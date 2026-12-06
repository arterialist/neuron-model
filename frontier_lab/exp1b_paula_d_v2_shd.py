"""Experiment 1B: PAULA-D v2 Resonant-Adaptive Dynamics, Bio-Scalable Minicolumns,
and NeuroBench Efficiency Accounting on Official SHD (5 seeds, 0% backprop, 0% replay).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_shd
from frontier_lab.paula_delay_cortex import (
    ColumnarBlockDecorrelatedReadout,
    PAULADecorrelatedReadout,
    PAULADelayCortexV2,
)

SEEDS = [11, 23, 44, 77, 91]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp1b_paula_d_v2_shd.json"


def summarize(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    return {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "std": float(np.std([r[k] for r in rows])),
            "vals": [float(r[k]) for r in rows],
        }
        for k in rows[0]
    }


def forgetting(R: np.ndarray) -> float:
    nt = R.shape[0]
    return float(np.mean([np.max(R[j:nt, j]) - R[nt - 1, j] for j in range(nt - 1)]))


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    d = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"].astype(np.float64), d["y_train"]
    X_te, y_te, spk_te = d["X_test"].astype(np.float64), d["y_test"], d["spk_test"]
    unseen = np.isin(spk_te, [4, 5])

    configs = [
        ("PAULA-D v1 Baseline (H=1024, G=1)", 1, 2.0, dict(
            h_neurons=1024, n_phases=4, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=28, in_scale=1.8, psp_decay=0.70, thresh_min=0.0, thresh_max=0.15,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=0.0, sfa_beta=0.0)),
        ("PAULA-D v2 Resonant (H=1024, w=2.0, G=1)", 1, 2.0, dict(
            h_neurons=1024, n_phases=4, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=28, in_scale=1.8, psp_decay=0.70, thresh_min=0.0, thresh_max=0.15,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=2.0, sfa_beta=0.0)),
        ("PAULA-D v2 Spiking+Res+SFA (H=1024, spk=1)", 1, 3.0, dict(
            h_neurons=1024, n_phases=4, fan_in=16, fan_rec=0, rec_rho=0.0,
            max_in_delay=28, in_scale=2.5, psp_decay=0.65, thresh_min=0.12, thresh_max=0.38,
            spike_mode=1, cooldown_c=2, readout_decay=0.90,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=1.8, sfa_beta=0.15, sfa_decay=0.92)),
        ("PAULA-D v2 Minicolumns (H=2048, G=4)", 4, 0.5, dict(
            h_neurons=2048, n_phases=4, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=30, in_scale=1.8, psp_decay=0.70, thresh_min=0.0, thresh_max=0.15,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=2.0, sfa_beta=0.0)),
        ("PAULA-D v2 Minicolumns (H=2048, G=8)", 8, 0.5, dict(
            h_neurons=2048, n_phases=4, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=30, in_scale=1.8, psp_decay=0.70, thresh_min=0.0, thresh_max=0.15,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=2.0, sfa_beta=0.0)),
        ("PAULA-D v2 Minicolumns (H=2048, G=16)", 16, 0.25, dict(
            h_neurons=2048, n_phases=4, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=30, in_scale=1.8, psp_decay=0.70, thresh_min=0.0, thresh_max=0.15,
            tonotopic_frac=0.75, tonotopic_sigma=8.0, res_omega_max=2.0, sfa_beta=0.0)),
    ]

    results: Dict[str, Any] = {"seeds": SEEDS, "models": {}}

    for name, G, alpha, kw in configs:
        rows = []
        for s in SEEDS:
            t0 = time.perf_counter()
            cortex = PAULADelayCortexV2(n_inputs=140, seed=s, **kw)
            R_tr = cortex.forward(X_tr)
            sp_tr, sy_tr = cortex.last_sparsity, cortex.last_synops_per_sample
            R_te = cortex.forward(X_te)
            sp_te, sy_te = cortex.last_sparsity, cortex.last_synops_per_sample

            # Fit both offline & 5-Task Class-IL strictly online (0% replay)
            if G == 1:
                ro = PAULADecorrelatedReadout(cortex.feat_dim, 20, alpha=alpha)
                mem_mb = (ro.P.nbytes + ro.W.nbytes) / (1024**2)
            else:
                ro = ColumnarBlockDecorrelatedReadout(cortex.feat_dim, 20, n_columns=G, alpha=alpha, n_phases=kw["n_phases"])
                mem_mb = ro.memory_bytes / (1024**2)

            rng = np.random.default_rng(s)
            R_mat = np.zeros((5, 5), dtype=np.float64)
            for t_idx in range(5):
                cls_t = list(range(t_idx * 4, (t_idx + 1) * 4))
                perm = rng.permutation(np.flatnonzero(np.isin(y_tr, cls_t)))
                ro.fit_stream(R_tr[perm], y_tr[perm], batch_size=512)
                preds = ro.predict_scores(R_te).argmax(axis=1)
                for j in range(t_idx + 1):
                    jm = np.isin(y_te, list(range(j * 4, (j + 1) * 4)))
                    R_mat[t_idx, j] = float((preds[jm] == y_te[jm]).mean() * 100.0)

            preds_f = ro.predict_scores(R_te).argmax(axis=1)
            dt_s = time.perf_counter() - t0
            rows.append({
                "overall": float((preds_f == y_te).mean() * 100.0),
                "unseen_spk": float((preds_f[unseen] == y_te[unseen]).mean() * 100.0),
                "forgetting_5task": forgetting(R_mat),
                "sparsity_pct": float(sp_te * 100.0),
                "synops_per_sample": float(sy_te),
                "decorr_mem_mb": float(mem_mb),
                "time_s": float(dt_s),
            })
        summ = summarize(rows)
        results["models"][name] = summ
        print(
            f"{name:44s} | Acc={summ['overall']['mean']:.2f}±{summ['overall']['std']:.2f}% "
            f"| Unseen={summ['unseen_spk']['mean']:.2f}% | Sp={summ['sparsity_pct']['mean']:.1f}% "
            f"| SynOps={summ['synops_per_sample']['mean']:.0f} | Mem={summ['decorr_mem_mb']['mean']:.1f}MB "
            f"| Forget={summ['forgetting_5task']['mean']:.2f}% ({summ['time_s']['mean']:.1f}s)"
        )

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved PAULA-D v2 & NeuroBench SHD results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
