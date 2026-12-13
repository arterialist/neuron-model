"""Phase 3A-Supplement (`I3A_Pin`): Clean Same-Channel Peak-to-Final Engram Pinning & Causal STC Lesion.

Forensic follow-up to cross-domain `exp_i3a_crystallization.py`:
  In cross-domain `SHD -> N-MNIST`, `Lesion_No_STC_PAULA` and `BP_Sequential_Sparse` already
  collapsed to ~19.5% (forgetting Tasks 0..3) BEFORE t=5, leaving little room for further drop
  during t=5->10 on disjoint visual channels.
  Here we track EVERY task's own static readout columns `W_ro[:, 2k:2k+2]` and top-10% column
  engram sets (no cross-task mean-subtraction artifact!) from its exact peak step `t = k+1` to
  the final step `t = 5` on shared-channel SHD 5-task (140 audio ch, 10 spoken digits), across
  all 27 models (3 families x N in {128, 256, 384} x 3 seeds [11, 23, 44]).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

INTERP_DIR = Path(__file__).resolve().parents[1]
NEURON_MODEL_ROOT = INTERP_DIR.parent
for _p in (str(INTERP_DIR), str(NEURON_MODEL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp20b_ssc35_and_unified_cl import _make_cl_net
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork
from src.models import BackpropRecurrentSNN, set_thread_caps

WIDTHS = [128, 256, 384]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA_Unified_CL", "Lesion_No_STC_PAULA", "BP_Sequential_Sparse"]
OUT_PATH = INTERP_DIR / "results" / "exp_i3a_within_domain_pinning.json"


def _get_w_ro_cols(model: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw [4*N, 10] and neuron-summed [N, 10] static readout weights (ZERO data!)."""
    if isinstance(model, PAULASpikingNetwork):
        ro = model.readout_layer
        w = (ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)).detach().cpu().numpy()
        N = model.hidden_layers[0].out_dim
    else:
        w = model.ro.weight.detach().cpu().numpy().T
        N = model.hidden_dim
    return w.copy(), w.reshape(4, N, 10).sum(axis=0).copy()


def _worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    family, width, seed = args
    os.environ["OMP_NUM_THREADS"] = "2"
    set_thread_caps()
    t0 = time.perf_counter()

    d = load_shd(n_bins=40, n_channels=140, max_time=1.0, use_cache=True)
    tasks_tr, tasks_te = [], []
    for k in range(5):
        cl = [2 * k, 2 * k + 1]
        mtr = np.isin(d["y_train"], cl)
        mte = np.isin(d["y_test"], cl)
        tasks_tr.append((d["X_train"][mtr].astype(np.float32), d["y_train"][mtr].astype(np.int64)))
        tasks_te.append((d["X_test"][mte].astype(np.float32), d["y_test"][mte].astype(np.int64)))

    rng = np.random.default_rng(seed + 909)
    if family == "PAULA_Unified_CL":
        base = _make_cl_net(140, 10, 12, "Unified_LCNE_STC", seed)
        model: Any = PAULASpikingNetwork(140, [width], 10, cfg=PAULASpikingConfig(**vars(base.cfg)), learn_hidden=True, hid_init_scale=4.2, seed=seed)
        model.pretrain_predictive_unsupervised(tasks_tr[0][0], epochs=3, batch_size=64, seed=seed)
        opt = None
    elif family == "Lesion_No_STC_PAULA":
        base = _make_cl_net(140, 10, 12, "Lesion_Naive_Live", seed)
        model = PAULASpikingNetwork(140, [width], 10, cfg=PAULASpikingConfig(**vars(base.cfg)), learn_hidden=True, hid_init_scale=4.2, seed=seed)
        model.pretrain_predictive_unsupervised(tasks_tr[0][0], epochs=3, batch_size=64, seed=seed)
        opt = None
    else:
        torch.manual_seed(seed)
        model = BackpropRecurrentSNN(140, width, 10, n_ro_windows=4, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)

    is_paula = isinstance(model, PAULASpikingNetwork)
    k10 = max(4, int(round(0.10 * width)))

    def _eval_tasks() -> List[float]:
        accs = []
        for xev, yev in tasks_te:
            if is_paula:
                p = model.predict_scores(xev, batch_size=128).argmax(axis=1)
            else:
                model.eval()
                with torch.no_grad():
                    p = model(torch.from_numpy(xev)).argmax(dim=1).numpy()
            accs.append(float((p == yev).mean() * 100.0))
        return accs

    R = np.zeros((5, 5), dtype=np.float64)
    peak_w_cols: Dict[int, np.ndarray] = {}
    peak_top_sets: Dict[int, List[set]] = {}
    peak_hid_reps: Dict[int, np.ndarray] = {}

    for tid, (xt, yt) in enumerate(tasks_tr):
        if is_paula:
            for _ in range(4):
                perm = rng.permutation(len(xt))
                for s0 in range(0, len(xt), 64):
                    idx = perm[s0 : s0 + 64]
                    model.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))
        else:
            assert opt is not None
            model.train()
            Xt, yt_t = torch.from_numpy(xt), torch.from_numpy(yt)
            t_rate = 4.2 / 40.0
            for _ in range(4):
                perm = rng.permutation(len(Xt))
                for s0 in range(0, len(Xt), 64):
                    idx = perm[s0 : s0 + 64]
                    opt.zero_grad()
                    log, spk = model.forward_with_spikes(Xt[idx])
                    mr = spk.mean()
                    loss = F.cross_entropy(log, yt_t[idx]) + 0.28 * (mr + 4.0 * F.relu(mr - t_rate))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            model.eval()

        R[tid, :] = _eval_tasks()
        w_full, w_sum = _get_w_ro_cols(model)
        peak_w_cols[tid] = w_full[:, 2 * tid : 2 * tid + 2].copy()
        peak_top_sets[tid] = [
            set(np.argsort(w_sum[:, 2 * tid])[-k10:].tolist()),
            set(np.argsort(w_sum[:, 2 * tid + 1])[-k10:].tolist()),
        ]
        # Snapshot hidden representation on task tid's test trials
        xev_t = torch.from_numpy(tasks_te[tid][0])
        with torch.no_grad():
            if is_paula:
                _, _, outs, _ = model.forward_batch(xev_t, record_traces=False, update_homeostasis=False, training=False)
                O_t = outs[0]["O_seq"].mean(dim=1).numpy()
            else:
                _, O_seq = model.forward_with_spikes(xev_t)
                O_t = O_seq.mean(dim=1).numpy()
        peak_hid_reps[tid] = O_t.copy()

    # Final comparison at t=5 for Tasks 0..3 (peak -> final!)
    w_fin, w_fin_sum = _get_w_ro_cols(model)
    forgets, w_cos_list, jac_list, rep_cos_list, w_norm_ratio_list = [], [], [], [], []
    for tid in range(4):
        forgets.append(float(R[tid, tid] - R[4, tid]))
        # Column cosine of task tid's own 2 readout columns (peak -> final)
        A = peak_w_cols[tid]
        B = w_fin[:, 2 * tid : 2 * tid + 2]
        c_vals = [float(np.dot(A[:, j], B[:, j]) / ((np.linalg.norm(A[:, j]) * np.linalg.norm(B[:, j])) + 1e-8)) for j in (0, 1)]
        w_cos_list.append(float(np.mean(c_vals)))
        # L2 weight norm retention ratio ||B|| / ||A||
        n_vals = [float(np.linalg.norm(B[:, j]) / (np.linalg.norm(A[:, j]) + 1e-8)) for j in (0, 1)]
        w_norm_ratio_list.append(float(np.mean(n_vals)))
        # Pure column-own top-10% Jaccard (zero cross-task subtraction confound!)
        s_fin = [
            set(np.argsort(w_fin_sum[:, 2 * tid])[-k10:].tolist()),
            set(np.argsort(w_fin_sum[:, 2 * tid + 1])[-k10:].tolist()),
        ]
        j_vals = [len(peak_top_sets[tid][j] & s_fin[j]) / float(len(peak_top_sets[tid][j] | s_fin[j])) for j in (0, 1)]
        jac_list.append(float(np.mean(j_vals)))
        # Hidden representation cosine (peak -> final)
        xev_t = torch.from_numpy(tasks_te[tid][0])
        with torch.no_grad():
            if is_paula:
                _, _, outs, _ = model.forward_batch(xev_t, record_traces=False, update_homeostasis=False, training=False)
                O_f = outs[0]["O_seq"].mean(dim=1).numpy()
            else:
                _, O_seq = model.forward_with_spikes(xev_t)
                O_f = O_seq.mean(dim=1).numpy()
        O_p = peak_hid_reps[tid]
        rc = np.sum(O_p * O_f, axis=1) / ((np.linalg.norm(O_p, axis=1) * np.linalg.norm(O_f, axis=1)) + 1e-8)
        rep_cos_list.append(float(np.mean(rc)))

    rec = {
        "family": family,
        "width": width,
        "seed": seed,
        "final_acc": float(np.mean(R[4, :])),
        "forgetting_peak_to_final": float(np.mean(forgets)),
        "w_ro_col_cosine_peak_to_final": float(np.mean(w_cos_list)),
        "w_ro_norm_ratio_peak_to_final": float(np.mean(w_norm_ratio_list)),
        "col_engram_jaccard_peak_to_final": float(np.mean(jac_list)),
        "hid_rep_cosine_peak_to_final": float(np.mean(rep_cos_list)),
        "per_task_final": [round(float(x), 2) for x in R[4, :]],
        "per_task_peak": [round(float(R[k, k]), 2) for k in range(5)],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  DONE [{family:20s} N={width:3d} S={seed}] acc={rec['final_acc']:.1f}% forget={rec['forgetting_peak_to_final']:.1f}pp | "
        f"WroCos={rec['w_ro_col_cosine_peak_to_final']:.3f} Jac={rec['col_engram_jaccard_peak_to_final']:.3f} RepCos={rec['hid_rep_cosine_peak_to_final']:.3f} t={rec['elapsed_s']}s",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.perf_counter()
    jobs = [(f, w, s) for f in FAMILIES for w in WIDTHS for s in SEEDS]
    print(f"=== [Phase 3A Within-Domain Peak-to-Final Engram Pinning: {len(jobs)} models] ===", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        records = list(ex.map(_worker, jobs))

    forgets = np.array([r["forgetting_peak_to_final"] for r in records])
    laws = {}
    for k in ("w_ro_col_cosine_peak_to_final", "col_engram_jaccard_peak_to_final", "hid_rep_cosine_peak_to_final"):
        x = np.array([r[k] for r in records])
        rp, pp = stats.pearsonr(x, forgets)
        rs, ps = stats.spearmanr(x, forgets)
        laws[k] = {"pearson_r": float(rp), "r_squared": float(rp * rp), "pearson_p": float(pp), "spearman_rho": float(rs), "spearman_p": float(ps)}

    out = {"widths": WIDTHS, "seeds": SEEDS, "families": FAMILIES, "predictive_laws": laws, "records": records, "wall_s": round(time.perf_counter() - t0, 1)}
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print("\nSaved within-domain pinning ->", OUT_PATH, "wall=", out["wall_s"], "s")
    print("Predictive Laws vs Peak-to-Final Forgetting (R^2):", {k: round(v["r_squared"], 4) for k, v in laws.items()})


if __name__ == "__main__":
    main()
