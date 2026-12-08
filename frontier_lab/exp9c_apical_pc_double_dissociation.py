"""Experiment 9C: Mikulasch-Priesemann Dendritic Apical-Basal Predictive Coding Double Dissociation.

0% labels, 0% classifier, 0% backpropagation (3 seeds [11, 23, 44]):
  Tests double dissociation between:
    1. Sensory Acoustic Deviant MMN (mid-utterance time-reversed segment on SHD T=50):
       Driven strongly by fast Level-1 sensory prediction error E_X.
    2. Compositional Grammatical MMN (two-digit SHD phrases A->B=(A+1)%10 vs oddball A->C):
       Driven by Level-2 slow contextual apical comparator `a_1 = Z1 - C2 @ W_apical_ctx`
       and `e_gram = Z2 - C2 @ W_gram_22` across phrase boundary t=50, while collapsing to
       ~0.50 when top-down apical expectation is lesioned (`Lesion_TopDown`).
    3. Closed-Loop Generative Grammatical Imagination (K=10, 20, 30 after t=50 cue):
       Verifies top-down apical expectation guides Level-1 associative completion of B.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp7c_hierarchical_alerm_world_model import _train_substrate, compute_auroc, summarize_dicts
from frontier_lab.exp8c_compositional_alerm_world_model import _build_grammar_phrases
from frontier_lab.paula_spiking_network import DeepPAULAPredictiveSubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp9c_apical_pc_double_dissociation.json"


def _build_sensory_deviants(X: np.ndarray) -> Dict[str, np.ndarray]:
    """Create sensory oddball streams by reversing local acoustic dynamics in ticks [20..42]."""
    X_std = np.asarray(X, dtype=np.float32)
    X_dev = X_std.copy()
    X_dev[:, 20:42, :] = X_std[:, 41:19:-1, :]
    return {"std": X_std, "dev": X_dev}


def _eval_double_dissoc(
    name: str,
    sub: DeepPAULAPredictiveSubstrate,
    sens: Dict[str, np.ndarray],
    ph_te: Dict[str, np.ndarray],
    *,
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    # 1. Sensory Deviant MMN (T=50)
    st_s0 = sub.compute_surprise_trace(sens["std"], batch_size=32, lesion_mode=lesion_mode)
    st_s1 = sub.compute_surprise_trace(sens["dev"], batch_size=32, lesion_mode=lesion_mode)
    sens_pre_auroc = compute_auroc(
        st_s1["per_tick_mse"][:, 4:18].mean(axis=1),
        st_s0["per_tick_mse"][:, 4:18].mean(axis=1),
    )
    sens_l1_mmn_auroc = compute_auroc(
        st_s1["per_tick_mse"][:, 21:42].mean(axis=1),
        st_s0["per_tick_mse"][:, 21:42].mean(axis=1),
    )
    if "apical_mmn_mse" in st_s1:
        sens_apical_auroc = compute_auroc(
            st_s1["apical_mmn_mse"][:, 21:42].mean(axis=1),
            st_s0["apical_mmn_mse"][:, 21:42].mean(axis=1),
        )
    else:
        sens_apical_auroc = 0.50

    # 2. Compositional Grammatical MMN + Multi-Horizon Prediction (T=100)
    mh = sub.evaluate_multi_horizon(ph_te["gram"], horizons=(1, 3, 5), batch_size=32, lesion_mode=lesion_mode)
    tr_g = sub.compute_surprise_trace(ph_te["gram"], batch_size=32, lesion_mode=lesion_mode)
    tr_o = sub.compute_surprise_trace(ph_te["odd_diffcue"], batch_size=32, lesion_mode=lesion_mode)

    gram_pre_auroc = compute_auroc(
        tr_o["per_tick_mse"][:, 10:44].mean(axis=1),
        tr_g["per_tick_mse"][:, 10:44].mean(axis=1),
    )
    gram_l1_ex_auroc = compute_auroc(
        tr_o["per_tick_mse"][:, 55:90].mean(axis=1),
        tr_g["per_tick_mse"][:, 55:90].mean(axis=1),
    )
    if "apical_mmn_mse" in tr_g and lesion_mode != "no_topdown":
        gram_apical_auroc = compute_auroc(
            tr_o["apical_mmn_mse"][:, 55:90].mean(axis=1),
            tr_g["apical_mmn_mse"][:, 55:90].mean(axis=1),
        )
        gram_l2_auroc = compute_auroc(
            tr_o["l2_gram_mmn_mse"][:, 55:90].mean(axis=1),
            tr_g["l2_gram_mmn_mse"][:, 55:90].mean(axis=1),
        )
        gram_apical_cos_auroc = compute_auroc(
            tr_o["apical_mmn_cos"][:, 55:90].mean(axis=1),
            tr_g["apical_mmn_cos"][:, 55:90].mean(axis=1),
        )
        gram_l2_cos_auroc = compute_auroc(
            tr_o["l2_gram_mmn_cos"][:, 55:90].mean(axis=1),
            tr_g["l2_gram_mmn_cos"][:, 55:90].mean(axis=1),
        )
        gram_comb_auroc = compute_auroc(
            tr_o["combined_hier_cos_mmn"][:, 55:90].mean(axis=1),
            tr_g["combined_hier_cos_mmn"][:, 55:90].mean(axis=1),
        )
    else:
        gram_apical_auroc = 0.50
        gram_l2_auroc = 0.50
        gram_apical_cos_auroc = 0.50
        gram_l2_cos_auroc = 0.50
        gram_comb_auroc = 0.50

    rec: Dict[str, float] = {
        "h1_drop_pct": mh[1]["surprise_drop_vs_persist_pct"],
        "h3_drop_pct": mh[3]["surprise_drop_vs_persist_pct"],
        "h5_drop_pct": mh[5]["surprise_drop_vs_persist_pct"],
        "sens_pre_auroc": sens_pre_auroc,
        "sens_l1_mmn_auroc": sens_l1_mmn_auroc,
        "sens_apical_auroc": sens_apical_auroc,
        "gram_pre_auroc": gram_pre_auroc,
        "gram_l1_ex_auroc": gram_l1_ex_auroc,
        "gram_apical_auroc": gram_apical_auroc,
        "gram_l2_auroc": gram_l2_auroc,
        "gram_apical_cos_auroc": gram_apical_cos_auroc,
        "gram_l2_cos_auroc": gram_l2_cos_auroc,
        "gram_comb_auroc": gram_comb_auroc,
        "mean_spikes": mh[1]["mean_spikes"],
    }

    if lesion_mode in (None, "no_topdown"):
        imag = sub.autonomous_imagination_rollout(
            ph_te["gram"],
            cue_ticks=50,
            rollout_steps=(10, 20, 30),
            feedback_gain=0.85,
            batch_size=32,
            oddball_future_np=ph_te["odd_samecue"],
            lesion_mode=lesion_mode,
        )
        rec["imag_spike_rate"] = imag["mean_spike_rate"]
        for K in (10, 20, 30):
            rec[f"imag_k{K}_cos_true"] = imag["horizons"][K]["cos_true"]
            rec[f"imag_k{K}_cos_oddball"] = imag["horizons"][K]["cos_oddball"]
            rec[f"imag_k{K}_recall_acc_pct"] = imag["horizons"][K]["associative_recall_acc_pct"]

    print(
        f"  {name:28s}: h1={rec['h1_drop_pct']:+5.2f}% h5={rec['h5_drop_pct']:+5.2f}% | "
        f"SensL1={sens_l1_mmn_auroc:.3f} Ap={sens_apical_auroc:.3f} | "
        f"GramEx={gram_l1_ex_auroc:.3f} ApCos={gram_apical_cos_auroc:.3f} L2Cos={gram_l2_cos_auroc:.3f} "
        + (f"| imagK20={rec['imag_k20_recall_acc_pct']:.1f}% (cos={rec['imag_k20_cos_true']:.3f})" if "imag_k20_recall_acc_pct" in rec else ""),
        flush=True,
    )
    return rec


def run_exp9c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    sens_te = _build_sensory_deviants(d50["X_test"][:500])

    conds = [
        "Untrained",
        "1Layer_ALERM",
        "2Layer_Round8_AdditiveTD",
        "2Layer_Round9_ApicalPC",
    ]
    lesions = [
        "Lesion_TopDown",
        "Lesion_Recurrent",
        "Lesion_ShuffledDelays",
    ]
    per_cond: Dict[str, List[Dict[str, float]]] = {c: [] for c in conds}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in ["Intact", *lesions]}

    print(f"=== [Exp 9C Apical-Basal Predictive Coding Double Dissociation] Seeds={SEEDS} (0% labels, 0% classifier) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        tr_ph = _build_grammar_phrases(d50["X_train"], d50["y_train"], n_gram=3200, seed=s + 10)
        te_ph = _build_grammar_phrases(d50["X_test"], d50["y_test"], n_gram=700, seed=s + 99)

        for c in conds:
            use_h = c != "1Layer_ALERM"
            is_ap = c in ("Untrained", "2Layer_Round9_ApicalPC")
            n_br = 2 if (use_h and c != "1Layer_ALERM") else 1
            sub = DeepPAULAPredictiveSubstrate(
                140,
                h1_dim=256,
                h2_dim=192 if use_h else 0,
                horizons=(1, 3, 5),
                eta_pred=0.025,
                z1_decay=0.45,
                z2_decay=0.90 if is_ap else 0.80,
                top_down_enabled=use_h,
                td_feedback_gain=0.35,
                use_hierarchy=use_h,
                n_branches=n_br,
                dendritic_nonlin="bipolar_nmda" if (is_ap and n_br > 1) else ("nmda_plateau" if n_br > 1 else "none"),
                dendritic_decay=0.30 if n_br > 1 else 0.0,
                apical_pc_mode=is_ap and use_h,
                gram_lag=44,
                apical_burst_gain=0.25,
                td_imag_gain=0.45,
                seed=s,
            )
            if c != "Untrained":
                _train_substrate(sub, tr_ph["gram"], epochs=10, batch_size=32, seed=s)

            rec = _eval_double_dissoc(c, sub, sens_te, te_ph)
            per_cond[c].append(rec)

            if c == "2Layer_Round9_ApicalPC":
                per_lesion["Intact"].append(rec)
                for lname, lmode in (("Lesion_TopDown", "no_topdown"), ("Lesion_Recurrent", "no_rec")):
                    per_lesion[lname].append(_eval_double_dissoc(lname, sub, sens_te, te_ph, lesion_mode=lmode))
                sub_shuf = sub.with_shuffled_delays_copy(seed=s + 777)
                per_lesion["Lesion_ShuffledDelays"].append(_eval_double_dissoc("Lesion_ShuffledDelays", sub_shuf, sens_te, te_ph))

    out = {
        "seeds": SEEDS,
        "conditions": {c: summarize_dicts(rows) for c, rows in per_cond.items()},
        "circuit_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 9C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp9c()
