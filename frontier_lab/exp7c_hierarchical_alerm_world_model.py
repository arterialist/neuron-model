"""Experiment 7C: Hierarchical Readout-Free ALERM World Model on Official SHD.

0% labels, 0% classifier, 0% backpropagation:
  1. Multi-horizon spike prediction (t+1, t+3, t+5) vs persistence baseline.
  2. Closed-loop 40% -> 60% autonomous sequence completion vs shuffled-cue control.
  3. Zero-shot Temporal Violation Detection AUROC strictly from local E_dir:
       (a) Forward vs Time-Reversed SHD utterances.
       (b) Intact vs Mid-Utterance Chimeric Splices (digit A t<40 + digit B t>=40)
           and post-splice surprise ratio.
  4. Label-Free, Zero-Replay Continual Predictive Retention across 5 disjoint 4-digit groups.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.paula_spiking_network import DeepPAULAPredictiveSubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp7c_hierarchical_alerm_world_model.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact rank-based Mann-Whitney AUROC (0.5 = chance, 1.0 = perfect)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return 0.5
    all_v = np.concatenate([pos, neg])
    order = np.argsort(all_v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    # Handle ties with average rank
    sv = all_v[order]
    i = 0
    while i < len(sv):
        j = i + 1
        while j < len(sv) and sv[j] == sv[i]:
            j += 1
        if j - i > 1:
            avg_r = 0.5 * (ranks[order[i]] + ranks[order[j - 1]])
            ranks[order[i:j]] = avg_r
        i = j
    r_pos = ranks[:n_p].sum()
    return float((r_pos - n_p * (n_p + 1) / 2.0) / float(n_p * n_n))


def _train_substrate(
    sub: DeepPAULAPredictiveSubstrate,
    X_tr: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
) -> None:
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    n = len(X_tr)
    for ep in range(epochs):
        lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            sub.train_step_predictive(X_t[idx], learn_pred=True, learn_hidden=True, lr_scale=lrs)


def _eval_substrate(
    name: str,
    sub: DeepPAULAPredictiveSubstrate,
    X_te: np.ndarray,
    X_te_rev: np.ndarray,
    X_te_splice: np.ndarray,
    X_shuf_cue: np.ndarray,
) -> Dict[str, float]:
    mh = sub.evaluate_multi_horizon(X_te, horizons=(1, 3, 5), batch_size=32)
    comp = sub.autonomous_complete(X_te, cue_frac=0.4, feedback_gain=0.85, batch_size=32)
    comp_shuf = sub.autonomous_complete(X_te, cue_frac=0.4, feedback_gain=0.85, batch_size=32, cue_override_np=X_shuf_cue)

    tr_intact = sub.compute_surprise_trace(X_te, batch_size=32)
    tr_rev = sub.compute_surprise_trace(X_te_rev, batch_size=32)
    tr_spl = sub.compute_surprise_trace(X_te_splice, batch_size=32)

    rev_auroc = compute_auroc(tr_rev["per_sample_mse"], tr_intact["per_sample_mse"])

    # Mid-utterance Chimeric Splice occurs at tick t=40 (t-index 39 in t+1 diff [0..78])
    pre_int = tr_intact["per_tick_mse"][:, 25:38].mean(axis=1)
    post_int = tr_intact["per_tick_mse"][:, 39:48].mean(axis=1)
    pre_spl = tr_spl["per_tick_mse"][:, 25:38].mean(axis=1)
    post_spl = tr_spl["per_tick_mse"][:, 39:48].mean(axis=1)

    ratio_int = post_int / np.maximum(1e-6, pre_int)
    ratio_spl = post_spl / np.maximum(1e-6, pre_spl)
    splice_auroc_ratio = compute_auroc(ratio_spl, ratio_int)
    splice_auroc_raw = compute_auroc(post_spl, post_int)
    splice_spike_ratio = float(ratio_spl.mean() / max(1e-6, float(ratio_int.mean())))

    rec = {
        "h1_mse": mh[1]["pred_mse"],
        "h1_drop_pct": mh[1]["surprise_drop_vs_persist_pct"],
        "h1_cos": mh[1]["pred_cos"],
        "h3_mse": mh[3]["pred_mse"],
        "h3_drop_pct": mh[3]["surprise_drop_vs_persist_pct"],
        "h3_cos": mh[3]["pred_cos"],
        "h5_mse": mh[5]["pred_mse"],
        "h5_drop_pct": mh[5]["surprise_drop_vs_persist_pct"],
        "h5_cos": mh[5]["pred_cos"],
        "mean_spikes": mh[1]["mean_spikes"],
        "comp_sens_cos": comp["sensory_completion_cos"],
        "comp_hid_cos": comp["hidden_traj_cos"],
        "comp_shuf_sens_cos": comp_shuf["sensory_completion_cos"],
        "reversal_auroc": rev_auroc,
        "splice_auroc_ratio": splice_auroc_ratio,
        "splice_auroc_raw": splice_auroc_raw,
        "splice_spike_ratio": splice_spike_ratio,
    }
    if "per_sample_td_mse" in tr_intact and "per_sample_td_mse" in tr_rev:
        rec["td_reversal_auroc"] = compute_auroc(tr_rev["per_sample_td_mse"], tr_intact["per_sample_td_mse"])
    print(
        f"  {name:32s}: h1_drop={rec['h1_drop_pct']:+5.2f}% h3={rec['h3_drop_pct']:+5.2f}% h5={rec['h5_drop_pct']:+5.2f}% | "
        f"comp={rec['comp_sens_cos']:.3f} (shuf={rec['comp_shuf_sens_cos']:.3f}) | "
        f"rev_auc={rec['reversal_auroc']:.3f} spl_auc={rec['splice_auroc_ratio']:.3f} (ratio={rec['splice_spike_ratio']:.2f}x)",
        flush=True,
    )
    return rec


def run_exp7c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_te, y_te = d["X_test"], d["y_test"]

    X_te_rev = X_te[:, ::-1, :].copy()
    rng_sp = np.random.default_rng(777)
    # Build deterministic wrong-digit chimeric splices & wrong-digit cue controls (labels only for constructing test benchmark!)
    shuf_idx = np.arange(len(X_te))
    for i in range(len(X_te)):
        cand = int(rng_sp.integers(0, len(X_te)))
        while y_te[cand] == y_te[i]:
            cand = int(rng_sp.integers(0, len(X_te)))
        shuf_idx[i] = cand
    X_shuf_cue = X_te[shuf_idx]
    X_te_splice = X_te.copy()
    X_te_splice[:, 40:, :] = X_shuf_cue[:, 40:, :]

    conds = [
        "Untrained",
        "1Layer_ALERM_Round6",
        "2Layer_Hierarchical_NoTopDown",
        "2Layer_Hierarchical_FullTopDown",
    ]
    per_cond: Dict[str, List[Dict[str, float]]] = {c: [] for c in conds}
    cl_pred_naive: List[Dict[str, float]] = []
    cl_pred_cons: List[Dict[str, float]] = []

    print(f"=== [Exp 7C Hierarchical ALERM World Model] 3 Seeds {SEEDS} (0% labels, 0% classifier) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        for c in conds:
            use_h = c != "1Layer_ALERM_Round6"
            td_on = c == "2Layer_Hierarchical_FullTopDown"
            sub = DeepPAULAPredictiveSubstrate(
                140, h1_dim=256, h2_dim=192 if use_h else 0, horizons=(1, 3, 5),
                eta_pred=0.025, z1_decay=0.45, z2_decay=0.80,
                top_down_enabled=td_on, td_feedback_gain=0.35, use_hierarchy=use_h, seed=s,
            )
            if c != "Untrained":
                _train_substrate(sub, X_tr, epochs=12, batch_size=32, seed=s)
            per_cond[c].append(_eval_substrate(c, sub, X_te, X_te_rev, X_te_splice, X_shuf_cue))

        # Label-Free Zero-Replay 5-Group Continual Predictive Retention (4 digits per group)
        for use_cons, bucket in ((False, cl_pred_naive), (True, cl_pred_cons)):
            sub_cl = DeepPAULAPredictiveSubstrate(
                140, h1_dim=256, h2_dim=192, horizons=(1, 3, 5),
                eta_pred=0.025, top_down_enabled=True, td_feedback_gain=0.35, use_hierarchy=True,
                metaplastic_consolidation=use_cons,
                dendritic_kwta_frac=0.20 if use_cons else 0.0,
                seed=s,
            )
            R5 = np.zeros((5, 5), dtype=np.float64)
            for gid in range(5):
                gm = (y_tr >= gid * 4) & (y_tr < (gid + 1) * 4)
                _train_substrate(sub_cl, X_tr[gm], epochs=6, batch_size=32, seed=s + gid)
                for ev_g in range(gid + 1):
                    em = (y_te >= ev_g * 4) & (y_te < (ev_g + 1) * 4)
                    R5[gid, ev_g] = sub_cl.evaluate_multi_horizon(X_te[em], horizons=(1,), batch_size=64)[1]["surprise_drop_vs_persist_pct"]
            final_drops = R5[4, :].tolist()
            cl_rec = {
                "mean_h1_drop_pct": float(np.mean(final_drops)),
                "group0_h1_drop_pct": float(R5[4, 0]),
                "drop_forget_pct": float(np.mean([np.max(R5[j:5, j]) - R5[4, j] for j in range(4)])),
            }
            bucket.append(cl_rec)
        print(
            f"  [Label-Free 5-Grp Pred Retention seed={s}] Naive={cl_pred_naive[-1]['mean_h1_drop_pct']:+.2f}% "
            f"(g0={cl_pred_naive[-1]['group0_h1_drop_pct']:+.2f}%, fg={cl_pred_naive[-1]['drop_forget_pct']:.2f}%) | "
            f"Cons_kWTA={cl_pred_cons[-1]['mean_h1_drop_pct']:+.2f}% (g0={cl_pred_cons[-1]['group0_h1_drop_pct']:+.2f}%, fg={cl_pred_cons[-1]['drop_forget_pct']:.2f}%)",
            flush=True,
        )

    out = {
        "seeds": SEEDS,
        "conditions": {c: summarize_dicts(rows) for c, rows in per_cond.items()},
        "continual_predictive_5group_zero_replay": {
            "naive": summarize_dicts(cl_pred_naive),
            "metaplastic_ui_plast_kwta": summarize_dicts(cl_pred_cons),
        },
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 7C Hierarchical ALERM World Model results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp7c()
