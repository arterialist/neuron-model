"""Experiment 8C: Readout-Free Compositional World Model, Imagination & Circuit Lesioning in ALERM.

0% labels during training, 0% classifier anywhere, 0% backpropagation:
  1. Compositional Sequential Grammar Benchmark (`T=100`, two-digit SHD phrases (A, B)):
       - Unlabeled training set strictly follows cyclic grammar B = (A + 1) % 10
         with uniform digit frequency in both Slot 1 and Slot 2.
       - Zero-shot Mismatch Negativity (MMN) AUROC strictly from local E_dir:
         pre-boundary control (`t in [10..44]`, ~0.50) vs post-boundary Oddball (`t in [52..85]`).
  2. Closed-Loop Autonomous Generative Imagination (`K = 10, 20, 30` ticks after `t=50` cue):
       - Firing stability, cosine to true grammatical B vs oddball C, and zero-label
         Associative Phrase Recall Accuracy (`cos(imagined, B_true) > cos(imagined, C_oddball)`).
  3. Surgical Causal Circuit Lesioning on trained `2Layer_Dendritic_FullTopDown`:
       - `Intact`, `Lesion_TopDown`, `Lesion_Recurrent`, `Lesion_LinearDendrites`, `Lesion_ShuffledDelays`.
  4. 5-Group Zero-Replay Continual Predictive Retention (`SHD T=80`):
       - `Naive` vs `Round7_Cons_kWTA` vs `Round8_DendriticSurpriseGated` (`n_branches=4`, NMDA).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp7c_hierarchical_alerm_world_model import _train_substrate, compute_auroc, summarize_dicts
from frontier_lab.paula_spiking_network import DeepPAULAPredictiveSubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp8c_compositional_alerm_world_model.json"


def _build_grammar_phrases(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_gram: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Construct uniform two-digit phrases (A, B) with A, B in 0..9."""
    rng = np.random.default_rng(seed)
    by_digit = [np.flatnonzero(y == d) for d in range(10)]
    T1 = X.shape[1]
    C = X.shape[2]

    gram = np.zeros((n_gram, 2 * T1, C), dtype=np.float32)
    odd_samecue = np.zeros((n_gram, 2 * T1, C), dtype=np.float32)
    odd_diffcue = np.zeros((n_gram, 2 * T1, C), dtype=np.float32)

    for i in range(n_gram):
        a = i % 10
        b = (a + 1) % 10
        c = (a + int(rng.integers(2, 10))) % 10  # Guaranteed != (a + 1) % 10

        ia = int(rng.choice(by_digit[a]))
        ia2 = int(rng.choice(by_digit[a]))
        ib = int(rng.choice(by_digit[b]))
        ic = int(rng.choice(by_digit[c]))

        gram[i, :T1] = X[ia]
        gram[i, T1:] = X[ib]

        odd_samecue[i, :T1] = X[ia]
        odd_samecue[i, T1:] = X[ic]

        odd_diffcue[i, :T1] = X[ia2]
        odd_diffcue[i, T1:] = X[ic]

    perm = rng.permutation(n_gram)
    return {
        "gram": gram[perm],
        "odd_samecue": odd_samecue[perm],
        "odd_diffcue": odd_diffcue[perm],
    }


def _eval_compositional(
    name: str,
    sub: DeepPAULAPredictiveSubstrate,
    X_gram: np.ndarray,
    X_odd_diff: np.ndarray,
    X_odd_same: np.ndarray,
    *,
    lesion_mode: str | None = None,
) -> Dict[str, float]:
    mh = sub.evaluate_multi_horizon(X_gram, horizons=(1, 3, 5), batch_size=32, lesion_mode=lesion_mode)
    tr_g = sub.compute_surprise_trace(X_gram, batch_size=32, lesion_mode=lesion_mode)
    tr_o = sub.compute_surprise_trace(X_odd_diff, batch_size=32, lesion_mode=lesion_mode)

    # Pre-boundary control [10..44] vs Post-boundary compositional violation [52..85]
    pre_g = tr_g["per_tick_mse"][:, 10:44].mean(axis=1)
    pre_o = tr_o["per_tick_mse"][:, 10:44].mean(axis=1)
    post_g = tr_g["per_tick_mse"][:, 52:85].mean(axis=1)
    post_o = tr_o["per_tick_mse"][:, 52:85].mean(axis=1)

    pre_auroc = compute_auroc(pre_o, pre_g)
    post_auroc = compute_auroc(post_o, post_g)
    ratio_g = post_g / np.maximum(1e-6, pre_g)
    ratio_o = post_o / np.maximum(1e-6, pre_o)
    mmn_ratio_auroc = compute_auroc(ratio_o, ratio_g)
    mmn_spike_ratio = float(ratio_o.mean() / max(1e-6, float(ratio_g.mean())))

    rec: Dict[str, float] = {
        "h1_drop_pct": mh[1]["surprise_drop_vs_persist_pct"],
        "h3_drop_pct": mh[3]["surprise_drop_vs_persist_pct"],
        "h5_drop_pct": mh[5]["surprise_drop_vs_persist_pct"],
        "pre_boundary_auroc": pre_auroc,
        "post_boundary_mmn_auroc": post_auroc,
        "mmn_ratio_auroc": mmn_ratio_auroc,
        "mmn_spike_ratio": mmn_spike_ratio,
        "mean_spikes": mh[1]["mean_spikes"],
    }
    if lesion_mode is None:
        imag = sub.autonomous_imagination_rollout(
            X_gram,
            cue_ticks=50,
            rollout_steps=(10, 20, 30),
            feedback_gain=0.85,
            batch_size=32,
            oddball_future_np=X_odd_same,
        )
        rec["imag_spike_rate"] = imag["mean_spike_rate"]
        for K in (10, 20, 30):
            rec[f"imag_k{K}_cos_true"] = imag["horizons"][K]["cos_true"]
            rec[f"imag_k{K}_cos_oddball"] = imag["horizons"][K]["cos_oddball"]
            rec[f"imag_k{K}_recall_acc_pct"] = imag["horizons"][K]["associative_recall_acc_pct"]
            rec[f"imag_k{K}_norm_ratio"] = imag["horizons"][K]["norm_ratio"]

    print(
        f"  {name:30s}: h1={rec['h1_drop_pct']:+5.2f}% h5={rec['h5_drop_pct']:+5.2f}% | "
        f"preAUC={pre_auroc:.3f} postMMN={post_auroc:.3f} (rat={mmn_ratio_auroc:.3f}, {mmn_spike_ratio:.2f}x)"
        + (f" | imagK20_rec={rec['imag_k20_recall_acc_pct']:.1f}% (cos={rec['imag_k20_cos_true']:.3f})" if lesion_mode is None else ""),
        flush=True,
    )
    return rec


def run_exp8c() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    d80 = load_shd(n_bins=80, n_channels=140, max_time=1.0)

    conds = [
        "Untrained",
        "1Layer_ALERM",
        "2Layer_NoTopDown",
        "2Layer_Dendritic_FullTopDown",
    ]
    lesion_names = [
        "Lesion_TopDown",
        "Lesion_Recurrent",
        "Lesion_LinearDendrites",
        "Lesion_ShuffledDelays",
    ]
    per_cond: Dict[str, List[Dict[str, float]]] = {c: [] for c in conds}
    per_lesion: Dict[str, List[Dict[str, float]]] = {k: [] for k in ["Intact", *lesion_names]}
    cl_buckets: Dict[str, List[Dict[str, float]]] = {
        "naive": [],
        "round7_cons_kwta": [],
        "round8_dendritic_surprise_gated": [],
    }

    print(f"=== [Exp 8C Compositional ALERM World Model & Lesioning] 3 Seeds {SEEDS} (0% labels, 0% classifier) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        tr_ph = _build_grammar_phrases(d50["X_train"], d50["y_train"], n_gram=3200, seed=s + 10)
        te_ph = _build_grammar_phrases(d50["X_test"], d50["y_test"], n_gram=700, seed=s + 99)

        for c in conds:
            use_h = c != "1Layer_ALERM"
            td_on = c == "2Layer_Dendritic_FullTopDown"
            n_br = 2 if c == "2Layer_Dendritic_FullTopDown" else 1
            nl = "nmda_plateau" if c == "2Layer_Dendritic_FullTopDown" else "none"
            sub = DeepPAULAPredictiveSubstrate(
                140,
                h1_dim=256,
                h2_dim=192 if use_h else 0,
                horizons=(1, 3, 5),
                eta_pred=0.025,
                z1_decay=0.45,
                z2_decay=0.80,
                top_down_enabled=td_on,
                td_feedback_gain=0.35,
                use_hierarchy=use_h,
                n_branches=n_br,
                dendritic_nonlin=nl,
                dendritic_decay=0.30 if n_br > 1 else 0.0,
                seed=s,
            )
            if c != "Untrained":
                _train_substrate(sub, tr_ph["gram"], epochs=10, batch_size=32, seed=s)

            rec = _eval_compositional(c, sub, te_ph["gram"], te_ph["odd_diffcue"], te_ph["odd_samecue"])
            per_cond[c].append(rec)

            if c == "2Layer_Dendritic_FullTopDown":
                per_lesion["Intact"].append({k: rec[k] for k in ["h1_drop_pct", "h3_drop_pct", "h5_drop_pct", "post_boundary_mmn_auroc", "mmn_ratio_auroc"]})
                for lname, lmode in (
                    ("Lesion_TopDown", "no_topdown"),
                    ("Lesion_Recurrent", "no_rec"),
                    ("Lesion_LinearDendrites", "linear_dendrites"),
                ):
                    lrec = _eval_compositional(lname, sub, te_ph["gram"], te_ph["odd_diffcue"], te_ph["odd_samecue"], lesion_mode=lmode)
                    per_lesion[lname].append({k: lrec[k] for k in ["h1_drop_pct", "h3_drop_pct", "h5_drop_pct", "post_boundary_mmn_auroc", "mmn_ratio_auroc"]})
                sub_shuf = sub.with_shuffled_delays_copy(seed=s + 777)
                srec = _eval_compositional("Lesion_ShuffledDelays", sub_shuf, te_ph["gram"], te_ph["odd_diffcue"], te_ph["odd_samecue"])
                per_lesion["Lesion_ShuffledDelays"].append({k: srec[k] for k in ["h1_drop_pct", "h3_drop_pct", "h5_drop_pct", "post_boundary_mmn_auroc", "mmn_ratio_auroc"]})

        # 5-Group Label-Free Continual Predictive Retention on SHD T=80
        X80_tr, y80_tr = d80["X_train"], d80["y_train"]
        X80_te, y80_te = d80["X_test"], d80["y_test"]
        for cname, kw in (
            ("naive", dict(metaplastic_consolidation=False, dendritic_kwta_frac=0.0, n_branches=1, dendritic_nonlin="none", dendritic_surprise_gating=False)),
            ("round7_cons_kwta", dict(metaplastic_consolidation=True, dendritic_kwta_frac=0.20, n_branches=1, dendritic_nonlin="none", dendritic_surprise_gating=False)),
            ("round8_dendritic_surprise_gated", dict(metaplastic_consolidation=True, dendritic_kwta_frac=0.20, n_branches=4, dendritic_nonlin="nmda_plateau", dendritic_decay=0.30, dendritic_surprise_gating=True, alpha_branch_consol=2.0, beta_branch_consol=10.0)),
        ):
            sub_cl = DeepPAULAPredictiveSubstrate(
                140, h1_dim=256, h2_dim=192, horizons=(1, 3, 5), eta_pred=0.025, top_down_enabled=True, td_feedback_gain=0.35, use_hierarchy=True, seed=s, **kw
            )
            R5 = np.zeros((5, 5), dtype=np.float64)
            for gid in range(5):
                gm = (y80_tr >= gid * 4) & (y80_tr < (gid + 1) * 4)
                _train_substrate(sub_cl, X80_tr[gm], epochs=6, batch_size=32, seed=s + gid)
                for ev_g in range(gid + 1):
                    em = (y80_te >= ev_g * 4) & (y80_te < (ev_g + 1) * 4)
                    R5[gid, ev_g] = sub_cl.evaluate_multi_horizon(X80_te[em], horizons=(1,), batch_size=64)[1]["surprise_drop_vs_persist_pct"]
            cl_buckets[cname].append({
                "mean_h1_drop_pct": float(np.mean(R5[4, :])),
                "group0_h1_drop_pct": float(R5[4, 0]),
                "drop_forget_pct": float(np.mean([np.max(R5[j:5, j]) - R5[4, j] for j in range(4)])),
            })
        print(
            f"  [5-Grp Pred Retention seed={s}] Naive={cl_buckets['naive'][-1]['mean_h1_drop_pct']:+.2f}% (fg={cl_buckets['naive'][-1]['drop_forget_pct']:.2f}%) | "
            f"R7={cl_buckets['round7_cons_kwta'][-1]['mean_h1_drop_pct']:+.2f}% (fg={cl_buckets['round7_cons_kwta'][-1]['drop_forget_pct']:.2f}%) | "
            f"R8_Dend={cl_buckets['round8_dendritic_surprise_gated'][-1]['mean_h1_drop_pct']:+.2f}% (fg={cl_buckets['round8_dendritic_surprise_gated'][-1]['drop_forget_pct']:.2f}%)",
            flush=True,
        )

    out = {
        "seeds": SEEDS,
        "compositional_conditions": {c: summarize_dicts(rows) for c, rows in per_cond.items()},
        "circuit_lesions": {k: summarize_dicts(rows) for k, rows in per_lesion.items()},
        "continual_predictive_5group_zero_replay": {k: summarize_dicts(v) for k, v in cl_buckets.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 8C Compositional World Model results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp8c()
