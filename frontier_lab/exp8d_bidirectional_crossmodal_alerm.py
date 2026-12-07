"""Experiment 8D: Bidirectional Balanced Cross-Modal Binding & Cocktail-Party Denoising in ALERM.

Uses paired Spoken English Digits (SHD 0-9) + Saccadic Event MNIST Digits (0-9)
with 0% labels, 0% classifier, 0% backpropagation:
  1. Bidirectional hallucination: Audio -> Visual (`a2v`) AND Visual -> Audio (`v2a`)
     with online per-stream RMS variance normalization + rectified dendritic predictors.
  2. Zero-label Audio-Visual Mismatch Detection AUROC (variance-balanced E_dir + hub disagreement).
  3. Zero-label Cross-Modal Retrieval (instance Recall@1, Recall@5, MRR + class Recall@1, Recall@5)
     enhanced by reciprocal batch-centered cross-modal attractor alignment.
  4. Cocktail-Party Sensory Rescue (`drop_frac = 0.50, 0.75`): can congruent vision reconstruct
     heavily masked audio channels better than audio-only AND better than incongruent vision?
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from frontier_lab.data_loaders import load_av_digits
from frontier_lab.exp7c_hierarchical_alerm_world_model import compute_auroc
from frontier_lab.exp7d_crossmodal_alerm_binding import (
    _retrieval_metrics,
    _train_crossmodal,
    summarize_dicts,
)
from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp8d_bidirectional_crossmodal_alerm.json"


def run_exp8d() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=11)
    Xa_tr, Xv_tr = d["Xa_train"], d["Xv_train"]
    Xa_te, Xv_te, y_te = d["Xa_test"], d["Xv_test"], d["y_test"]

    rng_m = np.random.default_rng(505)
    mism_idx = np.arange(len(y_te))
    for i in range(len(y_te)):
        j = int(rng_m.integers(0, len(y_te)))
        while y_te[j] == y_te[i]:
            j = int(rng_m.integers(0, len(y_te)))
        mism_idx[i] = j
    Xv_mism = Xv_te[mism_idx]

    conds = [
        "Untrained",
        "Unimodal_NoHub",
        "Round7_Unbalanced_Hub",
        "Round8_Balanced_NMDA_Hub",
    ]
    per_cond: Dict[str, List[Dict[str, float]]] = {c: [] for c in conds}

    print(
        f"=== [Exp 8D Bidirectional Balanced Cross-Modal ALERM] 3 Seeds {SEEDS} "
        f"(train={Xa_tr.shape}/{Xv_tr.shape}, test={Xa_te.shape}, 0% labels) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        for c in conds:
            use_hub = c != "Unimodal_NoHub"
            is_v2 = c == "Round8_Balanced_NMDA_Hub"
            sub = CrossModalPAULASubstrate(
                aud_dim=Xa_tr.shape[2],
                vis_dim=Xv_tr.shape[2],
                enc_dim=256,
                hub_dim=384,
                eta_pred=0.025,
                p_drop_mod=0.35,
                use_hub=use_hub,
                balanced_v2=is_v2,
                n_branches=2 if is_v2 else 1,
                seed=s,
            )
            sp = 0.0
            if c != "Untrained":
                sp = _train_crossmodal(sub, Xa_tr, Xv_tr, epochs=14, batch_size=64, seed=s)

            hal = sub.hallucinate_crossmodal(Xa_te, Xv_te, batch_size=32, seed=s + 9)
            sup_match = sub.compute_congruence_surprise(Xa_te, Xv_te, batch_size=32)
            sup_mism = sub.compute_congruence_surprise(Xa_te, Xv_mism, batch_size=32)
            emb_a, emb_v = sub.extract_hub_embeddings(Xa_te, Xv_te, batch_size=32, n_windows=4)
            ret = _retrieval_metrics(emb_a, emb_v, y_te)
            cp = sub.evaluate_cocktail_party_denoising(Xa_te, Xv_te, drop_fracs=(0.50, 0.75), batch_size=32, seed=s + 99)

            rec = {
                **hal,
                "mismatch_auroc_cross_mse": compute_auroc(sup_mism["cross_pred_mse"], sup_match["cross_pred_mse"]),
                "mismatch_auroc_hub_dis": compute_auroc(sup_mism["hub_disagreement"], sup_match["hub_disagreement"]),
                "mismatch_auroc_combined": compute_auroc(sup_mism["combined_surprise"], sup_match["combined_surprise"]),
                **ret,
                "cp50_audio_only_mse": cp[0.50]["audio_only_masked_mse"],
                "cp50_cong_vis_mse": cp[0.50]["congruent_vis_masked_mse"],
                "cp50_incong_vis_mse": cp[0.50]["incongruent_vis_masked_mse"],
                "cp50_rescue_vs_audio_pct": cp[0.50]["congruent_rescue_pct_vs_audio_only"],
                "cp50_rescue_vs_incong_pct": cp[0.50]["congruent_rescue_pct_vs_incong"],
                "cp50_cong_cos": cp[0.50]["congruent_vis_masked_cos"],
                "cp50_audio_only_cos": cp[0.50]["audio_only_masked_cos"],
                "cp75_audio_only_mse": cp[0.75]["audio_only_masked_mse"],
                "cp75_cong_vis_mse": cp[0.75]["congruent_vis_masked_mse"],
                "cp75_incong_vis_mse": cp[0.75]["incongruent_vis_masked_mse"],
                "cp75_rescue_vs_audio_pct": cp[0.75]["congruent_rescue_pct_vs_audio_only"],
                "cp75_rescue_vs_incong_pct": cp[0.75]["congruent_rescue_pct_vs_incong"],
                "mean_spikes": sp,
            }
            per_cond[c].append(rec)
            print(
                f"  {c:26s}: a2v={rec['a2v_mse_drop_pct']:+6.2f}% (cos={rec['a2v_cos']:.3f}/shuf={rec['a2v_shuffled_cos']:.3f}) | "
                f"v2a={rec['v2a_mse_drop_pct']:+6.2f}% | mism={rec['mismatch_auroc_combined']:.3f} "
                f"(mse={rec['mismatch_auroc_cross_mse']:.3f}/dis={rec['mismatch_auroc_hub_dis']:.3f}) | "
                f"clsR1={rec['class_r1_pct']:.1f}% | cp75={rec['cp75_rescue_vs_audio_pct']:+.2f}% (inc={rec['cp75_rescue_vs_incong_pct']:+.2f}%)",
                flush=True,
            )

    out = {
        "seeds": SEEDS,
        "conditions": {c: summarize_dicts(rows) for c, rows in per_cond.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 8D Bidirectional Cross-Modal ALERM results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp8d()
