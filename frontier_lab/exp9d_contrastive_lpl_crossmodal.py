"""Experiment 9D: Contrastive-LPL Dual-Trace Cross-Modal Hub in ALERM (0% labels, 0% classifier).

Evaluates whether Halvagal-Zenke LPL local decorrelation + CLAPP-inspired unimodal
cross-modal contrastive attractor alignment + bipolar NMDA hub sharpens cross-modal
digit class & instance retrieval, mismatch surprise AUROC, and cocktail-party rescue
on paired Spoken English Digits (SHD 0-9) + Real Saccadic DVS N-MNIST Digits (0-9).

Causal Ablation Arms (3 seeds [11, 23, 44], batch_size=64, epochs=14):
  1. Round8_Balanced_NMDA_Hub:        Round 8 baseline (`balanced_v2=True`, 2-br NMDA).
  2. Round9_DualTrace_NoContrastive:  Dual fast/slow traces (`cl_weight=0`, `lpl=0`), isolating dual trace.
  3. Round9_ContrastiveLPL_V3_Hub:    Full Round 9 hub (`cl_weight=0.65`, `lpl_hub_decorr=0.20`, bipolar NMDA).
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
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp9d_contrastive_lpl_crossmodal.json"


def _make_sub(arm: str, *, aud_dim: int, vis_dim: int, seed: int) -> CrossModalPAULASubstrate:
    common = dict(
        aud_dim=aud_dim,
        vis_dim=vis_dim,
        enc_dim=256,
        hub_dim=384,
        eta_pred=0.025,
        p_drop_mod=0.35,
        use_hub=True,
        n_branches=2,
        seed=seed,
    )
    if arm == "Round8_Balanced_NMDA_Hub":
        return CrossModalPAULASubstrate(**common, balanced_v2=True, contrastive_lpl_v3=False)
    if arm == "Round9_BipolarNMDA_NoLPL":
        return CrossModalPAULASubstrate(
            **common,
            balanced_v2=True,
            contrastive_lpl_v3=False,
            dendritic_nonlin="bipolar_nmda",
        )
    if arm == "Round9_CrossModal_LPL_VICReg":
        return CrossModalPAULASubstrate(
            **common,
            contrastive_lpl_v3=True,
            cl_weight=0.25,
            lpl_hub_decorr=0.25,
            dendritic_nonlin="bipolar_nmda",
        )
    raise ValueError(f"Unknown arm: {arm}")


def run_exp9d() -> Dict[str, Any]:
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

    arms = [
        "Round8_Balanced_NMDA_Hub",
        "Round9_BipolarNMDA_NoLPL",
        "Round9_CrossModal_LPL_VICReg",
    ]
    per_arm: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}

    print(
        f"=== [Exp 9D Contrastive-LPL Cross-Modal ALERM] Seeds={SEEDS} "
        f"(train={Xa_tr.shape}/{Xv_tr.shape}, test={Xa_te.shape}, 0% labels) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        for arm in arms:
            sub = _make_sub(arm, aud_dim=Xa_tr.shape[2], vis_dim=Xv_tr.shape[2], seed=s)
            sp = _train_crossmodal(sub, Xa_tr, Xv_tr, epochs=14, batch_size=64, seed=s)

            hal = sub.hallucinate_crossmodal(Xa_te, Xv_te, batch_size=32, seed=s + 9)
            sup_match = sub.compute_congruence_surprise(Xa_te, Xv_te, batch_size=32)
            sup_mism = sub.compute_congruence_surprise(Xa_te, Xv_mism, batch_size=32)
            emb_a, emb_v = sub.extract_hub_embeddings(Xa_te, Xv_te, batch_size=32, n_windows=4)
            ret = _retrieval_metrics(emb_a, emb_v, y_te)
            cp = sub.evaluate_cocktail_party_denoising(Xa_te, Xv_te, drop_fracs=(0.50, 0.75), batch_size=32, seed=s + 99)

            rec = {
                **hal,
                "mism_mse": compute_auroc(sup_mism["cross_pred_mse"], sup_match["cross_pred_mse"]),
                "mism_hub_dis": compute_auroc(sup_mism["hub_disagreement"], sup_match["hub_disagreement"]),
                "mism_combined": compute_auroc(sup_mism["combined_surprise"], sup_match["combined_surprise"]),
                **ret,
                "cp75_rescue_vs_audio": cp[0.75]["congruent_rescue_pct_vs_audio_only"],
                "cp75_rescue_vs_incong": cp[0.75]["congruent_rescue_pct_vs_incong"],
                "mean_spikes": sp,
            }
            per_arm[arm].append(rec)
            print(
                f"  {arm:32s}: a2v={rec['a2v_mse_drop_pct']:+6.2f}% (cos={rec['a2v_cos']:.3f}) | "
                f"v2a={rec['v2a_mse_drop_pct']:+6.2f}% | mism_dis={rec['mism_hub_dis']:.3f} (comb={rec['mism_combined']:.3f}) | "
                f"clsR1={rec['class_r1_pct']:.1f}% R5={rec['class_r5_pct']:.1f}% mrr={rec['inst_mrr']:.4f} | "
                f"cp75={rec['cp75_rescue_vs_audio']:+.2f}% (inc={rec['cp75_rescue_vs_incong']:+.2f}%)",
                flush=True,
            )

    out = {
        "seeds": SEEDS,
        "arms": {a: summarize_dicts(rows) for a, rows in per_arm.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 9D results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp9d()
