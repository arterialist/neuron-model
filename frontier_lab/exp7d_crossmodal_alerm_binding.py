"""Experiment 7D: Cross-Modal Audio-Visual Binding in Readout-Free PAULA (ALERM Hub).

Uses paired Spoken English Digits (SHD 0-9) + Saccadic Event MNIST Digits (0-9)
with 0% labels, 0% classifier, 0% backpropagation:
  1. Audio-only -> Visual & Visual-only -> Audio spike hallucination (MSE drop & cosine).
  2. Zero-label Audio-Visual Mismatch Detection AUROC purely from local cross-modal E_dir
     & centered hub disagreement.
  3. Zero-label Cross-Modal Retrieval (instance Recall@1, Recall@5, MRR + semantic-class
     Recall@1, Recall@5 evaluated post-hoc on unseen paired test set).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_av_digits
from frontier_lab.exp7c_hierarchical_alerm_world_model import compute_auroc
from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp7d_crossmodal_alerm_binding.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def _retrieval_metrics(emb_a: np.ndarray, emb_v: np.ndarray, y_te: np.ndarray) -> Dict[str, float]:
    na = emb_a / np.maximum(1e-8, np.linalg.norm(emb_a, axis=1, keepdims=True))
    nv = emb_v / np.maximum(1e-8, np.linalg.norm(emb_v, axis=1, keepdims=True))
    sim = na @ nv.T  # [N, N]
    n = len(sim)
    order = np.argsort(-sim, axis=1)

    inst_r1, inst_r5, inst_mrr = [], [], []
    cls_r1, cls_r5 = [], []
    for i in range(n):
        ranked = order[i]
        pos = int(np.flatnonzero(ranked == i)[0])
        inst_r1.append(1.0 if pos == 0 else 0.0)
        inst_r5.append(1.0 if pos < 5 else 0.0)
        inst_mrr.append(1.0 / float(pos + 1))

        top_classes = y_te[ranked[:5]]
        cls_r1.append(1.0 if top_classes[0] == y_te[i] else 0.0)
        cls_r5.append(1.0 if y_te[i] in top_classes else 0.0)

    return {
        "inst_r1_pct": float(np.mean(inst_r1) * 100.0),
        "inst_r5_pct": float(np.mean(inst_r5) * 100.0),
        "inst_mrr": float(np.mean(inst_mrr)),
        "class_r1_pct": float(np.mean(cls_r1) * 100.0),
        "class_r5_pct": float(np.mean(cls_r5) * 100.0),
    }


def _train_crossmodal(
    sub: CrossModalPAULASubstrate,
    Xa: np.ndarray,
    Xv: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    xa_t = torch.from_numpy(np.asarray(Xa, dtype=np.float32))
    xv_t = torch.from_numpy(np.asarray(Xv, dtype=np.float32))
    n = len(Xa)
    sp_last = 0.0
    for ep in range(epochs):
        lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        sps = []
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = sub.train_step_crossmodal(xa_t[idx], xv_t[idx], learn_pred=True, learn_hidden=True, lr_scale=lrs)
            sps.append(st["spikes"])
        sp_last = float(np.mean(sps))
    return sp_last


def run_exp7d() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=11)
    Xa_tr, Xv_tr = d["Xa_train"], d["Xv_train"]
    Xa_te, Xv_te, y_te = d["Xa_test"], d["Xv_test"], d["y_test"]

    # Deterministic wrong-digit pairings for mismatch AUROC
    rng_m = np.random.default_rng(505)
    mism_idx = np.arange(len(y_te))
    for i in range(len(y_te)):
        j = int(rng_m.integers(0, len(y_te)))
        while y_te[j] == y_te[i]:
            j = int(rng_m.integers(0, len(y_te)))
        mism_idx[i] = j
    Xv_mism = Xv_te[mism_idx]

    conds = ["Untrained", "Unimodal_NoHub", "Full_CrossModal_ALERM_Hub"]
    per_cond: Dict[str, List[Dict[str, float]]] = {c: [] for c in conds}

    print(
        f"=== [Exp 7D Cross-Modal ALERM Binding] 3 Seeds {SEEDS} "
        f"(train={Xa_tr.shape}/{Xv_tr.shape}, test={Xa_te.shape}, 0% labels) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"\n--- Seed {s} ---", flush=True)
        for c in conds:
            use_hub = c != "Unimodal_NoHub"
            sub = CrossModalPAULASubstrate(
                aud_dim=Xa_tr.shape[2],
                vis_dim=Xv_tr.shape[2],
                enc_dim=256,
                hub_dim=384,
                eta_pred=0.025,
                p_drop_mod=0.35,
                use_hub=use_hub,
                seed=s,
            )
            sp = 0.0
            if c != "Untrained":
                sp = _train_crossmodal(sub, Xa_tr, Xv_tr, epochs=14, batch_size=32, seed=s)

            hal = sub.hallucinate_crossmodal(Xa_te, Xv_te, batch_size=32, seed=s + 9)
            sup_match = sub.compute_congruence_surprise(Xa_te, Xv_te, batch_size=32)
            sup_mism = sub.compute_congruence_surprise(Xa_te, Xv_mism, batch_size=32)
            emb_a, emb_v = sub.extract_hub_embeddings(Xa_te, Xv_te, batch_size=32, n_windows=4)
            ret = _retrieval_metrics(emb_a, emb_v, y_te)

            rec = {
                **hal,
                "mismatch_auroc_cross_mse": compute_auroc(sup_mism["cross_pred_mse"], sup_match["cross_pred_mse"]),
                "mismatch_auroc_hub_dis": compute_auroc(sup_mism["hub_disagreement"], sup_match["hub_disagreement"]),
                "mismatch_auroc_combined": compute_auroc(sup_mism["combined_surprise"], sup_match["combined_surprise"]),
                **ret,
                "mean_spikes": sp,
            }
            per_cond[c].append(rec)
            print(
                f"  {c:28s}: a2v_drop={rec['a2v_mse_drop_pct']:+5.2f}% (cos={rec['a2v_cos']:.3f}/shuf={rec['a2v_shuffled_cos']:.3f}) | "
                f"v2a_drop={rec['v2a_mse_drop_pct']:+5.2f}% (cos={rec['v2a_cos']:.3f}/shuf={rec['v2a_shuffled_cos']:.3f}) | "
                f"mism_auc={rec['mismatch_auroc_combined']:.3f} | cls_R@1={rec['class_r1_pct']:.1f}% MRR={rec['inst_mrr']:.4f}",
                flush=True,
            )

    out = {
        "seeds": SEEDS,
        "conditions": {c: summarize_dicts(rows) for c, rows in per_cond.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 7D Cross-Modal ALERM Binding results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp7d()
