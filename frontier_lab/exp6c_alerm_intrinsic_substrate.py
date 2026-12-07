"""Experiment 6C: Readout-Free, Label-Free Intrinsic PAULA & ALERM Substrate Validation.

Evaluates PAULA/ALERM purely as a self-organizing predictive dynamical substrate
on real 20-class SHD spike trains (ZERO external classifiers, ZERO class labels
used in training):
  1. PAULA 'P' (Prediction): Self-supervised next-tick spike prediction using local
     directional error E_dir(t) = X(t) - X_hat(t), RetrogradeSignalEvent -> M_vector,
     and local PAULA spike-age plastic graph delays d(v, H).
  2. ALERM 'R & M' (Recall & Memory): Cue-triggered autonomous sequence completion
     (40% prefix cue -> 60% closed-loop self-sustained rollout in spike space) vs
     untrained, non-recurrent, and wrong-cue shuffled controls.
  3. ALERM 'A & E' (Geometry, Energy & Online Adaptation): Label-free spike-manifold
     Fisher discriminant ratio, centroid margin, participation ratio, Fisher-per-spike,
     and zero-reset continuous mid-stream 5x / 0.2x gain perturbation resilience.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.paula_spiking_network import PAULAPredictiveSubstrate, PAULASpikingConfig

SEEDS = [11, 23, 44]
OUT_PATH = Path(__file__).resolve().parent / "results" / "exp6c_alerm_intrinsic_substrate.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def compute_intrinsic_manifold_geometry(feats: np.ndarray, labels: np.ndarray, mean_spikes: float) -> Dict[str, float]:
    """Label-free geometric metrics on [N, D] spike features (0% classifier training)."""
    F = np.asarray(feats, dtype=np.float64)
    F_norm = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
    y = np.asarray(labels, dtype=np.int64)
    classes = np.unique(y)

    mu_all = F_norm.mean(axis=0, keepdims=True)
    centroids = np.stack([F_norm[y == c].mean(axis=0) for c in classes], axis=0)
    centroids_unit = centroids / (np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8)

    tr_sb = 0.0
    tr_sw = 0.0
    for idx, c in enumerate(classes):
        m = y == c
        fc = F_norm[m]
        diff_b = centroids[idx : idx + 1] - mu_all
        tr_sb += float(m.sum()) * float(np.sum(diff_b * diff_b))
        diff_w = fc - centroids[idx : idx + 1]
        tr_sw += float(np.sum(diff_w * diff_w))

    fisher = tr_sb / max(1e-8, tr_sw)

    # Cosine margin to true centroid vs closest competing centroid
    sims = F_norm @ centroids_unit.T  # [N, C]
    cls_map = {int(c): i for i, c in enumerate(classes)}
    true_idx = np.array([cls_map[int(v)] for v in y], dtype=np.int64)
    true_sims = sims[np.arange(len(y)), true_idx]
    sims_other = sims.copy()
    sims_other[np.arange(len(y)), true_idx] = -1e9
    best_other = sims_other.max(axis=1)
    cos_margin = float(np.mean(true_sims - best_other))

    # Effective participation ratio (dimensionality) via covariance Gram eigenvalues
    fc = F_norm - mu_all
    if fc.shape[0] > fc.shape[1]:
        cov = (fc.T @ fc) / float(len(fc))
    else:
        cov = (fc @ fc.T) / float(len(fc))
    ev = np.maximum(0.0, np.linalg.eigvalsh(cov))
    pr = float((ev.sum() ** 2) / max(1e-12, float(np.sum(ev * ev))))

    return {
        "fisher_ratio": float(fisher),
        "centroid_cos_margin": cos_margin,
        "participation_ratio": pr,
        "mean_spikes": float(mean_spikes),
        "fisher_per_spike": float(fisher / max(1e-4, float(mean_spikes))),
    }


def _train_predictive(
    variant: str,
    X_tr: np.ndarray,
    *,
    H_dim: int = 256,
    epochs: int = 8,
    batch_size: int = 32,
    seed: int = 11,
) -> PAULAPredictiveSubstrate:
    common_kw = dict(
        delta_decay=0.95,
        gamma_e=0.85,
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=16,
        f_target=0.10,
        k_homeo=1.6,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        local_rms_norm=True,
        rms_eps=1e-3,
        rh_decay=0.005,
        eta_post=0.015,
        eta_delay=0.06,
        eta_rec=0.012,
    )
    if variant == "untrained_vanilla":
        cfg = PAULASpikingConfig(**{k: v for k, v in common_kw.items() if k not in ("local_rms_norm", "rms_eps")},
                                 homeostatic_r=False, ei_shunting=False, eligibility_traces=False, retrograde_credit="none", plastic_delays=False)
        return PAULAPredictiveSubstrate(X_tr.shape[2], H_dim, cfg=cfg, eta_pred=0.0, hid_init_scale=4.0, seed=seed)
    elif variant == "pred_readback_only":
        cfg = PAULASpikingConfig(**common_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True,
                                 retrograde_credit="none", plastic_delays=False, heterogeneous_lambda=True, recurrent_ei=True)
        sub = PAULAPredictiveSubstrate(X_tr.shape[2], H_dim, cfg=cfg, eta_pred=0.03, hid_init_scale=4.0, seed=seed)
        learn_hid = False
    elif variant == "retro_fixed_delay":
        cfg = PAULASpikingConfig(**common_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True,
                                 retrograde_credit="aligned_retro", plastic_delays=False, heterogeneous_lambda=True, recurrent_ei=True)
        sub = PAULAPredictiveSubstrate(X_tr.shape[2], H_dim, cfg=cfg, eta_pred=0.03, hid_init_scale=4.0, seed=seed)
        learn_hid = True
    elif variant == "full_predictive_no_rec":
        cfg = PAULASpikingConfig(**common_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True,
                                 retrograde_credit="aligned_retro", plastic_delays=True, heterogeneous_lambda=True, recurrent_ei=False)
        sub = PAULAPredictiveSubstrate(X_tr.shape[2], H_dim, cfg=cfg, eta_pred=0.03, hid_init_scale=4.0, seed=seed)
        learn_hid = True
    elif variant == "full_predictive_paula":
        cfg = PAULASpikingConfig(**common_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True,
                                 retrograde_credit="aligned_retro", plastic_delays=True, heterogeneous_lambda=True, recurrent_ei=True)
        sub = PAULAPredictiveSubstrate(X_tr.shape[2], H_dim, cfg=cfg, eta_pred=0.03, hid_init_scale=4.0, seed=seed)
        learn_hid = True
    else:
        raise ValueError(variant)

    rng = np.random.default_rng(seed)
    x_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    n = len(x_t)
    for ep in range(epochs):
        lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            sub.train_step_self_supervised(x_t[idx], learn_pred=True, learn_hidden=learn_hid, lr_scale=lrs)
    return sub


def _eval_zero_reset_drift(
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    evolved: bool,
    seed: int,
) -> Dict[str, float]:
    """Stream continuous SHD test utterances across 1.0x -> 5.0x -> 0.2x gain shifts with NO reset."""
    n = min(len(X_te), 960)
    seg = n // 3
    rng = np.random.default_rng(seed + 88)
    order = rng.permutation(len(X_te))[:n]
    X_seq = X_te[order].astype(np.float32)

    if evolved:
        cfg = PAULASpikingConfig(
            delta_decay=0.95, gamma_e=0.85, lambda_param=8.0, r_base=0.35, b_base=0.80, c=4, max_delay=16,
            homeostatic_r=True, f_target=0.10, k_homeo=1.6, ei_shunting=True, g_shunt=1.6,
            input_shunt_norm=True, input_shunt_eps=0.02, eligibility_traces=True,
            retrograde_credit="aligned_retro", plastic_delays=True, local_rms_norm=True, rms_eps=1e-3,
            heterogeneous_lambda=True, recurrent_ei=True, eta_post=0.015, eta_delay=0.06, eta_rec=0.012,
        )
    else:
        cfg = PAULASpikingConfig(
            delta_decay=0.95, lambda_param=8.0, r_base=0.35, b_base=0.80, c=4, max_delay=16,
            homeostatic_r=False, ei_shunting=False, input_shunt_norm=False, eligibility_traces=True,
            retrograde_credit="none", plastic_delays=False, local_rms_norm=True, rms_eps=1e-3,
        )

    sub = PAULAPredictiveSubstrate(X_te.shape[2], 256, cfg=cfg, eta_pred=0.03, hid_init_scale=4.0, seed=seed)

    # Pre-adapt 4 epochs on normal 1.0x stream before measuring zero-reset phase shifts
    for _ in range(4):
        for s0 in range(0, seg, 32):
            sub.train_step_self_supervised(torch.from_numpy(X_seq[s0 : s0 + 32]), learn_pred=True, learn_hidden=evolved)

    def _run_phase(arr: np.ndarray) -> Dict[str, float]:
        sps, mses = [], []
        for s0 in range(0, len(arr), 32):
            xb = torch.from_numpy(arr[s0 : s0 + 32])
            # Update homeostatic F_avg & local E_dir continuously with NO state reset
            st = sub.train_step_self_supervised(xb, learn_pred=True, learn_hidden=evolved, lr_scale=0.35)
            sps.append(st["spikes"])
            mses.append(st["pred_mse"])
        return {"sp": float(np.mean(sps)), "mse": float(np.mean(mses))}

    p1 = _run_phase(X_seq[:seg] * 1.0)
    p2 = _run_phase(X_seq[seg : 2 * seg] * 5.0)
    p3 = _run_phase(X_seq[2 * seg : 3 * seg] * 0.2)

    sp_shift_5x = abs(p2["sp"] - p1["sp"]) / max(1e-4, p1["sp"]) * 100.0
    sp_shift_02x = abs(p3["sp"] - p1["sp"]) / max(1e-4, p1["sp"]) * 100.0
    return {
        "sp_1x": p1["sp"],
        "sp_5x": p2["sp"],
        "sp_02x": p3["sp"],
        "spike_drift_5x_pct": float(sp_shift_5x),
        "spike_drift_02x_pct": float(sp_shift_02x),
        "mse_ratio_5x": float(p2["mse"] / max(1e-6, p1["mse"])),
        "mse_ratio_02x": float(p3["mse"] / max(1e-6, p1["mse"])),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Exp 6C] Readout-Free, Label-Free Intrinsic PAULA & ALERM Validation (Official SHD) ===")
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, X_te, y_te = d["X_train"], d["X_test"], d["y_test"]
    print(f"  SHD shapes: train={X_tr.shape} (LABELS IGNORED), test={X_te.shape}")

    pred_variants = ["untrained_vanilla", "pred_readback_only", "retro_fixed_delay", "full_predictive_no_rec", "full_predictive_paula"]
    pred_rows: Dict[str, List[Dict[str, float]]] = {v: [] for v in pred_variants}
    comp_rows: Dict[str, List[Dict[str, float]]] = {k: [] for k in ("untrained", "no_rec", "full_paula", "shuffled_cue_ctrl")}
    geom_rows: Dict[str, List[Dict[str, float]]] = {k: [] for k in ("raw_cochlea", "untrained_vanilla", "self_sup_predictive_paula")}
    drift_rows: Dict[str, List[Dict[str, float]]] = {k: [] for k in ("vanilla_paula", "evolved_paula")}

    # Raw cochlea label-free geometry baseline
    raw_chunks = np.array_split(X_te.astype(np.float32), 4, axis=1)
    R_te_raw = np.concatenate([c.mean(axis=1) for c in raw_chunks], axis=1)
    geom_raw = compute_intrinsic_manifold_geometry(R_te_raw, y_te, float(X_te.sum(axis=(1, 2)).mean()))

    # Wrong-class shuffled-cue pairing for content-specificity control
    rng_sh = np.random.default_rng(707)
    shuf_order = rng_sh.permutation(len(X_te))
    for i in range(len(X_te)):
        if y_te[shuf_order[i]] == y_te[i]:
            shuf_order[i] = (shuf_order[i] + 13) % len(X_te)
    X_te_shuf = X_te[shuf_order]

    for s in SEEDS:
        print(f"\n--- Seed {s} ---")
        geom_rows["raw_cochlea"].append(geom_raw)

        subs: Dict[str, PAULAPredictiveSubstrate] = {}
        for v in pred_variants:
            sub = _train_predictive(v, X_tr, H_dim=256, epochs=8, batch_size=32, seed=s)
            subs[v] = sub
            pr = sub.predict_stream(X_te, batch_size=64)
            pred_rows[v].append(pr)
            print(f"  [Predict] {v:23s}: mse={pr['pred_mse']:.5f} (persist={pr['persist_mse']:.5f}, drop={pr['surprise_drop_vs_persist_pct']:+.2f}%) | cos={pr['pred_cos']:.3f} | sp={pr['mean_spikes']:.2f}", flush=True)

        # Autonomous sequence completion (40% cue -> 60% closed-loop suffix)
        c_un = subs["untrained_vanilla"].autonomous_complete(X_te, cue_frac=0.4, batch_size=64)
        c_nr = subs["full_predictive_no_rec"].autonomous_complete(X_te, cue_frac=0.4, batch_size=64)
        c_fu = subs["full_predictive_paula"].autonomous_complete(X_te, cue_frac=0.4, batch_size=64)
        c_sh = subs["full_predictive_paula"].autonomous_complete(X_te, cue_frac=0.4, batch_size=64, cue_override_np=X_te_shuf)
        comp_rows["untrained"].append(c_un)
        comp_rows["no_rec"].append(c_nr)
        comp_rows["full_paula"].append(c_fu)
        comp_rows["shuffled_cue_ctrl"].append(c_sh)
        print(f"  [Complete 40->60%] untrain_cos={c_un['sensory_completion_cos']:.3f} | no_rec_cos={c_nr['sensory_completion_cos']:.3f} | full_cos={c_fu['sensory_completion_cos']:.3f} (traj={c_fu['hidden_traj_cos']:.3f}) | shuf_ctrl={c_sh['sensory_completion_cos']:.3f}", flush=True)

        # Label-free intrinsic spike-manifold geometry
        F_un, sp_un = subs["untrained_vanilla"].extract_hidden_activity(X_te, batch_size=64)
        F_fp, sp_fp = subs["full_predictive_paula"].extract_hidden_activity(X_te, batch_size=64)
        g_un = compute_intrinsic_manifold_geometry(F_un, y_te, sp_un)
        g_fp = compute_intrinsic_manifold_geometry(F_fp, y_te, sp_fp)
        geom_rows["untrained_vanilla"].append(g_un)
        geom_rows["self_sup_predictive_paula"].append(g_fp)
        print(f"  [Manifold 0%-label] raw_fisher={geom_raw['fisher_ratio']:.4f} | untrain={g_un['fisher_ratio']:.4f} | full_pred={g_fp['fisher_ratio']:.4f} (margin={g_fp['centroid_cos_margin']:+.4f}, PR={g_fp['participation_ratio']:.1f})", flush=True)

        # Zero-reset mid-stream 5x / 0.2x drift
        dv = _eval_zero_reset_drift(X_te, y_te, evolved=False, seed=s)
        de = _eval_zero_reset_drift(X_te, y_te, evolved=True, seed=s)
        drift_rows["vanilla_paula"].append(dv)
        drift_rows["evolved_paula"].append(de)
        print(f"  [Zero-Reset Drift] vanilla_sp_drift_5x={dv['spike_drift_5x_pct']:.1f}%/0.2x={dv['spike_drift_02x_pct']:.1f}% | evolved={de['spike_drift_5x_pct']:.1f}%/{de['spike_drift_02x_pct']:.1f}%", flush=True)

    summary = {
        "seeds": SEEDS,
        "prediction_shd_test": {v: summarize_dicts(rows) for v, rows in pred_rows.items()},
        "autonomous_completion_40_to_60": {k: summarize_dicts(rows) for k, rows in comp_rows.items()},
        "label_free_manifold_geometry": {k: summarize_dicts(rows) for k, rows in geom_rows.items()},
        "zero_reset_midstream_drift": {k: summarize_dicts(rows) for k, rows in drift_rows.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete Exp 6C intrinsic ALERM validation to {OUT_PATH} in {summary['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
