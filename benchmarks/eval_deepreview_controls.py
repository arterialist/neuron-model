"""Standalone matched control and diagnostic suite addressing peer-review queries.

Runs strictly under ``torch.no_grad()`` using the unmodified ``PAULASpikingNetwork`` and
``DeepPAULAPredictiveSubstrate`` implementations on cached official datasets:
  A. Exp. 7C forecasting controls: full-channel causal linear AR + matched 1L frozen-hidden
     spiking reservoir with trained linear predictive heads (3 seeds {11, 23, 44}).
  B. HLOP projection ordering diagnostic on 10-task SHD (CL12, 3 seeds): measures exact
     fractional subspace leakage ||H Δu_info||_F / ||Δu_info||_F and retention under
     pre-scaling HLOP (0.85) vs. post-scaling HLOP (0.85 and 1.00).
  C. Continual-learning controls on 5-task DVS10 and 7-task SSC-14 (3 seeds): joint-training
     upper bounds on both custom splits plus matched frozen-hidden q^4 continual baseline
     on 5-task DVS10 (with per-task final accuracy vectors).
  D. Matched controls directly at the SHD G0 (88.49%) operating point (3 seeds):
     frozen-G0 (with and without 5-epoch HDP-LPL pretraining), fixed-delay, zero-delay,
     and plastic-delay arms, reporting both overall (2,264 clips) and speaker-disjoint
     held-out speakers 4 & 5 (1,840 clips) test accuracy.
  E. SSC-35 4-window random-projection null ridge-penalty sweep (alpha in {2, 20, 200, 1000})
     at N_tr=6,000, widths 384 vs. 768 across 3 seeds.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
OUT_PATH = ROOT / "exp_deepreview_controls.json"
SEEDS = [11, 23, 44]


def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in rows[0]:
        v0 = rows[0][k]
        if isinstance(v0, (int, float, np.floating, np.integer)):
            vals = [float(r[k]) for r in rows]
            out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
        elif isinstance(v0, list) and v0 and isinstance(v0[0], (int, float, np.floating, np.integer)):
            arr = np.asarray([r[k] for r in rows], dtype=np.float64)
            out[k] = {"mean": arr.mean(axis=0).tolist(), "std": arr.std(axis=0).tolist()}
    return out


# ---------------------------------------------------------------------------
# Suite A: Exp. 7C forecasting controls (Linear AR + Frozen-hidden 1L reservoir)
# ---------------------------------------------------------------------------
def _run_suite_a_linear_ar() -> Dict[str, Any]:
    d = np.load(CACHE / "shd_T80_C140_M1.00.npz")
    X_tr = d["X_train"].astype(np.float32)
    X_te = d["X_test"].astype(np.float32)

    def causal_trace(X: np.ndarray, decay: float) -> np.ndarray:
        B, T, C = X.shape
        Z = np.zeros_like(X)
        zc = np.zeros((B, C), dtype=np.float32)
        om = 1.0 - decay
        for t in range(T):
            zc = decay * zc + om * X[:, t, :]
            Z[:, t, :] = zc
        return Z

    # Two causal exponential input traces matching z1_decay=0.45 and z2_decay=0.80
    Z_tr = np.concatenate([causal_trace(X_tr, 0.45), causal_trace(X_tr, 0.80)], axis=2)
    Z_te = np.concatenate([causal_trace(X_te, 0.45), causal_trace(X_te, 0.80)], axis=2)
    D = Z_tr.shape[2]
    out: Dict[str, Any] = {}
    for alpha in (2.0, 50.0):
        key = f"linear_ar_2trace_alpha{int(alpha)}"
        res_a: Dict[str, Any] = {}
        for h in (1, 3, 5):
            A = Z_tr[:, :-h, :].reshape(-1, D).astype(np.float64)
            Y = X_tr[:, h:, :].reshape(-1, X_tr.shape[2]).astype(np.float64)
            # Add intercept
            A_b = np.concatenate([A, np.ones((A.shape[0], 1), dtype=np.float64)], axis=1)
            reg = alpha * np.eye(D + 1, dtype=np.float64)
            reg[-1, -1] = 0.0
            W = np.linalg.solve(A_b.T @ A_b + reg, A_b.T @ Y)

            A_te = Z_te[:, :-h, :].reshape(-1, D).astype(np.float64)
            A_te_b = np.concatenate([A_te, np.ones((A_te.shape[0], 1), dtype=np.float64)], axis=1)
            Y_te = X_te[:, h:, :].reshape(-1, X_te.shape[2]).astype(np.float64)
            pred = A_te_b @ W
            mse = float(np.mean((Y_te - pred) ** 2))
            pers = float(np.mean((X_te[:, h:, :] - X_te[:, :-h, :]) ** 2))
            drop = float((1.0 - mse / max(1e-12, pers)) * 100.0)
            res_a[f"h{h}_mse"] = mse
            res_a[f"h{h}_drop_pct"] = drop
        out[key] = res_a
    return out


def _suite_a_frozen_worker(seed: int) -> Tuple[int, Dict[str, float]]:
    torch.set_num_threads(2)
    from benchmarks.paula_spiking_network import DeepPAULAPredictiveSubstrate

    d = np.load(CACHE / "shd_T80_C140_M1.00.npz")
    X_tr = d["X_train"].astype(np.float32)
    X_te = d["X_test"].astype(np.float32)

    sub = DeepPAULAPredictiveSubstrate(
        140,
        h1_dim=256,
        h2_dim=0,
        horizons=(1, 3, 5),
        eta_pred=0.025,
        z1_decay=0.45,
        z2_decay=0.80,
        top_down_enabled=False,
        td_feedback_gain=0.35,
        use_hierarchy=False,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(X_tr)
    n = len(X_tr)
    epochs = 12
    for ep in range(epochs):
        lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        for s0 in range(0, n, 32):
            idx = perm[s0 : s0 + 32]
            sub.train_step_predictive(X_t[idx], learn_pred=True, learn_hidden=False, lr_scale=lrs)

    mh = sub.evaluate_multi_horizon(X_te, horizons=(1, 3, 5), batch_size=32)
    rec = {
        "h1_mse": float(mh[1]["pred_mse"]),
        "h1_drop_pct": float(mh[1]["surprise_drop_vs_persist_pct"]),
        "h3_mse": float(mh[3]["pred_mse"]),
        "h3_drop_pct": float(mh[3]["surprise_drop_vs_persist_pct"]),
        "h5_mse": float(mh[5]["pred_mse"]),
        "h5_drop_pct": float(mh[5]["surprise_drop_vs_persist_pct"]),
        "mean_spikes": float(mh[1]["mean_spikes"]),
    }
    print(
        f"[Suite A Frozen-7C s={seed}] h1={rec['h1_drop_pct']:+.2f}% h3={rec['h3_drop_pct']:+.2f}% h5={rec['h5_drop_pct']:+.2f}%",
        flush=True,
    )
    return seed, rec


# ---------------------------------------------------------------------------
# Suite B: HLOP projection ordering & subspace leakage diagnostic (SHD 10-task CL12)
# ---------------------------------------------------------------------------
def _suite_b_hlop_worker(args: Tuple[str, int]) -> Tuple[str, int, Dict[str, Any]]:
    mode, seed = args
    torch.set_num_threads(2)
    from benchmarks.exp10d_disjoint_assembly_continual import _make_cil_net_v10
    from benchmarks.exp7b_zero_replay_continual_paula import compute_forgetting
    from benchmarks.paula_spiking_network import PAULASpikingLayer, PAULASpikingNetwork

    d = np.load(CACHE / "shd_T80_C140_M1.00.npz")
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)

    base = _make_cil_net_v10("CL7_Round9_LiveHidden_SurpriseRecruit", in_dim=140, num_classes=20, max_delay=20, seed=seed)
    cfg_h = base.cfg
    cfg_h.hlop_subspace_dim = 48
    cfg_h.hlop_eta = 0.03
    alpha_p = 1.0 if mode == "post_scaling_100" else 0.85
    cfg_h.hlop_proj_strength = alpha_p
    net = PAULASpikingNetwork(140, [384], 20, cfg=cfg_h, learn_hidden=True, hid_init_scale=4.2, seed=seed)

    # Instrument layer 0 _apply_grad_update to measure exact ||H_act Δu_info|| / ||Δu_info||
    # and optionally apply HLOP AFTER RMS + q_ijb scaling (preserving ker(H_act) in Δu_info).
    h0 = net.hidden_layers[0]
    leak_ratios: List[float] = []
    orig_apply = h0._apply_grad_update

    @torch.no_grad()
    def wrapped_apply(grad_w, **kw):
        w_before = h0.u_i_info.clone()
        active_h = h0.H_sub[: h0._hlop_used] if (h0.H_sub is not None and h0._hlop_active and h0._hlop_used > 0) else None
        if mode.startswith("post_scaling_") and active_h is not None:
            saved_p = h0.cfg.hlop_proj_strength
            h0.cfg.hlop_proj_strength = 0.0
            try:
                orig_apply(grad_w, **kw)
            finally:
                h0.cfg.hlop_proj_strength = saved_p
            dw_raw = h0.u_i_info - w_before
            dw_proj = dw_raw - alpha_p * (active_h.T @ (active_h @ dw_raw))
            w_min = 0.0 if kw.get("clamp_nonneg", False) else float(h0.cfg.w_min)
            h0.u_i_info = torch.clamp(w_before + dw_proj, w_min, float(h0.cfg.w_max))
            h0._dirty_bins = True
        else:
            orig_apply(grad_w, **kw)

        if active_h is not None:
            dw_actual = h0.u_i_info - w_before
            denom = float(dw_actual.norm().item())
            if denom > 1e-12:
                proj_norm = float((active_h @ dw_actual).norm().item())
                leak_ratios.append(proj_norm / denom)

    h0._apply_grad_update = wrapped_apply  # type: ignore[method-assign]

    t0_mask = y_tr < 2
    net.pretrain_predictive_unsupervised(X_tr[t0_mask], epochs=6, batch_size=32, seed=seed)

    rng = np.random.default_rng(seed + 909)
    n_tasks = 10
    R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    for tid in range(n_tasks):
        lo, hi = tid * 2, (tid + 1) * 2
        tr_m = (y_tr >= lo) & (y_tr < hi)
        xt = torch.from_numpy(X_tr[tr_m])
        yt = torch.from_numpy(y_tr[tr_m])
        for ep in range(10):
            lrs = 0.4 + 0.6 * 0.5 * (1.0 + float(np.cos(np.pi * ep / 10.0)))
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), 32):
                idx = perm[s0 : s0 + 32]
                net.train_step_online(xt[idx], yt[idx], lr_scale=lrs)
        net.consolidate_hlop_subspace(X_tr[tr_m], n_new=5, steps=25, batch_size=64)
        preds = net.predict_scores(X_te, batch_size=64).argmax(axis=1)
        for ev_tid in range(tid + 1):
            em = (y_te >= ev_tid * 2) & (y_te < (ev_tid + 1) * 2)
            R[tid, ev_tid] = float((preds[em] == y_te[em]).mean() * 100.0)

    final_row = R[n_tasks - 1, :].tolist()
    rec = {
        "cl_acc": float(np.mean(final_row)),
        "cl_forget": float(compute_forgetting(R)),
        "task0_final": float(final_row[0]),
        "mean_subspace_leak_ratio": float(np.mean(leak_ratios)) if leak_ratios else 0.0,
        "max_subspace_leak_ratio": float(np.max(leak_ratios)) if leak_ratios else 0.0,
    }
    print(
        f"[Suite B HLOP {mode:17s} s={seed}] acc={rec['cl_acc']:.2f}% fg={rec['cl_forget']:.2f} "
        f"T0={rec['task0_final']:.2f}% leak={rec['mean_subspace_leak_ratio']:.4f}",
        flush=True,
    )
    return mode, seed, rec


# ---------------------------------------------------------------------------
# Suite C: DVS10 & SSC-14 Joint Upper Bounds + DVS10 Frozen-Hidden q^4 CL
# ---------------------------------------------------------------------------
def _suite_c_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    torch.set_num_threads(2)
    from benchmarks.exp20b_ssc35_and_unified_cl import _make_cl_net
    from benchmarks.exp7b_zero_replay_continual_paula import compute_forgetting
    from benchmarks.paula_spiking_network import PAULASpikingNetwork

    d_dvs = np.load(CACHE / "dvs_gesture_T50_P8_M2.00.npz")
    m_tr = d_dvs["y_train"] < 10
    m_te = d_dvs["y_test"] < 10
    Xd_tr, yd_tr = d_dvs["X_train"][m_tr].astype(np.float32), d_dvs["y_train"][m_tr].astype(np.int64)
    Xd_te, yd_te = d_dvs["X_test"][m_te].astype(np.float32), d_dvs["y_test"][m_te].astype(np.int64)

    # 1. DVS10 Frozen-Hidden q^4 continual baseline (exact Exp. 20B config, learn_hidden=False).
    # Matches exp7b/8b/12b/13b CL4: learn_hidden=False at construction leaves hidden weights,
    # delays, and recurrent weights unchanged during Task-0 pretrain (updating only F_avg).
    net_fr = _make_cl_net(512, 10, 16, "Lesion_No_LCNE_STC", seed)
    net_fr = PAULASpikingNetwork(512, [384], 10, cfg=net_fr.cfg, learn_hidden=False, hid_init_scale=4.2, seed=seed)
    rng_cl = np.random.default_rng(seed + 909)
    t0_d = Xd_tr[yd_tr < 2]
    net_fr.pretrain_predictive_unsupervised(t0_d, epochs=4, batch_size=min(64, max(16, len(t0_d))), seed=seed)
    R = np.zeros((5, 5), dtype=np.float64)
    for tid in range(5):
        mt = np.isin(yd_tr, [2 * tid, 2 * tid + 1])
        xt, yt = Xd_tr[mt], yd_tr[mt]
        for _ in range(14):
            perm = rng_cl.permutation(len(xt))
            for s0 in range(0, len(xt), 32):
                idx = perm[s0 : s0 + 32]
                net_fr.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))
        for ev_t in range(tid + 1):
            me = np.isin(yd_te, [2 * ev_t, 2 * ev_t + 1])
            preds = net_fr.predict_scores(Xd_te[me], batch_size=64).argmax(axis=1)
            R[tid, ev_t] = float((preds == yd_te[me]).mean() * 100.0)
    dvs_fr_row = R[4, :].tolist()
    dvs_frozen_cl = {
        "cl_acc": float(np.mean(dvs_fr_row)),
        "cl_forget": float(compute_forgetting(R)),
        "task0_final": float(dvs_fr_row[0]),
        "per_task_final": dvs_fr_row,
    }

    # 2. DVS10 Joint-Training Upper Bound (exact Exp. 20B [384] architecture, no clip norm, standard softmax, 14 ep)
    base_j = _make_cl_net(512, 10, 16, "Lesion_Naive_Live", seed)
    cfg_j = base_j.cfg
    cfg_j.cil_mode = False
    cfg_j.ro_norm_homeostasis = False
    cfg_j.metaplastic_consolidation = False
    cfg_j.dendritic_kwta_frac = 0.0
    net_dj = PAULASpikingNetwork(512, [384], 10, cfg=cfg_j, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    net_dj.pretrain_predictive_unsupervised(Xd_tr, epochs=4, batch_size=64, seed=seed)
    rng_j = np.random.default_rng(seed)
    for ep in range(14):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / 14.0)))
        perm = rng_j.permutation(len(Xd_tr))
        for s0 in range(0, len(Xd_tr), 32):
            idx = perm[s0 : s0 + 32]
            net_dj.train_step_online(torch.from_numpy(Xd_tr[idx]), torch.from_numpy(yd_tr[idx]), lr_scale=lrs)
    dvs_joint_preds = net_dj.predict_scores(Xd_te, batch_size=64).argmax(axis=1)
    dvs_joint_per_task = [float((dvs_joint_preds[np.isin(yd_te, [2*t, 2*t+1])] == yd_te[np.isin(yd_te, [2*t, 2*t+1])]).mean() * 100.0) for t in range(5)]
    dvs_joint = {
        "joint_acc": float((dvs_joint_preds == yd_te).mean() * 100.0),
        "joint_task_mean": float(np.mean(dvs_joint_per_task)),
        "per_task_final": dvs_joint_per_task,
    }

    # 3. SSC-14 Joint-Training Upper Bound (exact Exp. 20B capped 900/250 split, [384] architecture, 10 ep)
    d_ssc = np.load(CACHE / "ssc_T50_C140_M1.00.npz")
    rng_s = np.random.default_rng(seed)
    itr_l, ite_l = [], []
    for c in range(14):
        itr_l.append(rng_s.choice(np.flatnonzero(d_ssc["y_train"] == c), size=min(900, int(np.sum(d_ssc["y_train"] == c))), replace=False))
        ite_l.append(rng_s.choice(np.flatnonzero(d_ssc["y_test"] == c), size=min(250, int(np.sum(d_ssc["y_test"] == c))), replace=False))
    itr = np.concatenate(itr_l)
    ite = np.concatenate(ite_l)
    Xs_tr, ys_tr = d_ssc["X_train"][itr].astype(np.float32), d_ssc["y_train"][itr].astype(np.int64)
    Xs_te, ys_te = d_ssc["X_test"][ite].astype(np.float32), d_ssc["y_test"][ite].astype(np.int64)

    base_s = _make_cl_net(140, 14, 18, "Lesion_Naive_Live", seed)
    cfg_s = base_s.cfg
    cfg_s.cil_mode = False
    cfg_s.ro_norm_homeostasis = False
    cfg_s.metaplastic_consolidation = False
    cfg_s.dendritic_kwta_frac = 0.0
    net_sj = PAULASpikingNetwork(140, [384], 14, cfg=cfg_s, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    net_sj.pretrain_predictive_unsupervised(Xs_tr, epochs=4, batch_size=64, seed=seed)
    for ep in range(10):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / 10.0)))
        perm = rng_s.permutation(len(Xs_tr))
        for s0 in range(0, len(Xs_tr), 64):
            idx = perm[s0 : s0 + 64]
            net_sj.train_step_online(torch.from_numpy(Xs_tr[idx]), torch.from_numpy(ys_tr[idx]), lr_scale=lrs)
    ssc_joint_preds = net_sj.predict_scores(Xs_te, batch_size=128).argmax(axis=1)
    ssc_joint = {"joint_acc": float((ssc_joint_preds == ys_te).mean() * 100.0)}

    print(
        f"[Suite C s={seed}] DVS10 frozen_q4={dvs_frozen_cl['cl_acc']:.2f}% (T0={dvs_frozen_cl['task0_final']:.2f}%) | "
        f"DVS10 joint={dvs_joint['joint_acc']:.2f}% | SSC14 joint={ssc_joint['joint_acc']:.2f}%",
        flush=True,
    )
    return seed, {
        "dvs10_frozen_q4_cl": dvs_frozen_cl,
        "dvs10_joint_upper": dvs_joint,
        "ssc14_joint_upper": ssc_joint,
    }


# ---------------------------------------------------------------------------
# Suite D: SHD G0 (88.49%) Matched Frozen-G0 + 3-Arm Delay Ablation + Held-Out Speakers
# ---------------------------------------------------------------------------
def _suite_d_g0_worker(args: Tuple[str, int]) -> Tuple[str, int, Dict[str, float]]:
    arm, seed = args
    torch.set_num_threads(2)
    from benchmarks.exp11a_resonant_hdp_paula_shd_ssc import _make_cfg_v11
    from benchmarks.paula_spiking_network import PAULASpikingNetwork

    d = np.load(CACHE / "shd_T80_C140_M1.00.npz")
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)
    spk_te = d["spk_test"].astype(np.int64)
    heldout_mask = np.isin(spk_te, [4, 5])

    hdims, cfg, _ = _make_cfg_v11("G0_Round10_U2_HDP_384_4Win", max_delay=32)
    if arm in ("G0_Frozen_NoPretrain", "G0_Frozen_PostHDP", "G0_FixedDelays", "G0_ZeroDelays"):
        cfg.plastic_delays = False
    else:
        cfg.plastic_delays = True

    unsup_ep = 0 if arm == "G0_Frozen_NoPretrain" else 5
    learn_sup = arm not in ("G0_Frozen_NoPretrain", "G0_Frozen_PostHDP")

    # Always initialize with hidden_delay_mode="uniform" so the per-layer RNG stream
    # produces bit-for-bit identical u_i_info, u_i_retro, inv_lambda_vec, delta_vec,
    # R_pred_aux, rec_mask, and W_rec across all arms; zero delays afterward for G0_ZeroDelays.
    net = PAULASpikingNetwork(
        140,
        hdims,
        20,
        cfg=cfg,
        learn_hidden=True,
        hidden_delay_mode="uniform",
        hid_init_scale=4.2,
        seed=seed,
    )
    if arm == "G0_ZeroDelays":
        for lyr in net.hidden_layers:
            lyr.delays.zero_()
            lyr._dirty_bins = True
    rng = np.random.default_rng(seed)
    if unsup_ep > 0:
        net.pretrain_predictive_unsupervised(X_tr, epochs=unsup_ep, batch_size=64, lr_scale=0.6, seed=seed)

    # Freeze hidden layers after optional HDP-LPL pretraining for the frozen arms
    if not learn_sup:
        net.learn_hidden = False
        for lyr in net.hidden_layers:
            lyr.learn_weights = False

    X_t = torch.from_numpy(X_tr)
    y_t = torch.from_numpy(y_tr)
    epochs = 18
    sp_last = 0.0
    for ep in range(epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(epochs))))
        perm = rng.permutation(len(X_t))
        ep_sp = []
        for s0 in range(0, len(X_t), 64):
            idx = perm[s0 : s0 + 64]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
        sp_last = float(np.mean(ep_sp))

    preds = net.predict_scores(X_te, batch_size=64).argmax(axis=1)
    acc_all = float((preds == y_te).mean() * 100.0)
    acc_ho = float((preds[heldout_mask] == y_te[heldout_mask]).mean() * 100.0)
    acc_sh = float((preds[~heldout_mask] == y_te[~heldout_mask]).mean() * 100.0)
    rec = {
        "acc_all": acc_all,
        "acc_heldout_spk45": acc_ho,
        "acc_shared_spk": acc_sh,
        "mean_spikes": sp_last,
    }
    print(
        f"[Suite D {arm:20s} s={seed}] all={acc_all:.2f}% | heldout(4,5)={acc_ho:.2f}% | shared={acc_sh:.2f}% | sp={sp_last:.2f}",
        flush=True,
    )
    return arm, seed, rec


# ---------------------------------------------------------------------------
# Suite E: SSC-35 4-window random-projection null ridge-alpha verification (3 seeds)
# ---------------------------------------------------------------------------
def _run_suite_e_ssc_probe() -> Dict[str, Any]:
    dc = np.load(CACHE / "ssc_T50_C140_M1.00.npz")
    X_tr, y_tr = dc["X_train"].astype(np.float32), dc["y_train"].astype(np.int64)
    X_te, y_te = dc["X_test"].astype(np.float32), dc["y_test"].astype(np.int64)

    def probe(F_tr: np.ndarray, ytr: np.ndarray, F_ev: np.ndarray, yev: np.ndarray, alpha: float) -> float:
        mu = F_tr.mean(axis=0, keepdims=True)
        sd = F_tr.std(axis=0, keepdims=True) + 1e-6
        A = (F_tr - mu) / sd
        B = (F_ev - mu) / sd
        Y = np.zeros((len(ytr), 35), dtype=np.float32)
        Y[np.arange(len(ytr)), ytr] = 1.0
        D = A.shape[1]
        W = np.linalg.solve(A.T @ A + alpha * np.eye(D, dtype=np.float32), A.T @ Y)
        return float(((B @ W).argmax(axis=1) == yev).mean() * 100.0)

    rows_by_key: Dict[str, List[Dict[str, float]]] = {}
    for seed in SEEDS:
        rng_hg = np.random.default_rng(seed + 1234)
        i_tr = rng_hg.choice(len(X_tr), size=6000, replace=False)
        i_ev = rng_hg.choice(len(X_te), size=4000, replace=False)
        R_tr = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr[i_tr], 4, axis=1)], axis=1)
        R_ev = np.concatenate([c.mean(axis=1) for c in np.array_split(X_te[i_ev], 4, axis=1)], axis=1)
        for hid in (384, 768):
            rng = np.random.default_rng(seed + 777)
            P = rng.normal(0.0, 1.0 / np.sqrt(R_tr.shape[1]), size=(R_tr.shape[1], 4 * hid)).astype(np.float32)
            Z_tr, Z_ev = np.maximum(0.0, R_tr @ P), np.maximum(0.0, R_ev @ P)
            for alpha in (2.0, 20.0, 200.0, 1000.0):
                k = f"hid{hid}_alpha{int(alpha)}"
                rows_by_key.setdefault(k, []).append({"null_acc": probe(Z_tr, y_tr[i_tr], Z_ev, y_te[i_ev], alpha)})
    return {k: _summarize(v) for k, v in rows_by_key.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only-zero-delays",
        action="store_true",
        help="Re-run only the RNG-matched G0_ZeroDelays arm (3 seeds) and update existing output JSON.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")

    if args.only_zero_delays:
        if not OUT_PATH.exists():
            raise FileNotFoundError(f"Expected existing {OUT_PATH} for --only-zero-delays update")
        out = json.loads(OUT_PATH.read_text())
        print("=== Re-running RNG-matched G0_ZeroDelays across 3 seeds {11, 23, 44} ===", flush=True)
        zd_by_seed: Dict[int, Dict[str, float]] = {}
        with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
            futs = [ex.submit(_suite_d_g0_worker, ("G0_ZeroDelays", s)) for s in SEEDS]
            for f in as_completed(futs):
                _, s, rec = f.result()
                zd_by_seed[s] = rec
        zd_sum = _summarize([zd_by_seed[s] for s in SEEDS])
        out["suite_d_shd_g0_controls"]["G0_ZeroDelays"] = zd_sum
        fixed_all = out["suite_d_shd_g0_controls"]["G0_FixedDelays"]["acc_all"]["vals"]
        fixed_ho = out["suite_d_shd_g0_controls"]["G0_FixedDelays"]["acc_heldout_spk45"]["vals"]
        zero_all = zd_sum["acc_all"]["vals"]
        zero_ho = zd_sum["acc_heldout_spk45"]["vals"]
        diff_all = [a - b for a, b in zip(fixed_all, zero_all)]
        diff_ho = [a - b for a, b in zip(fixed_ho, zero_ho)]
        out["suite_d_paired_diffs"]["Fixed_minus_Zero_all"] = {
            "mean": float(np.mean(diff_all)),
            "std": float(np.std(diff_all)),
            "vals": diff_all,
        }
        out["suite_d_paired_diffs"]["Fixed_minus_Zero_heldout"] = {
            "mean": float(np.mean(diff_ho)),
            "std": float(np.std(diff_ho)),
            "vals": diff_ho,
        }
        out["zero_delays_rng_matched"] = True
        OUT_PATH.write_text(json.dumps(out, indent=2))
        print(
            f"Updated G0_ZeroDelays in {OUT_PATH} in {time.perf_counter() - t0:.1f}s: "
            f"all={zd_sum['acc_all']['mean']:.2f}±{zd_sum['acc_all']['std']:.2f}% | "
            f"heldout={zd_sum['acc_heldout_spk45']['mean']:.2f}±{zd_sum['acc_heldout_spk45']['std']:.2f}% | "
            f"Fixed-Zero all={np.mean(diff_all):+.2f}±{np.std(diff_all):.2f} | "
            f"Fixed-Zero heldout={np.mean(diff_ho):+.2f}±{np.std(diff_ho):.2f}",
            flush=True,
        )
        return

    print("=== Running Deep Review Controls (Suites A, B, C, D, E) across 3 seeds {11, 23, 44} ===", flush=True)

    # Fast deterministic Suites A (linear AR) and E first
    lin_ar = _run_suite_a_linear_ar()
    print("Suite A Linear AR:", json.dumps(lin_ar, indent=2), flush=True)
    ssc_probe = _run_suite_e_ssc_probe()
    print("Suite E SSC-35 Null Alpha Sweep:", {k: round(v["null_acc"]["mean"], 2) for k, v in ssc_probe.items()}, flush=True)

    # Run parallel worker pools across 6 workers (2 threads each = 12 cores)
    suite_a_frozen: Dict[int, Dict[str, float]] = {}
    suite_b_rows: Dict[str, Dict[int, Dict[str, Any]]] = {}
    suite_c_rows: Dict[int, Dict[str, Any]] = {}
    suite_d_rows: Dict[str, Dict[int, Dict[str, float]]] = {}

    # Stage 1: Suites A (3 jobs) + B (9 jobs) + C (3 jobs) = 15 jobs
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs = []
        for s in SEEDS:
            futs.append(("A", ex.submit(_suite_a_frozen_worker, s)))
            futs.append(("C", ex.submit(_suite_c_worker, s)))
            for m in ("pre_scaling_085", "post_scaling_085", "post_scaling_100"):
                futs.append(("B", ex.submit(_suite_b_hlop_worker, (m, s))))
        for tag, f in futs:
            res = f.result()
            if tag == "A":
                s, rec = res
                suite_a_frozen[s] = rec
            elif tag == "C":
                s, rec = res
                suite_c_rows[s] = rec
            else:
                m, s, rec = res
                suite_b_rows.setdefault(m, {})[s] = rec

    # Stage 2: Suite D (5 arms x 3 seeds = 15 jobs)
    arms = ["G0_Frozen_NoPretrain", "G0_Frozen_PostHDP", "G0_ZeroDelays", "G0_FixedDelays", "G0_PlasticDelays"]
    with ProcessPoolExecutor(max_workers=6, mp_context=ctx) as ex:
        futs_d = [ex.submit(_suite_d_g0_worker, (a, s)) for a in arms for s in SEEDS]
        for f in as_completed(futs_d):
            a, s, rec = f.result()
            suite_d_rows.setdefault(a, {})[s] = rec

    # Assemble clean JSON with ordered seeds [11, 23, 44]
    out: Dict[str, Any] = {
        "seeds": SEEDS,
        "suite_a_7c_controls": {
            "linear_ar": lin_ar,
            "frozen_1l_trained_head": _summarize([suite_a_frozen[s] for s in SEEDS]),
        },
        "suite_b_hlop_leakage_shd_10task": {
            m: _summarize([suite_b_rows[m][s] for s in SEEDS]) for m in ("pre_scaling_085", "post_scaling_085", "post_scaling_100")
        },
        "suite_c_cl_controls": {
            k: _summarize([suite_c_rows[s][k] for s in SEEDS])
            for k in ("dvs10_frozen_q4_cl", "dvs10_joint_upper", "ssc14_joint_upper")
        },
        "suite_d_shd_g0_controls": {
            a: _summarize([suite_d_rows[a][s] for s in SEEDS]) for a in arms
        },
        "suite_e_ssc35_null_alpha_sweep": ssc_probe,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }

    # Add paired seed differences for Suite D
    def paired(a1: str, a2: str, key: str) -> Dict[str, Any]:
        diffs = [suite_d_rows[a1][s][key] - suite_d_rows[a2][s][key] for s in SEEDS]
        return {"mean": float(np.mean(diffs)), "std": float(np.std(diffs)), "vals": diffs}

    out["suite_d_paired_diffs"] = {
        "Plastic_minus_Fixed_all": paired("G0_PlasticDelays", "G0_FixedDelays", "acc_all"),
        "Plastic_minus_Fixed_heldout": paired("G0_PlasticDelays", "G0_FixedDelays", "acc_heldout_spk45"),
        "Fixed_minus_Zero_all": paired("G0_FixedDelays", "G0_ZeroDelays", "acc_all"),
        "Fixed_minus_Zero_heldout": paired("G0_FixedDelays", "G0_ZeroDelays", "acc_heldout_spk45"),
        "Fixed_minus_FrozenNoPre_all": paired("G0_FixedDelays", "G0_Frozen_NoPretrain", "acc_all"),
        "Fixed_minus_FrozenPostHDP_all": paired("G0_FixedDelays", "G0_Frozen_PostHDP", "acc_all"),
        "FrozenPostHDP_minus_FrozenNoPre_all": paired("G0_Frozen_PostHDP", "G0_Frozen_NoPretrain", "acc_all"),
        "Plastic_minus_FrozenNoPre_all": paired("G0_PlasticDelays", "G0_Frozen_NoPretrain", "acc_all"),
        "Plastic_minus_FrozenNoPre_heldout": paired("G0_PlasticDelays", "G0_Frozen_NoPretrain", "acc_heldout_spk45"),
    }

    out["zero_delays_rng_matched"] = True
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved all Deep Review controls to {OUT_PATH} in {out['total_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
