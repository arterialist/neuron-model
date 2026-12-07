"""Experiment 8B: Active Dendritic Surprise-Gated & Drift-Free Zero-Replay Continual PAULA.

Tests 10-Task SHD Class-Incremental (20 classes, 2/task, 0% replay, 0% task ID) and
5-Task Real DVS N-MNIST Class-Incremental (10 classes, 2/task, 0% replay, 0% task ID).

Causal Ablation Rungs:
  CL0_Naive_Softmax:                 Standard softmax readout, no consolidation.
  CL3_Round7_Baseline:               Round 7 winner (Task-0 ALERM + k-WTA + linear shield).
  CL4_DriftFree_Shield:              Adds drift-free column consolidation (beta=28, gate^4 wd)
                                     with zero coordinate drift (`online_ei_decorr=False`).
  CL5_DendriticSurpriseGated_CIL:    Unfreezes hidden cortex across ALL tasks (`learn_hidden=True`)
                                     using 4-branch NMDA plateau dendrites + selective top-1 branch
                                     surprise gating (`u_branch_plast`) + drift-free consolidation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_nmnist, load_shd
from frontier_lab.exp7b_zero_replay_continual_paula import compute_forgetting, summarize_dicts
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp8b_dendritic_continual_paula.json"


def _make_cil_net_v8(
    rung: str,
    *,
    in_dim: int,
    num_classes: int,
    max_delay: int,
    seed: int,
) -> PAULASpikingNetwork:
    base_kw = dict(
        delta_decay=0.95,
        heterogeneous_decay=True,
        decay_min=0.80,
        decay_max=0.97,
        gamma_e=0.85,
        lambda_param=10.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=max_delay,
        homeostatic_r=True,
        f_target=0.10,
        k_homeo=1.8,
        ei_shunting=True,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        n_ro_windows=4,
        eta_post=0.012,
        eta_delay=0.04,
        eta_rec=0.008,
        eta_ro=0.03,
        wd_ro=0.015,
        rh_decay=0.02,
        use_rust_kernel=True,
    )

    if rung == "CL0_Naive_Softmax":
        cfg = PAULASpikingConfig(**base_kw)
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.0, seed=seed)

    if rung == "CL3_Round7_Baseline":
        kw = dict(base_kw)
        kw["eta_ro"] = 0.035
        cfg = PAULASpikingConfig(
            **kw,
            dendritic_kwta_frac=0.20,
            metaplastic_consolidation=True,
            alpha_consol=3.0,
            beta_consol=16.0,
            cil_mode=True,
            ro_norm_homeostasis=True,
            cil_comp_thresh=0.35,
            cil_neg_scale=0.30,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=False, hid_init_scale=4.2, seed=seed)

    if rung == "CL4_DriftFree_Shield":
        kw = dict(base_kw)
        kw["eta_ro"] = 0.035
        cfg = PAULASpikingConfig(
            **kw,
            dendritic_kwta_frac=0.20,
            metaplastic_consolidation=True,
            alpha_consol=3.0,
            beta_consol=20.0,
            cil_mode=True,
            ro_norm_homeostasis=True,
            cil_comp_thresh=0.35,
            cil_neg_scale=0.30,
            cil_drift_free=True,
            beta_col_shield=28.0,
            online_ei_decorr=False,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=False, hid_init_scale=4.2, seed=seed)

    if rung == "CL5_DendriticSurpriseGated_CIL":
        kw = dict(base_kw)
        kw["eta_post"] = 0.004
        kw["eta_delay"] = 0.015
        kw["eta_rec"] = 0.003
        kw["eta_ro"] = 0.035
        cfg = PAULASpikingConfig(
            **kw,
            dendritic_kwta_frac=0.20,
            metaplastic_consolidation=True,
            alpha_consol=3.0,
            beta_consol=20.0,
            cil_mode=True,
            ro_norm_homeostasis=True,
            cil_comp_thresh=0.35,
            cil_neg_scale=0.30,
            cil_drift_free=True,
            beta_col_shield=28.0,
            online_ei_decorr=False,
            n_branches=4,
            dendritic_nonlin="nmda_plateau",
            dendritic_decay=0.35,
            dendritic_surprise_gating=True,
            alpha_branch_consol=1.5,
            beta_branch_consol=8.0,
            branch_alloc_temp=3.0,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)

    raise ValueError(rung)


def _run_cil_v8(
    dataset_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    num_classes: int,
    n_tasks: int,
    max_delay: int,
    epochs_per_task: int,
    batch_size: int = 32,
) -> Dict[str, Any]:
    rungs = [
        "CL0_Naive_Softmax",
        "CL3_Round7_Baseline",
        "CL4_DriftFree_Shield",
        "CL5_DendriticSurpriseGated_CIL",
    ]
    cls_per_task = num_classes // n_tasks
    per_rung_rows: Dict[str, List[Dict[str, Any]]] = {r: [] for r in rungs}

    print(f"\n=== [Exp 8B {dataset_name}] {n_tasks}-Task Class-Incremental ({num_classes} classes, 0% replay, 0% task ID) ===", flush=True)
    for s in SEEDS:
        print(f"--- Seed {s} ---", flush=True)
        rng = np.random.default_rng(s + 808)
        for rung in rungs:
            t0 = time.perf_counter()
            net = _make_cil_net_v8(rung, in_dim=X_tr.shape[2], num_classes=num_classes, max_delay=max_delay, seed=s)
            if rung != "CL0_Naive_Softmax":
                # Task-0 label-free predictive self-organization strictly on Task-0 data
                t0_mask = y_tr < cls_per_task
                net.pretrain_predictive_unsupervised(X_tr[t0_mask], epochs=6, batch_size=32, seed=s)

            R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            sp_list = []
            for tid in range(n_tasks):
                lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
                tr_m = (y_tr >= lo) & (y_tr < hi)
                xt = torch.from_numpy(np.asarray(X_tr[tr_m], dtype=np.float32))
                yt = torch.from_numpy(np.asarray(y_tr[tr_m], dtype=np.int64))
                for ep in range(epochs_per_task):
                    lrs = 0.4 + 0.6 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs_per_task))))
                    perm = rng.permutation(len(xt))
                    for s0 in range(0, len(xt), batch_size):
                        idx = perm[s0 : s0 + batch_size]
                        st = net.train_step_online(xt[idx], yt[idx], lr_scale=lrs)
                        sp_list.append(st["spikes"])

                preds = net.predict_scores(X_te, batch_size=64).argmax(axis=1)
                for ev_tid in range(tid + 1):
                    elo, ehi = ev_tid * cls_per_task, (ev_tid + 1) * cls_per_task
                    em = (y_te >= elo) & (y_te < ehi)
                    R[tid, ev_tid] = float((preds[em] == y_te[em]).mean() * 100.0) if np.any(em) else 0.0

            dt = time.perf_counter() - t0
            final_row = R[n_tasks - 1, :].tolist()
            ubp = net.hidden_layers[0].u_branch_plast if net.hidden_layers else torch.zeros(1)
            rec = {
                "cl_acc": float(np.mean(final_row)),
                "cl_forget": compute_forgetting(R),
                "task0_final": float(R[n_tasks - 1, 0]),
                "per_task_final_acc": final_row,
                "mean_spikes": float(np.mean(sp_list)),
                "branch_plast_mean": float(ubp.mean().item()),
                "branch_plast_max": float(ubp.max().item()),
                "time_s": round(dt, 1),
            }
            per_rung_rows[rung].append(rec)
            print(
                f"  {rung:34s}: cl_acc={rec['cl_acc']:.2f}% | forget={rec['cl_forget']:.2f}% | "
                f"task0={rec['task0_final']:.2f}% | sp={rec['mean_spikes']:.2f} | br_max={rec['branch_plast_max']:.2f} | t={dt:.1f}s",
                flush=True,
            )

    return {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()}


def run_exp8b() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    shd_cil = _run_cil_v8(
        "SHD_10Task",
        d_shd["X_train"],
        d_shd["y_train"],
        d_shd["X_test"],
        d_shd["y_test"],
        num_classes=20,
        n_tasks=10,
        max_delay=20,
        epochs_per_task=10,
    )

    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    nmnist_cil = _run_cil_v8(
        "NMNIST_5Task",
        d_nm["X_train"],
        d_nm["y_train"],
        d_nm["X_test"],
        d_nm["y_test"],
        num_classes=10,
        n_tasks=5,
        max_delay=12,
        epochs_per_task=10,
    )

    out = {
        "seeds": SEEDS,
        "shd_10task_zero_replay": shd_cil,
        "nmnist_5task_zero_replay": nmnist_cil,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 8B Dendritic Continual PAULA results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp8b()
