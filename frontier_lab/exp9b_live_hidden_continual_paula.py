"""Experiment 9B: Live-Hidden Surprise-Recruited Continual PAULA (0% replay, 0% task ID).

Evaluates 3 zero-replay continual benchmarks across 3 seeds [11, 23, 44]:
  1. 10-Task SHD CIL (20 classes, 2/task).
  2. 5-Task Real DVS N-MNIST CIL (10 classes, 2/task).
  3. 7-Task Cached SSC-14 CIL (first 14 classes from cached SSC, 2/task).

Causal Ablation Arms:
  CL4_FrozenHidden_DriftFree:       Round 8 winner (frozen Task-0 ALERM hidden + drift-free readout).
  CL5_Round8_LiveHidden_BranchGate: Round 8 live-hidden baseline (branch gate only, no neuron shield).
  CL6_LiveHidden_NeuronCons_NoNov:  Live hidden + selective top-k neuron consolidation (`novelty=0`).
  CL7_LiveHidden_SurpriseRecruit:   Live hidden + neuron consolidation + self-referential novelty
                                    recruitment + 2-branch bipolar NMDA dendrites + drift-free readout.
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
SSC_CACHE = Path(__file__).resolve().parent / "cache" / "ssc_T50_C140_M1.00.npz"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp9b_live_hidden_continual_paula.json"


def _load_ssc_subset(n_classes: int = 14, max_tr_per_cls: int = 900, max_te_per_cls: int = 250, seed: int = 11) -> Dict[str, np.ndarray]:
    if not SSC_CACHE.exists():
        raise FileNotFoundError(f"Expected cached SSC at {SSC_CACHE}")
    d = np.load(SSC_CACHE)
    rng = np.random.default_rng(seed)
    tr_idx, te_idx = [], []
    for c in range(n_classes):
        itr = np.flatnonzero(d["y_train"] == c)
        ite = np.flatnonzero(d["y_test"] == c)
        if len(itr) > max_tr_per_cls:
            itr = rng.choice(itr, size=max_tr_per_cls, replace=False)
        if len(ite) > max_te_per_cls:
            ite = rng.choice(ite, size=max_te_per_cls, replace=False)
        tr_idx.append(itr)
        te_idx.append(ite)
    itr_all = np.concatenate(tr_idx)
    ite_all = np.concatenate(te_idx)
    return {
        "X_train": d["X_train"][itr_all].astype(np.float32),
        "y_train": d["y_train"][itr_all].astype(np.int64),
        "X_test": d["X_test"][ite_all].astype(np.float32),
        "y_test": d["y_test"][ite_all].astype(np.int64),
    }


def _make_cil_net_v9(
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
        eta_post=0.005,
        eta_delay=0.02,
        eta_rec=0.004,
        eta_ro=0.035,
        wd_ro=0.015,
        rh_decay=0.02,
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
        use_rust_kernel=True,
    )

    if rung == "CL4_FrozenHidden_DriftFree":
        kw = dict(base_kw)
        kw["eta_post"] = 0.012
        kw["eta_delay"] = 0.04
        kw["eta_rec"] = 0.008
        cfg = PAULASpikingConfig(**kw)
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=False, hid_init_scale=4.2, seed=seed)

    if rung == "CL5_Round8_LiveHidden_BranchGate":
        cfg = PAULASpikingConfig(
            **base_kw,
            n_branches=4,
            dendritic_nonlin="nmda_plateau",
            dendritic_decay=0.35,
            dendritic_surprise_gating=True,
            alpha_branch_consol=1.5,
            beta_branch_consol=8.0,
            branch_alloc_temp=3.0,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)

    if rung == "CL6_LiveHidden_NeuronCons_NoNov":
        cfg = PAULASpikingConfig(
            **base_kw,
            n_branches=2,
            dendritic_nonlin="bipolar_nmda",
            dendritic_decay=0.25,
            neuron_consolidation=True,
            alpha_neuron_consol=0.25,
            beta_neuron_consol=20.0,
            novelty_recruit_bonus=0.0,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)

    if rung == "CL7_LiveHidden_SurpriseRecruit":
        cfg = PAULASpikingConfig(
            **base_kw,
            n_branches=2,
            dendritic_nonlin="bipolar_nmda",
            dendritic_decay=0.25,
            neuron_consolidation=True,
            alpha_neuron_consol=0.25,
            beta_neuron_consol=20.0,
            novelty_recruit_bonus=0.22,
        )
        return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)

    raise ValueError(rung)


def _run_cil_v9(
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
        "CL4_FrozenHidden_DriftFree",
        "CL5_Round8_LiveHidden_BranchGate",
        "CL6_LiveHidden_NeuronCons_NoNov",
        "CL7_LiveHidden_SurpriseRecruit",
    ]
    cls_per_task = num_classes // n_tasks
    per_rung_rows: Dict[str, List[Dict[str, Any]]] = {r: [] for r in rungs}

    print(f"\n=== [Exp 9B {dataset_name}] {n_tasks}-Task Class-Incremental ({num_classes} classes, 0% replay, 0% task ID) ===", flush=True)
    for s in SEEDS:
        print(f"--- Seed {s} ---", flush=True)
        rng = np.random.default_rng(s + 909)
        for rung in rungs:
            t0 = time.perf_counter()
            net = _make_cil_net_v9(rung, in_dim=X_tr.shape[2], num_classes=num_classes, max_delay=max_delay, seed=s)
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
            unp = net.hidden_layers[0].u_neuron_plast if net.hidden_layers else torch.zeros(1)
            rec = {
                "cl_acc": float(np.mean(final_row)),
                "cl_forget": compute_forgetting(R),
                "task0_final": float(R[n_tasks - 1, 0]),
                "per_task_final_acc": final_row,
                "mean_spikes": float(np.mean(sp_list)),
                "frac_consolidated_neurons": float((unp > 0.25).float().mean().item()),
                "mean_u_neuron": float(unp.mean().item()),
                "time_s": round(dt, 1),
            }
            per_rung_rows[rung].append(rec)
            print(
                f"  {rung:34s}: cl_acc={rec['cl_acc']:.2f}% | forget={rec['cl_forget']:.2f}% | "
                f"task0={rec['task0_final']:.2f}% | cons={rec['frac_consolidated_neurons']*100:.1f}% (u={rec['mean_u_neuron']:.2f}) | t={dt:.1f}s",
                flush=True,
            )

    return {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()}


def run_exp9b() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    shd_cil = _run_cil_v9(
        "SHD_10Task", d_shd["X_train"], d_shd["y_train"], d_shd["X_test"], d_shd["y_test"],
        num_classes=20, n_tasks=10, max_delay=20, epochs_per_task=10,
    )

    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    nmnist_cil = _run_cil_v9(
        "NMNIST_5Task", d_nm["X_train"], d_nm["y_train"], d_nm["X_test"], d_nm["y_test"],
        num_classes=10, n_tasks=5, max_delay=12, epochs_per_task=10,
    )

    d_ssc = _load_ssc_subset(n_classes=14, max_tr_per_cls=900, max_te_per_cls=250, seed=11)
    ssc_cil = _run_cil_v9(
        "SSC_14Class_7Task", d_ssc["X_train"], d_ssc["y_train"], d_ssc["X_test"], d_ssc["y_test"],
        num_classes=14, n_tasks=7, max_delay=18, epochs_per_task=6, batch_size=64,
    )

    out = {
        "seeds": SEEDS,
        "shd_10task_zero_replay": shd_cil,
        "nmnist_5task_zero_replay": nmnist_cil,
        "ssc_7task_zero_replay": ssc_cil,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 9B Live-Hidden Continual PAULA results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp9b()
