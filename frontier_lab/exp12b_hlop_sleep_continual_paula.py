"""Experiment 12B: HLOP-PAULA Local Lateral Hebbian Orthogonal Subspace Continual Learning.

0% replay buffer, 0% SVD, 0% task ID, 0% backpropagation.
Evaluates whether local Sanger / GHA orthogonal gradient projection (`hlop_subspace_dim=48`,
`consolidate_hlop_subspace`) + pure-Hebbian generative wake-sleep SRC (`CL13`) beats live-hidden
continual PAULA (`CL7`) and challenges frozen-hidden drift-free CIL (`CL4`) across 3 benchmarks:
  1. 10-Task SHD CIL (20 classes, 2/task).
  2. 5-Task Real DVS N-MNIST CIL (10 classes, 2/task).
  3. 7-Task Cached SSC-14 CIL (14 classes, 2/task).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_nmnist, load_shd
from frontier_lab.exp10d_disjoint_assembly_continual import _make_cil_net_v10
from frontier_lab.exp7b_zero_replay_continual_paula import compute_forgetting, summarize_dicts
from frontier_lab.exp9b_live_hidden_continual_paula import _load_ssc_subset

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp12b_hlop_sleep_continual_paula.json"


def _run_cil_hlop_v12(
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
        "CL7_LiveHidden_Baseline",
        "CL12_LiveHidden_HLOP_Subspace",
        "CL13_LiveHidden_HLOP_Plus_GenSleepSRC",
    ]
    cls_per_task = num_classes // n_tasks
    T_data = int(X_tr.shape[1])
    per_rung_rows: Dict[str, List[Dict[str, Any]]] = {r: [] for r in rungs}

    print(
        f"\n=== [Exp 12B {dataset_name}] {n_tasks}-Task Class-Incremental ({num_classes} classes, 0% replay, 0% SVD, 0% task ID) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"--- Seed {s} ---", flush=True)
        rng = np.random.default_rng(s + 909)
        for rung in rungs:
            t0 = time.perf_counter()
            base_rung = (
                "CL4_FrozenHidden_DriftFree"
                if rung == "CL4_FrozenHidden_DriftFree"
                else "CL7_Round9_LiveHidden_SurpriseRecruit"
            )
            net = _make_cil_net_v10(
                base_rung,
                in_dim=X_tr.shape[2],
                num_classes=num_classes,
                max_delay=max_delay,
                seed=s,
            )
            use_hlop = rung in ("CL12_LiveHidden_HLOP_Subspace", "CL13_LiveHidden_HLOP_Plus_GenSleepSRC")
            if use_hlop:
                # Re-build with HLOP subspace enabled on hidden layers (readout untouched)
                cfg_h = net.cfg
                cfg_h.hlop_subspace_dim = 48
                cfg_h.hlop_eta = 0.03
                cfg_h.hlop_proj_strength = 0.85
                if rung == "CL13_LiveHidden_HLOP_Plus_GenSleepSRC":
                    cfg_h.wake_pred_observer = True
                    cfg_h.eta_pred_aux = 0.015
                from frontier_lab.paula_spiking_network import PAULASpikingNetwork

                net = PAULASpikingNetwork(
                    X_tr.shape[2], [384], num_classes, cfg=cfg_h, learn_hidden=True, hid_init_scale=4.2, seed=s
                )

            t0_mask = y_tr < cls_per_task
            net.pretrain_predictive_unsupervised(X_tr[t0_mask], epochs=6, batch_size=32, seed=s)

            R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            sp_list = []
            hlop_cap = 0.0
            sleep_margin = 0.0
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

                if use_hlop:
                    hs = net.consolidate_hlop_subspace(X_tr[tr_m], n_new=5, steps=25, batch_size=64)
                    hlop_cap = float(hs["capture_ratio"])

                if rung == "CL13_LiveHidden_HLOP_Plus_GenSleepSRC":
                    sl = net.sleep_replay_consolidation(
                        mode="generative_src",
                        n_steps=30,
                        batch_size=32,
                        noise_std=0.18,
                        lr_sleep_ro=0.006,
                        lr_sleep_hid=0.0012,
                        T_dream=T_data,
                        seed=s + 100 * (tid + 1),
                    )
                    sleep_margin = float(sl["mean_margin"])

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
                "hlop_capture_ratio": hlop_cap,
                "last_sleep_margin": sleep_margin,
                "mean_u_neuron": float(unp.mean().item()),
                "time_s": round(dt, 1),
            }
            per_rung_rows[rung].append(rec)
            print(
                f"  {rung:40s}: cl_acc={rec['cl_acc']:.2f}% | forget={rec['cl_forget']:.2f}% | "
                f"task0={rec['task0_final']:.2f}% | cap={hlop_cap:.2f} | t={dt:.1f}s",
                flush=True,
            )

    return {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()}


def run_exp12b() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    shd_cil = _run_cil_hlop_v12(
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
    nmnist_cil = _run_cil_hlop_v12(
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

    d_ssc = _load_ssc_subset(n_classes=14, max_tr_per_cls=900, max_te_per_cls=250, seed=11)
    ssc_cil = _run_cil_hlop_v12(
        "SSC_14Class_7Task",
        d_ssc["X_train"],
        d_ssc["y_train"],
        d_ssc["X_test"],
        d_ssc["y_test"],
        num_classes=14,
        n_tasks=7,
        max_delay=18,
        epochs_per_task=6,
        batch_size=64,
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
    print(f"\nSaved Exp 12B HLOP-PAULA Continual results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp12b()
