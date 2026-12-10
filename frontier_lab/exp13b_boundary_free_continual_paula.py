"""Experiment 13B: Truly Task-Boundary-Free Autonomous HLOP & Generative Sleep Continual PAULA.

100% PAULA+ALERM faithful:
  - 0% stored replay buffer, 0% SVD, 0% test-time task IDs, 0% backpropagation.
  - 0% training task-boundary hooks in CL14 & CL15: both run over a single flat
    continuous batch stream calling ONLY `net.train_step_online(xb, yb)`!
  - Local Sanger/GHA working subspace (`H_work`) tracks current input statistics online,
    and internal neuromodulatory surprise bursts (`_nov_fast - _nov_slow > delta`)
    autonomously commit `H_work -> H_sub` (CL14) and trigger zero-data `generative_src`
    sleep bursts (CL15).

Evaluated across 3 seeds [11, 23, 44] on 4 benchmarks:
  1. shd_10task_boundary_free (20 classes, 10 sequential blocks, sharp shifts)
  2. shd_blurry10_gradual_stream (20 classes, 25% overlapping gradual transition ramps)
  3. nmnist_5task_boundary_free (Real DVS N-MNIST, 10 classes, 5 sequential blocks)
  4. ssc14_7task_boundary_free (Cached SSC-14, 14 classes, 7 sequential blocks)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from frontier_lab.data_loaders import load_nmnist, load_shd
from frontier_lab.exp10d_disjoint_assembly_continual import _make_cil_net_v10
from frontier_lab.exp7b_zero_replay_continual_paula import compute_forgetting, summarize_dicts
from frontier_lab.exp9b_live_hidden_continual_paula import _load_ssc_subset
from frontier_lab.paula_spiking_network import PAULASpikingNetwork

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp13b_boundary_free_continual_paula.json"


def _build_flat_stream(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    num_classes: int,
    n_tasks: int,
    epochs_per_task: int,
    batch_size: int,
    seed: int,
    blurry_frac: float = 0.0,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[int]]:
    """Build a flat stream of mini-batches and diagnostic-only eval step indices."""
    rng = np.random.default_rng(seed)
    cls_per_task = num_classes // n_tasks
    task_batches: List[List[Tuple[np.ndarray, np.ndarray]]] = []
    for tid in range(n_tasks):
        lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
        tm = (y_tr >= lo) & (y_tr < hi)
        xt, yt = X_tr[tm], y_tr[tm]
        b_list: List[Tuple[np.ndarray, np.ndarray]] = []
        for _ in range(epochs_per_task):
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), batch_size):
                idx = perm[s0 : s0 + batch_size]
                if len(idx) > 0:
                    b_list.append((xt[idx], yt[idx]))
        task_batches.append(b_list)

    if blurry_frac <= 0.0:
        flat: List[Tuple[np.ndarray, np.ndarray]] = []
        eval_ends: List[int] = []
        for b_list in task_batches:
            flat.extend(b_list)
            eval_ends.append(len(flat))
        return flat, eval_ends

    # Smooth overlapping transition ramps between adjacent tasks (no discrete boundaries)
    task_pools = []
    for tid in range(n_tasks):
        lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
        tm = (y_tr >= lo) & (y_tr < hi)
        task_pools.append((X_tr[tm], y_tr[tm]))

    flat = []
    eval_ends = []
    for tid in range(n_tasks):
        b_list = task_batches[tid]
        n_b = len(b_list)
        ramp = max(1, int(round(blurry_frac * n_b)))
        for bi, (xb, yb) in enumerate(b_list):
            if tid < n_tasks - 1 and bi >= n_b - ramp:
                alpha = float(bi - (n_b - ramp) + 1) / float(ramp + 1)
                n_cur = len(xb)
                n_nxt = max(1, min(n_cur - 1, int(round(alpha * n_cur))))
                keep_c = rng.choice(n_cur, size=n_cur - n_nxt, replace=False)
                xn_pool, yn_pool = task_pools[tid + 1]
                pick_n = rng.choice(len(xn_pool), size=n_nxt, replace=len(xn_pool) < n_nxt)
                x_mix = np.concatenate([xb[keep_c], xn_pool[pick_n]], axis=0)
                y_mix = np.concatenate([yb[keep_c], yn_pool[pick_n]], axis=0)
                shuf = rng.permutation(len(x_mix))
                flat.append((x_mix[shuf], y_mix[shuf]))
            else:
                flat.append((xb, yb))
        eval_ends.append(len(flat))
    return flat, eval_ends


def _run_continual_suite(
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
    blurry_frac: float = 0.0,
) -> Dict[str, Any]:
    rungs = [
        "CL4_FrozenHidden_DriftFree",
        "CL7_LiveHidden_Baseline",
    ]
    if blurry_frac <= 0.0:
        rungs.append("CL12_OracleBoundary_HLOP")
    rungs.extend(
        [
            "CL14_BoundaryFree_AutoHLOP",
            "CL15_BoundaryFree_AutoHLOP_AutoGenSleep",
        ]
    )

    cls_per_task = num_classes // n_tasks
    T_data = int(X_tr.shape[1])
    per_rung_rows: Dict[str, List[Dict[str, Any]]] = {r: [] for r in rungs}

    print(
        f"\n=== [Exp 13B {dataset_name}] {n_tasks}-Task CIL ({num_classes} classes, blurry={blurry_frac:.2f}, "
        f"0% replay, 0% SVD, 0% boundary hooks in CL14/15) ===",
        flush=True,
    )
    for s in SEEDS:
        print(f"--- Seed {s} ---", flush=True)
        flat_stream, eval_ends = _build_flat_stream(
            X_tr,
            y_tr,
            num_classes=num_classes,
            n_tasks=n_tasks,
            epochs_per_task=epochs_per_task,
            batch_size=batch_size,
            seed=s + 909,
            blurry_frac=blurry_frac,
        )
        t0_mask = y_tr < cls_per_task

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
            if rung in ("CL12_OracleBoundary_HLOP", "CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep"):
                cfg_h = net.cfg
                cfg_h.hlop_subspace_dim = 60
                cfg_h.hlop_eta = 0.03
                cfg_h.hlop_proj_strength = 0.85
                if rung in ("CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep"):
                    cfg_h.hlop_online_streaming = True
                    cfg_h.hlop_work_dim = 5
                    cfg_h.surprise_trigger_delta = 0.14
                    cfg_h.surprise_min_steps = 90
                    cfg_h.surprise_warmup_steps = 30
                if rung == "CL15_BoundaryFree_AutoHLOP_AutoGenSleep":
                    cfg_h.wake_pred_observer = True
                    cfg_h.eta_pred_aux = 0.015
                    cfg_h.auto_sleep_enabled = True
                    cfg_h.auto_sleep_mode = "generative_src"
                    cfg_h.auto_sleep_steps = 25
                    cfg_h.auto_sleep_noise_std = 0.18
                    cfg_h.auto_sleep_lr_ro = 0.006
                    cfg_h.auto_sleep_lr_hid = 0.0012
                net = PAULASpikingNetwork(
                    X_tr.shape[2], [384], num_classes, cfg=cfg_h, learn_hidden=True, hid_init_scale=4.2, seed=s
                )

            net.pretrain_predictive_unsupervised(X_tr[t0_mask], epochs=6, batch_size=32, seed=s)

            R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            sp_list = []
            prev_end = 0
            for tid, end_idx in enumerate(eval_ends):
                seg_batches = flat_stream[prev_end:end_idx]
                for b_i, (xb_np, yb_np) in enumerate(seg_batches):
                    ep_approx = int((b_i * epochs_per_task) / max(1, len(seg_batches)))
                    lrs = (
                        0.70
                        if rung in ("CL14_BoundaryFree_AutoHLOP", "CL15_BoundaryFree_AutoHLOP_AutoGenSleep")
                        else (0.4 + 0.6 * 0.5 * (1.0 + float(np.cos(np.pi * ep_approx / max(1, epochs_per_task)))))
                    )
                    st = net.train_step_online(
                        torch.from_numpy(xb_np),
                        torch.from_numpy(yb_np),
                        lr_scale=lrs,
                    )
                    sp_list.append(st["spikes"])

                if rung == "CL12_OracleBoundary_HLOP":
                    lo, hi = tid * cls_per_task, (tid + 1) * cls_per_task
                    tr_m = (y_tr >= lo) & (y_tr < hi)
                    net.consolidate_hlop_subspace(X_tr[tr_m], n_new=5, steps=25, batch_size=64)

                # Diagnostic-only eval (zero test task IDs, training=False)
                preds = net.predict_scores(X_te, batch_size=64).argmax(axis=1)
                for ev_tid in range(tid + 1):
                    elo, ehi = ev_tid * cls_per_task, (ev_tid + 1) * cls_per_task
                    em = (y_te >= elo) & (y_te < ehi)
                    R[tid, ev_tid] = float((preds[em] == y_te[em]).mean() * 100.0) if np.any(em) else 0.0
                prev_end = end_idx

            dt = time.perf_counter() - t0
            final_row = R[n_tasks - 1, :].tolist()
            used_dims = float(net.hidden_layers[0]._hlop_used) if net.hidden_layers else 0.0
            n_trig = float(len(net.auto_trigger_steps))
            rec = {
                "cl_acc": float(np.mean(final_row)),
                "cl_forget": compute_forgetting(R),
                "task0_final": float(R[n_tasks - 1, 0]),
                "per_task_final_acc": final_row,
                "mean_spikes": float(np.mean(sp_list)),
                "n_auto_triggers": n_trig,
                "hlop_used_dims": used_dims,
                "time_s": round(dt, 1),
            }
            per_rung_rows[rung].append(rec)
            print(
                f"  {rung:42s}: cl_acc={rec['cl_acc']:.2f}% | forget={rec['cl_forget']:.2f}% | "
                f"task0={rec['task0_final']:.2f}% | trig={int(n_trig)} dims={int(used_dims)} | t={dt:.1f}s",
                flush=True,
            )

    return {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()}


def run_exp13b() -> Dict[str, Any]:
    t0 = time.perf_counter()
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    shd_sharp = _run_continual_suite(
        "SHD_10Task_BoundaryFree",
        d_shd["X_train"],
        d_shd["y_train"],
        d_shd["X_test"],
        d_shd["y_test"],
        num_classes=20,
        n_tasks=10,
        max_delay=20,
        epochs_per_task=10,
        blurry_frac=0.0,
    )
    shd_blurry = _run_continual_suite(
        "SHD_Blurry10_GradualStream",
        d_shd["X_train"],
        d_shd["y_train"],
        d_shd["X_test"],
        d_shd["y_test"],
        num_classes=20,
        n_tasks=10,
        max_delay=20,
        epochs_per_task=10,
        blurry_frac=0.25,
    )

    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    nmnist_bf = _run_continual_suite(
        "NMNIST_5Task_BoundaryFree",
        d_nm["X_train"],
        d_nm["y_train"],
        d_nm["X_test"],
        d_nm["y_test"],
        num_classes=10,
        n_tasks=5,
        max_delay=12,
        epochs_per_task=10,
        blurry_frac=0.0,
    )

    d_ssc = _load_ssc_subset(n_classes=14, max_tr_per_cls=900, max_te_per_cls=250, seed=11)
    ssc_bf = _run_continual_suite(
        "SSC14_7Task_BoundaryFree",
        d_ssc["X_train"],
        d_ssc["y_train"],
        d_ssc["X_test"],
        d_ssc["y_test"],
        num_classes=14,
        n_tasks=7,
        max_delay=18,
        epochs_per_task=6,
        batch_size=64,
        blurry_frac=0.0,
    )

    out = {
        "seeds": SEEDS,
        "shd_10task_boundary_free": shd_sharp,
        "shd_blurry10_gradual_stream": shd_blurry,
        "nmnist_5task_boundary_free": nmnist_bf,
        "ssc14_7task_boundary_free": ssc_bf,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 13B Boundary-Free Continual results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp13b()
