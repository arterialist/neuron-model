"""Experiment 9A: Multi-Timescale BAC Active Dendrites & Local-SSL (LPL) on SHD & Full 35-Class SSC.

Stage 1 (`--mode val`): Held-out SHD validation ladder (Speakers {0,1}, Seed 11, 0% test leakage):
  - B0_Round8_D1_2BrLinear:      Round 8 winner (2-branch linear, scalar decay=0.30).
  - B1_MultiScale2Br_Linear:     Multi-timescale branches (0.0, 0.55) with matched forward traces.
  - B2_MultiScale2Br_BipolarNMDA: Multi-timescale + smooth sign-symmetric bipolar NMDA plateau.
  - B3_MultiScale2Br_BAC:        Multi-timescale + Larkum apical-basal BAC coincidence gating.
  - B4_MultiScale4Br_BAC:        4-timescale branches (0.0, 0.35, 0.65, 0.85) + BAC coincidence.
  - B5_LPL_Unsup_Pretrain_Plus_BAC: Pure 0%-label LPL+ALERM pretraining -> Hard Gate sep_hidden,
                                    10%-label few-shot PAULA readout, and 100%-label full accuracy.

Stage 2 (`--mode full`):
  1. Official 3-seed SHD Test (`B0`, top val winner in `B1..B4`, and `B5_LPL_Unsup_Pretrain`).
  2. Full Cached 35-Class SSC (`75,466` train, `20,382` test, 2 seeds [11, 23]):
     `R0_Raw_OnlinePAULAReadout`, `B0`, top val winner, and `B5_LPL_Unsup_Pretrain`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp7a_deep_paula_shd_nmnist import (
    _hard_gate_metrics,
    _probe_linear_sep,
    _train_and_eval_rung,
    summarize_dicts,
)
from frontier_lab.exp8a_dendritic_paula_shd_ssc import _raw_4win_sep
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
SSC_CACHE = Path(__file__).resolve().parent / "cache" / "ssc_T50_C140_M1.00.npz"
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp9a_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp9a_bac_lpl_shd_ssc.json"


def _make_cfg_v9(rung: str, *, max_delay: int = 32) -> Tuple[List[int], PAULASpikingConfig, bool]:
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
        k_homeo=1.6,
        ei_shunting=True,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        sfa_enabled=True,
        sfa_inc=0.25,
        sfa_decay=0.90,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        rec_density=0.25,
        rec_radius=0.75,
        n_ro_windows=4,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        use_rust_kernel=True,
    )

    if rung == "R0_Raw_OnlinePAULAReadout":
        c = PAULASpikingConfig(**base_kw)
        c.homeostatic_r = False
        c.ei_shunting = False
        c.heterogeneous_lambda = False
        c.heterogeneous_decay = False
        c.sfa_enabled = False
        c.recurrent_ei = False
        c.plastic_delays = False
        return [], c, False

    if rung == "B0_Round8_D1_2BrLinear":
        return [384], PAULASpikingConfig(**base_kw, n_branches=2, dendritic_nonlin="none", dendritic_decay=0.30), True

    if rung == "B1_MultiScale2Br_Linear":
        return [384], PAULASpikingConfig(**base_kw, n_branches=2, dendritic_nonlin="none", dendritic_decay_vec=(0.0, 0.55)), True

    if rung == "B2_MultiScale2Br_BipolarNMDA":
        return (
            [384],
            PAULASpikingConfig(
                **base_kw,
                n_branches=2,
                dendritic_nonlin="bipolar_nmda",
                dendritic_decay_vec=(0.0, 0.55),
                nmda_bipolar_kappa=0.65,
            ),
            True,
        )

    if rung == "B3_MultiScale2Br_BAC":
        return (
            [384],
            PAULASpikingConfig(
                **base_kw,
                n_branches=2,
                dendritic_nonlin="bac_coincidence",
                dendritic_decay_vec=(0.0, 0.55),
                nmda_bipolar_kappa=0.55,
                bac_gain=0.35,
            ),
            True,
        )

    if rung == "B4_MultiScale4Br_BAC":
        return (
            [384],
            PAULASpikingConfig(
                **base_kw,
                n_branches=4,
                dendritic_nonlin="bac_coincidence",
                dendritic_decay_vec=(0.0, 0.35, 0.65, 0.85),
                nmda_bipolar_kappa=0.50,
                bac_gain=0.30,
            ),
            True,
        )

    if rung == "B5_LPL_Unsup_Pretrain_Plus_BAC":
        return (
            [384],
            PAULASpikingConfig(
                **base_kw,
                n_branches=2,
                dendritic_nonlin="bac_coincidence",
                dendritic_decay_vec=(0.0, 0.55),
                nmda_bipolar_kappa=0.55,
                bac_gain=0.35,
                lpl_aux_weight=0.25,
                lpl_decorr_weight=0.18,
            ),
            True,
        )

    raise ValueError(rung)


def _run_b5_lpl_pretrain(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    num_classes: int,
    max_delay: int,
    epochs_full: int,
    batch_size: int,
    seed: int,
    sep_raw: float,
    unsup_cap: int = 24000,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hdims, cfg, _ = _make_cfg_v9("B5_LPL_Unsup_Pretrain_Plus_BAC", max_delay=max_delay)
    net = PAULASpikingNetwork(X_tr.shape[2], hdims, num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    rng = np.random.default_rng(seed + 55)

    # Phase 1: Pure 0%-label LPL + ALERM unsupervised self-organization
    if len(X_tr) > unsup_cap:
        u_idx = rng.choice(len(X_tr), size=unsup_cap, replace=False)
        X_unsup = X_tr[u_idx]
    else:
        X_unsup = X_tr
    net.pretrain_predictive_unsupervised(X_unsup, epochs=6, batch_size=max(64, batch_size), seed=seed)

    # Evaluate 0%-label Hard Gate on unsupervised hidden representations!
    cap = min(6000, len(X_tr))
    cap_e = min(4000, len(X_ev))
    idx_tr0 = rng.choice(len(X_tr), size=cap, replace=False) if len(X_tr) > cap else np.arange(len(X_tr))
    idx_ev0 = rng.choice(len(X_ev), size=cap_e, replace=False) if len(X_ev) > cap_e else np.arange(len(X_ev))
    sep_raw_0 = _raw_4win_sep(X_tr[idx_tr0], y_tr[idx_tr0], X_ev[idx_ev0], y_ev[idx_ev0], num_classes=num_classes)
    gate0 = _hard_gate_metrics(
        net,
        X_tr[idx_tr0],
        y_tr[idx_tr0],
        X_ev[idx_ev0],
        y_ev[idx_ev0],
        num_classes=num_classes,
        sep_raw=sep_raw_0,
        mean_spikes=0.0,
        seed=seed,
    )
    sep_unsup_0lbl = float(gate0["sep_hidden"])

    # Phase 2A: 10%-label few-shot online PAULA readout on frozen 0%-label features
    fs_idx = []
    for c in range(num_classes):
        ci = np.flatnonzero(y_tr == c)
        k = max(2, int(round(0.10 * len(ci))))
        fs_idx.append(rng.choice(ci, size=min(k, len(ci)), replace=False))
    fs_all = np.concatenate(fs_idx)
    saved_lh = net.learn_hidden
    net.learn_hidden = False
    for ep in range(6):
        perm = rng.permutation(len(fs_all))
        for s0 in range(0, len(fs_all), batch_size):
            idb = fs_all[perm[s0 : s0 + batch_size]]
            net.train_step_online(torch.from_numpy(X_tr[idb]), torch.from_numpy(y_tr[idb]), lr_scale=1.0)
    preds_fs = net.predict_scores(X_ev, batch_size=128).argmax(axis=1)
    acc_10pct = float((preds_fs == y_ev).mean() * 100.0)
    net.learn_hidden = saved_lh

    # Phase 2B: Full 100%-label online PAULA refinement
    sp_l = []
    for ep in range(epochs_full):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs_full))))
        perm = rng.permutation(len(X_tr))
        for s0 in range(0, len(X_tr), batch_size):
            idb = perm[s0 : s0 + batch_size]
            st = net.train_step_online(torch.from_numpy(X_tr[idb]), torch.from_numpy(y_tr[idb]), lr_scale=lrs)
            sp_l.append(st["spikes"])
    preds_full = net.predict_scores(X_ev, batch_size=128).argmax(axis=1)
    acc_full = float((preds_full == y_ev).mean() * 100.0)

    gate_full = _hard_gate_metrics(
        net,
        X_tr[idx_tr0],
        y_tr[idx_tr0],
        X_ev[idx_ev0],
        y_ev[idx_ev0],
        num_classes=num_classes,
        sep_raw=sep_raw_0,
        mean_spikes=float(np.mean(sp_l)),
        seed=seed,
    )
    sep_full = float(gate_full["sep_hidden"])

    dt = time.perf_counter() - t0
    sp_m = float(np.mean(sp_l))
    print(
        f"  {'B5_LPL_Unsup_Pretrain_Plus_BAC':34s}: 0%sep={sep_unsup_0lbl:.2f}% (raw={sep_raw_0:.2f}%, null={gate0['sep_rand_proj']:.2f}%) | "
        f"10%acc={acc_10pct:.2f}% | 100%acc={acc_full:.2f}% | sep_full={sep_full:.2f}% | sp={sp_m:.2f} | t={dt:.1f}s",
        flush=True,
    )
    return {
        "sep_unsup_0lbl": sep_unsup_0lbl,
        "sep_unsup_rand_proj": float(gate0["sep_rand_proj"]),
        "sep_raw_probe": sep_raw_0,
        "unsup_passes_hard_gate": float(gate0["passes_hard_gate"]),
        "acc_10pct_fewshot": acc_10pct,
        "acc": acc_full,
        "mean_spikes": sp_m,
        "acc_per_spike": acc_full / max(1e-6, sp_m),
        "sep_raw": sep_raw,
        "sep_rand_proj": float(gate_full["sep_rand_proj"]),
        "sep_hidden": sep_full,
        "delta_vs_raw": sep_full - sep_raw_0,
        "delta_vs_null": float(gate_full["delta_vs_null"]),
        "passes_hard_gate": float(gate_full["passes_hard_gate"]),
        "fisher_ratio": float(gate_full["fisher_ratio"]),
        "participation_ratio": float(gate_full["participation_ratio"]),
        "time_s": round(dt, 1),
    }


def run_val_ladder() -> Dict[str, Any]:
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_full, y_full, spk_full = d["X_train"], d["y_train"], d["spk_train"]
    val_mask = np.isin(spk_full, [0, 1])
    tr_mask = ~val_mask
    X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
    X_val, y_val = X_full[val_mask], y_full[val_mask]
    sep_raw = _raw_4win_sep(X_tr, y_tr, X_val, y_val, num_classes=20)

    sup_rungs = [
        "B0_Round8_D1_2BrLinear",
        "B1_MultiScale2Br_Linear",
        "B2_MultiScale2Br_BipolarNMDA",
        "B3_MultiScale2Br_BAC",
        "B4_MultiScale4Br_BAC",
    ]
    print(f"=== [Exp 9A SHD Val Ladder] train={X_tr.shape}, val={X_val.shape}, Raw sep={sep_raw:.2f}% ===", flush=True)
    results: Dict[str, Any] = {}
    for rung in sup_rungs:
        hdims, cfg, learn_h = _make_cfg_v9(rung, max_delay=32)
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_val, y_val,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
            epochs=16, batch_size=64, seed=11, sep_raw=sep_raw,
        )
        results[rung] = rec

    results["B5_LPL_Unsup_Pretrain_Plus_BAC"] = _run_b5_lpl_pretrain(
        X_tr, y_tr, X_val, y_val,
        num_classes=20, max_delay=32, epochs_full=14, batch_size=64, seed=11, sep_raw=sep_raw,
    )

    best_dend = max(["B1_MultiScale2Br_Linear", "B2_MultiScale2Br_BipolarNMDA", "B3_MultiScale2Br_BAC", "B4_MultiScale4Br_BAC"], key=lambda r: results[r]["acc"])
    summary = {
        "sep_raw_val": sep_raw,
        "b0_val_acc": results["B0_Round8_D1_2BrLinear"]["acc"],
        "best_dendritic_rung": best_dend,
        "best_dendritic_val_acc": results[best_dend]["acc"],
        "ladder": results,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\n[Exp 9A Val Summary] B0={summary['b0_val_acc']:.2f}% | BestDend={best_dend} ({summary['best_dendritic_val_acc']:.2f}%)", flush=True)
    return summary


def run_full_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_sum = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_sum = run_val_ladder()
    best_dend = val_sum["best_dendritic_rung"]

    # 1. Official SHD Test (3 seeds)
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d_shd["X_train"], d_shd["y_train"]
    X_te, y_te = d_shd["X_test"], d_shd["y_test"]
    sep_raw_shd = _raw_4win_sep(X_tr, y_tr, X_te, y_te, num_classes=20)

    shd_rungs = ["B0_Round8_D1_2BrLinear", best_dend]
    shd_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in shd_rungs}
    shd_rows["B5_LPL_Unsup_Pretrain_Plus_BAC"] = []

    print(f"\n=== [Exp 9A Official SHD Test] Seeds={SEEDS} | BestDend={best_dend} (Raw sep={sep_raw_shd:.2f}%) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- SHD Seed {s} ---", flush=True)
        for r in shd_rungs:
            hdims, cfg, learn_h = _make_cfg_v9(r, max_delay=32)
            _, rec = _train_and_eval_rung(
                r, X_tr, y_tr, X_te, y_te,
                num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
                epochs=18, batch_size=64, seed=s, sep_raw=sep_raw_shd,
            )
            shd_rows[r].append(rec)
        shd_rows["B5_LPL_Unsup_Pretrain_Plus_BAC"].append(
            _run_b5_lpl_pretrain(
                X_tr, y_tr, X_te, y_te,
                num_classes=20, max_delay=32, epochs_full=14, batch_size=64, seed=s, sep_raw=sep_raw_shd,
            )
        )

    # 2. Full Cached SSC 35-Class (75,466 train, 20,382 test, 2 seeds [11, 23])
    if not SSC_CACHE.exists():
        raise FileNotFoundError(f"Expected cached SSC at {SSC_CACHE}")
    dc = np.load(SSC_CACHE)
    X_ssc_tr = dc["X_train"].astype(np.float32)
    y_ssc_tr = dc["y_train"].astype(np.int64)
    X_ssc_te = dc["X_test"].astype(np.float32)
    y_ssc_te = dc["y_test"].astype(np.int64)
    rng_hg = np.random.default_rng(1234)
    idx_tr_hg = rng_hg.choice(len(X_ssc_tr), size=min(7000, len(X_ssc_tr)), replace=False)
    idx_te_hg = rng_hg.choice(len(X_ssc_te), size=min(4000, len(X_ssc_te)), replace=False)
    sep_raw_ssc = _raw_4win_sep(X_ssc_tr[idx_tr_hg], y_ssc_tr[idx_tr_hg], X_ssc_te[idx_te_hg], y_ssc_te[idx_te_hg], num_classes=35)

    ssc_seeds = [11, 23]
    ssc_sup = ["R0_Raw_OnlinePAULAReadout", "B0_Round8_D1_2BrLinear", best_dend]
    ssc_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in [*ssc_sup, "B5_LPL_Unsup_Pretrain_Plus_BAC"]}

    print(
        f"\n=== [Exp 9A Full Cached SSC 35-Class] Seeds={ssc_seeds} | train={X_ssc_tr.shape}, test={X_ssc_te.shape} (Raw sep={sep_raw_ssc:.2f}%) ===",
        flush=True,
    )
    for s in ssc_seeds:
        print(f"\n--- SSC Seed {s} ---", flush=True)
        for r in ssc_sup:
            hdims, cfg, learn_h = _make_cfg_v9(r, max_delay=20)
            net_s, rec = _train_and_eval_rung(
                r, X_ssc_tr, y_ssc_tr, X_ssc_te, y_ssc_te,
                num_classes=35, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
                epochs=10, batch_size=128, seed=s, sep_raw=None,
            )
            if hdims:
                gate = _hard_gate_metrics(
                    net_s, X_ssc_tr[idx_tr_hg], y_ssc_tr[idx_tr_hg], X_ssc_te[idx_te_hg], y_ssc_te[idx_te_hg],
                    num_classes=35, sep_raw=sep_raw_ssc, mean_spikes=rec["mean_spikes"], seed=s,
                )
                rec.update(gate)
                print(
                    f"    [SSC Hard Gate] sep_hid={rec['sep_hidden']:.2f}% vs raw={sep_raw_ssc:.2f}% / null={rec['sep_rand_proj']:.2f}% (pass={rec['passes_hard_gate']})",
                    flush=True,
                )
            ssc_rows[r].append(rec)
        ssc_rows["B5_LPL_Unsup_Pretrain_Plus_BAC"].append(
            _run_b5_lpl_pretrain(
                X_ssc_tr, y_ssc_tr, X_ssc_te, y_ssc_te,
                num_classes=35, max_delay=20, epochs_full=8, batch_size=128, seed=s, sep_raw=sep_raw_ssc, unsup_cap=24000,
            )
        )

    out = {
        "seeds": SEEDS,
        "locked_val": val_sum,
        "shd_test": {"sep_raw": sep_raw_shd, "rungs": {k: summarize_dicts(v) for k, v in shd_rows.items()}},
        "ssc_35class": {
            "seeds": ssc_seeds,
            "num_classes": 35,
            "train_size": int(len(X_ssc_tr)),
            "test_size": int(len(X_ssc_te)),
            "sep_raw": sep_raw_ssc,
            "rungs": {k: summarize_dicts(v) for k, v in ssc_rows.items()},
        },
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 9A Results to {FULL_RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("val", "full"), default="val")
    args = p.parse_args()
    if args.mode == "val":
        run_val_ladder()
    else:
        run_full_benchmark()
