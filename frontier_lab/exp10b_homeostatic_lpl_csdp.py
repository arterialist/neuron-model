"""Experiment 10B: Fixed 0%-Label Homeostatic LPL & EchoSpike/CSDP Self-Supervised PAULA.

Tests whether rate-guarded zero-mean Homeostatic-Decorr LPL (`lpl_mode="homeostatic_decorr"`,
`lpl_unsup_only=True`) and EchoSpike/CSDP local temporal-view contrastive slowness + k-WTA
(`pretrain_csdp_unsupervised`) eliminate Round 9's unsupervised firing-rate & PR collapse
while lifting 0%-label linear separability, frozen-hidden few-shot online PAULA readout
(5%, 10%, 25%), and 100%-label live refinement across 3 seeds [11, 23, 44]:
  1. Official SHD (T=80, C=140, 20 classes)
  2. Real DVS N-MNIST (T=30, pool=2, 10 classes)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from frontier_lab.data_loaders import load_nmnist, load_shd
from frontier_lab.exp7a_deep_paula_shd_nmnist import _hard_gate_metrics, summarize_dicts
from frontier_lab.exp8a_dendritic_paula_shd_ssc import _raw_4win_sep
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp10b_homeostatic_lpl_csdp.json"


def _make_ssl_cfg(rung: str, *, max_delay: int) -> PAULASpikingConfig:
    common = dict(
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
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_decay_vec=(0.0, 0.45),
        nmda_bipolar_kappa=0.55,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        use_rust_kernel=True,
    )
    if rung == "U0_RandomInit_Null":
        return PAULASpikingConfig(**common, lpl_aux_weight=0.0, lpl_mode="homeostatic_decorr", lpl_unsup_only=True)
    if rung == "U1_Round9_LegacyLPL":
        return PAULASpikingConfig(**common, lpl_aux_weight=0.25, lpl_decorr_weight=0.18, lpl_mode="legacy", lpl_unsup_only=False)
    if rung in ("U2_HDP_LPL_Predictive", "U3_CSDP_Temporal_Slowness_kWTA"):
        return PAULASpikingConfig(**common, lpl_aux_weight=0.25, lpl_decorr_weight=0.20, lpl_mode="homeostatic_decorr", lpl_unsup_only=True)
    raise ValueError(f"Unknown rung: {rung}")


def _eval_ssl_rung(
    rung: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    num_classes: int,
    max_delay: int,
    unsup_epochs: int,
    refine_epochs: int,
    batch_size: int,
    seed: int,
    sep_raw: float,
) -> Dict[str, float]:
    t0 = time.perf_counter()
    cfg = _make_ssl_cfg(rung, max_delay=max_delay)
    net = PAULASpikingNetwork(X_tr.shape[2], [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    rng = np.random.default_rng(seed + 102)

    # Phase 1: Pure 0%-label unsupervised self-organization
    if rung == "U1_Round9_LegacyLPL":
        net.pretrain_predictive_unsupervised(X_tr, epochs=unsup_epochs, batch_size=batch_size, lr_scale=1.0, seed=seed)
    elif rung == "U2_HDP_LPL_Predictive":
        net.pretrain_predictive_unsupervised(X_tr, epochs=unsup_epochs, batch_size=batch_size, lr_scale=0.6, seed=seed)
    elif rung == "U3_CSDP_Temporal_Slowness_kWTA":
        net.pretrain_csdp_unsupervised(X_tr, epochs=unsup_epochs, batch_size=batch_size, lr_scale=0.6, jitter=3, chan_drop=0.12, kwta_frac=0.25, seed=seed)

    # Evaluate 0%-label hidden manifold geometry & firing rate
    cap_tr = min(4000, len(X_tr))
    cap_te = min(2500, len(X_te))
    idx_tr = rng.choice(len(X_tr), size=cap_tr, replace=False) if len(X_tr) > cap_tr else np.arange(len(X_tr))
    idx_te = rng.choice(len(X_te), size=cap_te, replace=False) if len(X_te) > cap_te else np.arange(len(X_te))
    _, unsup_sp = net.extract_hidden_activity(X_te[idx_te], batch_size=128)
    gate0 = _hard_gate_metrics(
        net,
        X_tr[idx_tr],
        y_tr[idx_tr],
        X_te[idx_te],
        y_te[idx_te],
        num_classes=num_classes,
        sep_raw=sep_raw,
        mean_spikes=unsup_sp,
        seed=seed,
    )

    # Snapshot initial readout state so 5%, 10%, 25% few-shot runs are strictly independent on frozen hidden
    ro = net.readout_layer
    ro_snap = (
        ro.u_i_info.clone(),
        ro.u_i_plast.clone(),
        ro.u_i_retro.clone(),
        ro.v_w.clone(),
        ro.delays.clone(),
        ro.F_avg.clone(),
    )

    def _reset_readout() -> None:
        ro.u_i_info.copy_(ro_snap[0])
        ro.u_i_plast.copy_(ro_snap[1])
        ro.u_i_retro.copy_(ro_snap[2])
        ro.v_w.copy_(ro_snap[3])
        ro.delays.copy_(ro_snap[4])
        ro.F_avg.copy_(ro_snap[5])
        ro._dirty_bins = True

    fewshot_accs: Dict[str, float] = {}
    net.learn_hidden = False
    for pct, label_k in ((0.05, "acc_5pct_frozen"), (0.10, "acc_10pct_frozen"), (0.25, "acc_25pct_frozen")):
        _reset_readout()
        fs_parts = []
        for c in range(num_classes):
            ci = np.flatnonzero(y_tr == c)
            k = max(2, int(round(pct * len(ci))))
            fs_parts.append(rng.choice(ci, size=min(k, len(ci)), replace=False))
        fs_all = np.concatenate(fs_parts)
        for ep in range(8):
            lrs = 0.4 + 0.6 * 0.5 * (1.0 + float(np.cos(np.pi * ep / 8.0)))
            perm = rng.permutation(len(fs_all))
            for s0 in range(0, len(fs_all), batch_size):
                idb = fs_all[perm[s0 : s0 + batch_size]]
                net.train_step_online(torch.from_numpy(X_tr[idb]), torch.from_numpy(y_tr[idb]), lr_scale=lrs)
        preds = net.predict_scores(X_te, batch_size=128).argmax(axis=1)
        fewshot_accs[label_k] = float((preds == y_te).mean() * 100.0)

    # Phase 3: 100%-label live PAULA refinement (starting from fresh readout)
    _reset_readout()
    net.learn_hidden = True
    sp_l = []
    for ep in range(refine_epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, refine_epochs))))
        perm = rng.permutation(len(X_tr))
        for s0 in range(0, len(X_tr), batch_size):
            idb = perm[s0 : s0 + batch_size]
            st = net.train_step_online(torch.from_numpy(X_tr[idb]), torch.from_numpy(y_tr[idb]), lr_scale=lrs)
            sp_l.append(st["spikes"])
    preds_full = net.predict_scores(X_te, batch_size=128).argmax(axis=1)
    acc_full = float((preds_full == y_te).mean() * 100.0)
    sp_ref = float(np.mean(sp_l))
    gate_full = _hard_gate_metrics(
        net,
        X_tr[idx_tr],
        y_tr[idx_tr],
        X_te[idx_te],
        y_te[idx_te],
        num_classes=num_classes,
        sep_raw=sep_raw,
        mean_spikes=sp_ref,
        seed=seed,
    )

    dt = time.perf_counter() - t0
    rec = {
        "sep_raw_0lbl": float(sep_raw),
        "sep_unsup_0lbl": float(gate0["sep_hidden"]),
        "sep_unsup_rand_proj": float(gate0["sep_rand_proj"]),
        "unsup_passes_hard_gate": float(gate0["passes_hard_gate"]),
        "unsup_mean_spikes": float(unsup_sp),
        "unsup_PR": float(gate0["participation_ratio"]),
        "acc_5pct_frozen": fewshot_accs["acc_5pct_frozen"],
        "acc_10pct_frozen": fewshot_accs["acc_10pct_frozen"],
        "acc_25pct_frozen": fewshot_accs["acc_25pct_frozen"],
        "acc_100pct_refined": acc_full,
        "refined_mean_spikes": sp_ref,
        "refined_sep_hidden": float(gate_full["sep_hidden"]),
        "refined_PR": float(gate_full["participation_ratio"]),
        "refined_passes_hard_gate": float(gate_full["passes_hard_gate"]),
        "time_s": round(dt, 1),
    }
    print(
        f"  {rung:32s}: 0%sep={rec['sep_unsup_0lbl']:.2f}% (raw={sep_raw:.2f}%, sp0={unsup_sp:.2f}, PR0={rec['unsup_PR']:.2f}) | "
        f"fs5/10/25={rec['acc_5pct_frozen']:.1f}/{rec['acc_10pct_frozen']:.1f}/{rec['acc_25pct_frozen']:.1f}% | "
        f"100%acc={acc_full:.2f}% (sp={sp_ref:.2f}, sep={rec['refined_sep_hidden']:.2f}%) | t={dt:.1f}s",
        flush=True,
    )
    return rec


def run_exp10b() -> Dict[str, Any]:
    t0 = time.perf_counter()
    rungs = [
        "U0_RandomInit_Null",
        "U1_Round9_LegacyLPL",
        "U2_HDP_LPL_Predictive",
        "U3_CSDP_Temporal_Slowness_kWTA",
    ]

    # 1. Official SHD
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    sep_raw_shd = _raw_4win_sep(d_shd["X_train"], d_shd["y_train"], d_shd["X_test"], d_shd["y_test"], num_classes=20)
    shd_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in rungs}
    print(f"=== [Exp 10B SHD Self-Supervised PAULA] Seeds={SEEDS} | Raw sep={sep_raw_shd:.2f}% ===", flush=True)
    for s in SEEDS:
        print(f"\n--- SHD Seed {s} ---", flush=True)
        for r in rungs:
            shd_rows[r].append(
                _eval_ssl_rung(
                    r, d_shd["X_train"], d_shd["y_train"], d_shd["X_test"], d_shd["y_test"],
                    num_classes=20, max_delay=32, unsup_epochs=5, refine_epochs=14, batch_size=64, seed=s, sep_raw=sep_raw_shd,
                )
            )

    # 2. Cached Real DVS N-MNIST
    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    sep_raw_nm = _raw_4win_sep(d_nm["X_train"], d_nm["y_train"], d_nm["X_test"], d_nm["y_test"], num_classes=10)
    nm_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in rungs}
    print(f"\n=== [Exp 10B N-MNIST Self-Supervised PAULA] Seeds={SEEDS} | Raw sep={sep_raw_nm:.2f}% ===", flush=True)
    for s in SEEDS:
        print(f"\n--- N-MNIST Seed {s} ---", flush=True)
        for r in rungs:
            nm_rows[r].append(
                _eval_ssl_rung(
                    r, d_nm["X_train"], d_nm["y_train"], d_nm["X_test"], d_nm["y_test"],
                    num_classes=10, max_delay=12, unsup_epochs=5, refine_epochs=10, batch_size=64, seed=s, sep_raw=sep_raw_nm,
                )
            )

    out = {
        "seeds": SEEDS,
        "shd_ssl": {r: summarize_dicts(rows) for r, rows in shd_rows.items()},
        "nmnist_ssl": {r: summarize_dicts(rows) for r, rows in nm_rows.items()},
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 10B results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp10b()
