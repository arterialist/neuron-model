"""Experiment 14A (Time-Boxed Causal Check): Local Hidden Synaptic Scaling for KP-PAULA.

Strictly time-boxed 1-seed (Seed 11) Held-out SHD Val Speakers {0,1} check ONLY.
Hard stop-rule: ONLY promote to multi-seed sweeps if at least one `SynScale` KP rung
achieves `acc >= L0_acc - 2.0` AND `mean_spikes <= 7.5`. Otherwise record causal
diagnostic (ruling out hidden firing-rate creep as sole cause) and stop.

Parallelized cleanly with 3 spawned workers x 2 threads across the 6 P-cores.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Tuple

RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp14a_kp_synaptic_scaling_val_check.json"


def _run_val_rung_worker(args: Tuple[str, int]) -> Tuple[str, Dict[str, Any]]:
    rung, seed = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

    import numpy as np
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(2)

    from frontier_lab.data_loaders import load_shd
    from frontier_lab.exp7a_deep_paula_shd_nmnist import _hard_gate_metrics
    from frontier_lab.exp8a_dendritic_paula_shd_ssc import _raw_4win_sep
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_full, y_full, spk_full = d["X_train"], d["y_train"], d["spk_train"]
    val_mask = np.isin(spk_full, [0, 1])
    tr_mask = ~val_mask
    X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
    X_val, y_val = X_full[val_mask], y_full[val_mask]
    sep_raw = _raw_4win_sep(X_tr, y_tr, X_val, y_val, num_classes=20)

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
        max_delay=32,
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
        sfa_resonant=True,
        sfa_res_a=0.35,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        rec_density=0.25,
        rec_radius=0.75,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_decay_vec=(0.0, 0.45),
        nmda_bipolar_kappa=0.55,
        lpl_aux_weight=0.25,
        lpl_decorr_weight=0.20,
        lpl_mode="homeostatic_decorr",
        lpl_unsup_only=True,
        retro_rms_norm=True,
        retro_target_rms=0.08,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        n_ro_windows=4,
        use_rust_kernel=True,
    )

    if rung == "L0_Ref_K0_Aligned_384":
        hdims = [384]
        cfg = PAULASpikingConfig(**base_kw, retrograde_credit="aligned_retro")
    elif rung == "L1_KP_Matched_512_SynScale_NoAug":
        hdims = [512]
        kw = dict(base_kw)
        kw.update(
            retrograde_credit="kolen_pollack_retro",
            kp_rms_matched=True,
            wd_ro=0.02,
            ro_scale_norm=True,
            synaptic_scaling_homeo=True,
            f_target=0.082,
            syn_scale_eta=0.03,
            k_homeo=2.8,
        )
        cfg = PAULASpikingConfig(**kw)
    elif rung == "L2_KP_Matched_512_SynScale_Stoch":
        hdims = [512]
        kw = dict(base_kw)
        kw.update(
            retrograde_credit="kolen_pollack_retro",
            kp_rms_matched=True,
            wd_ro=0.04,
            ro_scale_norm=True,
            synaptic_scaling_homeo=True,
            f_target=0.082,
            syn_scale_eta=0.03,
            k_homeo=2.8,
            p_release=0.92,
            input_time_jitter=2,
            input_chan_drop=0.05,
        )
        cfg = PAULASpikingConfig(**kw)
    else:
        raise ValueError(f"Unknown rung: {rung}")

    t0 = time.perf_counter()
    net = PAULASpikingNetwork(X_tr.shape[2], hdims, 20, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    net.pretrain_predictive_unsupervised(X_tr, epochs=5, batch_size=64, lr_scale=0.6, seed=seed)

    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    sp_last, m_last = 0.0, 0.0
    epochs, batch_size = 16, 64
    for ep in range(epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(epochs))))
        perm = rng.permutation(len(X_t))
        ep_sp, ep_m = [], []
        for s0 in range(0, len(X_t), batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
            ep_m.append(st["hidden_m"])
        sp_last = float(np.mean(ep_sp))
        m_last = float(np.mean(ep_m))
        if (ep + 1) % 4 == 0:
            print(f"  [{rung}] ep {ep + 1}/{epochs} sp={sp_last:.2f} M={m_last:.4f}", flush=True)

    sc = net.predict_scores(X_val, batch_size=128)
    acc = float((sc.argmax(axis=1) == y_val).mean() * 100.0)
    kp_cos = float(
        F.cosine_similarity(
            net.readout_layer.u_i_info.reshape(-1),
            net.readout_layer.u_i_retro.reshape(-1),
            dim=0,
        ).item()
    )
    gate = _hard_gate_metrics(
        net, X_tr, y_tr, X_val, y_val, num_classes=20, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed
    )
    dt = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "acc": acc,
        "mean_spikes": sp_last,
        "acc_per_spike": acc / max(1e-6, sp_last),
        "hidden_m": m_last,
        "kp_ro_cos": kp_cos,
        "time_s": round(dt, 1),
    }
    rec.update(gate)
    print(
        f"  DONE {rung:34s}: acc={acc:.2f}% | sp={sp_last:.2f} | kp_cos={kp_cos:.3f} | "
        f"sep_hid={rec['sep_hidden']:.2f}% | t={dt:.1f}s",
        flush=True,
    )
    return rung, rec


def run_exp14a_check() -> Dict[str, Any]:
    t0 = time.perf_counter()
    rungs = [
        "L0_Ref_K0_Aligned_384",
        "L1_KP_Matched_512_SynScale_NoAug",
        "L2_KP_Matched_512_SynScale_Stoch",
    ]
    print(
        "=== [Exp 14A_KP_Check (3-Worker P-Core Parallel, 1-Seed SHD Val)] Rungs="
        + str(rungs)
        + " ===",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    res: Dict[str, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        for rung, rec in ex.map(_run_val_rung_worker, [(r, 11) for r in rungs]):
            res[rung] = rec

    l0_acc = res["L0_Ref_K0_Aligned_384"]["acc"]
    promoted = bool(
        any(
            res[r]["acc"] >= l0_acc - 2.0 and res[r]["mean_spikes"] <= 7.5
            for r in ("L1_KP_Matched_512_SynScale_NoAug", "L2_KP_Matched_512_SynScale_Stoch")
        )
    )
    if promoted:
        diag = "PROMOTE_ELIGIBLE: Local hidden synaptic scaling closed KP Val gap within 2 pts at sp <= 7.5."
    else:
        diag = (
            "HARD_STOP_TRIGGERED: Rate-anchored KP still lags L0 by >2 pts or exceeds sp=7.5; "
            "rules out raw firing-rate creep as sole cause of KP-readout generalization gap."
        )
    out = {
        "seed": 11,
        "split": "shd_val_speakers_0_1",
        "rungs": res,
        "promoted": promoted,
        "diagnostic_conclusion": diag,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\n[Exp 14A_KP_Check Summary] L0={l0_acc:.2f}% | promoted={promoted} | {diag}", flush=True)
    print(f"Saved Exp 14A_KP_Check results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp14a_check()
