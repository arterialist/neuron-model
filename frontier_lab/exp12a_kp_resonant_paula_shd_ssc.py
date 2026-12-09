"""Experiment 12A: RMS-Matched Kolen-Pollack Resonant PAULA on SHD & Full 35-Class SSC.

Stage 1 (`--mode val`): Held-out SHD validation ladder (Speakers {0,1}, Seed 11, 5 ep HDP-LPL + 16 ep refine):
  - H0_Round11_G3_Resonant_384_Aligned:   [384], sfa_resonant=True, aligned_retro, retro_rms_norm=True, 4 win.
  - H1_KP_Matched_Resonant_384_4Win:      [384], sfa_resonant=True, kolen_pollack_retro, kp_rms_matched=True, retro_rms_norm=True.
  - H2_KP_Matched_Resonant_Wide512_4Win:  [512], sfa_resonant=True, kolen_pollack_retro, kp_rms_matched=True, retro_rms_norm, ro_scale_norm.
  - H3_KP_Matched_Resonant_Wide640_4Win:  [640], same as H2 at width 640.
  - H4_KP_Matched_Resonant_Wide512_6Win:  [512], n_ro_windows=6, sfa_resonant=True, kolen_pollack_retro, kp_rms_matched=True.
  - H5_KP_Matched_Linear2Br_Wide640_4Win: [640], sfa_resonant=False (Rust-fast SFA), kolen_pollack_retro, kp_rms_matched=True.

Stage 2 (`--mode full`):
  1. Official 3-seed SHD Test (H0 + top 2 val winners from H1..H5, 5 ep pretrain + 18 ep refine).
  2. Full Cached 35-Class SSC (75,466 train, 20,382 test, 2 seeds [11, 23], 3 ep HDP-LPL on 24k + 12 ep refine):
     R0_Raw_OnlinePAULAReadout, H0, and top 1 val winner from H1..H5.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp7a_deep_paula_shd_nmnist import _hard_gate_metrics, _train_and_eval_rung, summarize_dicts
from frontier_lab.exp8a_dendritic_paula_shd_ssc import _raw_4win_sep
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
SSC_CACHE = Path(__file__).resolve().parent / "cache" / "ssc_T50_C140_M1.00.npz"
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp12a_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp12a_frontier_paula_shd_ssc.json"


def _make_cfg_v12(rung: str, *, max_delay: int = 32) -> Tuple[List[int], PAULASpikingConfig, bool]:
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
        use_rust_kernel=True,
    )

    if rung == "R0_Raw_OnlinePAULAReadout":
        c = PAULASpikingConfig(**base_kw, n_ro_windows=4, retrograde_credit="aligned_retro")
        c.homeostatic_r = False
        c.ei_shunting = False
        c.heterogeneous_lambda = False
        c.heterogeneous_decay = False
        c.sfa_enabled = False
        c.recurrent_ei = False
        c.plastic_delays = False
        c.n_branches = 1
        c.dendritic_nonlin = "none"
        c.dendritic_decay_vec = None
        c.lpl_aux_weight = 0.0
        c.retro_rms_norm = False
        return [], c, False

    if rung == "H0_Round11_G3_Resonant_384_Aligned":
        return (
            [384],
            PAULASpikingConfig(**base_kw, n_ro_windows=4, retrograde_credit="aligned_retro", sfa_resonant=True, sfa_res_a=0.35),
            True,
        )

    if rung == "H1_KP_Matched_Resonant_384_4Win":
        return (
            [384],
            PAULASpikingConfig(
                **base_kw, n_ro_windows=4, retrograde_credit="kolen_pollack_retro", kp_rms_matched=True, sfa_resonant=True, sfa_res_a=0.35
            ),
            True,
        )

    if rung == "H2_KP_Matched_Resonant_Wide512_4Win":
        return (
            [512],
            PAULASpikingConfig(
                **base_kw,
                n_ro_windows=4,
                retrograde_credit="kolen_pollack_retro",
                kp_rms_matched=True,
                ro_scale_norm=True,
                sfa_resonant=True,
                sfa_res_a=0.35,
            ),
            True,
        )

    if rung == "H3_KP_Matched_Resonant_Wide640_4Win":
        return (
            [640],
            PAULASpikingConfig(
                **base_kw,
                n_ro_windows=4,
                retrograde_credit="kolen_pollack_retro",
                kp_rms_matched=True,
                ro_scale_norm=True,
                sfa_resonant=True,
                sfa_res_a=0.35,
            ),
            True,
        )

    if rung == "H4_KP_Matched_Resonant_Wide512_6Win":
        return (
            [512],
            PAULASpikingConfig(
                **base_kw,
                n_ro_windows=6,
                retrograde_credit="kolen_pollack_retro",
                kp_rms_matched=True,
                ro_scale_norm=True,
                sfa_resonant=True,
                sfa_res_a=0.35,
            ),
            True,
        )

    if rung == "H5_KP_Matched_Linear2Br_Wide640_4Win":
        return (
            [640],
            PAULASpikingConfig(
                **base_kw,
                n_ro_windows=4,
                retrograde_credit="kolen_pollack_retro",
                kp_rms_matched=True,
                ro_scale_norm=True,
                sfa_resonant=False,
            ),
            True,
        )

    raise ValueError(f"Unknown rung: {rung}")


def _train_eval_v12(
    rung: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    num_classes: int,
    max_delay: int,
    unsup_epochs: int,
    epochs: int,
    batch_size: int,
    seed: int,
    sep_raw: Optional[float],
    unsup_cap: int = 24000,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    hdims, cfg, learn_h = _make_cfg_v12(rung, max_delay=max_delay)
    if not hdims:
        return _train_and_eval_rung(
            rung,
            X_tr,
            y_tr,
            X_ev,
            y_ev,
            num_classes=num_classes,
            hidden_dims=hdims,
            cfg=cfg,
            learn_hidden=learn_h,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            sep_raw=sep_raw,
            hid_init_scale=4.2,
        )

    t0 = time.perf_counter()
    net = PAULASpikingNetwork(X_tr.shape[2], hdims, num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)
    rng = np.random.default_rng(seed)
    X_u = X_tr[rng.choice(len(X_tr), size=unsup_cap, replace=False)] if len(X_tr) > unsup_cap else X_tr
    if unsup_epochs > 0:
        net.pretrain_predictive_unsupervised(X_u, epochs=unsup_epochs, batch_size=max(64, batch_size), lr_scale=0.6, seed=seed)

    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    sp_last, m_last = 0.0, 0.0
    for ep in range(epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(len(X_t))
        ep_sp, ep_m = [], []
        for s0 in range(0, len(X_t), batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
            ep_m.append(st["hidden_m"])
        sp_last = float(np.mean(ep_sp))
        m_last = float(np.mean(ep_m))
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            print(f"    [{rung}] ep {ep + 1}/{epochs} sp={sp_last:.2f} M={m_last:.4f} lrs={lrs:.2f}", flush=True)

    sc = net.predict_scores(X_ev, batch_size=128)
    acc = float((sc.argmax(axis=1) == y_ev).mean() * 100.0)
    kp_ro_cos = float(
        F.cosine_similarity(
            net.readout_layer.u_i_info.reshape(-1),
            net.readout_layer.u_i_retro.reshape(-1),
            dim=0,
        ).item()
    )
    dt = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "acc": acc,
        "mean_spikes": sp_last,
        "acc_per_spike": acc / max(1e-6, sp_last),
        "hidden_m": m_last,
        "kp_ro_cos": kp_ro_cos,
        "time_s": round(dt, 1),
    }
    if sep_raw is not None:
        gate = _hard_gate_metrics(net, X_tr, y_tr, X_ev, y_ev, num_classes=num_classes, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed)
        rec.update(gate)
    print(
        f"  {rung:42s}: acc={acc:.2f}% (acc/sp={rec['acc_per_spike']:.2f}) | sp={sp_last:.2f} | "
        f"kp_cos={kp_ro_cos:.3f} | "
        + (f"sep_hid={rec['sep_hidden']:.2f}% (d_raw={rec['delta_vs_raw']:+.2f}%) | " if "sep_hidden" in rec else "")
        + f"t={dt:.1f}s",
        flush=True,
    )
    return net, rec


def run_val_ladder() -> Dict[str, Any]:
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_full, y_full, spk_full = d["X_train"], d["y_train"], d["spk_train"]
    val_mask = np.isin(spk_full, [0, 1])
    tr_mask = ~val_mask
    X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
    X_val, y_val = X_full[val_mask], y_full[val_mask]
    sep_raw = _raw_4win_sep(X_tr, y_tr, X_val, y_val, num_classes=20)

    rungs = [
        "H0_Round11_G3_Resonant_384_Aligned",
        "H1_KP_Matched_Resonant_384_4Win",
        "H2_KP_Matched_Resonant_Wide512_4Win",
        "H3_KP_Matched_Resonant_Wide640_4Win",
        "H4_KP_Matched_Resonant_Wide512_6Win",
        "H5_KP_Matched_Linear2Br_Wide640_4Win",
    ]
    print(f"=== [Exp 12A SHD Val Ladder] train={X_tr.shape}, val={X_val.shape}, Raw sep={sep_raw:.2f}% ===", flush=True)
    results: Dict[str, Any] = {}
    for rung in rungs:
        _, rec = _train_eval_v12(
            rung,
            X_tr,
            y_tr,
            X_val,
            y_val,
            num_classes=20,
            max_delay=32,
            unsup_epochs=5,
            epochs=16,
            batch_size=64,
            seed=11,
            sep_raw=sep_raw,
        )
        results[rung] = rec

    cands = sorted(rungs[1:], key=lambda r: results[r]["acc"], reverse=True)
    summary = {
        "sep_raw_val": sep_raw,
        "h0_val_acc": results["H0_Round11_G3_Resonant_384_Aligned"]["acc"],
        "best_val_rung": cands[0],
        "second_val_rung": cands[1],
        "best_val_acc": results[cands[0]]["acc"],
        "ladder": results,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(
        f"\n[Exp 12A Val Summary] H0={summary['h0_val_acc']:.2f}% | Top1={cands[0]} ({summary['best_val_acc']:.2f}%) | "
        f"Top2={cands[1]} ({results[cands[1]]['acc']:.2f}%)",
        flush=True,
    )
    return summary


def run_full_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_sum = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_sum = run_val_ladder()
    top1 = val_sum["best_val_rung"]
    top2 = val_sum["second_val_rung"]

    # 1. Official SHD Test (3 seeds)
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d_shd["X_train"], d_shd["y_train"]
    X_te, y_te = d_shd["X_test"], d_shd["y_test"]
    sep_raw_shd = _raw_4win_sep(X_tr, y_tr, X_te, y_te, num_classes=20)

    shd_rungs = ["H0_Round11_G3_Resonant_384_Aligned", top1, top2]
    shd_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in shd_rungs}
    print(f"\n=== [Exp 12A Official SHD Test] Seeds={SEEDS} | Rungs={shd_rungs} (Raw sep={sep_raw_shd:.2f}%) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- SHD Seed {s} ---", flush=True)
        for r in shd_rungs:
            _, rec = _train_eval_v12(
                r,
                X_tr,
                y_tr,
                X_te,
                y_te,
                num_classes=20,
                max_delay=32,
                unsup_epochs=5,
                epochs=18,
                batch_size=64,
                seed=s,
                sep_raw=sep_raw_shd,
            )
            shd_rows[r].append(rec)

    # 2. Full Cached SSC 35-Class (2 seeds [11, 23])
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
    ssc_rungs = ["R0_Raw_OnlinePAULAReadout", "H0_Round11_G3_Resonant_384_Aligned", top1]
    ssc_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in ssc_rungs}
    print(
        f"\n=== [Exp 12A Full Cached SSC 35-Class] Seeds={ssc_seeds} | train={X_ssc_tr.shape}, test={X_ssc_te.shape} (Raw sep={sep_raw_ssc:.2f}%) ===",
        flush=True,
    )
    for s in ssc_seeds:
        print(f"\n--- SSC Seed {s} ---", flush=True)
        for r in ssc_rungs:
            net_s, rec = _train_eval_v12(
                r,
                X_ssc_tr,
                y_ssc_tr,
                X_ssc_te,
                y_ssc_te,
                num_classes=35,
                max_delay=20,
                unsup_epochs=3,
                epochs=12,
                batch_size=128,
                seed=s,
                sep_raw=None,
                unsup_cap=24000,
            )
            if r != "R0_Raw_OnlinePAULAReadout":
                gate = _hard_gate_metrics(
                    net_s,
                    X_ssc_tr[idx_tr_hg],
                    y_ssc_tr[idx_tr_hg],
                    X_ssc_te[idx_te_hg],
                    y_ssc_te[idx_te_hg],
                    num_classes=35,
                    sep_raw=sep_raw_ssc,
                    mean_spikes=rec["mean_spikes"],
                    seed=s,
                )
                rec.update(gate)
                print(
                    f"    [SSC Hard Gate] sep_hid={rec['sep_hidden']:.2f}% vs raw={sep_raw_ssc:.2f}% / null={rec['sep_rand_proj']:.2f}% (pass={rec['passes_hard_gate']})",
                    flush=True,
                )
            ssc_rows[r].append(rec)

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
    print(f"\nSaved Exp 12A Results to {FULL_RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("val", "full"), default="val")
    args = p.parse_args()
    if args.mode == "val":
        run_val_ladder()
    else:
        run_full_benchmark()
