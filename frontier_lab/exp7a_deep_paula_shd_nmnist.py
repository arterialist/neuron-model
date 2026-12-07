"""Experiment 7A: Rust-Accelerated Deep & Predictive PAULA on SHD (20-class) & Real DVS N-MNIST (10-class).

100% authentic end-to-end spiking PAULA (0% backprop, 0% offline ZCA/Krotov, 0% ridge readout):
  - Tests heterogeneous dendritic decays, fast intrinsic excitability adaptation (SFA),
    centered-difference vs spike-age delay eligibility, deep multi-layer credit assignment
    (chain vs direct_retro vs kolen_pollack_retro + local E_dir predictive aux loss),
    input divisive shunting (10x / 0.1x gain invariance), and B=1 Rust online streaming.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frontier_lab.data_loaders import load_nmnist, load_shd
from frontier_lab.exp6c_alerm_intrinsic_substrate import compute_intrinsic_manifold_geometry
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp7a_shd_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp7a_deep_paula_shd_nmnist.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def _probe_linear_sep(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    F_ev: np.ndarray,
    y_ev: np.ndarray,
    num_classes: int,
    alpha: float = 2.0,
) -> float:
    """Strictly diagnostic external linear probe for Andrei's Hard Gate (NEVER used as readout)."""
    d = F_tr.shape[1]
    Y = np.zeros((len(y_tr), num_classes), dtype=np.float64)
    Y[np.arange(len(y_tr)), y_tr] = 1.0
    mu = F_tr.mean(axis=0, keepdims=True)
    sd = F_tr.std(axis=0, keepdims=True) + 1e-6
    Xtr = (F_tr.astype(np.float64) - mu) / sd
    Xev = (F_ev.astype(np.float64) - mu) / sd
    G = Xtr.T @ Xtr
    G[np.diag_indices(d)] += float(alpha)
    W = np.linalg.solve(G, Xtr.T @ Y)
    return float(((Xev @ W).argmax(axis=1) == y_ev).mean() * 100.0)


def _hard_gate_metrics(
    net: PAULASpikingNetwork,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    num_classes: int,
    sep_raw: float,
    mean_spikes: float,
    seed: int,
) -> Dict[str, Any]:
    F_tr_h, _ = net.extract_hidden_activity(X_tr, batch_size=64, n_windows=4)
    F_ev_h, sp_ev = net.extract_hidden_activity(X_ev, batch_size=64, n_windows=4)
    sep_hid = _probe_linear_sep(F_tr_h, y_tr, F_ev_h, y_ev, num_classes=num_classes, alpha=2.0)

    rng = np.random.default_rng(seed + 777)
    chunks_tr = np.array_split(X_tr.astype(np.float32), 4, axis=1)
    chunks_ev = np.array_split(X_ev.astype(np.float32), 4, axis=1)
    R_tr_raw = np.concatenate([c.mean(axis=1) for c in chunks_tr], axis=1)
    R_ev_raw = np.concatenate([c.mean(axis=1) for c in chunks_ev], axis=1)
    P_null = rng.normal(0.0, 1.0 / np.sqrt(R_tr_raw.shape[1]), size=(R_tr_raw.shape[1], F_tr_h.shape[1])).astype(np.float32)
    sep_null = _probe_linear_sep(
        np.maximum(0.0, R_tr_raw @ P_null),
        y_tr,
        np.maximum(0.0, R_ev_raw @ P_null),
        y_ev,
        num_classes=num_classes,
        alpha=2.0,
    )
    geom = compute_intrinsic_manifold_geometry(F_ev_h, y_ev, sp_ev if sp_ev > 0 else mean_spikes)
    return {
        "sep_raw": float(sep_raw),
        "sep_rand_proj": float(sep_null),
        "sep_hidden": float(sep_hid),
        "delta_vs_raw": float(sep_hid - sep_raw),
        "delta_vs_null": float(sep_hid - sep_null),
        "passes_hard_gate": bool(sep_hid > sep_raw and sep_hid > sep_null),
        "fisher_ratio": float(geom["fisher_ratio"]),
        "centroid_cos_margin": float(geom["centroid_cos_margin"]),
        "participation_ratio": float(geom["participation_ratio"]),
    }


def _train_and_eval_rung(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    num_classes: int,
    hidden_dims: Sequence[int],
    cfg: PAULASpikingConfig,
    learn_hidden: bool,
    epochs: int,
    batch_size: int,
    seed: int,
    sep_raw: Optional[float] = None,
    hid_init_scale: float = 4.0,
    device: Optional[torch.device] = None,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    t0 = time.perf_counter()
    net = PAULASpikingNetwork(
        in_dim=X_tr.shape[2],
        hidden_dims=hidden_dims,
        num_classes=num_classes,
        cfg=cfg,
        learn_hidden=learn_hidden,
        hidden_delay_mode="uniform",
        hid_init_scale=hid_init_scale,
        seed=seed,
        device=device,
    )
    rng = np.random.default_rng(seed)
    n = len(X_tr)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))

    sp_last = 0.0
    m_last = 0.0
    for ep in range(epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
        perm = rng.permutation(n)
        ep_sp, ep_m = [], []
        for s0 in range(0, n, batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
            ep_m.append(st["hidden_m"])
        sp_last = float(np.mean(ep_sp))
        m_last = float(np.mean(ep_m))
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs or batch_size == 1:
            print(f"    [{name}] ep {ep + 1}/{epochs} sp={sp_last:.2f} M={m_last:.4f} lrs={lrs:.2f}", flush=True)

    sc = net.predict_scores(X_ev, batch_size=64)
    acc = float((sc.argmax(axis=1) == y_ev).mean() * 100.0)
    dt = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "acc": acc,
        "mean_spikes": sp_last,
        "acc_per_spike": float(acc / max(1e-4, sp_last)),
        "hidden_m": m_last,
        "time_s": round(dt, 1),
    }
    if hidden_dims and sep_raw is not None:
        gate = _hard_gate_metrics(
            net, X_tr, y_tr, X_ev, y_ev, num_classes=num_classes, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed
        )
        rec.update(gate)
    print(
        f"  {name:38s}: acc={acc:.2f}% (acc/sp={rec['acc_per_spike']:.2f}) | sp={sp_last:.2f} | M_hid={m_last:.4f}"
        + (f" | sep_hid={rec['sep_hidden']:.2f}% (d_raw={rec['delta_vs_raw']:+.2f}%, fisher={rec['fisher_ratio']:.3f})" if "sep_hidden" in rec else "")
        + f" | t={dt:.1f}s",
        flush=True,
    )
    return net, rec


def _make_cfg(
    rung: str,
    *,
    delay_mode: str = "spike_age",
    max_delay: int = 32,
    input_shunt_norm: bool = False,
) -> Tuple[List[int], PAULASpikingConfig, bool]:
    base_kw = dict(
        delta_decay=0.95,
        gamma_e=0.85,
        lambda_param=10.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=20,
        f_target=0.10,
        k_homeo=1.6,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        n_ro_windows=4,
        ro_temp=1.0,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        rec_density=0.25,
        rec_radius=0.75,
        p_release=1.0,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        plastic_delays=True,
        input_shunt_norm=input_shunt_norm,
        use_rust_kernel=True,
    )

    if rung == "R0_Raw_OnlinePAULAReadout":
        c = PAULASpikingConfig(**base_kw)
        c.homeostatic_r = False
        c.ei_shunting = False
        c.heterogeneous_lambda = False
        c.recurrent_ei = False
        c.plastic_delays = False
        c.p_release = 1.0
        return [], c, False

    if rung == "R1_VanillaPAULA_FrozenHidden":
        c = PAULASpikingConfig(
            delta_decay=0.95,
            lambda_param=10.0,
            r_base=0.35,
            b_base=0.80,
            c=4,
            max_delay=15,
            n_ro_windows=1,
            eligibility_traces=False,
            plasticity_mode="reward_hebb",
            nm_plasticity_kappa=1.0,
            eta_ro=0.025,
            rh_decay=0.02,
            use_rust_kernel=True,
        )
        return [384], c, False

    if rung == "B0_Round6_Winner":
        c = PAULASpikingConfig(**base_kw, retrograde_credit="aligned_retro")
        return [384], c, True

    r7_kw = dict(base_kw)
    r7_kw["max_delay"] = max_delay
    r7_kw["heterogeneous_decay"] = True
    r7_kw["decay_min"] = 0.80
    r7_kw["decay_max"] = 0.97
    r7_kw["sfa_enabled"] = True
    r7_kw["sfa_inc"] = 0.20
    r7_kw["sfa_decay"] = 0.90
    r7_kw["delay_elig_mode"] = delay_mode

    if rung in ("B1_CenteredDiff_HeteroSFA_D32", "B1b_SpikeAge_HeteroSFA_D32"):
        dm = "centered_diff" if rung.startswith("B1_") else "spike_age"
        r7_kw["delay_elig_mode"] = dm
        c = PAULASpikingConfig(**r7_kw, retrograde_credit="aligned_retro")
        return [384], c, True

    if rung == "B2_Single_Plus_LocalPredAux":
        c = PAULASpikingConfig(**r7_kw, retrograde_credit="aligned_retro", local_pred_aux_weight=0.15, eta_pred_aux=0.015)
        return [384], c, True

    if rung == "B3_Deep2Hidden_ChainRetro":
        r7_kw["r_base"] = 0.25
        r7_kw["b_base"] = 0.65
        c = PAULASpikingConfig(**r7_kw, retrograde_credit="aligned_retro")
        return [384, 256], c, True

    if rung == "B4_Deep2Hidden_DirectApical_RMSPred":
        r7_kw["r_base"] = 0.25
        r7_kw["b_base"] = 0.65
        c = PAULASpikingConfig(**r7_kw, retrograde_credit="direct_retro", local_pred_aux_weight=0.15, eta_pred_aux=0.015)
        return [384, 256], c, True

    if rung == "B5_Deep2Hidden_MultiScale_Cortical":
        r7_kw["r_base"] = 0.25
        r7_kw["b_base"] = 0.65
        c = PAULASpikingConfig(
            **r7_kw,
            retrograde_credit="aligned_retro",
            multiscale_readout=True,
            local_pred_aux_weight=0.15,
            eta_pred_aux=0.015,
        )
        return [384, 256], c, True

    if rung == "B6_Deep2Hidden_MultiScale_KP":
        r7_kw["r_base"] = 0.25
        r7_kw["b_base"] = 0.65
        c = PAULASpikingConfig(
            **r7_kw,
            retrograde_credit="kolen_pollack_retro",
            multiscale_readout=True,
            eta_kp=0.02,
            wd_kp=0.05,
            local_pred_aux_weight=0.15,
            eta_pred_aux=0.015,
        )
        return [384, 256], c, True

    if rung == "B7_HeteroMildSFA_D32_H384":
        msfa_kw = dict(r7_kw)
        msfa_kw["delay_elig_mode"] = "spike_age"
        msfa_kw["decay_min"] = 0.82
        msfa_kw["decay_max"] = 0.97
        msfa_kw["sfa_inc"] = 0.08
        msfa_kw["sfa_decay"] = 0.88
        msfa_kw["n_ro_windows"] = 4
        msfa_kw["p_release"] = 1.0
        msfa_kw["wd_ro"] = 0.02
        msfa_kw["eta_ro"] = 0.025
        c = PAULASpikingConfig(**msfa_kw, retrograde_credit="aligned_retro", local_pred_aux_weight=0.0)
        return [384], c, True

    if rung == "B8_Wide512_HeteroMildSFA_D32":
        msfa_kw = dict(r7_kw)
        msfa_kw["delay_elig_mode"] = "spike_age"
        msfa_kw["decay_min"] = 0.82
        msfa_kw["decay_max"] = 0.97
        msfa_kw["sfa_inc"] = 0.08
        msfa_kw["sfa_decay"] = 0.88
        msfa_kw["n_ro_windows"] = 4
        msfa_kw["p_release"] = 1.0
        msfa_kw["wd_ro"] = 0.02
        msfa_kw["eta_ro"] = 0.025
        c = PAULASpikingConfig(**msfa_kw, retrograde_credit="aligned_retro", local_pred_aux_weight=0.0)
        return [512], c, True

    if rung == "B9_Deep2Hidden_MultiScale_L2Driven":
        msfa_kw = dict(r7_kw)
        msfa_kw["delay_elig_mode"] = "spike_age"
        msfa_kw["decay_min"] = 0.82
        msfa_kw["decay_max"] = 0.97
        msfa_kw["sfa_inc"] = 0.08
        msfa_kw["sfa_decay"] = 0.88
        msfa_kw["n_ro_windows"] = 4
        msfa_kw["p_release"] = 1.0
        msfa_kw["wd_ro"] = 0.02
        msfa_kw["eta_ro"] = 0.025
        msfa_kw["r_base"] = 0.28
        msfa_kw["b_base"] = 0.68
        c = PAULASpikingConfig(
            **msfa_kw,
            retrograde_credit="aligned_retro",
            multiscale_readout=True,
            deep_init_mult=2.2,
            local_pred_aux_weight=0.0,
        )
        return [384, 256], c, True

    raise ValueError(f"Unknown rung: {rung}")


def run_val_ladder() -> Dict[str, Any]:
    print("=== [Exp 7A SHD Val Ladder] Speakers {0,1} Held-Out Val (Seed=11, Zero Test Leakage) ===", flush=True)
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train_sub"], d["y_train_sub"]
    X_va, y_va = d["X_val"], d["y_val"]
    R_tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1)
    R_va_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_va.astype(np.float32), 4, axis=1)], axis=1)
    sep_raw = _probe_linear_sep(R_tr_raw, y_tr, R_va_raw, y_va, num_classes=20, alpha=2.0)
    print(f"  Raw cochlea linear separability baseline on Val: {sep_raw:.2f}%", flush=True)

    ladder: Dict[str, Any] = {}
    for rung in ("B0_Round6_Winner", "B1_CenteredDiff_HeteroSFA_D32", "B1b_SpikeAge_HeteroSFA_D32"):
        hdims, cfg, lr_h = _make_cfg(rung)
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_va, y_va,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        ladder[rung] = rec

    best_dmode = (
        "centered_diff"
        if ladder["B1_CenteredDiff_HeteroSFA_D32"]["acc"] >= ladder["B1b_SpikeAge_HeteroSFA_D32"]["acc"]
        else "spike_age"
    )
    print(f"  -> Selected delay_elig_mode on Val: {best_dmode}", flush=True)

    for rung in (
        "B2_Single_Plus_LocalPredAux",
        "B3_Deep2Hidden_ChainRetro",
        "B4_Deep2Hidden_DirectApical_RMSPred",
        "B5_Deep2Hidden_MultiScale_Cortical",
        "B6_Deep2Hidden_MultiScale_KP",
    ):
        hdims, cfg, lr_h = _make_cfg(rung, delay_mode=best_dmode)
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_va, y_va,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        ladder[rung] = rec

    deep_cands = [
        "B4_Deep2Hidden_DirectApical_RMSPred",
        "B5_Deep2Hidden_MultiScale_Cortical",
        "B6_Deep2Hidden_MultiScale_KP",
    ]
    best_deep = max(deep_cands, key=lambda k: ladder[k]["acc"])
    all_cands = [k for k in ladder if k != "B0_Round6_Winner"]
    overall_winner = max(all_cands, key=lambda k: ladder[k]["acc"])

    summary = {
        "sep_raw_val": float(sep_raw),
        "best_delay_mode": best_dmode,
        "best_deep_rung": best_deep,
        "best_deep_val_acc": float(ladder[best_deep]["acc"]),
        "deep_chain_val_acc": float(ladder["B3_Deep2Hidden_ChainRetro"]["acc"]),
        "b0_val_acc": float(ladder["B0_Round6_Winner"]["acc"]),
        "overall_winner_rung": overall_winner,
        "overall_winner_val_acc": float(ladder[overall_winner]["acc"]),
        "ladder": ladder,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(
        f"\nSaved Exp 7A Val Ladder -> B0={summary['b0_val_acc']:.2f}%, "
        f"B3_Chain={summary['deep_chain_val_acc']:.2f}%, {best_deep}={summary['best_deep_val_acc']:.2f}%, "
        f"Overall={overall_winner} ({summary['overall_winner_val_acc']:.2f}%)",
        flush=True,
    )
    return summary


def run_val_refine() -> Dict[str, Any]:
    """Run only the 3 targeted Val refinement rungs (B7, B8, B9) on top of existing Val JSON."""
    if not VAL_RESULTS_PATH.exists():
        return run_val_ladder()
    summary = json.loads(VAL_RESULTS_PATH.read_text())
    ladder = summary["ladder"]
    for stale_k in list(ladder.keys()):
        if stale_k.endswith("_W8"):
            ladder.pop(stale_k, None)
    sep_raw = float(summary["sep_raw_val"])
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train_sub"], d["y_train_sub"]
    X_va, y_va = d["X_val"], d["y_val"]

    print(f"=== [Exp 7A SHD Val Refinement] B7, B8, B9 on Held-Out Val (Raw sep={sep_raw:.2f}%) ===", flush=True)
    for rung in (
        "B7_HeteroMildSFA_D32_H384",
        "B8_Wide512_HeteroMildSFA_D32",
        "B9_Deep2Hidden_MultiScale_L2Driven",
    ):
        hdims, cfg, lr_h = _make_cfg(rung, delay_mode="spike_age")
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_va, y_va,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        ladder[rung] = rec

    deep_cands = [
        k for k in (
            "B4_Deep2Hidden_DirectApical_RMSPred",
            "B5_Deep2Hidden_MultiScale_Cortical",
            "B6_Deep2Hidden_MultiScale_KP",
            "B9_Deep2Hidden_MultiScale_L2Driven",
        ) if k in ladder
    ]
    best_deep = max(deep_cands, key=lambda k: ladder[k]["acc"])
    all_cands = [k for k in ladder if k != "B0_Round6_Winner"]
    overall_winner = max(all_cands, key=lambda k: ladder[k]["acc"])

    summary["best_deep_rung"] = best_deep
    summary["best_deep_val_acc"] = float(ladder[best_deep]["acc"])
    summary["overall_winner_rung"] = overall_winner
    summary["overall_winner_val_acc"] = float(ladder[overall_winner]["acc"])
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(
        f"\nUpdated Exp 7A Val Ladder -> BestDeep={best_deep} ({summary['best_deep_val_acc']:.2f}%), "
        f"Overall={overall_winner} ({summary['overall_winner_val_acc']:.2f}%)",
        flush=True,
    )
    return summary


def _eval_perturbations(net: PAULASpikingNetwork, X_te: np.ndarray, y_te: np.ndarray, unseen_mask: Optional[np.ndarray]) -> Dict[str, float]:
    res: Dict[str, float] = {}
    if unseen_mask is not None and np.any(unseen_mask):
        res["unseen_spk"] = float((net.predict_scores(X_te[unseen_mask], batch_size=64).argmax(axis=1) == y_te[unseen_mask]).mean() * 100.0)
    res["gain_10x"] = float((net.predict_scores(X_te * 10.0, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    res["gain_01x"] = float((net.predict_scores(X_te * 0.1, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    res["time_reversed"] = float((net.predict_scores(X_te[:, ::-1, :].copy(), batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    return res


def run_full_suite() -> Dict[str, Any]:
    t_all = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_summary = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_summary = run_val_ladder()

    best_dmode = str(val_summary["best_delay_mode"])
    best_deep = str(val_summary["best_deep_rung"])
    overall_winner = str(val_summary["overall_winner_rung"])

    # 1. Official 20-Class SHD Test (3 Seeds)
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d_shd["X_train"], d_shd["y_train"]
    X_te, y_te = d_shd["X_test"], d_shd["y_test"]
    unseen_mask = ~np.isin(d_shd["spk_test"], np.unique(d_shd["spk_train"]))
    sep_raw_shd = _probe_linear_sep(
        np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1),
        y_tr,
        np.concatenate([c.mean(axis=1) for c in np.array_split(X_te.astype(np.float32), 4, axis=1)], axis=1),
        y_te,
        num_classes=20,
        alpha=2.0,
    )

    single_cands = [
        k for k in (
            "B1_CenteredDiff_HeteroSFA_D32",
            "B1b_SpikeAge_HeteroSFA_D32",
            "B2_Single_Plus_LocalPredAux",
            "B7_HeteroMildSFA_D32_H384",
            "B8_Wide512_HeteroMildSFA_D32",
        ) if k in val_summary["ladder"]
    ]
    best_single = max(single_cands, key=lambda k: val_summary["ladder"][k]["acc"])

    shd_rungs = list(dict.fromkeys([
        "B0_Round6_Winner",
        best_single,
        "B3_Deep2Hidden_ChainRetro",
        best_deep,
        overall_winner,
    ]))

    print(f"\n=== [Exp 7A Full SHD Test] 3 Seeds {SEEDS} | Rungs={shd_rungs} (Raw sep={sep_raw_shd:.2f}%) ===", flush=True)
    shd_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in shd_rungs}
    shd_shunt_rows: List[Dict[str, float]] = []
    shd_b1_rec: Dict[str, float] = {}

    for s in SEEDS:
        print(f"\n--- SHD Seed {s} ---", flush=True)
        for r in shd_rungs:
            hdims, cfg, lr_h = _make_cfg(r, delay_mode=best_dmode)
            net, rec = _train_and_eval_rung(
                r, X_tr, y_tr, X_te, y_te,
                num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=s, sep_raw=sep_raw_shd,
            )
            row = {k: float(rec[k]) for k in ("acc", "mean_spikes", "acc_per_spike", "hidden_m", "time_s", "sep_hidden", "delta_vs_raw", "delta_vs_null", "fisher_ratio")}
            if r == overall_winner:
                row.update(_eval_perturbations(net, X_te, y_te, unseen_mask))
            shd_rows[r].append(row)

        # Overall winner + input_shunt_norm=True (exact 10x / 0.1x invariance)
        hdims_s, cfg_s, lr_hs = _make_cfg(overall_winner, delay_mode=best_dmode, input_shunt_norm=True)
        net_s, rec_s = _train_and_eval_rung(
            f"{overall_winner}_InputShunt", X_tr, y_tr, X_te, y_te,
            num_classes=20, hidden_dims=hdims_s, cfg=cfg_s, learn_hidden=lr_hs, epochs=18, batch_size=32, seed=s, sep_raw=sep_raw_shd,
        )
        s_row = {k: float(rec_s[k]) for k in ("acc", "mean_spikes", "acc_per_spike", "hidden_m", "time_s", "sep_hidden", "delta_vs_raw", "delta_vs_null", "fisher_ratio")}
        s_row.update(_eval_perturbations(net_s, X_te, y_te, unseen_mask))
        shd_shunt_rows.append(s_row)

        if s == SEEDS[0]:
            hdims_b1, cfg_b1, lr_b1 = _make_cfg(overall_winner, delay_mode=best_dmode, input_shunt_norm=True)
            cfg_b1.eta_post *= 0.25
            cfg_b1.eta_ro *= 0.25
            cfg_b1.eta_delay *= 0.25
            _, rec_b1 = _train_and_eval_rung(
                f"{overall_winner}_B1_RustStream", X_tr, y_tr, X_te, y_te,
                num_classes=20, hidden_dims=hdims_b1, cfg=cfg_b1, learn_hidden=lr_b1, epochs=10, batch_size=1, seed=s, sep_raw=sep_raw_shd,
            )
            shd_b1_rec = {k: float(rec_b1[k]) for k in ("acc", "mean_spikes", "acc_per_spike", "time_s", "sep_hidden", "delta_vs_raw", "fisher_ratio")}

    # 2. Real Prophesee DVS N-MNIST Test (10 classes, 3 Seeds)
    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    Xn_tr, yn_tr = d_nm["X_train"], d_nm["y_train"]
    Xn_te, yn_te = d_nm["X_test"], d_nm["y_test"]
    sep_raw_nm = _probe_linear_sep(
        np.concatenate([c.mean(axis=1) for c in np.array_split(Xn_tr.astype(np.float32), 4, axis=1)], axis=1),
        yn_tr,
        np.concatenate([c.mean(axis=1) for c in np.array_split(Xn_te.astype(np.float32), 4, axis=1)], axis=1),
        yn_te,
        num_classes=10,
        alpha=2.0,
    )
    print(f"\n=== [Exp 7A Real DVS N-MNIST] 3 Seeds {SEEDS} (train={Xn_tr.shape}, test={Xn_te.shape}, Raw sep={sep_raw_nm:.2f}%) ===", flush=True)
    nm_rungs = list(dict.fromkeys([
        "R0_Raw_OnlinePAULAReadout",
        "R1_VanillaPAULA_FrozenHidden",
        best_single,
        best_deep,
    ]))
    nm_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in nm_rungs}
    nm_shunt_rows: List[Dict[str, float]] = []

    for s in SEEDS:
        print(f"\n--- N-MNIST Seed {s} ---", flush=True)
        for r in nm_rungs:
            hdims, cfg, lr_h = _make_cfg(r, delay_mode=best_dmode, max_delay=12)
            net, rec = _train_and_eval_rung(
                r, Xn_tr, yn_tr, Xn_te, yn_te,
                num_classes=10, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=16, batch_size=32, seed=s, sep_raw=sep_raw_nm,
            )
            row = {k: float(rec[k]) for k in ("acc", "mean_spikes", "acc_per_spike", "hidden_m", "time_s")}
            if "sep_hidden" in rec:
                for gk in ("sep_hidden", "delta_vs_raw", "delta_vs_null", "fisher_ratio"):
                    row[gk] = float(rec[gk])
            if r == best_deep:
                row.update(_eval_perturbations(net, Xn_te, yn_te, None))
            nm_rows[r].append(row)

        hdims_ns, cfg_ns, lr_hns = _make_cfg(best_deep, delay_mode=best_dmode, max_delay=12, input_shunt_norm=True)
        net_ns, rec_ns = _train_and_eval_rung(
            f"{best_deep}_InputShunt", Xn_tr, yn_tr, Xn_te, yn_te,
            num_classes=10, hidden_dims=hdims_ns, cfg=cfg_ns, learn_hidden=lr_hns, epochs=16, batch_size=32, seed=s, sep_raw=sep_raw_nm,
        )
        ns_row = {k: float(rec_ns[k]) for k in ("acc", "mean_spikes", "acc_per_spike", "hidden_m", "time_s", "sep_hidden", "delta_vs_raw", "delta_vs_null", "fisher_ratio")}
        ns_row.update(_eval_perturbations(net_ns, Xn_te, yn_te, None))
        nm_shunt_rows.append(ns_row)

    summary = {
        "seeds": SEEDS,
        "locked_val": val_summary,
        "shd_test": {
            "sep_raw": float(sep_raw_shd),
            "rungs": {r: summarize_dicts(rows) for r, rows in shd_rows.items()},
            "winner_input_shunt": summarize_dicts(shd_shunt_rows),
            "winner_b1_streaming_seed11": shd_b1_rec,
        },
        "nmnist_test": {
            "sep_raw": float(sep_raw_nm),
            "rungs": {r: summarize_dicts(rows) for r, rows in nm_rows.items()},
            "winner_input_shunt": summarize_dicts(nm_shunt_rows),
        },
        "total_time_s": round(time.perf_counter() - t_all, 1),
    }
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Exp 7A Full Results to {FULL_RESULTS_PATH} in {summary['total_time_s']}s", flush=True)
    return summary


def run_val_refine() -> Dict[str, Any]:
    """Run only the 3 targeted Val refinement rungs (B7, B8, B9) on top of existing Val JSON."""
    if not VAL_RESULTS_PATH.exists():
        return run_val_ladder()
    summary = json.loads(VAL_RESULTS_PATH.read_text())
    ladder = summary["ladder"]
    for stale_k in list(ladder.keys()):
        if stale_k.endswith("_W8"):
            ladder.pop(stale_k, None)
    sep_raw = float(summary["sep_raw_val"])
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train_sub"], d["y_train_sub"]
    X_va, y_va = d["X_val"], d["y_val"]

    print(f"=== [Exp 7A SHD Val Refinement] B7, B8, B9 on Held-Out Val (Raw sep={sep_raw:.2f}%) ===", flush=True)
    for rung in (
        "B7_HeteroMildSFA_D32_H384",
        "B8_Wide512_HeteroMildSFA_D32",
        "B9_Deep2Hidden_MultiScale_L2Driven",
    ):
        hdims, cfg, lr_h = _make_cfg(rung, delay_mode="spike_age")
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_va, y_va,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        ladder[rung] = rec

    deep_cands = [
        k for k in (
            "B4_Deep2Hidden_DirectApical_RMSPred",
            "B5_Deep2Hidden_MultiScale_Cortical",
            "B6_Deep2Hidden_MultiScale_KP",
            "B9_Deep2Hidden_MultiScale_L2Driven",
        ) if k in ladder
    ]
    best_deep = max(deep_cands, key=lambda k: ladder[k]["acc"])
    all_cands = [k for k in ladder if k != "B0_Round6_Winner"]
    overall_winner = max(all_cands, key=lambda k: ladder[k]["acc"])

    summary["best_deep_rung"] = best_deep
    summary["best_deep_val_acc"] = float(ladder[best_deep]["acc"])
    summary["overall_winner_rung"] = overall_winner
    summary["overall_winner_val_acc"] = float(ladder[overall_winner]["acc"])
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(
        f"\nUpdated Exp 7A Val Ladder -> BestDeep={best_deep} ({summary['best_deep_val_acc']:.2f}%), "
        f"Overall={overall_winner} ({summary['overall_winner_val_acc']:.2f}%)",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "val_refine", "full"], default="val")
    args = ap.parse_args()
    if args.mode == "val":
        run_val_ladder()
    elif args.mode == "val_refine":
        run_val_refine()
    else:
        run_full_suite()
