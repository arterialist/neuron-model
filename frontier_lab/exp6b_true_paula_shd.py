"""Experiment 6B: True-PAULA Causal Ablation Ladder on Official 20-Class SHD.

100% authentic end-to-end spiking PAULA (0% backprop, 0% offline ZCA/Krotov, 0% ridge readout):
  - All classification & training uses spiking PAULASpikingNetwork + local three-factor
    neuromodulation, retrograde signaling (aligned_retro / symmetric_retro), and plastic delays.
  - External linear probe (Ridge) is used ONLY as an evaluation instrument for Andrei's Hard
    Gate (`sep(PAULA hidden) > sep(raw input)` and `> sep(matched random projection null)`).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.exp6c_alerm_intrinsic_substrate import compute_intrinsic_manifold_geometry
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
N_CLASSES = 20
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp6b_shd_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp6b_true_paula_shd.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def compute_forgetting(R: np.ndarray) -> float:
    nt = R.shape[0]
    if nt <= 1:
        return 0.0
    return float(np.mean([np.max(R[j:nt, j]) - R[nt - 1, j] for j in range(nt - 1)]))


def _probe_linear_sep(F_tr: np.ndarray, y_tr: np.ndarray, F_ev: np.ndarray, y_ev: np.ndarray, alpha: float = 1.0) -> float:
    """Strictly diagnostic external linear probe for Andrei's Hard Gate (NEVER used as readout)."""
    d = F_tr.shape[1]
    Y = np.zeros((len(y_tr), N_CLASSES), dtype=np.float64)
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
    sep_raw: float,
    mean_spikes: float,
    seed: int,
) -> Dict[str, Any]:
    """Verify Andrei's Hard Gate + label-free intrinsic spike-manifold Fisher ratio."""
    F_tr_h, _ = net.extract_hidden_activity(X_tr, batch_size=64, n_windows=4)
    F_ev_h, sp_ev = net.extract_hidden_activity(X_ev, batch_size=64, n_windows=4)
    sep_hid = _probe_linear_sep(F_tr_h, y_tr, F_ev_h, y_ev, alpha=2.0)

    # Matched-dimension random-projection null over the raw temporal windows
    rng = np.random.default_rng(seed + 777)
    chunks_tr = np.array_split(X_tr.astype(np.float32), 4, axis=1)
    chunks_ev = np.array_split(X_ev.astype(np.float32), 4, axis=1)
    R_tr_raw = np.concatenate([c.mean(axis=1) for c in chunks_tr], axis=1)
    R_ev_raw = np.concatenate([c.mean(axis=1) for c in chunks_ev], axis=1)
    P_null = rng.normal(0.0, 1.0 / np.sqrt(R_tr_raw.shape[1]), size=(R_tr_raw.shape[1], F_tr_h.shape[1])).astype(np.float32)
    sep_null = _probe_linear_sep(np.maximum(0.0, R_tr_raw @ P_null), y_tr, np.maximum(0.0, R_ev_raw @ P_null), y_ev, alpha=2.0)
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
    hidden_dims: Sequence[int],
    cfg: PAULASpikingConfig,
    learn_hidden: bool,
    epochs: int,
    batch_size: int,
    seed: int,
    sep_raw: Optional[float] = None,
    device: Optional[torch.device] = None,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    t0 = time.perf_counter()
    in_dim = X_tr.shape[2]
    net = PAULASpikingNetwork(
        in_dim=in_dim,
        hidden_dims=hidden_dims,
        num_classes=N_CLASSES,
        cfg=cfg,
        learn_hidden=learn_hidden,
        hidden_delay_mode="uniform",
        hid_init_scale=4.0,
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
        # Biological critical-period plasticity taper (stabilizes late-epoch learning)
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
        if (ep + 1) % 5 == 0 or (ep + 1) == epochs:
            print(f"    [{name}] ep {ep + 1}/{epochs} sp={sp_last:.2f} M={m_last:.3f} lrs={lrs:.2f}", flush=True)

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
        gate = _hard_gate_metrics(net, X_tr, y_tr, X_ev, y_ev, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed)
        rec.update(gate)
    print(
        f"  {name:30s}: acc={acc:.2f}% (acc/sp={rec['acc_per_spike']:.2f}) | sp={sp_last:.2f} | M_hid={m_last:.3f}"
        + (f" | sep_hid={rec['sep_hidden']:.2f}% (d_raw={rec['delta_vs_raw']:+.2f}%, fisher={rec['fisher_ratio']:.3f})" if "sep_hidden" in rec else "")
        + f" | t={dt:.1f}s",
        flush=True,
    )
    return net, rec


def _make_cfg_for_rung(
    rung: str,
    *,
    H_dim: int = 384,
    lambda_param: float = 10.0,
    max_delay: int = 20,
    g_shunt: float = 1.6,
    eta_post: float = 0.015,
    eta_delay: float = 0.05,
    eta_rec: float = 0.01,
    eta_ro: float = 0.025,
    input_shunt_norm: bool = False,
    metaplastic_consolidation: bool = False,
) -> Tuple[List[int], PAULASpikingConfig, bool]:
    base_kw = dict(
        delta_decay=0.95,
        gamma_e=0.85,
        lambda_param=lambda_param,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=max_delay,
        f_target=0.10,
        k_homeo=1.6,
        g_shunt=g_shunt,
        beta_inh=0.55,
        w_lat_inh=0.15,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eta_post=eta_post,
        eta_delay=eta_delay,
        eta_rec=eta_rec,
        eta_ro=eta_ro,
        wd_ro=0.005,
        rh_decay=0.005,
        ro_temp=1.0,
        rms_eps=1e-3,
        input_shunt_norm=input_shunt_norm,
        input_shunt_eps=0.02,
        metaplastic_consolidation=metaplastic_consolidation,
        alpha_consol=0.5,
        beta_consol=4.0,
    )
    evolved_kw = dict(
        n_ro_windows=4,
        local_rms_norm=True,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        p_release=0.85,
    )
    if rung == "R0_Raw_OnlinePAULAReadout":
        return [], PAULASpikingConfig(**base_kw, n_ro_windows=4, local_rms_norm=True, p_release=0.85, eligibility_traces=True, retrograde_credit="none"), False
    if rung == "R1_VanillaPAULA_FrozenHidden":
        c = PAULASpikingConfig(**base_kw, homeostatic_r=False, ei_shunting=False, eligibility_traces=False, retrograde_credit="none", plastic_delays=False)
        c.eta_ro = 0.03
        return [H_dim], c, False
    if rung == "R2_Plus_Homeo_EIShunting_Recurrent":
        c = PAULASpikingConfig(**base_kw, homeostatic_r=True, ei_shunting=True, heterogeneous_lambda=True, recurrent_ei=True, eligibility_traces=False, retrograde_credit="none", plastic_delays=False)
        c.eta_ro = 0.03
        return [H_dim], c, False
    if rung == "R3_Plus_Eligibility_MultiDelayRO":
        return [H_dim], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="none", plastic_delays=False), False
    if rung == "R4a_Plus_Retrograde_Aligned":
        return [H_dim], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="aligned_retro", plastic_delays=False), True
    if rung == "R4b_Plus_Retrograde_Symmetric":
        return [H_dim], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="symmetric_retro", plastic_delays=False), True
    if rung == "R5_Plus_PlasticDelays":
        return [H_dim], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="aligned_retro", plastic_delays=True), True
    if rung == "R5_Plus_PlasticDelays_Sym":
        return [H_dim], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="symmetric_retro", plastic_delays=True), True
    if rung == "R5_Deep2Hidden":
        return [H_dim, max(128, H_dim // 2)], PAULASpikingConfig(**base_kw, **evolved_kw, homeostatic_r=True, ei_shunting=True, eligibility_traces=True, retrograde_credit="aligned_retro", plastic_delays=True), True
    raise ValueError(rung)


def run_val_ladder() -> Dict[str, Any]:
    print("=== [Exp 6B Validation Ladder] Official 20-Class SHD Val (Speakers {0, 1}, Seed=11, Zero Test Leakage) ===")
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train_sub"], d["y_train_sub"]
    X_va, y_va = d["X_val"], d["y_val"]
    print(f"  SHD splits: train_sub={X_tr.shape}, val={X_va.shape}, test={d['X_test'].shape}")

    # Raw input linear separability reference for Andrei's Hard Gate
    R_tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1)
    R_va_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_va.astype(np.float32), 4, axis=1)], axis=1)
    sep_raw = _probe_linear_sep(R_tr_raw, y_tr, R_va_raw, y_va, alpha=2.0)
    print(f"  Raw cochlea linear separability baseline on Val: {sep_raw:.2f}%")

    # Step 1: Light Val hyperparameter sweep on Evolved PAULA (0 test inspection)
    hp_cands = [
        dict(H_dim=384, lambda_param=10.0, max_delay=20, g_shunt=1.6, eta_post=0.015, eta_delay=0.05, eta_rec=0.010, eta_ro=0.025),
        dict(H_dim=384, lambda_param=10.0, max_delay=20, g_shunt=1.6, eta_post=0.010, eta_delay=0.04, eta_rec=0.008, eta_ro=0.015),
        dict(H_dim=384, lambda_param=10.0, max_delay=24, g_shunt=1.4, eta_post=0.012, eta_delay=0.06, eta_rec=0.010, eta_ro=0.015),
        dict(H_dim=512, lambda_param=12.0, max_delay=20, g_shunt=1.6, eta_post=0.010, eta_delay=0.04, eta_rec=0.008, eta_ro=0.015),
    ]
    print("\n--- Step 1: Evolved PAULA Architecture & Parameter Sweep on Val ---")
    hp_runs = []
    best_hp = hp_cands[0]
    best_hp_acc = -1.0
    for idx, hp in enumerate(hp_cands):
        hdims, cfg, lr_h = _make_cfg_for_rung("R5_Plus_PlasticDelays", **hp)
        _, rec = _train_and_eval_rung(
            f"HP_{idx}_H{hp['H_dim']}_D{hp['max_delay']}_lr{hp['eta_ro']}",
            X_tr, y_tr, X_va, y_va,
            hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=16, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        hp_runs.append({"hp": hp, "rec": rec})
        if rec["acc"] > best_hp_acc:
            best_hp_acc = rec["acc"]
            best_hp = hp

    # Step 2: Run Complete Causal Ablation Ladder with locked Val hyperparameters
    print(f"\n--- Step 2: Causal Ablation Ladder on Val (locked HP={best_hp}) ---")
    rungs = [
        "R0_Raw_OnlinePAULAReadout",
        "R1_VanillaPAULA_FrozenHidden",
        "R2_Plus_Homeo_EIShunting_Recurrent",
        "R3_Plus_Eligibility_MultiDelayRO",
        "R4a_Plus_Retrograde_Aligned",
        "R4b_Plus_Retrograde_Symmetric",
        "R5_Plus_PlasticDelays",
        "R5_Plus_PlasticDelays_Sym",
        "R5_Deep2Hidden",
    ]
    ladder_res: Dict[str, Any] = {}
    for rung in rungs:
        hdims, cfg, lr_h = _make_cfg_for_rung(rung, **best_hp)
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_va, y_va,
            hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
        )
        ladder_res[rung] = rec

    # Check input_shunt_norm on Val winner (for exact 10x / 0.1x gain invariance)
    win_candidates = ["R5_Plus_PlasticDelays", "R5_Plus_PlasticDelays_Sym", "R5_Deep2Hidden"]
    win_rung = max(win_candidates, key=lambda k: ladder_res[k]["acc"])
    hdims_w, cfg_shunt, lr_hw = _make_cfg_for_rung(win_rung, input_shunt_norm=True, **best_hp)
    _, shunt_rec = _train_and_eval_rung(
        f"{win_rung}_InputShunt", X_tr, y_tr, X_va, y_va,
        hidden_dims=hdims_w, cfg=cfg_shunt, learn_hidden=lr_hw, epochs=18, batch_size=32, seed=11, sep_raw=sep_raw,
    )
    ladder_res[f"{win_rung}_InputShunt"] = shunt_rec

    summary = {
        "sep_raw_val": float(sep_raw),
        "best_hp": best_hp,
        "winner_rung": win_rung,
        "winner_val_acc": float(ladder_res[win_rung]["acc"]),
        "winner_shunt_val_acc": float(shunt_rec["acc"]),
        "vanilla_val_acc": float(ladder_res["R1_VanillaPAULA_FrozenHidden"]["acc"]),
        "hp_sweep": hp_runs,
        "ladder": ladder_res,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Exp 6B Val Ladder to {VAL_RESULTS_PATH}")
    print(f"Summary: R1_Vanilla={summary['vanilla_val_acc']:.2f}% | Winner={win_rung} ({summary['winner_val_acc']:.2f}%) | InputShunt={shunt_rec['acc']:.2f}%")
    return summary


def _eval_cl10(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    win_rung: str,
    best_hp: Dict[str, Any],
    use_consolidation: bool,
    seed: int,
    epochs_per_task: int = 8,
    batch_size: int = 32,
) -> Dict[str, float]:
    hdims, cfg, lr_h = _make_cfg_for_rung(
        win_rung, input_shunt_norm=True, metaplastic_consolidation=use_consolidation, **best_hp
    )
    net = PAULASpikingNetwork(
        in_dim=X_tr.shape[2],
        hidden_dims=hdims,
        num_classes=N_CLASSES,
        cfg=cfg,
        learn_hidden=lr_h,
        hidden_delay_mode="uniform",
        hid_init_scale=4.0,
        seed=seed,
    )
    rng = np.random.default_rng(seed + 404)
    R10 = np.zeros((10, 10), dtype=np.float64)
    for ti in range(10):
        cls_t = [2 * ti, 2 * ti + 1]
        m_tr = np.isin(y_tr, cls_t)
        xt = torch.from_numpy(np.asarray(X_tr[m_tr], dtype=np.float32))
        yt = torch.from_numpy(np.asarray(y_tr[m_tr], dtype=np.int64))
        for _ in range(epochs_per_task):
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), batch_size):
                idx = perm[s0 : s0 + batch_size]
                net.train_step_online(xt[idx], yt[idx])
        sc = net.predict_scores(X_te, batch_size=64)
        pred = sc.argmax(axis=1)
        for tj in range(ti + 1):
            mj = np.isin(y_te, [2 * tj, 2 * tj + 1])
            R10[ti, tj] = float((pred[mj] == y_te[mj]).mean() * 100.0)
    cl_acc = float((net.predict_scores(X_te, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    return {"cl10_acc": cl_acc, "cl10_forget": compute_forgetting(R10), "task0_final": float(R10[9, 0])}


def run_full_exp6b() -> None:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_summary = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_summary = run_val_ladder()

    best_hp = val_summary["best_hp"]
    win_rung = val_summary["winner_rung"]

    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr, spk_tr = d["X_train"], d["y_train"], d["spk_train"]
    X_te, y_te, spk_te = d["X_test"], d["y_test"], d["spk_test"]
    unseen_mask = ~np.isin(spk_te, np.unique(spk_tr))

    R_tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1)
    R_te_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_te.astype(np.float32), 4, axis=1)], axis=1)
    sep_raw_test = _probe_linear_sep(R_tr_raw, y_tr, R_te_raw, y_te, alpha=2.0)

    rungs_full = [
        "R0_Raw_OnlinePAULAReadout",
        "R1_VanillaPAULA_FrozenHidden",
        "R3_Plus_Eligibility_MultiDelayRO",
        "R4a_Plus_Retrograde_Aligned",
        "R4b_Plus_Retrograde_Symmetric",
        "R5_Plus_PlasticDelays",
    ]
    if win_rung not in rungs_full:
        rungs_full.append(win_rung)

    print(f"\n=== [Exp 6B Full Evaluation] 3 Seeds {SEEDS} on Official 20-Class SHD Test (Unseen Spk N={int(unseen_mask.sum())}/{len(X_te)}) ===")
    per_rung_rows: Dict[str, List[Dict[str, float]]] = {r: [] for r in rungs_full}
    win_shunt_rows: List[Dict[str, float]] = []
    win_b1_rows: List[Dict[str, float]] = []
    cl_naive_rows: List[Dict[str, float]] = []
    cl_cons_rows: List[Dict[str, float]] = []

    X_te_10x = X_te * 10.0
    X_te_01x = X_te * 0.1
    X_te_rev = X_te[:, ::-1, :].copy()

    for s in SEEDS:
        print(f"\n--- Seed {s} ---")
        for rung in rungs_full:
            hdims, cfg, lr_h = _make_cfg_for_rung(rung, **best_hp)
            net, rec = _train_and_eval_rung(
                rung, X_tr, y_tr, X_te, y_te,
                hidden_dims=hdims, cfg=cfg, learn_hidden=lr_h, epochs=18, batch_size=32, seed=s, sep_raw=sep_raw_test,
            )
            row = {
                "overall": float(rec["acc"]),
                "mean_spikes": float(rec["mean_spikes"]),
                "acc_per_spike": float(rec["acc_per_spike"]),
                "hidden_m": float(rec["hidden_m"]),
                "time_s": float(rec["time_s"]),
            }
            if "sep_hidden" in rec:
                row["sep_hidden"] = float(rec["sep_hidden"])
                row["delta_vs_raw"] = float(rec["delta_vs_raw"])
                row["delta_vs_null"] = float(rec["delta_vs_null"])
                row["fisher_ratio"] = float(rec["fisher_ratio"])
            # Biological perturbations on winner & vanilla baseline
            if rung in ("R1_VanillaPAULA_FrozenHidden", win_rung):
                row["unseen_spk"] = float((net.predict_scores(X_te[unseen_mask], batch_size=64).argmax(axis=1) == y_te[unseen_mask]).mean() * 100.0) if np.any(unseen_mask) else row["overall"]
                row["gain_10x"] = float((net.predict_scores(X_te_10x, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
                row["gain_01x"] = float((net.predict_scores(X_te_01x, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
                row["time_reversed"] = float((net.predict_scores(X_te_rev, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
            per_rung_rows[rung].append(row)

        # Winner with Input Shunt Normalization (exact 10x / 0.1x biological gain invariance)
        hdims_s, cfg_s, lr_hs = _make_cfg_for_rung(win_rung, input_shunt_norm=True, **best_hp)
        net_s, rec_s = _train_and_eval_rung(
            f"{win_rung}_InputShunt", X_tr, y_tr, X_te, y_te,
            hidden_dims=hdims_s, cfg=cfg_s, learn_hidden=lr_hs, epochs=18, batch_size=32, seed=s, sep_raw=sep_raw_test,
        )
        win_shunt_rows.append({
            "overall": float(rec_s["acc"]),
            "unseen_spk": float((net_s.predict_scores(X_te[unseen_mask], batch_size=64).argmax(axis=1) == y_te[unseen_mask]).mean() * 100.0) if np.any(unseen_mask) else float(rec_s["acc"]),
            "gain_10x": float((net_s.predict_scores(X_te_10x, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0),
            "gain_01x": float((net_s.predict_scores(X_te_01x, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0),
            "time_reversed": float((net_s.predict_scores(X_te_rev, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0),
            "sep_hidden": float(rec_s["sep_hidden"]),
            "delta_vs_raw": float(rec_s["delta_vs_raw"]),
            "delta_vs_null": float(rec_s["delta_vs_null"]),
            "fisher_ratio": float(rec_s["fisher_ratio"]),
            "mean_spikes": float(rec_s["mean_spikes"]),
            "acc_per_spike": float(rec_s["acc_per_spike"]),
        })

        # Strict B=1 single-trial streaming verification on Seed=11
        if s == SEEDS[0]:
            hdims_b1, cfg_b1, lr_b1 = _make_cfg_for_rung(win_rung, input_shunt_norm=True, **best_hp)
            cfg_b1.eta_post *= 0.25
            cfg_b1.eta_ro *= 0.25
            cfg_b1.eta_delay *= 0.25
            _, rec_b1 = _train_and_eval_rung(
                f"{win_rung}_B1_Online", X_tr, y_tr, X_te, y_te,
                hidden_dims=hdims_b1, cfg=cfg_b1, learn_hidden=lr_b1, epochs=6, batch_size=1, seed=s, sep_raw=sep_raw_test,
            )
            win_b1_rows.append({"overall": float(rec_b1["acc"]), "mean_spikes": float(rec_b1["mean_spikes"]), "time_s": float(rec_b1["time_s"])})

        # 10-Task Online Continual Learning (0% replay): Naive vs u_i.plast Metaplastic Consolidation
        r_cl_naive = _eval_cl10(X_tr, y_tr, X_te, y_te, win_rung=win_rung, best_hp=best_hp, use_consolidation=False, seed=s)
        r_cl_cons = _eval_cl10(X_tr, y_tr, X_te, y_te, win_rung=win_rung, best_hp=best_hp, use_consolidation=True, seed=s)
        print(f"  [CL-10 0% replay seed={s}] Naive={r_cl_naive['cl10_acc']:.2f}% (fg={r_cl_naive['cl10_forget']:.2f}%) | Metaplastic_ui.plast={r_cl_cons['cl10_acc']:.2f}% (fg={r_cl_cons['cl10_forget']:.2f}%)", flush=True)
        cl_naive_rows.append(r_cl_naive)
        cl_cons_rows.append(r_cl_cons)

    summary = {
        "seeds": SEEDS,
        "sep_raw_test": float(sep_raw_test),
        "locked_val": val_summary,
        "test_rungs": {r: summarize_dicts(rows) for r, rows in per_rung_rows.items()},
        "winner_with_input_shunt": summarize_dicts(win_shunt_rows),
        "winner_b1_streaming_seed11": win_b1_rows[0] if win_b1_rows else {},
        "continual_10task_zero_replay": {
            "naive_no_consolidation": summarize_dicts(cl_naive_rows),
            "metaplastic_ui_plast": summarize_dicts(cl_cons_rows),
        },
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved complete Exp 6B SHD results to {FULL_RESULTS_PATH} in {summary['total_time_s']:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "full"], default="val")
    args = parser.parse_args()
    if args.mode == "val":
        run_val_ladder()
    else:
        run_full_exp6b()


if __name__ == "__main__":
    main()
