"""Experiment 6A: True-PAULA Temporal Causality & Local Delay/Retrograde Proof.

Strict PAULA philosophy:
  - 100% online B=1 single-trial streaming through spiking PAULA networks.
  - 0% backpropagation / autograd, 0% closed-form ridge/linear-algebra solvers.
  - Tasks have IDENTICAL total spike counts per channel across classes so any
    pure rate-code baseline sits at ~50% chance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44, 57, 71]
OUT_PATH = Path(__file__).resolve().parent / "results" / "exp6a_paula_temporal_causality.json"


def _make_temporal_xor(seed: int, n_repeats: int = 12, T: int = 28) -> Tuple[np.ndarray, np.ndarray]:
    """4 patterns with jittered onset (+/-1 tick): identical 1 spike/channel across all classes."""
    rng = np.random.default_rng(seed)
    base = [((5, 5), 0), ((16, 16), 0), ((5, 16), 1), ((16, 5), 1)]
    xs, ys = [], []
    for _ in range(n_repeats):
        for (t0, t1), lbl in base:
            j = int(rng.integers(-1, 2))
            x = np.zeros((T, 2), dtype=np.float32)
            x[np.clip(t0 + j, 0, T - 1), 0] = 1.0
            x[np.clip(t1 + j, 0, T - 1), 1] = 1.0
            xs.append(x)
            ys.append(lbl)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _make_spike_order(seed: int, n_trials: int = 64, T: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Class 0: Channel 0 leads Channel 1 by 7..10 ticks. Class 1: Channel 1 leads Channel 0."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in range(n_trials):
        cls = i % 2
        t_start = int(rng.integers(3, 14))
        gap = int(rng.integers(7, 11))
        x = np.zeros((T, 2), dtype=np.float32)
        if cls == 0:
            x[t_start, 0] = 1.0
            x[t_start + gap, 1] = 1.0
        else:
            x[t_start, 1] = 1.0
            x[t_start + gap, 0] = 1.0
        xs.append(x)
        ys.append(cls)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _make_interval_disc(seed: int, n_trials: int = 64, T: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Class 0: Short coincidence (gap 0..2 ticks). Class 1: Long gap (10..13 ticks)."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in range(n_trials):
        cls = i % 2
        t_start = int(rng.integers(3, 13))
        gap = int(rng.integers(0, 3)) if cls == 0 else int(rng.integers(10, 14))
        x = np.zeros((T, 2), dtype=np.float32)
        x[t_start, 0] = 1.0
        x[np.clip(t_start + gap, 0, T - 1), 1] = 1.0
        xs.append(x)
        ys.append(cls)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _eval_rate_only_baseline(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, seed: int) -> float:
    """Online PAULA readout on collapsed rate counts (time integrated out)."""
    X_tr_rate = np.repeat(X_tr.mean(axis=1, keepdims=True), X_tr.shape[1], axis=1)
    X_te_rate = np.repeat(X_te.mean(axis=1, keepdims=True), X_te.shape[1], axis=1)
    cfg = PAULASpikingConfig(eligibility_traces=True, eta_ro=0.25, wd_ro=0.01, max_delay=0, ro_temp=0.3)
    net = PAULASpikingNetwork(2, [], 2, cfg=cfg, seed=seed)
    rng = np.random.default_rng(seed)
    xt = torch.from_numpy(X_tr_rate)
    yt = torch.from_numpy(y_tr)
    for _ in range(30):
        for i in rng.permutation(len(X_tr_rate)):
            net.train_step_online(xt[i : i + 1], yt[i : i + 1])
    sc = net.predict_scores(X_te_rate, batch_size=len(X_te_rate))
    return float((sc.argmax(axis=1) == y_te).mean() * 100.0)


def _eval_paula_variant(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    variant: str,
    seed: int,
    epochs: int = 35,
) -> Dict[str, float]:
    if variant == "vanilla_paula":
        cfg = PAULASpikingConfig(
            delta_decay=0.95, lambda_param=6.0, r_base=0.25, b_base=0.65, c=3, max_delay=0,
            eligibility_traces=False, retrograde_credit="none", plastic_delays=False, eta_ro=0.20,
        )
        net = PAULASpikingNetwork(2, [6], 2, cfg=cfg, learn_hidden=False, hidden_delay_mode="zero", hid_init_scale=1.2, seed=seed)
    elif variant == "elig_frozen_hid":
        cfg = PAULASpikingConfig(
            delta_decay=0.95, gamma_e=0.85, lambda_param=6.0, r_base=0.20, b_base=0.55, c=3, max_delay=14,
            homeostatic_r=True, f_target=0.10, k_homeo=1.6, ei_shunting=True, g_shunt=1.0,
            eligibility_traces=True, retrograde_credit="none", plastic_delays=False,
            eta_ro=0.40, wd_ro=0.005, ro_temp=0.25,
        )
        net = PAULASpikingNetwork(2, [6], 2, cfg=cfg, learn_hidden=False, hidden_delay_mode="zero", hid_init_scale=1.2, seed=seed)
    elif variant == "retro_aligned_fixed_delay":
        cfg = PAULASpikingConfig(
            delta_decay=0.95, gamma_e=0.85, lambda_param=6.0, r_base=0.20, b_base=0.55, c=3, max_delay=14,
            homeostatic_r=True, f_target=0.10, k_homeo=1.6, ei_shunting=True, g_shunt=1.0,
            eligibility_traces=True, retrograde_credit="aligned_retro", plastic_delays=False,
            psi_width=0.80, eta_post=0.25, eta_ro=0.40, wd_ro=0.005, rh_decay=0.002, ro_temp=0.25,
        )
        net = PAULASpikingNetwork(2, [6], 2, cfg=cfg, learn_hidden=True, hidden_delay_mode="zero", hid_init_scale=1.2, seed=seed)
    elif variant in ("evolved_aligned_retro_delays", "evolved_sym_retro_delays"):
        rmode = "aligned_retro" if variant == "evolved_aligned_retro_delays" else "symmetric_retro"
        cfg = PAULASpikingConfig(
            delta_decay=0.95, gamma_e=0.85, lambda_param=6.0, r_base=0.20, b_base=0.55, c=3, max_delay=14,
            homeostatic_r=True, f_target=0.10, k_homeo=1.6, ei_shunting=True, g_shunt=1.0,
            eligibility_traces=True, retrograde_credit=rmode, plastic_delays=True,
            psi_width=0.80, eta_post=0.25, eta_delay=0.35, eta_ro=0.40, wd_ro=0.005, rh_decay=0.002, ro_temp=0.25,
        )
        net = PAULASpikingNetwork(2, [6], 2, cfg=cfg, learn_hidden=True, hidden_delay_mode="zero", hid_init_scale=1.2, seed=seed)
    else:
        raise ValueError(variant)

    rng = np.random.default_rng(seed)
    xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)
    sp_vals = []
    for _ in range(epochs):
        for idx in rng.permutation(len(X_tr)):
            st = net.train_step_online(xt[idx : idx + 1], yt[idx : idx + 1])
            sp_vals.append(st["spikes"])

    sc = net.predict_scores(X_te, batch_size=len(X_te))
    acc = float((sc.argmax(axis=1) == y_te).mean() * 100.0)
    return {"acc": acc, "mean_spikes": float(np.mean(sp_vals[-len(X_tr) :])), "hidden_m": float(net.last_hidden_m_mag)}


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Exp 6A] True-PAULA B=1 Online Temporal Causality Proof ===")
    variants = [
        "vanilla_paula",
        "elig_frozen_hid",
        "retro_aligned_fixed_delay",
        "evolved_aligned_retro_delays",
        "evolved_sym_retro_delays",
    ]
    tasks = {
        "temporal_xor": lambda s: (_make_temporal_xor(s, 12), _make_temporal_xor(s + 500, 6)),
        "spike_order": lambda s: (_make_spike_order(s, 48), _make_spike_order(s + 500, 32)),
        "interval_disc": lambda s: (_make_interval_disc(s, 48), _make_interval_disc(s + 500, 32)),
    }

    results: Dict[str, Any] = {"seeds": SEEDS, "tasks": {}}
    for tname, gen_fn in tasks.items():
        print(f"\n--- Task: {tname} ---")
        rate_accs = []
        per_var: Dict[str, List[Dict[str, float]]] = {v: [] for v in variants}
        for s in SEEDS:
            (X_tr, y_tr), (X_te, y_te) = gen_fn(s)
            rate_accs.append(_eval_rate_only_baseline(X_tr, y_tr, X_te, y_te, s))
            for v in variants:
                per_var[v].append(_eval_paula_variant(X_tr, y_tr, X_te, y_te, variant=v, seed=s))

        t_out: Dict[str, Any] = {
            "rate_only_baseline": {"mean": float(np.mean(rate_accs)), "std": float(np.std(rate_accs)), "vals": rate_accs}
        }
        print(f"  rate_only_baseline         : {t_out['rate_only_baseline']['mean']:.2f} +/- {t_out['rate_only_baseline']['std']:.2f}%")
        for v in variants:
            accs = [r["acc"] for r in per_var[v]]
            sps = [r["mean_spikes"] for r in per_var[v]]
            ms = [r["hidden_m"] for r in per_var[v]]
            t_out[v] = {
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "vals": accs,
                "mean_spikes": float(np.mean(sps)),
                "hidden_m": float(np.mean(ms)),
            }
            print(f"  {v:27s}: {t_out[v]['acc_mean']:.2f} +/- {t_out[v]['acc_std']:.2f}% (sp={t_out[v]['mean_spikes']:.2f}, M_hid={t_out[v]['hidden_m']:.3f})")
        results["tasks"][tname] = t_out

    results["total_time_s"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved Exp 6A results to {OUT_PATH} in {results['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
