"""Experiment 8A: Multi-Branch Active Dendritic PAULA on SHD (20-class) & SSC (35-class).

Stage 1 (`--mode val`): Held-out SHD validation ladder (Speakers {0,1}, Seed 11, 0% test leakage)
comparing Round 7 single-branch winner (`D0`) against multi-branch linear (`D1`), 2-branch NMDA (`D2`),
4-branch NMDA (`D3`), and 2-hidden deep dendritic multi-scale (`D4`), locking `best_dendritic_rung`.

Stage 2 (`--mode full`):
  1. Official 3-seed SHD Test (`D0`, `best_dendritic_rung`, `D4`, plus `InputShunt` 10x/0.1x gain invariance).
  2. True Spiking PAULA Benchmark on Spiking Speech Commands (SSC, 35 classes) with clean 480s
     download guard (and high-res `shd_T100` fallback only if external download is unavailable).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from frontier_lab.data_loaders import load_shd, load_ssc
from frontier_lab.exp7a_deep_paula_shd_nmnist import (
    _eval_perturbations,
    _probe_linear_sep,
    _train_and_eval_rung,
    summarize_dicts,
)
from frontier_lab.paula_spiking_network import PAULASpikingConfig

SEEDS = [11, 23, 44]
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp8a_shd_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp8a_dendritic_paula_shd_ssc.json"


def _raw_4win_sep(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray, num_classes: int) -> float:
    tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1)
    ev_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_ev.astype(np.float32), 4, axis=1)], axis=1)
    return _probe_linear_sep(tr_raw, y_tr, ev_raw, y_ev, num_classes=num_classes, alpha=2.0)


def _make_cfg_v8(rung: str, *, max_delay: int = 32, input_shunt_norm: bool = False) -> Tuple[List[int], PAULASpikingConfig, bool]:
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
        input_shunt_norm=input_shunt_norm,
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

    if rung == "D0_Round7_B1b_SingleBranch":
        return [384], PAULASpikingConfig(**base_kw, n_branches=1, dendritic_nonlin="none"), True

    if rung == "D1_MultiBranch2_Linear":
        return [384], PAULASpikingConfig(**base_kw, n_branches=2, dendritic_nonlin="none", dendritic_decay=0.30), True

    if rung == "D2_MultiBranch2_NMDA":
        return [384], PAULASpikingConfig(**base_kw, n_branches=2, dendritic_nonlin="nmda_plateau", dendritic_decay=0.35), True

    if rung == "D3_MultiBranch4_NMDA":
        return [384], PAULASpikingConfig(**base_kw, n_branches=4, dendritic_nonlin="nmda_plateau", dendritic_decay=0.35), True

    if rung == "D4_Deep2Hidden_Dendritic2_MultiScale":
        kw = dict(base_kw)
        kw["retrograde_credit"] = "direct_retro"
        kw["eta_post"] = 0.018
        kw["eta_delay"] = 0.06
        return (
            [256, 256],
            PAULASpikingConfig(
                **kw,
                multiscale_readout=True,
                local_pred_aux_weight=0.15,
                eta_pred_aux=0.015,
                deep_init_mult=2.2,
                n_branches=2,
                dendritic_nonlin="nmda_plateau",
                dendritic_decay=0.35,
            ),
            True,
        )

    raise ValueError(rung)


def run_val_ladder() -> Dict[str, Any]:
    d = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_full, y_full, spk_full = d["X_train"], d["y_train"], d["spk_train"]
    val_speakers = {0, 1}
    val_mask = np.isin(spk_full, list(val_speakers))
    tr_mask = ~val_mask
    X_tr, y_tr = X_full[tr_mask], y_full[tr_mask]
    X_val, y_val = X_full[val_mask], y_full[val_mask]
    sep_raw = _raw_4win_sep(X_tr, y_tr, X_val, y_val, num_classes=20)

    rungs = [
        "D0_Round7_B1b_SingleBranch",
        "D1_MultiBranch2_Linear",
        "D2_MultiBranch2_NMDA",
        "D3_MultiBranch4_NMDA",
        "D4_Deep2Hidden_Dendritic2_MultiScale",
    ]
    print(f"=== [Exp 8A SHD Val Ladder] train={X_tr.shape}, val={X_val.shape} (Speakers={sorted(val_speakers)}), Raw sep={sep_raw:.2f}% ===", flush=True)
    results: Dict[str, Any] = {}
    for rung in rungs:
        hdims, cfg, learn_h = _make_cfg_v8(rung, max_delay=32)
        _, rec = _train_and_eval_rung(
            rung, X_tr, y_tr, X_val, y_val,
            num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
            epochs=16, batch_size=64, seed=11, sep_raw=sep_raw,
        )
        results[rung] = rec

    best_single_dend = max(["D1_MultiBranch2_Linear", "D2_MultiBranch2_NMDA", "D3_MultiBranch4_NMDA"], key=lambda k: results[k]["acc"])
    best_dend = max([r for r in rungs if r != "D0_Round7_B1b_SingleBranch"], key=lambda k: results[k]["acc"])
    out = {
        "sep_raw_val": sep_raw,
        "d0_val_acc": results["D0_Round7_B1b_SingleBranch"]["acc"],
        "best_single_dend_rung": best_single_dend,
        "best_single_dend_val_acc": results[best_single_dend]["acc"],
        "best_dendritic_rung": best_dend,
        "best_dendritic_val_acc": results[best_dend]["acc"],
        "ladder": results,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(
        f"\n[Exp 8A Val Summary] D0={out['d0_val_acc']:.2f}% | BestDend={best_dend} ({out['best_dendritic_val_acc']:.2f}%) | "
        f"BestSingleDend={best_single_dend} ({out['best_single_dend_val_acc']:.2f}%)",
        flush=True,
    )
    return out


def _load_ssc_with_guard(timeout_s: int = 480) -> Optional[Dict[str, np.ndarray]]:
    socket.setdefaulttimeout(60)
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(load_ssc, None, 50, 140, 1.0, True)
    try:
        data = fut.result(timeout=timeout_s)
        ex.shutdown(wait=False)
        return data
    except Exception as exc:
        print(f"  [SSC Guard] load_ssc failed or timed out after {timeout_s}s ({exc}); falling back to high-res SHD T=100.", flush=True)
        ex.shutdown(wait=False)
        return None


def run_full_suite() -> Dict[str, Any]:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_summary = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_summary = run_val_ladder()

    best_single = val_summary["best_single_dend_rung"]
    d_shd = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    X_tr, y_tr = d_shd["X_train"], d_shd["y_train"]
    X_te, y_te, spk_te = d_shd["X_test"], d_shd["y_test"], d_shd["spk_test"]
    unseen_mask = (spk_te == 4) | (spk_te == 5)
    sep_raw_shd = _raw_4win_sep(X_tr, y_tr, X_te, y_te, num_classes=20)

    shd_rungs = list(dict.fromkeys(["D0_Round7_B1b_SingleBranch", best_single, "D4_Deep2Hidden_Dendritic2_MultiScale"]))
    winner_rung = val_summary["best_dendritic_rung"]
    per_rung_shd: Dict[str, List[Dict[str, Any]]] = {r: [] for r in shd_rungs}
    shunt_rows: List[Dict[str, Any]] = []

    print(f"\n=== [Exp 8A Official SHD Test] 3 Seeds {SEEDS} | Rungs={shd_rungs} (Raw sep={sep_raw_shd:.2f}%) ===", flush=True)
    for s in SEEDS:
        print(f"\n--- SHD Seed {s} ---", flush=True)
        for rung in shd_rungs:
            hdims, cfg, learn_h = _make_cfg_v8(rung, max_delay=32)
            net, rec = _train_and_eval_rung(
                rung, X_tr, y_tr, X_te, y_te,
                num_classes=20, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
                epochs=18, batch_size=64, seed=s, sep_raw=sep_raw_shd,
            )
            if rung == winner_rung:
                rec.update(_eval_perturbations(net, X_te, y_te, unseen_mask))
            per_rung_shd[rung].append(rec)

        hd_w, cfg_s, lh_s = _make_cfg_v8(winner_rung, max_delay=32, input_shunt_norm=True)
        net_s, rec_s = _train_and_eval_rung(
            f"{winner_rung}_InputShunt", X_tr, y_tr, X_te, y_te,
            num_classes=20, hidden_dims=hd_w, cfg=cfg_s, learn_hidden=lh_s,
            epochs=18, batch_size=64, seed=s, sep_raw=sep_raw_shd,
        )
        rec_s.update(_eval_perturbations(net_s, X_te, y_te, unseen_mask))
        shunt_rows.append(rec_s)

    # Stage 2B: SSC 35-Class True Spiking PAULA Benchmark (or SHD T=100 fallback)
    ssc_data = _load_ssc_with_guard(timeout_s=480)
    sec_rungs = ["R0_Raw_OnlinePAULAReadout", "D0_Round7_B1b_SingleBranch", best_single]
    sec_rows: Dict[str, List[Dict[str, Any]]] = {r: [] for r in sec_rungs}
    if ssc_data is not None:
        sec_name = "SSC_35Class"
        Xs_tr, ys_tr = ssc_data["X_train"], ssc_data["y_train"]
        Xs_te, ys_te = ssc_data["X_test"], ssc_data["y_test"]
        n_cls, max_d, ep_s, bs_s, sec_seeds = 35, 22, 8, 64, [11, 23]
    else:
        sec_name = "SHD_T100_HighRes_Fallback"
        d100 = load_shd(n_bins=100, n_channels=140, max_time=1.0)
        Xs_tr, ys_tr, Xs_te, ys_te = d100["X_train"], d100["y_train"], d100["X_test"], d100["y_test"]
        n_cls, max_d, ep_s, bs_s, sec_seeds = 20, 40, 16, 64, [11, 23]

    sep_raw_sec = _raw_4win_sep(Xs_tr, ys_tr, Xs_te, ys_te, num_classes=n_cls)
    print(f"\n=== [Exp 8A {sec_name}] Seeds={sec_seeds} | train={Xs_tr.shape}, test={Xs_te.shape} (Raw sep={sep_raw_sec:.2f}%) ===", flush=True)
    for s in sec_seeds:
        print(f"\n--- {sec_name} Seed {s} ---", flush=True)
        for rung in sec_rungs:
            hdims, cfg, learn_h = _make_cfg_v8(rung, max_delay=max_d)
            _, rec = _train_and_eval_rung(
                rung, Xs_tr, ys_tr, Xs_te, ys_te,
                num_classes=n_cls, hidden_dims=hdims, cfg=cfg, learn_hidden=learn_h,
                epochs=ep_s, batch_size=bs_s, seed=s, sep_raw=sep_raw_sec if hdims else None,
            )
            sec_rows[rung].append(rec)

    out = {
        "seeds": SEEDS,
        "locked_val": val_summary,
        "shd_test": {
            "sep_raw": sep_raw_shd,
            "rungs": {r: summarize_dicts(rows) for r, rows in per_rung_shd.items()},
            "winner_input_shunt": summarize_dicts(shunt_rows),
        },
        "secondary_benchmark": {
            "dataset": sec_name,
            "seeds": sec_seeds,
            "num_classes": n_cls,
            "sep_raw": sep_raw_sec,
            "rungs": {r: summarize_dicts(rows) for r, rows in sec_rows.items()},
        },
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 8A Results to {FULL_RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "full"], default="val")
    args = parser.parse_args()
    if args.mode == "val":
        run_val_ladder()
    else:
        run_full_suite()


if __name__ == "__main__":
    main()
