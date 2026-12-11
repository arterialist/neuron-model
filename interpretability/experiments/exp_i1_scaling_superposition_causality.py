"""Phase 1 (I1): Scaling Laws of Engram Localization, Superposition & Causal Selectivity.

Trains and audits genuine PAULASpikingNetwork vs. matched-width Backprop Recurrent SNNs
(standard & spike-rate-matched sparse) across widths N in {128, 256, 384, 512} and
3 seeds [11, 23, 44] on real SHD (80 bins, 140 channels, speaker-disjoint test).

Strict anti-leakage protocol:
  - Training & all circuit/engram discovery (selectivity, tuning, static connectome)
    use train split / static weights ONLY.
  - All accuracy, generalization, superposition, causal ablation, and delay-lesion
    evaluations are performed strictly on held-out unseen test speakers (X_test, y_test).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

from src.interventions import eval_paula_delay_specificity, run_causal_ablation_scaling
from src.metrics import (
    compute_connectome_metrics,
    compute_superposition_metrics,
    extract_hidden_spikes,
)
from src.models import (
    load_bp_checkpoint,
    load_paula_checkpoint,
    load_shd_cached,
    save_bp_checkpoint,
    save_paula_checkpoint,
    set_thread_caps,
    train_backprop_rsnn_shd,
    train_paula_shd,
)
from src.plotting_i1 import generate_i1_figures

WIDTHS = [128, 256, 384, 512]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA", "BP_Std", "BP_Sparse"]
ABLATION_FRACTIONS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)

CKPT_DIR = ROOT_DIR / "checkpoints"
PER_MODEL_DIR = ROOT_DIR / "results" / "per_model_i1"
RESULTS_PATH = ROOT_DIR / "results" / "exp_i1_scaling_superposition_causality.json"
FIG_DIR = ROOT_DIR / "figures"


def _run_single_job(args: Tuple[str, int, int, float, int, int, int, int]) -> Tuple[str, int, int, Dict[str, Any]]:
    family, width, seed, bp_sparse_l1, paula_unsup_ep, paula_sup_ep, bp_epochs, bp_bs = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
    set_thread_caps()

    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    res_file = PER_MODEL_DIR / f"{family}_N{width}_S{seed}.json"
    if res_file.exists():
        print(f"  [CACHE HIT] {family} N={width} S={seed}", flush=True)
        return family, width, seed, json.loads(res_file.read_text())

    d = load_shd_cached(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_te, y_te = d["X_test"], d["y_test"]

    ckpt_path = CKPT_DIR / f"{family}_N{width}_S{seed}.pt"
    t0 = time.perf_counter()

    if family == "PAULA":
        if ckpt_path.exists():
            model, train_meta = load_paula_checkpoint(ckpt_path)
        else:
            model, train_meta = train_paula_shd(
                X_tr, y_tr, width=width, seed=seed, unsup_epochs=paula_unsup_ep, sup_epochs=paula_sup_ep, batch_size=64, max_delay=20
            )
            save_paula_checkpoint(model, train_meta, ckpt_path)
    elif family == "BP_Std":
        if ckpt_path.exists():
            model, train_meta = load_bp_checkpoint(ckpt_path)
        else:
            model, train_meta = train_backprop_rsnn_shd(
                X_tr, y_tr, width=width, seed=seed, epochs=bp_epochs, batch_size=bp_bs, lr=3.5e-3,
                l1_spike_weight=0.0, label="BP_Std"
            )
            save_bp_checkpoint(model, train_meta, ckpt_path)
    elif family == "BP_Sparse":
        if ckpt_path.exists():
            model, train_meta = load_bp_checkpoint(ckpt_path)
        else:
            model, train_meta = train_backprop_rsnn_shd(
                X_tr, y_tr, width=width, seed=seed, epochs=bp_epochs, batch_size=bp_bs, lr=3.5e-3,
                l1_spike_weight=bp_sparse_l1, target_mean_spikes=7.0, label="BP_Sparse"
            )
            save_bp_checkpoint(model, train_meta, ckpt_path)
    else:
        raise ValueError(f"Unknown family: {family}")

    # Extract hidden spike trajectories on train (for discovery only) and test (for evaluation)
    O_tr, _, _ = extract_hidden_spikes(model, X_tr, batch_size=128)
    O_te, V_te, mean_sp_te = extract_hidden_spikes(model, X_te, batch_size=128)
    test_acc = float((V_te.argmax(axis=1) == y_te).mean() * 100.0)

    sup_metrics, s_act = compute_superposition_metrics(O_tr, y_tr, O_te, y_te, num_classes=20)
    conn_metrics, s_static = compute_connectome_metrics(model, O_tr, y_tr, s_act, num_classes=20)
    ablation = run_causal_ablation_scaling(
        model, X_te, y_te, s_act, s_static, fractions=ABLATION_FRACTIONS, n_random_draws=5, seed=seed
    )

    delay_lesion = None
    if family == "PAULA" and width == 384:
        delay_lesion = eval_paula_delay_specificity(model, X_te, y_te, s_act, frac=0.10, seed=seed)

    total_s = round(time.perf_counter() - t0, 2)
    rec: Dict[str, Any] = {
        "family": family,
        "width": int(width),
        "seed": int(seed),
        "test_acc": test_acc,
        "test_mean_spikes": mean_sp_te,
        "train_meta": train_meta,
        "eval_total_time_s": total_s,
    }
    rec.update(sup_metrics)
    rec.update(conn_metrics)
    rec["ablation"] = ablation
    if delay_lesion is not None:
        rec["delay_lesion"] = delay_lesion

    res_file.write_text(json.dumps(rec, indent=2))
    print(
        f"  DONE [{family:9s} N={width:3d} S={seed}] acc={test_acc:.2f}% | sp={sup_metrics['mean_spikes_per_neuron']:.2f} | "
        f"SI={sup_metrics['si_test_mean']:.3f} | cos={sup_metrics['proto_cent_cos_mean']:.3f} | "
        f"SR10={ablation['curve']['0.10']['activity']['selectivity_ratio']:.2f} | "
        f"stat_rho={conn_metrics['static_ro_spearman_signed']:.3f} | t={total_s:.1f}s",
        flush=True,
    )
    return family, width, seed, rec


def _mean_std_dict(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "vals": []}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "vals": arr}


def aggregate_i1_results(records: List[Dict[str, Any]], widths: List[int], seeds: List[int], families: List[str]) -> Dict[str, Any]:
    """Aggregate per-seed records into scaling-law summary tables."""
    by_key = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}

    scalar_keys = [
        "test_acc", "firing_density", "mean_spikes_per_neuron", "dead_neuron_frac",
        "si_test_mean", "si_test_median", "si_win_test_mean", "temporal_multiplex_gain_si",
        "monosemantic_frac_si05", "monosemantic_frac_keff3", "effective_polysemanticity_keff",
        "cross_split_tuning_corr", "proto_raw_cos_mean", "proto_cent_cos_mean", "proto_cent_cos_max",
        "pr_4win", "pr_4win_norm", "pr_rate", "pr_rate_norm",
        "probe_rate_acc", "probe_4win_acc", "temporal_probe_gain_pct",
        "static_ro_spearman_pos", "static_ro_spearman_signed",
        "static_ro_top10_jaccard_pos", "static_ro_top10_jaccard_signed",
        "static_sensory_mantel_r", "static_sensory_cluster_ari", "static_sensory_cluster_nmi",
    ]

    for fam in families:
        summary[fam] = {}
        for w in widths:
            rs = [by_key[(fam, w, s)] for s in seeds if (fam, w, s) in by_key]
            if not rs:
                continue
            w_sum: Dict[str, Any] = {}
            for k in scalar_keys:
                w_sum[k] = _mean_std_dict([r[k] for r in rs])
            w_sum["crit_frac_40pt_activity"] = _mean_std_dict([r["ablation"]["crit_frac_40pt_activity"] for r in rs])
            w_sum["crit_col_at_40pt_activity"] = _mean_std_dict([r["ablation"]["crit_col_at_40pt_activity"] for r in rs])
            w_sum["crit_frac_40pt_static"] = _mean_std_dict([r["ablation"]["crit_frac_40pt_static"] for r in rs])

            # Ablation curve aggregation
            frac_keys = list(rs[0]["ablation"]["curve"].keys())
            abl_sum: Dict[str, Any] = {}
            for fk in frac_keys:
                abl_sum[fk] = {
                    "m": rs[0]["ablation"]["curve"][fk]["m"],
                    "actual_frac": rs[0]["ablation"]["curve"][fk]["actual_frac"],
                    "random_control": {
                        mk: _mean_std_dict([r["ablation"]["curve"][fk]["random_control"][mk] for r in rs])
                        for mk in ["target_drop_mean", "collateral_drop_mean", "total_acc_drop_mean"]
                    },
                }
                for mode in ["activity", "static"]:
                    abl_sum[fk][mode] = {
                        mk: _mean_std_dict([r["ablation"]["curve"][fk][mode][mk] for r in rs])
                        for mk in [
                            "target_drop_mean", "collateral_drop_mean", "collateral_abs_change_mean",
                            "specificity_margin", "causal_excess_vs_rand", "selectivity_ratio", "selectivity_ratio_abs",
                        ]
                    }
            w_sum["ablation"] = abl_sum
            summary[fam][str(w)] = w_sum

    # Delay lesion summary at N=384 for PAULA
    dl_records = [by_key[("PAULA", 384, s)] for s in seeds if ("PAULA", 384, s) in by_key and "delay_lesion" in by_key[("PAULA", 384, s)]]
    dl_summary = None
    if dl_records:
        dl_summary = {
            "somatic_target_drop": _mean_std_dict([r["ablation"]["curve"]["0.10"]["activity"]["target_drop_mean"] for r in dl_records]),
            "somatic_col_drop": _mean_std_dict([r["ablation"]["curve"]["0.10"]["activity"]["collateral_drop_mean"] for r in dl_records]),
            "engram_delay_flatten_target_drop": _mean_std_dict([r["delay_lesion"]["engram_delay_flatten_target_drop"] for r in dl_records]),
            "engram_delay_flatten_col_drop": _mean_std_dict([r["delay_lesion"]["engram_delay_flatten_col_drop"] for r in dl_records]),
            "random_delay_flatten_target_drop": _mean_std_dict([r["delay_lesion"]["random_delay_flatten_target_drop"] for r in dl_records]),
            "random_delay_flatten_col_drop": _mean_std_dict([r["delay_lesion"]["random_delay_flatten_col_drop"] for r in dl_records]),
            "global_delay_flatten_drop": _mean_std_dict([r["delay_lesion"]["global_delay_flatten_drop"] for r in dl_records]),
        }

    return {
        "widths": widths,
        "seeds": seeds,
        "families": families,
        "summary": summary,
        "delay_lesion_384_summary": dl_summary,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, help="Parallel workers (each capped at 2 threads)")
    parser.add_argument("--bp-sparse-l1", type=float, default=0.45, help="L1 spike penalty for rate-matched BP_Sparse")
    parser.add_argument("--paula-unsup-ep", type=int, default=0)
    parser.add_argument("--paula-sup-ep", type=int, default=18)
    parser.add_argument("--bp-epochs", type=int, default=22)
    parser.add_argument("--bp-bs", type=int, default=128)
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    t0 = time.perf_counter()
    jobs = []
    # Schedule widest PAULA runs first so load balances smoothly across workers
    for fam in args.families:
        for w in sorted(args.widths, reverse=True):
            for s in args.seeds:
                jobs.append((fam, int(w), int(s), args.bp_sparse_l1, args.paula_unsup_ep, args.paula_sup_ep, args.bp_epochs, args.bp_bs))

    print(
        f"=== [Phase 1 (I1): {len(jobs)} runs | workers={args.workers} x 2 threads | widths={args.widths} | seeds={args.seeds}] ===",
        flush=True,
    )
    records: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for job in jobs:
            _, _, _, rec = _run_single_job(job)
            records.append(rec)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for _, _, _, rec in ex.map(_run_single_job, jobs):
                records.append(rec)

    out = aggregate_i1_results(records, args.widths, args.seeds, args.families)
    out["total_wall_time_s"] = round(time.perf_counter() - t0, 1)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    figs = generate_i1_figures(out, FIG_DIR)
    print(f"\nSaved I1 results -> {RESULTS_PATH} (wall={out['total_wall_time_s']}s)", flush=True)
    print("Generated figures:", [str(p) for p in figs], flush=True)


if __name__ == "__main__":
    main()
