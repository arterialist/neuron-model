"""Phase 1B (I1): PAULA vs. Matched Backprop RSNN Scaling Comparison.

Compares genuine local-plasticity PAULA (12 saved checkpoints across N in {128, 256, 384, 512}
and seeds [11, 23, 44]) against matched-width Backprop Recurrent SNNs:
  - BP_Std: standard surrogate-gradient RSNN with identical 4-window readout
  - BP_Sparse: rate-matched sparse surrogate-gradient RSNN (~4.5-5.0 spikes/neuron)

Evaluates all 4 required pillars on held-out SHD unseen speakers (n_bins=50):
  1. Superposition / monosemanticity & participation ratio scaling vs. width N
  2. Causal engram localization: necessity (top-k ablation vs random-k) + sufficiency (keep top-k only)
  3. Static-connectome decodability (zero forward passes / zero test labels)
  4. Real-time causal steering selectivity vs. norm-matched random steering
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

INTERP_DIR = Path(__file__).resolve().parents[1]
if str(INTERP_DIR) not in sys.path:
    sys.path.insert(0, str(INTERP_DIR))

import numpy as np
import torch

from src.interventions import (
    make_causal_evaluator,
    run_causal_ablation_scaling,
    run_causal_sufficiency_scaling,
    run_realtime_causal_steering,
)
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
    set_thread_caps,
    train_backprop_rsnn_shd,
)
from src.plotting_i1b import generate_i1b_figures

WIDTHS = [128, 256, 384, 512]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA", "BP_Std", "BP_Sparse"]
ABLATION_FRACTIONS = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
KEEP_FRACTIONS = (0.05, 0.10, 0.20, 0.30, 0.50)
STEER_GAINS = (0.5, 1.0, 2.0, 4.0)

CKPT_DIR = INTERP_DIR / "checkpoints"
I1_DIR = INTERP_DIR / "results" / "per_model_i1"
I1B_DIR = INTERP_DIR / "results" / "per_model_i1b"
RESULTS_PATH = INTERP_DIR / "results" / "exp_i1_backprop_comparison.json"
FIG_DIR = INTERP_DIR / "figures"


def _run_job(args: Tuple[str, int, int, float, int, int]) -> Tuple[str, int, int, Dict[str, Any]]:
    family, width, seed, bp_sparse_l1, bp_epochs, bp_bs = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
    set_thread_caps()

    I1B_DIR.mkdir(parents=True, exist_ok=True)
    out_file = I1B_DIR / f"{family}_N{width}_S{seed}.json"
    if out_file.exists():
        print(f"  [CACHE HIT] {family} N={width} S={seed}", flush=True)
        return family, width, seed, json.loads(out_file.read_text())

    d = load_shd_cached(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_te, y_te = d["X_test"], d["y_test"]

    ckpt_path = CKPT_DIR / f"{family}_N{width}_S{seed}.pt"
    t0 = time.perf_counter()

    if family == "PAULA":
        model, train_meta = load_paula_checkpoint(ckpt_path)
        prev_file = I1_DIR / f"PAULA_N{width}_S{seed}.json"
        prev_rec = json.loads(prev_file.read_text()) if prev_file.exists() else None
    elif family == "BP_Std":
        if ckpt_path.exists():
            model, train_meta = load_bp_checkpoint(ckpt_path)
        else:
            model, train_meta = train_backprop_rsnn_shd(
                X_tr, y_tr, width=width, seed=seed, epochs=bp_epochs, batch_size=bp_bs, lr=3.5e-3,
                l1_spike_weight=0.0, label="BP_Std"
            )
            save_bp_checkpoint(model, train_meta, ckpt_path)
        prev_rec = None
    elif family == "BP_Sparse":
        if ckpt_path.exists():
            model, train_meta = load_bp_checkpoint(ckpt_path)
        else:
            model, train_meta = train_backprop_rsnn_shd(
                X_tr, y_tr, width=width, seed=seed, epochs=bp_epochs, batch_size=bp_bs, lr=3.5e-3,
                l1_spike_weight=bp_sparse_l1, target_mean_spikes=4.7, label="BP_Sparse"
            )
            save_bp_checkpoint(model, train_meta, ckpt_path)
        prev_rec = None
    else:
        raise ValueError(family)

    O_tr, _, _ = extract_hidden_spikes(model, X_tr, batch_size=256)
    O_te, V_te, mean_sp_te = extract_hidden_spikes(model, X_te, batch_size=256)
    test_acc = float((V_te.argmax(axis=1) == y_te).mean() * 100.0)

    sup_metrics, s_act = compute_superposition_metrics(O_tr, y_tr, O_te, y_te, num_classes=20)
    conn_metrics, s_static = compute_connectome_metrics(model, O_tr, y_tr, s_act, num_classes=20)
    ev = make_causal_evaluator(model, X_te, y_te)

    if prev_rec is not None and "ablation" in prev_rec:
        ablation = prev_rec["ablation"]
    else:
        ablation = run_causal_ablation_scaling(
            model, X_te, y_te, s_act, s_static, fractions=ABLATION_FRACTIONS, n_random_draws=5, seed=seed, evaluator=ev
        )

    sufficiency = run_causal_sufficiency_scaling(
        model, X_te, y_te, s_act, s_static, keep_fractions=KEEP_FRACTIONS, n_random_draws=3, seed=seed, evaluator=ev
    )
    steering = run_realtime_causal_steering(
        model, X_te, y_te, s_act, s_static, engram_frac=0.10, gains=STEER_GAINS, n_random_draws=3, seed=seed, evaluator=ev
    )

    dt = round(time.perf_counter() - t0, 2)
    rec: Dict[str, Any] = {
        "family": family,
        "width": int(width),
        "seed": int(seed),
        "test_acc": test_acc,
        "test_mean_spikes": mean_sp_te,
        "train_meta": train_meta,
        "eval_total_time_s": dt,
    }
    rec.update(sup_metrics)
    rec.update(conn_metrics)
    rec["ablation"] = ablation
    rec["sufficiency"] = sufficiency
    rec["steering"] = steering
    if prev_rec is not None and "delay_lesion" in prev_rec:
        rec["delay_lesion"] = prev_rec["delay_lesion"]

    out_file.write_text(json.dumps(rec, indent=2))
    print(
        f"  DONE [{family:9s} N={width:3d} S={seed}] acc={test_acc:.2f}% sp={sup_metrics['mean_spikes_per_neuron']:.2f} "
        f"SI={sup_metrics['si_test_mean']:.3f} SR10_st={ablation['curve']['0.10']['static']['selectivity_ratio']:.2f} "
        f"Bal20_ac={sufficiency['curve']['0.20']['activity']['target_balanced_acc']:.1f}% "
        f"Steer2_st={steering['curve']['2.00']['static']['target_flip_rate']:.1f}% "
        f"(rnd={steering['curve']['2.00']['random_control']['target_flip_rate']:.1f}%) t={dt:.1f}s",
        flush=True,
    )
    return family, width, seed, rec


def _ms(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "vals": []}
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "vals": arr}


def aggregate_i1b_results(records: List[Dict[str, Any]], widths: List[int], seeds: List[int], families: List[str]) -> Dict[str, Any]:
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
        "static_neuron_pref_top1_acc", "static_neuron_pref_top3_acc",
        "static_sensory_mantel_r", "static_sensory_cluster_ari", "static_sensory_cluster_nmi",
    ]

    for fam in families:
        summary[fam] = {}
        for w in widths:
            rs = [by_key[(fam, w, s)] for s in seeds if (fam, w, s) in by_key]
            if not rs:
                continue
            w_sum: Dict[str, Any] = {k: _ms([r[k] for r in rs]) for k in scalar_keys}
            w_sum["crit_frac_40pt_activity"] = _ms([r["ablation"]["crit_frac_40pt_activity"] for r in rs])
            w_sum["crit_col_at_40pt_activity"] = _ms([r["ablation"]["crit_col_at_40pt_activity"] for r in rs])
            w_sum["crit_frac_40pt_static"] = _ms([r["ablation"]["crit_frac_40pt_static"] for r in rs])
            w_sum["crit_col_at_40pt_static"] = _ms([r["ablation"].get("crit_col_at_40pt_static") for r in rs])

            # Necessity curve
            abl_sum: Dict[str, Any] = {}
            for fk in rs[0]["ablation"]["curve"].keys():
                abl_sum[fk] = {
                    "m": rs[0]["ablation"]["curve"][fk]["m"],
                    "actual_frac": rs[0]["ablation"]["curve"][fk]["actual_frac"],
                    "random_control": {
                        mk: _ms([r["ablation"]["curve"][fk]["random_control"][mk] for r in rs])
                        for mk in ["target_drop_mean", "collateral_drop_mean", "total_acc_drop_mean"]
                    },
                }
                for mode in ["activity", "static"]:
                    abl_sum[fk][mode] = {
                        mk: _ms([r["ablation"]["curve"][fk][mode][mk] for r in rs])
                        for mk in [
                            "target_drop_mean", "collateral_drop_mean", "collateral_abs_change_mean",
                            "specificity_margin", "causal_excess_vs_rand", "selectivity_ratio", "selectivity_ratio_abs",
                        ]
                    }
            w_sum["ablation"] = abl_sum

            # Sufficiency curve
            suf_sum: Dict[str, Any] = {}
            for fk in rs[0]["sufficiency"]["curve"].keys():
                suf_sum[fk] = {
                    "k": rs[0]["sufficiency"]["curve"][fk]["k"],
                    "actual_frac": rs[0]["sufficiency"]["curve"][fk]["actual_frac"],
                    "random_control": {
                        mk: _ms([r["sufficiency"]["curve"][fk]["random_control"][mk] for r in rs])
                        for mk in ["target_recall", "target_fpr", "target_balanced_acc", "target_f1", "keep_other_acc"]
                    },
                }
                for mode in ["activity", "static"]:
                    suf_sum[fk][mode] = {
                        mk: _ms([r["sufficiency"]["curve"][fk][mode][mk] for r in rs])
                        for mk in [
                            "target_recall", "target_fpr", "target_balanced_acc", "target_f1", "keep_other_acc",
                            "balanced_acc_excess_vs_rand", "recall_excess_vs_rand", "f1_excess_vs_rand", "balanced_acc_retention_pct",
                        ]
                    }
            w_sum["sufficiency"] = suf_sum

            # Steering curve
            st_sum: Dict[str, Any] = {}
            for gk in rs[0]["steering"]["curve"].keys():
                st_sum[gk] = {
                    "gain_std": rs[0]["steering"]["curve"][gk]["gain_std"],
                    "m": rs[0]["steering"]["curve"][gk]["m"],
                    "random_control": {
                        mk: _ms([r["steering"]["curve"][gk]["random_control"][mk] for r in rs])
                        for mk in ["target_flip_rate", "any_flip_rate", "steering_precision", "true_class_acc", "extra_spikes"]
                    },
                }
                for mode in ["activity", "static"]:
                    st_sum[gk][mode] = {
                        mk: _ms([r["steering"]["curve"][gk][mode][mk] for r in rs])
                        for mk in [
                            "target_flip_rate", "any_flip_rate", "steering_precision", "true_class_acc",
                            "extra_spikes", "steering_selectivity_ratio", "steering_excess_vs_rand", "flip_per_extra_spike",
                        ]
                    }
            w_sum["steering"] = st_sum
            summary[fam][str(w)] = w_sum

    return {
        "widths": widths,
        "seeds": seeds,
        "families": families,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3, help="Parallel workers (each capped at 2 threads)")
    parser.add_argument("--bp-sparse-l1", type=float, default=0.28, help="L1 spike penalty for rate-matched BP_Sparse")
    parser.add_argument("--bp-epochs", type=int, default=22)
    parser.add_argument("--bp-bs", type=int, default=128)
    parser.add_argument("--families", nargs="+", default=FAMILIES)
    parser.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    t0 = time.perf_counter()
    jobs = []
    # Run PAULA sufficiency+steering first (fast, uses saved checkpoints), then Backprop widest-first
    for fam in args.families:
        for w in sorted(args.widths, reverse=True):
            for s in args.seeds:
                jobs.append((fam, int(w), int(s), args.bp_sparse_l1, args.bp_epochs, args.bp_bs))

    print(
        f"=== [Phase 1B (I1 Comparison): {len(jobs)} jobs | workers={args.workers} x 2 threads | families={args.families}] ===",
        flush=True,
    )
    records: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for job in jobs:
            _, _, _, rec = _run_job(job)
            records.append(rec)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for _, _, _, rec in ex.map(_run_job, jobs):
                records.append(rec)

    out = aggregate_i1b_results(records, args.widths, args.seeds, args.families)
    out["total_wall_time_s"] = round(time.perf_counter() - t0, 1)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    figs = generate_i1b_figures(out, FIG_DIR)
    print(f"\nSaved Phase 1B results -> {RESULTS_PATH} (wall={out['total_wall_time_s']}s)", flush=True)
    print("Generated figures:", [str(p) for p in figs], flush=True)


if __name__ == "__main__":
    main()
