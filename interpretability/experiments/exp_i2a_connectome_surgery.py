"""Phase 2A (`I2A`): Live Memory Inventory, Surgical Amnesia, & Mid-Stream Steering in Unified Cross-Domain PAULAConnectome.

Compares ONE unified single-clock continual-learning `PAULAConnectome` (`PAULA_Unified_CL`: 0% replay,
0% task IDs, LC-NE + Frey-Morris STC + HLOP on SHD audio 0..9 -> N-MNIST visual 10..19) against a
rate-matched oracle joint-trained Backprop RSNN (`BP_Joint_Sparse`) across:
  - Widths N in {128, 256, 384} x 3 seeds [11, 23, 44] = 18 unified dual-domain models.
  - Pillar 1: Zero-data static memory inventory (domain decoding, STC/HLOP subspace purity, engram disjointness).
  - Pillar 2: Surgical amnesia on shared hidden neurons (domain-level + 10-task-level same-domain vs
              cross-domain collateral + L2-norm-matched recurrent synapse surgery).
  - Pillar 3: Live mid-stream minimal-current behavioral steering (within-domain + cross-domain perceptual
              hijacking + minimal spike/current perturbation budget scaling law + post-pulse reversibility).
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

from src.i2a_engine import (
    UnifiedMultiDomainEvaluator,
    build_crossdomain_shd_nmnist,
    decode_static_memory_inventory,
    run_midstream_steering,
    run_surgical_amnesia,
    train_bp_joint_sparse_crossdomain,
    train_paula_unified_crossdomain,
)
from src.models import set_thread_caps

WIDTHS = [128, 256, 384]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA_Unified_CL", "BP_Joint_Sparse"]

PER_MODEL_DIR = INTERP_DIR / "results" / "per_model_i2a"
RESULTS_PATH = INTERP_DIR / "results" / "exp_i2a_connectome_surgery.json"


def _run_job(args: Tuple[str, int, int, int, int]) -> Tuple[str, int, int, Dict[str, Any]]:
    family, width, seed, paula_epochs, bp_epochs = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
    set_thread_caps()

    PER_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PER_MODEL_DIR / f"{family}_N{width}_S{seed}.json"
    if out_file.exists():
        print(f"  [CACHE HIT] {family} N={width} S={seed}", flush=True)
        return family, width, seed, json.loads(out_file.read_text())

    t0 = time.perf_counter()
    data = build_crossdomain_shd_nmnist(seed=seed, epochs_per_task=paula_epochs)

    if family == "PAULA_Unified_CL":
        model, train_meta = train_paula_unified_crossdomain(
            data, width=width, seed=seed, batch_size=64, unsup_epochs=3, max_delay=12
        )
    elif family == "BP_Joint_Sparse":
        model, train_meta = train_bp_joint_sparse_crossdomain(
            data, width=width, seed=seed, epochs=bp_epochs, batch_size=128, l1_spike_weight=0.28, target_mean_spikes=4.2
        )
    else:
        raise ValueError(family)

    t_train = round(time.perf_counter() - t0, 1)
    print(f"  [TRAINED {family:16s} N={width:3d} S={seed}] acc={train_meta['cl_acc']:.1f}% t_train={t_train}s -> running causal surgery & steering...", flush=True)
    ev = UnifiedMultiDomainEvaluator(
        model, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"]
    )
    equiv_err = ev.verify_equivalence(data["X_te_aud"], data["X_te_vis"])
    assert equiv_err < 1e-3, f"Evaluator equivalence check failed: max_diff={equiv_err}"

    inv_metrics, scores = decode_static_memory_inventory(model, ev, d_audio=data["d_audio"], seed=seed)
    surgery = run_surgical_amnesia(ev, scores, n_random_draws=5, seed=seed)
    steering = run_midstream_steering(ev, scores, engram_frac=0.15, n_random_draws=3, seed=seed)

    t_total = round(time.perf_counter() - t0, 1)
    rec: Dict[str, Any] = {
        "family": family,
        "width": int(width),
        "seed": int(seed),
        "train_time_s": t_train,
        "total_time_s": t_total,
        "evaluator_equiv_max_diff": equiv_err,
        "train_meta": train_meta,
        "inventory": inv_metrics,
        "surgery": surgery,
        "steering": steering,
    }
    out_file.write_text(json.dumps(rec, indent=2))

    ts10 = surgery["task_surgery"]["0.10"]
    dm50 = surgery["domain_surgery"]["0.50"]["modes"]["static_ro"]
    st4 = steering["curve"]["4.00"]["static"]
    print(
        f"  DONE [{family:16s} N={width:3d} S={seed}] "
        f"acc={train_meta['cl_acc']:.1f}% (SHD={train_meta['shd_acc']:.1f}%, NM={train_meta['nmnist_acc']:.1f}%) "
        f"sp={inv_metrics['mean_spikes_avg']:.2f} domAUC={inv_metrics['static_ro_dom_auroc']:.2f} "
        f"TaskSR10={ts10['task_selectivity_ratio']:.2f} (tgt={ts10['target_task_drop']:.1f}, same={ts10['same_domain_col_drop']:.1f}, cross={ts10['cross_domain_col_drop']:.1f}) "
        f"Dom50_tgt={dm50['mean_target_drop']:.1f}/col={dm50['mean_other_domain_col_drop']:.1f} "
        f"Steer4={st4['overall_target_flip']:.1f}% (prec={st4['steering_precision']:.1f}%, hijack={st4['cross_domain_hijack_flip']:.1f}%) "
        f"eq={equiv_err:.1e} t={t_total:.1f}s",
        flush=True,
    )
    return family, width, seed, rec


def _ms(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "vals": []}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "vals": arr,
    }


def aggregate_i2a(records: List[Dict[str, Any]], widths: List[int], seeds: List[int], families: List[str]) -> Dict[str, Any]:
    by_key = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}
    for fam in families:
        summary[fam] = {}
        for w in widths:
            rs = [by_key[(fam, w, s)] for s in seeds if (fam, w, s) in by_key]
            if not rs:
                continue
            wsum: Dict[str, Any] = {
                "cl_acc": _ms([r["train_meta"]["cl_acc"] for r in rs]),
                "shd_acc": _ms([r["train_meta"]["shd_acc"] for r in rs]),
                "nmnist_acc": _ms([r["train_meta"]["nmnist_acc"] for r in rs]),
                "cl_forgetting": _ms([r["train_meta"]["cl_forgetting"] for r in rs]),
                "evaluator_equiv_max": float(max(r["evaluator_equiv_max_diff"] for r in rs)),
            }
            inv_keys = [
                "mean_spikes_audio", "mean_spikes_visual", "mean_spikes_avg", "dead_neuron_frac",
                "static_ro_dom_spearman", "static_ro_dom_auroc",
                "static_sens_dom_spearman", "static_sens_dom_auroc",
                "static_stc_dom_spearman", "static_stc_dom_auroc",
                "shuffled_dom_auroc_null",
                "static_engram_jaccard_within_domain", "static_engram_jaccard_cross_domain",
                "engram_cross_domain_separation_ratio",
            ]
            wsum["inventory"] = {k: _ms([r["inventory"][k] for r in rs]) for k in inv_keys}
            wsum["inventory"]["hlop_mean_purity"] = _ms([r["inventory"]["hlop_subspace_inventory"].get("mean_purity") for r in rs])
            wsum["inventory"]["hlop_random_null_purity"] = _ms([r["inventory"]["hlop_subspace_inventory"].get("random_null_purity") for r in rs])
            wsum["inventory"]["hlop_n_tagged"] = _ms([r["inventory"]["hlop_subspace_inventory"].get("n_tagged") for r in rs])

            # Task surgery curve
            ts_sum: Dict[str, Any] = {}
            for fk in rs[0]["surgery"]["task_surgery"].keys():
                ts_sum[fk] = {
                    mk: _ms([r["surgery"]["task_surgery"][fk][mk] for r in rs])
                    for mk in [
                        "target_task_drop", "same_domain_col_drop", "cross_domain_col_drop",
                        "all_other_col_drop", "all_other_abs_change", "random_control_drop",
                        "task_selectivity_ratio", "task_selectivity_ratio_abs",
                        "same_domain_selectivity_ratio", "causal_excess_vs_rand",
                    ]
                }
            wsum["task_surgery"] = ts_sum

            # Domain surgery curve
            ds_sum: Dict[str, Any] = {}
            for fk in rs[0]["surgery"]["domain_surgery"].keys():
                ds_sum[fk] = {
                    "random_control": _ms([r["surgery"]["domain_surgery"][fk]["random_control"]["mean_drop"] for r in rs]),
                    "modes": {},
                }
                for mname in rs[0]["surgery"]["domain_surgery"][fk]["modes"].keys():
                    ds_sum[fk]["modes"][mname] = {
                        mk: _ms([r["surgery"]["domain_surgery"][fk]["modes"][mname][mk] for r in rs])
                        for mk in [
                            "erase_audio_target_drop", "erase_audio_visual_col_drop", "erase_audio_visual_retained",
                            "erase_visual_target_drop", "erase_visual_audio_col_drop", "erase_visual_audio_retained",
                            "mean_target_drop", "mean_other_domain_col_drop",
                            "domain_selectivity_ratio", "domain_excess_vs_rand",
                        ]
                    }
            wsum["domain_surgery"] = ds_sum

            # Recurrent synapse surgery
            if rs[0]["surgery"]["recurrent_synapse_surgery"]:
                wsum["recurrent_synapse_surgery"] = {
                    mk: _ms([r["surgery"]["recurrent_synapse_surgery"][mk] for r in rs])
                    for mk in ["target_task_drop", "other_task_col_drop", "norm_matched_random_drop", "selectivity_ratio", "mean_norm_match_ratio"]
                }

            # Steering curve
            st_sum: Dict[str, Any] = {
                "gain_for_50pct_flip": _ms([r["steering"]["gain_for_50pct_flip"] for r in rs]),
                "extra_spikes_for_50pct_flip": _ms([r["steering"]["extra_spikes_for_50pct_flip"] for r in rs]),
                "curve": {},
            }
            for gk in rs[0]["steering"]["curve"].keys():
                st_sum["curve"][gk] = {
                    "random_control": {
                        mk: _ms([r["steering"]["curve"][gk]["random_control"][mk] for r in rs])
                        for mk in ["within_domain_flip", "cross_domain_hijack_flip", "overall_target_flip", "steering_precision", "extra_spikes", "post_pulse_cosine_recovery"]
                    },
                    "static": {
                        mk: _ms([r["steering"]["curve"][gk]["static"][mk] for r in rs])
                        for mk in [
                            "within_domain_flip", "cross_domain_hijack_flip", "overall_target_flip", "any_flip",
                            "within_domain_precision", "steering_precision", "extra_spikes",
                            "flip_per_extra_spike", "steering_excess_vs_rand", "post_pulse_cosine_recovery",
                        ]
                    },
                }
            wsum["steering"] = st_sum
            summary[fam][str(w)] = wsum

    return {"widths": widths, "seeds": seeds, "families": families, "summary": summary, "records": records}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--paula-epochs", type=int, default=5)
    ap.add_argument("--bp-epochs", type=int, default=18)
    ap.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [
        (fam, int(w), int(s), int(args.paula_epochs), int(args.bp_epochs))
        for fam in args.families
        for w in sorted(args.widths, reverse=True)
        for s in args.seeds
    ]
    print(f"=== [Phase 2A (I2A): {len(jobs)} unified dual-domain models | workers={args.workers}] ===", flush=True)
    records: List[Dict[str, Any]] = []
    if args.workers <= 1:
        for j in jobs:
            _, _, _, rec = _run_job(j)
            records.append(rec)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for _, _, _, rec in ex.map(_run_job, jobs):
                records.append(rec)

    out = aggregate_i2a(records, args.widths, args.seeds, args.families)
    out["total_wall_time_s"] = round(time.perf_counter() - t0, 1)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 2A results -> {RESULTS_PATH} (wall={out['total_wall_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
