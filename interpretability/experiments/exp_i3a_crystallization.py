"""Phase 3A (`I3A`): Real-Time Engram Crystallization, Representational Drift, & Causal STC Pinning.

Runs 27 sequential SHD (Audio 0..9) -> N-MNIST (Vision 10..19) trajectories across:
  - Widths N in {128, 256, 384} x 3 seeds [11, 23, 44]
  - 3 families:
      1. PAULA_Unified_CL (intact LC-NE + Frey-Morris STC + HLOP, 0% replay)
      2. Lesion_No_STC_PAULA (identical PAULA connectome & k-WTA & cil_mode, STC/HLOP ablated)
      3. BP_Sequential_Sparse (rate-sparse Backprop RSNN trained sequentially, 0% replay)
Also computes the inference-only `k-WTA` Hijack Firewall Pareto frontier on all 9 final
`PAULA_Unified_CL` models (consumed by Phase 3B Part 2 without duplicating training).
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
from scipy import stats

from src.i2a_engine import build_crossdomain_shd_nmnist
from src.i3a_crystallization import run_crystallization_trajectory
from src.models import set_thread_caps

WIDTHS = [128, 256, 384]
SEEDS = [11, 23, 44]
FAMILIES = ["PAULA_Unified_CL", "Lesion_No_STC_PAULA", "BP_Sequential_Sparse"]

PER_MODEL_DIR = INTERP_DIR / "results" / "per_model_i3a"
RESULTS_PATH = INTERP_DIR / "results" / "exp_i3a_crystallization.json"


def _run_job(args: Tuple[str, int, int, int]) -> Tuple[str, int, int, Dict[str, Any]]:
    family, width, seed, epochs = args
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
    data = build_crossdomain_shd_nmnist(seed=seed, epochs_per_task=epochs)
    rec = run_crystallization_trajectory(
        family,
        data,
        width=width,
        seed=seed,
        epochs_per_task=epochs,
        batch_size=64,
        run_kwta_pareto_at_end=(family == "PAULA_Unified_CL"),
    )
    rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_file.write_text(json.dumps(rec, indent=2))

    fin = rec["final"]
    print(
        f"  DONE [{family:20s} N={width:3d} S={seed}] "
        f"SHD(t5->t10)={rec['t5_shd_acc']:.1f}%->{fin['shd_acc']:.1f}% (forget={fin['shd_forgetting_vs_t5']:+.1f}pp) "
        f"NM={fin['nmnist_acc']:.1f}% | JacSt={fin['shd_static_engram_jaccard_vs_t5']:.3f} "
        f"WroCos={fin['shd_w_ro_cosine_vs_t5']:.3f} RepCos={fin['shd_hidden_rep_cosine_vs_t5']:.3f} "
        f"domAUC={fin['static_ro_dom_auroc']:.3f} t={rec['elapsed_s']:.1f}s",
        flush=True,
    )
    return family, width, seed, rec


def _ms(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n": len(arr),
    }


def aggregate_i3a(records: List[Dict[str, Any]], widths: List[int], seeds: List[int], families: List[str]) -> Dict[str, Any]:
    by_key = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}

    traj_keys = [
        "shd_acc", "nmnist_acc", "all_acc", "seen_acc",
        "static_ro_dom_auroc", "static_stc_dom_auroc", "shd_static_engram_snr",
        "shd_forgetting_vs_t5", "shd_static_engram_jaccard_vs_t5",
        "shd_activity_engram_jaccard_vs_t5", "shd_w_ro_cosine_vs_t5",
        "shd_w_in_cosine_vs_t5", "shd_hidden_rep_cosine_vs_t5",
    ]

    for fam in families:
        summary[fam] = {}
        for w in widths:
            rs = [by_key[(fam, w, s)] for s in seeds if (fam, w, s) in by_key]
            if not rs:
                continue
            by_t: Dict[str, Any] = {}
            for ti in range(11):
                snaps = [r["trajectory"][ti] for r in rs]
                tsum: Dict[str, Any] = {k: _ms([sp.get(k) for sp in snaps]) for k in traj_keys}
                if "causal_ablation_10" in snaps[0]:
                    tsum["causal_ablation_10"] = {
                        ck: _ms([sp["causal_ablation_10"].get(ck) for sp in snaps])
                        for ck in ("target_task_drop", "other_col_drop", "other_abs_change", "task_sr10", "task_sr10_abs", "shd_target_drop", "shd_sr10")
                    }
                by_t[str(ti)] = tsum
            wsum: Dict[str, Any] = {"trajectory": by_t, "t5_shd_acc": _ms([r["t5_shd_acc"] for r in rs])}
            if "kwta_pareto" in rs[0]:
                kp_sum: Dict[str, Any] = {}
                for kf in rs[0]["kwta_pareto"].keys():
                    kp_sum[kf] = {
                        mk: _ms([r["kwta_pareto"][kf][mk] for r in rs])
                        for mk in rs[0]["kwta_pareto"][kf].keys()
                    }
                wsum["kwta_pareto"] = kp_sum
            summary[fam][str(w)] = wsum

    # Predictive law across all records: does Domain-1 static engram stability predict catastrophic forgetting?
    forgets = np.array([r["final"]["shd_forgetting_vs_t5"] for r in records], dtype=float)
    predictive_laws: Dict[str, Any] = {}
    for pred_key in (
        "shd_static_engram_jaccard_vs_t5",
        "shd_activity_engram_jaccard_vs_t5",
        "shd_w_ro_cosine_vs_t5",
        "shd_w_in_cosine_vs_t5",
        "shd_hidden_rep_cosine_vs_t5",
    ):
        x = np.array([r["final"][pred_key] for r in records], dtype=float)
        r_p, p_p = stats.pearsonr(x, forgets)
        r_s, p_s = stats.spearmanr(x, forgets)
        predictive_laws[pred_key] = {
            "pearson_r": float(r_p),
            "r_squared": float(r_p * r_p),
            "pearson_p": float(p_p),
            "spearman_rho": float(r_s),
            "spearman_p": float(p_s),
            "n_models": int(len(records)),
        }

    return {
        "widths": widths,
        "seeds": seeds,
        "families": families,
        "predictive_laws": predictive_laws,
        "summary": summary,
        "records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--widths", nargs="+", type=int, default=WIDTHS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--families", nargs="+", default=FAMILIES)
    args = ap.parse_args()

    t0 = time.perf_counter()
    # Run fastest families & widths cleanly, caching every model
    jobs = [
        (fam, int(w), int(s), int(args.epochs))
        for fam in args.families
        for w in sorted(args.widths, reverse=True)
        for s in args.seeds
    ]
    print(f"=== [Phase 3A (I3A): {len(jobs)} crystallization trajectories | workers={args.workers}] ===", flush=True)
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

    out = aggregate_i3a(records, args.widths, args.seeds, args.families)
    out["total_wall_time_s"] = round(time.perf_counter() - t0, 1)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 3A results -> {RESULTS_PATH} (wall={out['total_wall_time_s']}s)", flush=True)
    print("Predictive Laws vs SHD Forgetting (R^2):", {k: round(v["r_squared"], 4) for k, v in out["predictive_laws"].items()}, flush=True)


if __name__ == "__main__":
    main()
