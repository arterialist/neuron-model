"""Phase 3B (`I3B`): Quantitative Bridge to LLM MechInterp — Top-K SAEs & the k-WTA Hijack Firewall.

Part 1 (`--part sae`):
  Loads ALL 36 saved Phase 1B SHD checkpoints (PAULA, BP_Std, BP_Sparse x N in {128,256,384,512} x 3 seeds),
  trains matched Top-K SAEs (2x & 4x expansion) strictly on `train` split (on Apple MPS GPU if available),
  and measures out-of-sample monosemanticity unlock + error-preserving causal ablation selectivity
  against Raw Activity, Raw Static Weights (zero data), and Phase 1B somatic causal benchmarks.

Part 2 (`--part firewall`):
  Maps the exact Precision-Steerability-Robustness Pareto frontier of `k-WTA` (`k_frac in {0.10, 0.20, 0.35, 0.50, 1.00}`):
    - Trains `BP_Joint_Sparse` (N in {128, 256, 384} x 3 seeds) and applies post-hoc somatic `k-WTA` gates;
    - Merges `PAULA_Unified_CL` `k-WTA` sweeps computed at `t=10` in `per_model_i3a/` (zero duplicate PAULA training!).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

INTERP_DIR = Path(__file__).resolve().parents[1]
if str(INTERP_DIR) not in sys.path:
    sys.path.insert(0, str(INTERP_DIR))

import numpy as np
import torch

from src.i2a_engine import build_crossdomain_shd_nmnist, train_bp_joint_sparse_crossdomain
from src.i3a_crystallization import run_kwta_pareto_sweep
from src.i3b_sae_and_firewall import evaluate_model_sae_bridge
from src.models import load_bp_checkpoint, load_paula_checkpoint, load_shd_cached, set_thread_caps

CKPT_DIR = INTERP_DIR / "checkpoints"
PER_SAE_DIR = INTERP_DIR / "results" / "per_model_i3b_sae"
PER_FW_DIR = INTERP_DIR / "results" / "per_model_i3b_firewall"
PER_I3A_DIR = INTERP_DIR / "results" / "per_model_i3a"
SAE_RESULTS_PATH = INTERP_DIR / "results" / "exp_i3b_sae_bridge.json"
FW_RESULTS_PATH = INTERP_DIR / "results" / "exp_i3b_kwta_firewall.json"

WIDTHS_SHD = [128, 256, 384, 512]
WIDTHS_CL = [128, 256, 384]
SEEDS = [11, 23, 44]
FAMILIES_SHD = ["PAULA", "BP_Std", "BP_Sparse"]


def _ms(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n": len(arr),
    }


def run_sae_part() -> Dict[str, Any]:
    set_thread_caps()
    PER_SAE_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = load_shd_cached(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]

    # Load Phase 1B somatic reference for direct side-by-side comparison
    i1b_path = INTERP_DIR / "results" / "exp_i1_backprop_comparison.json"
    i1b_by_key = {}
    if i1b_path.exists():
        i1b = json.loads(i1b_path.read_text())
        i1b_by_key = {(r["family"], r["width"], r["seed"]): r for r in i1b["records"]}

    t0 = time.perf_counter()
    print(f"=== [Phase 3B Part 1 (SAE Bridge): 36 models x (2x, 4x Top-K SAE) | device={dev}] ===", flush=True)
    records: List[Dict[str, Any]] = []
    for fam in FAMILIES_SHD:
        for w in WIDTHS_SHD:
            for s in SEEDS:
                out_file = PER_SAE_DIR / f"{fam}_N{w}_S{s}.json"
                if out_file.exists():
                    rec = json.loads(out_file.read_text())
                    print(f"  [CACHE HIT] {fam} N={w} S={s}", flush=True)
                    records.append(rec)
                    continue

                ckpt = CKPT_DIR / f"{fam}_N{w}_S{s}.pt"
                if fam == "PAULA":
                    model, _ = load_paula_checkpoint(ckpt)
                else:
                    model, _ = load_bp_checkpoint(ckpt)

                res = evaluate_model_sae_bridge(model, X_tr, y_tr, X_te, y_te, expansions=(2, 4), seed=s, device=dev)
                rec = {"family": fam, "width": int(w), "seed": int(s), **res}
                if (fam, w, s) in i1b_by_key:
                    r1 = i1b_by_key[(fam, w, s)]
                    rec["phase1b_somatic_sr10_static"] = r1["ablation"]["curve"]["0.10"]["static"]["selectivity_ratio"]
                    rec["phase1b_somatic_sr10_static_abs"] = r1["ablation"]["curve"]["0.10"]["static"]["selectivity_ratio_abs"]
                    rec["phase1b_somatic_sr10_activity"] = r1["ablation"]["curve"]["0.10"]["activity"]["selectivity_ratio"]

                out_file.write_text(json.dumps(rec, indent=2))
                records.append(rec)
                s2, s4 = res["sae"]["2x"], res["sae"]["4x"]
                print(
                    f"  DONE [{fam:9s} N={w:3d} S={s}] acc={res['base_test_acc']:.1f}% | "
                    f"SI: raw={res['raw_selectivity']['si_mean']:.3f} -> 2x={s2['selectivity']['si_mean']:.3f} -> 4x={s4['selectivity']['si_mean']:.3f} | "
                    f"SR_abs: rawSt={res['raw_ablation_static']['sr_abs']:.2f} rawAc={res['raw_ablation_activity']['sr_abs']:.2f} "
                    f"sae2Ac={s2['ablation_eq_count_activity']['sr_abs']:.2f} sae4Ac={s4['ablation_eq_count_activity']['sr_abs']:.2f} "
                    f"sae4St={s4['ablation_eq_count_static']['sr_abs']:.2f} | FVE4={s4['fve']:.3f} rec4={s4['rec_test_acc']:.1f}%",
                    flush=True,
                )

    by_key = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}
    for fam in FAMILIES_SHD:
        summary[fam] = {}
        for w in WIDTHS_SHD:
            rs = [by_key[(fam, w, s)] for s in SEEDS]
            wsum: Dict[str, Any] = {
                "base_test_acc": _ms([r["base_test_acc"] for r in rs]),
                "phase1b_somatic_sr10_static": _ms([r.get("phase1b_somatic_sr10_static") for r in rs]),
                "phase1b_somatic_sr10_static_abs": _ms([r.get("phase1b_somatic_sr10_static_abs") for r in rs]),
                "raw_si": _ms([r["raw_selectivity"]["si_mean"] for r in rs]),
                "raw_mono05": _ms([r["raw_selectivity"]["mono_frac_si05"] for r in rs]),
                "raw_keff": _ms([r["raw_selectivity"]["keff_mean"] for r in rs]),
                "raw_static_sr": _ms([r["raw_ablation_static"]["sr"] for r in rs]),
                "raw_static_sr_abs": _ms([r["raw_ablation_static"]["sr_abs"] for r in rs]),
                "raw_static_tgt": _ms([r["raw_ablation_static"]["target_drop"] for r in rs]),
                "raw_static_col": _ms([r["raw_ablation_static"]["col_drop"] for r in rs]),
                "raw_act_sr": _ms([r["raw_ablation_activity"]["sr"] for r in rs]),
                "raw_act_sr_abs": _ms([r["raw_ablation_activity"]["sr_abs"] for r in rs]),
                "raw_act_tgt": _ms([r["raw_ablation_activity"]["target_drop"] for r in rs]),
                "sae": {},
            }
            for ek in ("2x", "4x"):
                wsum["sae"][ek] = {
                    "fve": _ms([r["sae"][ek]["fve"] for r in rs]),
                    "rec_test_acc": _ms([r["sae"][ek]["rec_test_acc"] for r in rs]),
                    "dead_frac": _ms([r["sae"][ek]["selectivity"]["dead_frac"] for r in rs]),
                    "si": _ms([r["sae"][ek]["selectivity"]["si_mean"] for r in rs]),
                    "si_gain_vs_raw": _ms([r["sae"][ek]["si_gain_vs_raw"] for r in rs]),
                    "mono05": _ms([r["sae"][ek]["selectivity"]["mono_frac_si05"] for r in rs]),
                    "keff": _ms([r["sae"][ek]["selectivity"]["keff_mean"] for r in rs]),
                    "eq_act_tgt": _ms([r["sae"][ek]["ablation_eq_count_activity"]["target_drop"] for r in rs]),
                    "eq_act_col": _ms([r["sae"][ek]["ablation_eq_count_activity"]["col_drop"] for r in rs]),
                    "eq_act_sr": _ms([r["sae"][ek]["ablation_eq_count_activity"]["sr"] for r in rs]),
                    "eq_act_sr_abs": _ms([r["sae"][ek]["ablation_eq_count_activity"]["sr_abs"] for r in rs]),
                    "eq_act_en": _ms([r["sae"][ek]["ablation_eq_count_activity"]["ablated_energy_frac"] for r in rs]),
                    "eq_static_tgt": _ms([r["sae"][ek]["ablation_eq_count_static"]["target_drop"] for r in rs]),
                    "eq_static_col": _ms([r["sae"][ek]["ablation_eq_count_static"]["col_drop"] for r in rs]),
                    "eq_static_sr": _ms([r["sae"][ek]["ablation_eq_count_static"]["sr"] for r in rs]),
                    "eq_static_sr_abs": _ms([r["sae"][ek]["ablation_eq_count_static"]["sr_abs"] for r in rs]),
                    "pct10_act_sr_abs": _ms([r["sae"][ek]["ablation_10pct_active_activity"]["sr_abs"] for r in rs]),
                }
            summary[fam][str(w)] = wsum

    out = {
        "widths": WIDTHS_SHD,
        "seeds": SEEDS,
        "families": FAMILIES_SHD,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "records": records,
    }
    SAE_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAE_RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved Phase 3B SAE Bridge -> {SAE_RESULTS_PATH} (wall={out['elapsed_s']}s)", flush=True)
    return out


def run_firewall_part() -> Dict[str, Any]:
    set_thread_caps()
    PER_FW_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print("=== [Phase 3B Part 2 (k-WTA Hijack Firewall Pareto): BP_Joint_Sparse + PAULA_Unified_CL] ===", flush=True)

    records: List[Dict[str, Any]] = []
    # 1. BP_Joint_Sparse post-hoc k-WTA gate sweep across N in {128, 256, 384} x 3 seeds
    for w in WIDTHS_CL:
        for s in SEEDS:
            out_file = PER_FW_DIR / f"BP_Joint_Sparse_N{w}_S{s}.json"
            if out_file.exists():
                rec = json.loads(out_file.read_text())
                print(f"  [CACHE HIT] BP_Joint_Sparse N={w} S={s}", flush=True)
                records.append(rec)
                continue
            data = build_crossdomain_shd_nmnist(seed=s, epochs_per_task=4)
            model, meta = train_bp_joint_sparse_crossdomain(
                data, width=w, seed=s, epochs=18, batch_size=128, l1_spike_weight=0.28, target_mean_spikes=4.2
            )
            pareto = run_kwta_pareto_sweep(model, data, seed=s)
            rec = {"family": "BP_Joint_Sparse", "width": int(w), "seed": int(s), "train_meta": meta, "kwta_pareto": pareto}
            out_file.write_text(json.dumps(rec, indent=2))
            records.append(rec)
            p100, p20 = pareto["1.00"], pareto["0.20"]
            print(
                f"  DONE [BP_Joint_Sparse  N={w:3d} S={s}] "
                f"k=100%: acc={p100['cl_acc']:.1f}% hijack={p100['steer6_cross_hijack']:.1f}% within={p100['steer6_within_flip']:.1f}% -> "
                f"k=20%: acc={p20['cl_acc']:.1f}% hijack={p20['steer6_cross_hijack']:.1f}% within={p20['steer6_within_flip']:.1f}%",
                flush=True,
            )

    # 2. Merge PAULA_Unified_CL k-WTA sweeps from per_model_i3a/ (zero duplicate training!)
    for w in WIDTHS_CL:
        for s in SEEDS:
            p_file = PER_I3A_DIR / f"PAULA_Unified_CL_N{w}_S{s}.json"
            if p_file.exists():
                d_p = json.loads(p_file.read_text())
                if "kwta_pareto" in d_p:
                    records.append({
                        "family": "PAULA_Unified_CL",
                        "width": int(w),
                        "seed": int(s),
                        "kwta_pareto": d_p["kwta_pareto"],
                    })

    by_key = {(r["family"], r["width"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}
    for fam in ("PAULA_Unified_CL", "BP_Joint_Sparse"):
        summary[fam] = {}
        for w in WIDTHS_CL:
            rs = [by_key[(fam, w, s)] for s in SEEDS if (fam, w, s) in by_key]
            if not rs:
                continue
            kp_sum: Dict[str, Any] = {}
            for kf in rs[0]["kwta_pareto"].keys():
                kp_sum[kf] = {mk: _ms([r["kwta_pareto"][kf][mk] for r in rs]) for mk in rs[0]["kwta_pareto"][kf].keys()}
            summary[fam][str(w)] = kp_sum

    out = {
        "widths": WIDTHS_CL,
        "seeds": SEEDS,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "records": records,
    }
    FW_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FW_RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved Phase 3B k-WTA Firewall -> {FW_RESULTS_PATH} (wall={out['elapsed_s']}s)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("sae", "firewall", "all"), default="all")
    args = ap.parse_args()
    if args.part in ("sae", "all"):
        run_sae_part()
    if args.part in ("firewall", "all"):
        run_firewall_part()


if __name__ == "__main__":
    main()
