"""Phase 4B (`I4B`): Direct Causal Sequence Transformer Bonus-Quest Transfer Experiment.

Evaluates 3 matched 2-layer Causal Sequence Transformers (`TF_GELU`, `TF_TopK`, `TF_Refractory`)
across N in {128, 256} x 3 seeds [11, 23, 44] = 18 Transformers on the exact dual-domain SHD + N-MNIST
token stream, PLUS post-hoc inference interventions on frozen `TF_GELU` (`posthoc_topk_20`,
`posthoc_gelu_clamp_15`, `posthoc_relu_clamp_c0`, `posthoc_refractory_c4`) and causal necessity
ablation on trained `TF_Refractory` (`ablate_ref_c0`) to strictly separate:
  (i) competitive k-WTA gating vs.
  (ii) amplitude clamping alone (`c=0, cap=1.5`) vs.
  (iii) PAULA-inspired temporal refractory cooldown (`c=4, cap=1.5`),
alongside Top-K SAE (2x & 4x) decomposability on Layer-2 4-window residual-stream features.
"""

from __future__ import annotations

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

from src.i2a_engine import build_crossdomain_shd_nmnist
from src.i4b_transformer_bridge import (
    eval_transformer_midstream_steering,
    eval_transformer_sae_bridge,
    train_causal_transformer,
)
from src.models import set_thread_caps

WIDTHS = [128, 256]
SEEDS = [11, 23, 44]
MODES = ["gelu", "topk", "refractory"]
GAINS_NATIVE = (4.0, 8.0, 12.0, 16.0)
REF_GAIN = 12.0
PER_DIR = INTERP_DIR / "results" / "per_model_i4b"
OUT_PATH = INTERP_DIR / "results" / "exp_i4b_transformer_transfer.json"


def _ms(vals: Sequence[float]) -> Dict[str, Any]:
    arr = [float(v) for v in vals]
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0}


def main() -> None:
    set_thread_caps()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    PER_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"=== [Phase 4B (I4B): Causal Sequence Transformer Transfer Test | N={WIDTHS} x 3 seeds | device={dev}] ===", flush=True)

    records: List[Dict[str, Any]] = []
    for w in WIDTHS:
        for s in SEEDS:
            data = build_crossdomain_shd_nmnist(seed=s, epochs_per_task=4)
            for mode in MODES:
                cache_file = PER_DIR / f"TF_{mode}_N{w}_S{s}.json"
                if cache_file.exists():
                    rec = json.loads(cache_file.read_text())
                    records.append(rec)
                    print(f"  [CACHE HIT] TF_{mode} N={w} S={s}", flush=True)
                    continue

                tm0 = time.perf_counter()
                model, meta = train_causal_transformer(data, d_model=w, mlp_mode=mode, seed=s, epochs=20, batch_size=128, device=dev)
                steer_native = eval_transformer_midstream_steering(model, data, gains=GAINS_NATIVE, seed=s, device=dev)
                sae_res = eval_transformer_sae_bridge(model, data, seed=s, device=dev)

                posthoc: Dict[str, Any] = {}
                if mode == "gelu":
                    posthoc["posthoc_topk_20"] = eval_transformer_midstream_steering(
                        model, data, override_mode="topk", override_topk_frac=0.20, gains=(REF_GAIN,), seed=s, device=dev
                    )
                    posthoc["posthoc_gelu_clamp_15"] = eval_transformer_midstream_steering(
                        model, data, override_mode="gelu_clamp", override_cap=1.5, gains=(REF_GAIN,), seed=s, device=dev
                    )
                    posthoc["posthoc_relu_clamp_c0"] = eval_transformer_midstream_steering(
                        model, data, override_mode="refractory", override_c_ref=0, override_cap=1.5, gains=(REF_GAIN,), seed=s, device=dev
                    )
                    posthoc["posthoc_refractory_c4"] = eval_transformer_midstream_steering(
                        model, data, override_mode="refractory", override_c_ref=4, override_cap=1.5, gains=(REF_GAIN,), seed=s, device=dev
                    )
                elif mode == "refractory":
                    # Causal necessity ablation: turn off c=4 -> c=0 (keeping identical cap=1.5) on trained TF_Refractory!
                    posthoc["ablate_ref_c0"] = eval_transformer_midstream_steering(
                        model, data, override_mode="refractory", override_c_ref=0, override_cap=1.5, gains=(REF_GAIN,), seed=s, device=dev
                    )

                rec = {
                    "mode": mode,
                    "d_model": int(w),
                    "seed": int(s),
                    "train_meta": meta,
                    "steering": steer_native,
                    "posthoc": posthoc,
                    "sae": sae_res,
                    "elapsed_s": round(time.perf_counter() - tm0, 1),
                }
                cache_file.write_text(json.dumps(rec, indent=2))
                records.append(rec)
                gk = f"{REF_GAIN:.1f}"
                c12 = steer_native["curve"][gk]
                s4 = sae_res["sae"]["4x"]
                extra = ""
                if "posthoc_refractory_c4" in posthoc:
                    pr = posthoc["posthoc_refractory_c4"]
                    pc = posthoc["posthoc_relu_clamp_c0"]
                    pt = posthoc["posthoc_topk_20"]
                    extra = (
                        f" | +TopK: hij={pt['curve'][gk]['cross_hijack']:.1f}%"
                        f" | +Clamp(c=0): acc={pc['cl_acc']:.1f}% hij={pc['curve'][gk]['cross_hijack']:.1f}%"
                        f" | +Ref(c=4): acc={pr['cl_acc']:.1f}% hij={pr['curve'][gk]['cross_hijack']:.1f}%"
                    )
                elif "ablate_ref_c0" in posthoc:
                    ab = posthoc["ablate_ref_c0"]
                    extra = f" | -Ref(c=0): acc={ab['cl_acc']:.1f}% hij={ab['curve'][gk]['cross_hijack']:.1f}% postCos={ab['curve'][gk]['post_pulse_cosine']:.2f}"
                print(
                    f"  DONE [TF_{mode:10s} N={w:3d} S={s}] acc={meta['cl_acc']:.1f}% | "
                    f"12σ: within={c12['within_flip']:.1f}% hijack={c12['cross_hijack']:.1f}% prec={c12['steering_precision']:.1f}% postCos={c12['post_pulse_cosine']:.2f} | "
                    f"SAE4: SI {sae_res['raw_selectivity']['si_mean']:.2f}->{s4['selectivity']['si_mean']:.2f} "
                    f"SR_abs rawSt={sae_res['raw_abl_static']['sr_abs']:.1f} sae4St={s4['ablation_eq_static']['sr_abs']:.1f} FVE={s4['fve']:.3f}{extra} ({rec['elapsed_s']}s)",
                    flush=True,
                )

    gk = f"{REF_GAIN:.1f}"
    by_k = {(r["mode"], r["d_model"], r["seed"]): r for r in records}
    summary: Dict[str, Any] = {}
    for mode in MODES:
        summary[mode] = {}
        for w in WIDTHS:
            rs = [by_k[(mode, w, s)] for s in SEEDS]
            st_sum = {
                gkey: {mk: _ms([r["steering"]["curve"][gkey][mk] for r in rs]) for mk in rs[0]["steering"]["curve"][gkey].keys()}
                for gkey in rs[0]["steering"]["curve"].keys()
            }
            ph_sum: Dict[str, Any] = {}
            for pk in rs[0]["posthoc"].keys():
                ph_sum[pk] = {
                    "cl_acc": _ms([r["posthoc"][pk]["cl_acc"] for r in rs]),
                    "curve_ref": {mk: _ms([r["posthoc"][pk]["curve"][gk][mk] for r in rs]) for mk in rs[0]["posthoc"][pk]["curve"][gk].keys()},
                }
            sae_sum = {
                "raw_si": _ms([r["sae"]["raw_selectivity"]["si_mean"] for r in rs]),
                "raw_static_sr_abs": _ms([r["sae"]["raw_abl_static"]["sr_abs"] for r in rs]),
                "raw_act_sr_abs": _ms([r["sae"]["raw_abl_act"]["sr_abs"] for r in rs]),
                "2x_si": _ms([r["sae"]["sae"]["2x"]["selectivity"]["si_mean"] for r in rs]),
                "2x_fve": _ms([r["sae"]["sae"]["2x"]["fve"] for r in rs]),
                "2x_act_sr_abs": _ms([r["sae"]["sae"]["2x"]["ablation_eq_act"]["sr_abs"] for r in rs]),
                "2x_static_sr_abs": _ms([r["sae"]["sae"]["2x"]["ablation_eq_static"]["sr_abs"] for r in rs]),
                "4x_si": _ms([r["sae"]["sae"]["4x"]["selectivity"]["si_mean"] for r in rs]),
                "4x_fve": _ms([r["sae"]["sae"]["4x"]["fve"] for r in rs]),
                "4x_rec_acc": _ms([r["sae"]["sae"]["4x"]["rec_test_acc"] for r in rs]),
                "4x_act_sr_abs": _ms([r["sae"]["sae"]["4x"]["ablation_eq_act"]["sr_abs"] for r in rs]),
                "4x_static_sr_abs": _ms([r["sae"]["sae"]["4x"]["ablation_eq_static"]["sr_abs"] for r in rs]),
            }
            summary[mode][str(w)] = {
                "cl_acc": _ms([r["train_meta"]["cl_acc"] for r in rs]),
                "steering": st_sum,
                "posthoc": ph_sum,
                "sae": sae_sum,
            }

    out = {
        "widths": WIDTHS,
        "seeds": SEEDS,
        "modes": MODES,
        "gains_native": list(GAINS_NATIVE),
        "ref_gain": REF_GAIN,
        "summary": summary,
        "records": records,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 4B Transformer Transfer -> {OUT_PATH} (wall={out['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
