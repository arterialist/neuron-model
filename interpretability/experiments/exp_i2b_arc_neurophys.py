"""Phase 2B (`I2B`): Live Closed-Loop Neurophysiology, Real-Time Causal Steering, & Mechanistic Diagnosis on PAULA ARC-AGI-3 (`v12`).

Runs strictly blind on Dev curriculum games (ez01, ez02, ez03, ez04, ul01, gp01) across 3 seeds [11, 23, 44]:
  1. Real-Time Pre-Motor Intent & CA1 Novelty Decoding from raw FastPAULAConnectome spikes
     (strict chronological 60/40 split vs shuffled null & 1-step lag persistence baseline).
  2. Live Closed-Loop "Silicon Lab Rat" Causal Steering + Reversibility:
     - 4-neuron `ppc_dir` minimal current pulse (0.11% of brain) vs norm-matched random 4-neuron control
     - 1-neuron `colliculus` minimal current pulse (0.026% of brain) vs norm-matched random 1-neuron control
     - Exact norm-preserving surgical permutation of online-learned Jacobian `W_jac` + restoration check
       vs L2-norm-matched random synaptic edit.
  3. Mechanistic Diagnosis of `Intact_v12` vs `Reflex_Clock_v12` vs `No_Counterfactual_v12` vs
     `Clock_Shielded_v12` (causal probe shielding `M_vector` & `a_sfa` from clock-dilution during
     internal deliberation ticks!).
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

from src.i2b_arc_neurophys import DEV_NEURO_GAMES, run_neurophys_episode

SEEDS = [11, 23, 44]
RESULTS_PATH = INTERP_DIR / "results" / "exp_i2b_arc_neurophys.json"

CONDITIONS: List[Tuple[str, str, bool, bool]] = [
    # (name, lesion_mode, clock_shield_delib, run_counterfactual_steering)
    ("Intact_v12", "none", False, True),
    ("Reflex_Clock_v12", "reflex_clock", False, True),
    ("No_Counterfactual_v12", "no_counterfactual_rollout", False, False),
    ("Clock_Shielded_v12", "none", True, False),
]


def _worker(args: Tuple[str, str, bool, bool, int, int]) -> Tuple[str, int, List[Dict[str, Any]]]:
    cond_name, lesion_mode, shield, do_steer, seed, max_actions = args
    os.environ["OMP_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    eps = []
    for spec in DEV_NEURO_GAMES:
        r = run_neurophys_episode(
            spec,
            lesion_mode=lesion_mode,
            seed=seed,
            max_actions=max_actions,
            clock_shield_delib=shield,
            run_counterfactual_steering=do_steer,
            steer_every=6,
        )
        eps.append(r)
    print(
        f"  DONE [{cond_name:22s} S={seed}] "
        f"lvls={np.mean([e['levels_completed'] for e in eps]):.2f} "
        f"uniq={np.mean([e['unique_frames'] for e in eps]):.1f} "
        f"M_coll={np.mean([e['physiology']['m_vector_at_colliculus_mean'] for e in eps]):.4f} "
        f"SFA_coll={np.mean([e['physiology']['sfa_at_colliculus_mean'] for e in eps]):.4f} "
        f"SFA_mot={np.mean([e['physiology']['sfa_at_motor_mean'] for e in eps]):.4f}",
        flush=True,
    )
    return cond_name, seed, eps


def _ms(vals: Sequence[Any]) -> Dict[str, Any]:
    arr = [float(v) for v in vals if v is not None]
    if not arr:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n": len(arr),
    }


def aggregate_condition(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    phys_keys = list(episodes[0]["physiology"].keys())
    phys_sum = {k: _ms([e["physiology"][k] for e in episodes]) for k in phys_keys}

    pm_eps = [e["decoding"]["pre_motor_action"] for e in episodes if e["decoding"].get("pre_motor_action", {}).get("valid")]
    ca1_eps = [e["decoding"]["ca1_novelty"] for e in episodes if "ca1_novelty" in e["decoding"]]

    dec_sum = {
        "pre_motor_action": {
            "acc": _ms([d["acc"] for d in pm_eps]),
            "bal_acc": _ms([d["bal_acc"] for d in pm_eps]),
            "macro_f1": _ms([d["macro_f1"] for d in pm_eps]),
            "shuffled_bal_acc": _ms([d["shuffled_bal_acc"] for d in pm_eps]),
            "lag1_persistence_bal_acc": _ms([d["lag1_persistence_bal_acc"] for d in pm_eps]),
            "lag1_persistence_acc": _ms([d["lag1_persistence_acc"] for d in pm_eps]),
            "switch_only_acc": _ms([d.get("switch_only_acc") for d in pm_eps]),
        },
        "ca1_novelty": {
            "auroc": _ms([d["auroc"] for d in ca1_eps]),
            "shuffled_auroc": _ms([d["shuffled_auroc"] for d in ca1_eps]),
            "ca1_new_mean": _ms([d["ca1_new_mean"] for d in ca1_eps]),
            "ca1_rep_mean": _ms([d["ca1_rep_mean"] for d in ca1_eps]),
            "ca1_new_minus_rep": _ms([d["ca1_new_minus_rep"] for d in ca1_eps]),
        },
    }

    steer_sum = None
    st_eps = [e["steering"] for e in episodes if e.get("steering") is not None]
    if st_eps:
        def _weighted_pool(section: str, subkey: str, metric: str) -> Dict[str, Any]:
            tot_sum = 0.0
            tot_n = 0
            ep_means = []
            for s in st_eps:
                d = s[section][subkey][metric] if subkey else s[section][metric]
                if d["n"] > 0 and d["mean"] is not None:
                    tot_sum += d["mean"] * d["n"]
                    tot_n += d["n"]
                    ep_means.append(d["mean"])
            return {
                "trial_weighted_mean": float(tot_sum / tot_n) if tot_n > 0 else None,
                "total_trials": int(tot_n),
                "episode_mean": float(np.mean(ep_means)) if ep_means else None,
                "episode_std": float(np.std(ep_means, ddof=1)) if len(ep_means) > 1 else 0.0,
            }

        steer_sum = {
            "ppc_dir_pulse": {
                gk: {m: _weighted_pool("ppc_dir_pulse", gk, m) for m in ("tgt_flip", "any_flip", "rnd_tgt_flip", "rnd_any_flip", "rev_match")}
                for gk in ("0.5", "1.0", "2.0", "4.0")
            },
            "colliculus_1neuron_pulse": {
                gk: {m: _weighted_pool("colliculus_1neuron_pulse", gk, m) for m in ("pixel_hijack", "ppc_reorient", "action_flip", "rnd_pixel_hijack", "rnd_action_flip")}
                for gk in ("0.5", "1.0", "2.0", "4.0")
            },
            "wjac_surgical_swap": {
                m: _weighted_pool("wjac_surgical_swap", "", m)
                for m in ("swap_target_flip", "swap_any_flip", "swap_coll_unchanged", "restore_exact_match", "rnd_norm_matched_flip")
            },
        }

    return {
        "n_episodes": len(episodes),
        "levels_completed": _ms([e["levels_completed"] for e in episodes]),
        "solve_rate": _ms([100.0 if e["won"] else 0.0 for e in episodes]),
        "unique_frames": _ms([e["unique_frames"] for e in episodes]),
        "total_actions": _ms([e["total_actions"] for e in episodes]),
        "decoding": dec_sum,
        "physiology": phys_sum,
        "steering": steer_sum,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-actions", type=int, default=140)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    t0 = time.perf_counter()
    jobs = [
        (cname, lmode, shield, do_steer, int(s), int(args.max_actions))
        for cname, lmode, shield, do_steer in CONDITIONS
        for s in args.seeds
    ]
    print(f"=== [Phase 2B (I2B): {len(jobs)} condition-seed suites x {len(DEV_NEURO_GAMES)} Dev games | workers={args.workers}] ===", flush=True)

    by_cond: Dict[str, List[Dict[str, Any]]] = {c[0]: [] for c in CONDITIONS}
    if args.workers <= 1:
        for j in jobs:
            cname, _s, eps = _worker(j)
            by_cond[cname].extend(eps)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for cname, _s, eps in ex.map(_worker, jobs):
                by_cond[cname].extend(eps)

    out = {
        "games": [g.game_id for g in DEV_NEURO_GAMES],
        "seeds": args.seeds,
        "max_actions": int(args.max_actions),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": {cname: aggregate_condition(eps) for cname, eps in by_cond.items()},
        "episodes": by_cond,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Phase 2B results -> {RESULTS_PATH} (wall={out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
