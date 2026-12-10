"""Experiment 16C: 100% Spiking PAULA Bidirectional Goal-Clamped Desirability Relaxation & Tolman Detouring.

Grounded in frontier NeuroAI research (https://arxiv.org/abs/2609.13219, https://arxiv.org/abs/2608.21814,
https://arxiv.org/abs/2606.28907) and hippocampal VTE reverse theta sweeps (Redish 2016; Foster & Wilson 2006).

100% PAULA+ALERM faithful:
  - 0% backpropagation / autograd
  - 0% SVD or offline whitening
  - 0% Python graph search (BFS/DFS/Dijkstra)
  - 0% rank/graph labels, and 0% digit labels in 0Lbl_FoldiakEI_SDR
  - 100% binary {0, 1} spikes in reverse VTE wavefronts (O_rev) and planned trajectories (O_plan)

Evaluated across 3 seeds [11, 23, 44] on real SHD spoken digits ({0..9}, unseen test speakers)
for BOTH 0%-label `0Lbl_FoldiakEI_SDR` and `LexiconGrounded` substrates:
  Part 1: 2D Depth-3 Binary Tree Reachability AUROC (42 ordered pairs) & Bifurcation Branch Routing
          (Root -> Leaves {3,4,5,6}) + No_BwdDesirability / No_NMDA_Gate causal lesions.
  Part 2: Asymmetric Diamond Optimal Shortest-Path Planning (S->A->G [2 hops] vs S->B->C->D->G [4 hops]),
          averaged across BOTH symmetric branch orientations (100 unseen-speaker queries/seed).
  Part 3: Tolman Zero-Shot Dynamic Obstacle Detouring (BlockShort -> reroute Long B with 0% retraining;
          BlockLong control -> stay Short A; BlockBoth -> safe halt).
  Part 4: 4-Way Biophysical Causal Lesions (`Lesion_No_BwdDesirability`, `Lesion_No_Forward_STDP`,
          `Lesion_No_ObsGABA`, `Lesion_No_NMDA_Gate`).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SEEDS = [11, 23, 44]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp16c_spiking_goal_relaxation_planning.json"
SUBSTRATE_NAMES = ["0Lbl_FoldiakEI_SDR", "LexiconGrounded"]


def _run_seed_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    """Run all 2D tree and asymmetric diamond planning benchmarks on one SHD seed."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

    import numpy as np
    import torch

    torch.set_num_threads(2)

    from frontier_lab.data_loaders import load_shd
    from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
    from frontier_lab.paula_spiking_network import (
        SpikingHippocampalPAULAGraph,
        SymbolicAssemblyPAULASubstrate,
    )

    t0 = time.perf_counter()
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    m_tr = d50["y_train"] < 10
    m_te = d50["y_test"] < 10
    X_tr, y_tr = d50["X_train"][m_tr], d50["y_train"][m_tr]
    X_te, y_te = d50["X_test"][m_te], d50["y_test"][m_te]
    tr_by_d = [np.flatnonzero(y_tr == d) for d in range(10)]
    te_by_d = [np.flatnonzero(y_te == d) for d in range(10)]

    rng = np.random.default_rng(seed)
    perm: List[int] = rng.permutation(10)[:7].tolist()

    sub_0 = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=384,
        n_assemblies=160,
        k_asm=20,
        tau_asm=0.60,
        use_hdp_lpl=True,
        use_ei_decorr=True,
        flat_sdr=True,
        seed=seed,
    )
    sub_0.train_sensory_unsupervised(X_tr, epochs=6, batch_size=64, seed=seed)
    sub_0.train_assemblies_unsupervised(
        X_tr, epochs=12, batch_size=64, jitter=2, multiview_contrastive=False, seed=seed
    )

    sub_lg = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=384,
        n_assemblies=40,
        k_asm=4,
        tau_asm=0.20,
        use_hdp_lpl=True,
        use_ei_decorr=False,
        flat_sdr=False,
        seed=seed,
    )
    sub_lg.train_sensory_unsupervised(X_tr, epochs=4, batch_size=64, seed=seed)
    sub_lg.train_assemblies_grounded(X_tr, y_tr, num_classes=10, epochs=12, batch_size=64, seed=seed)

    pur_0 = _diagnostic_assembly_purity(sub_0, X_te[:600], y_te[:600])
    pur_lg = _diagnostic_assembly_purity(sub_lg, X_te[:600], y_te[:600])
    print(f"[Seed {seed}] perm={perm} | Pur: 0Lbl={pur_0:.1f}% | Lex={pur_lg:.1f}%", flush=True)

    sub_specs = [
        ("0Lbl_FoldiakEI_SDR", sub_0),
        ("LexiconGrounded", sub_lg),
    ]
    seed_out: Dict[str, Any] = {name: {} for name, _ in sub_specs}

    for sub_name, sub_cur in sub_specs:
        hp = SpikingHippocampalPAULAGraph(sub_cur, seed=seed)
        S_tr = hp.encode_words_binary_sdr(X_tr, batch_size=64)
        S_te = hp.encode_words_binary_sdr(X_te, batch_size=64)

        refs: Dict[int, torch.Tensor] = {}
        for d in perm:
            r = S_te[te_by_d[d]].to(device=hp.device, dtype=torch.float32).mean(dim=0)
            refs[d] = r / (r.norm() + 1e-8)

        def _fit_edges(edges: Sequence[Tuple[int, int]], fit_seed: int) -> None:
            hp.train_adjacent_pairs_online(
                [S_tr[tr_by_d[u]] for u, _ in edges],
                [S_tr[tr_by_d[v]] for _, v in edges],
                epochs=60,
                n_per_pair=64,
                peer_cleanup=False,
                update_stop=True,
                reset=True,
                train_reverse=True,
                seed=fit_seed,
            )

        # --- Part 1: 2D Depth-3 Binary Tree Reachability & Bifurcation Routing ---
        t_edges = [
            (perm[0], perm[1]),
            (perm[0], perm[2]),
            (perm[1], perm[3]),
            (perm[1], perm[4]),
            (perm[2], perm[5]),
            (perm[2], perm[6]),
        ]
        _fit_edges(t_edges, seed + 101)

        reach_idx = {(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 3), (1, 4), (2, 5), (2, 6)}
        rng_t = np.random.default_rng(seed + 201)
        pos_sc, neg_sc = [], []
        tree_bin_ok = True
        for ui in range(7):
            for vi in range(7):
                if ui == vi:
                    continue
                su = S_te[rng_t.choice(te_by_d[perm[ui]], size=25, replace=True)]
                sv = S_te[rng_t.choice(te_by_d[perm[vi]], size=25, replace=True)]
                rel = hp.relax_backward_desirability(sv, n_sweeps=2, n_hops=3, seed=seed + 201)
                tree_bin_ok = tree_bin_ok and bool(torch.all((rel["O_rev"] == 0.0) | (rel["O_rev"] == 1.0)).item())
                sc = (su.to(hp.device) * rel["Z_des"]).sum(dim=1).cpu().numpy()
                if (ui, vi) in reach_idx:
                    pos_sc.append(sc)
                else:
                    neg_sc.append(sc)
        tree_auroc = float(
            SymbolicAssemblyPAULASubstrate._binary_auroc(np.concatenate(pos_sc), np.concatenate(neg_sc))
        )

        def _eval_tree_route(rev_lesion: Optional[str] = None, plan_lesion: Optional[str] = None) -> Tuple[float, float, bool]:
            h1_accs, lf_accs = [], []
            ok = True
            for leaf_i, mid_i in [(3, 1), (4, 1), (5, 2), (6, 2)]:
                su = S_te[rng_t.choice(te_by_d[perm[0]], size=40, replace=True)]
                sv = S_te[rng_t.choice(te_by_d[perm[leaf_i]], size=40, replace=True)]
                rel = hp.relax_backward_desirability(sv, n_sweeps=2, n_hops=3, lesion_mode=rev_lesion, seed=seed + 202)
                pl = hp.plan_goal_directed_rollout(
                    su, sv, rel["Z_des"], max_hops=3, lesion_mode=plan_lesion, seed=seed + 202
                )
                ok = ok and bool(torch.all((rel["O_rev"] == 0.0) | (rel["O_rev"] == 1.0)).item())
                ok = ok and bool(torch.all((pl["O_plan"] == 0.0) | (pl["O_plan"] == 1.0)).item())
                s1 = (pl["O_plan"][:, 0] * refs[perm[1]]).sum(dim=1)
                s2 = (pl["O_plan"][:, 0] * refs[perm[2]]).sum(dim=1)
                win = (s1 > s2) if mid_i == 1 else (s2 > s1)
                h1_accs.append(float((win.to(torch.float32) + 0.5 * (s1 == s2).to(torch.float32)).mean().item()) * 100.0)
                lf_accs.append(float((pl["hit_hop"] <= 2.0).to(torch.float32).mean().item()) * 100.0)
            return float(np.mean(h1_accs)), float(np.mean(lf_accs)), ok

        tr_h1, tr_lf, tr_ok1 = _eval_tree_route()
        tr_nr_h1, tr_nr_lf, tr_ok2 = _eval_tree_route(rev_lesion="no_bwd_desirability")
        tr_nn_h1, tr_nn_lf, tr_ok3 = _eval_tree_route(plan_lesion="no_nmda_gate")
        tree_res = {
            "reachability_auroc": tree_auroc,
            "hop1_route_acc": tr_h1,
            "leaf_arrive_acc": tr_lf,
            "lesion_no_bwd_hop1_acc": tr_nr_h1,
            "lesion_no_bwd_leaf_acc": tr_nr_lf,
            "lesion_no_nmda_hop1_acc": tr_nn_h1,
            "lesion_no_nmda_leaf_acc": tr_nn_lf,
            "binary_spikes_ok": 1.0 if (tree_bin_ok and tr_ok1 and tr_ok2 and tr_ok3) else 0.0,
        }
        print(
            f"  [S{seed}] {sub_name:18s} 2DTree | Reach_AUROC={tree_auroc:.3f} Hop1={tr_h1:.1f}% Leaf={tr_lf:.1f}% "
            f"(NoRev={tr_nr_h1:.1f}%, NoNMDA={tr_nn_h1:.1f}%)",
            flush=True,
        )

        # --- Parts 2, 3, 4: Symmetric Asymmetric Diamond + Tolman Detour + 4-Way Lesions ---
        rng_d = np.random.default_rng(seed + 301)
        diam_buckets: Dict[str, List[Dict[str, float]]] = {
            "Diamond_Open": [],
            "Diamond_BlockShort": [],
            "Diamond_BlockLong": [],
            "Diamond_BlockBoth": [],
            "Lesion_No_BwdDesirability": [],
            "Lesion_No_Forward_STDP": [],
            "Lesion_No_ObsGABA": [],
            "Lesion_No_NMDA_Gate": [],
        }

        for oi, (short_n, (b0, b1, b2)) in enumerate([(perm[1], (perm[2], perm[3], perm[4])), (perm[2], (perm[1], perm[3], perm[4]))]):
            S_n, G_n = perm[0], perm[5]
            d_edges = [(S_n, short_n), (short_n, G_n), (S_n, b0), (b0, b1), (b1, b2), (b2, G_n)]
            _fit_edges(d_edges, seed + 400 + oi * 17)

            def _eval_diam(
                block: Tuple[int, ...] = (),
                rev_lesion: Optional[str] = None,
                plan_lesion: Optional[str] = None,
            ) -> Dict[str, float]:
                su = S_te[rng_d.choice(te_by_d[S_n], size=50, replace=True)]
                sg = S_te[rng_d.choice(te_by_d[G_n], size=50, replace=True)]
                ov = [S_te[rng_d.choice(te_by_d[b], size=50, replace=True)] for b in block]
                rel = hp.relax_backward_desirability(
                    sg, obs_list=ov, n_sweeps=3, n_hops=5, lesion_mode=rev_lesion, seed=seed + 500 + oi
                )
                pl = hp.plan_goal_directed_rollout(
                    su, sg, rel["Z_des"], obs_list=ov, max_hops=5, lesion_mode=plan_lesion, seed=seed + 600 + oi
                )
                bin_ok = bool(torch.all((rel["O_rev"] == 0.0) | (rel["O_rev"] == 1.0)).item()) and bool(
                    torch.all((pl["O_plan"] == 0.0) | (pl["O_plan"] == 1.0)).item()
                )
                sS = (pl["O_plan"][:, 0] * refs[short_n]).sum(dim=1)
                sL = (pl["O_plan"][:, 0] * refs[b0]).sum(dim=1)
                p_short = float(((sS > sL).to(torch.float32) + 0.5 * (sS == sL).to(torch.float32)).mean().item()) * 100.0
                arr = float((pl["hit_hop"] <= 5.0).to(torch.float32).mean().item()) * 100.0
                vh = pl["hit_hop"][pl["hit_hop"] <= 5.0]
                mhop = float(vh.mean().item()) if len(vh) > 0 else 6.0
                return {
                    "p_short_pct": p_short,
                    "p_long_pct": 100.0 - p_short,
                    "arrive_g_pct": arr,
                    "mean_hops": mhop,
                    "binary_spikes_ok": 1.0 if bin_ok else 0.0,
                }

            op = _eval_diam()
            bs = _eval_diam(block=(short_n,))
            bl = _eval_diam(block=(b0,))
            bb = _eval_diam(block=(short_n, b0))
            nr = _eval_diam(rev_lesion="no_bwd_desirability")
            nf = _eval_diam(plan_lesion="no_stdp_fwd")
            no = _eval_diam(block=(short_n,), rev_lesion="no_obs_gaba", plan_lesion="no_obs_gaba")
            nn = _eval_diam(plan_lesion="no_nmda_gate")

            diam_buckets["Diamond_Open"].append({
                "p_short_pct": op["p_short_pct"],
                "arrive_g_pct": op["arrive_g_pct"],
                "mean_hops": op["mean_hops"],
                "binary_spikes_ok": op["binary_spikes_ok"],
            })
            diam_buckets["Diamond_BlockShort"].append({
                "p_long_pct": bs["p_long_pct"],
                "arrive_g_pct": bs["arrive_g_pct"],
                "mean_hops": bs["mean_hops"],
                "binary_spikes_ok": bs["binary_spikes_ok"],
            })
            diam_buckets["Diamond_BlockLong"].append({
                "p_short_pct": bl["p_short_pct"],
                "arrive_g_pct": bl["arrive_g_pct"],
                "mean_hops": bl["mean_hops"],
                "binary_spikes_ok": bl["binary_spikes_ok"],
            })
            diam_buckets["Diamond_BlockBoth"].append({
                "arrive_g_pct": bb["arrive_g_pct"],
                "binary_spikes_ok": bb["binary_spikes_ok"],
            })
            diam_buckets["Lesion_No_BwdDesirability"].append({
                "p_short_pct": nr["p_short_pct"],
                "arrive_g_pct": nr["arrive_g_pct"],
            })
            diam_buckets["Lesion_No_Forward_STDP"].append({
                "arrive_g_pct": nf["arrive_g_pct"],
            })
            diam_buckets["Lesion_No_ObsGABA"].append({
                "p_long_pct": no["p_long_pct"],
                "arrive_g_pct": no["arrive_g_pct"],
                "gaba_detour_gain_pct": bs["p_long_pct"] - no["p_long_pct"],
            })
            diam_buckets["Lesion_No_NMDA_Gate"].append({
                "p_short_pct": nn["p_short_pct"],
                "arrive_g_pct": nn["arrive_g_pct"],
            })

        diam_avg = {
            k: {mk: float(np.mean([row[mk] for row in rows])) for mk in rows[0].keys()}
            for k, rows in diam_buckets.items()
        }
        diam_avg["Diamond_Open"]["binary_spikes_ok"] = min(r["binary_spikes_ok"] for r in diam_buckets["Diamond_Open"])
        diam_avg["Diamond_BlockShort"]["binary_spikes_ok"] = min(r["binary_spikes_ok"] for r in diam_buckets["Diamond_BlockShort"])

        op_m = diam_avg["Diamond_Open"]
        bs_m = diam_avg["Diamond_BlockShort"]
        bl_m = diam_avg["Diamond_BlockLong"]
        bb_m = diam_avg["Diamond_BlockBoth"]
        no_m = diam_avg["Lesion_No_ObsGABA"]
        print(
            f"  [S{seed}] {sub_name:18s} Diam   | Open Short={op_m['p_short_pct']:.1f}% Arr={op_m['arrive_g_pct']:.1f}% h={op_m['mean_hops']:.2f} "
            f"| BlkS Long={bs_m['p_long_pct']:.1f}% Arr={bs_m['arrive_g_pct']:.1f}% h={bs_m['mean_hops']:.2f} "
            f"| BlkL Short={bl_m['p_short_pct']:.1f}% | BlkB Arr={bb_m['arrive_g_pct']:.1f}% "
            f"| NoObs={no_m['p_long_pct']:.1f}%",
            flush=True,
        )

        seed_out[sub_name] = {
            "tree_2d_depth3": tree_res,
            "diamond_and_tolman_detour": {
                k: diam_avg[k]
                for k in ("Diamond_Open", "Diamond_BlockShort", "Diamond_BlockLong", "Diamond_BlockBoth")
            },
            "causal_lesions": {
                k: diam_avg[k]
                for k in ("Lesion_No_BwdDesirability", "Lesion_No_Forward_STDP", "Lesion_No_ObsGABA", "Lesion_No_NMDA_Gate")
            },
        }

    dt_seed = time.perf_counter() - t0
    print(f"[Seed {seed}] Completed in {dt_seed:.1f}s", flush=True)
    return seed, seed_out


def run_exp16c() -> Dict[str, Any]:
    from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts

    t0 = time.perf_counter()
    print(
        f"=== [Exp 16C Spiking PAULA Bidirectional Desirability Planning & Tolman Detour (3-Worker Parallel)] Seeds={SEEDS} "
        f"(0% backprop, 0% SVD, 0% graph search, 0% rank/graph labels, 100% binary spikes) ===",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        seed_outputs = list(ex.map(_run_seed_worker, SEEDS))

    out_subs: Dict[str, Any] = {}
    for sub_name in SUBSTRATE_NAMES:
        ordered = [s_out[sub_name] for _, s_out in sorted(seed_outputs)]
        tree_agg = summarize_dicts([s["tree_2d_depth3"] for s in ordered])
        diam_keys = ("Diamond_Open", "Diamond_BlockShort", "Diamond_BlockLong", "Diamond_BlockBoth")
        diam_agg = {
            k: summarize_dicts([s["diamond_and_tolman_detour"][k] for s in ordered]) for k in diam_keys
        }
        les_keys = ("Lesion_No_BwdDesirability", "Lesion_No_Forward_STDP", "Lesion_No_ObsGABA", "Lesion_No_NMDA_Gate")
        les_agg = {
            k: summarize_dicts([s["causal_lesions"][k] for s in ordered]) for k in les_keys
        }
        out_subs[sub_name] = {
            "tree_2d_depth3": tree_agg,
            "diamond_and_tolman_detour": diam_agg,
            "causal_lesions": les_agg,
        }

    out = {
        "seeds": SEEDS,
        "substrates": out_subs,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 16C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp16c()
