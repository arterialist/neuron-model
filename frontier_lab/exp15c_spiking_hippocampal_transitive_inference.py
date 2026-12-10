"""Experiment 15C: 100% Spiking PAULA Hippocampal-Cortical Relational Graph & SWR Consolidation.

100% PAULA+ALERM faithful:
  - 0% backpropagation / autograd
  - 0% SVD or offline whitening
  - 0% Python graph search (BFS/DFS/Dijkstra)
  - 0% item rank labels and 0% digit labels in 0Lbl conditions
  - 0% stored replay data during spontaneous SWR offline sleep consolidation
  - 100% binary {0, 1} spikes in CA3 replay, GABAergic O_stop, cortical O_sr, and NMDA Goal coincidence

Evaluated across 3 seeds [11, 23, 44] on real SHD spoken digits ({0..9}, unseen test speakers)
for BOTH 0%-label `0Lbl_FoldiakEI_SDR` and `LexiconGrounded` substrates:
  Part 1: Zero-Shot 7-Item Asymmetric Transitive Inference (`Algebraic_Online_Replay` vs
          `Geometric_1Step_SWR_Sleep` vs `Control_1Step_No_SWR_Sleep`), including Symbolic Distance
          Effect (SDE), linear latency-distance scaling, and GABAergic O_stop selectivity.
  Part 2: 5-Way Biophysical Causal Lesions (`no_stdp_fwd`, `no_sfa`, `no_stop_gate`,
          `no_auto_attractor`, `no_goal_nmda`).
  Part 3: Disjoint-Graph Bridge Stitching (`(A->B->C)` + `(D->E->F)` then single edge `(C->D)`
          with 0% retraining of original chains -> cross-chain insight in Algebraic & SWR Geometric).
  Part 4: 2D Branching Tree Reachability (`Root->L1->L2`, `Root->R1->R2`: zero-shot 2-hop
          descendants vs cross-branch cousins AUROC).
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
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp15c_spiking_hippocampal_transitive_inference.json"

SUBSTRATE_NAMES = ["0Lbl_FoldiakEI_SDR", "LexiconGrounded"]

TI_MODES = [
    ("Algebraic_Online_Replay", "algebraic", None),
    ("Geometric_1Step_SWR_Sleep", "geometric", None),
    ("Control_1Step_No_SWR_Sleep", "control_1step", None),
]

LESION_SPECS: List[Tuple[str, Optional[str]]] = [
    ("Lesion_No_STDP_Fwd", "no_stdp_fwd"),
    ("Lesion_No_SFA_Stepping", "no_sfa"),
    ("Lesion_No_StopGate", "no_stop_gate"),
    ("Lesion_No_AutoAttractor", "no_auto_attractor"),
    ("Lesion_No_Goal_NMDA", "no_goal_nmda"),
]


def _run_seed_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    """Run all 4 relational graph benchmarks for both substrates on one SHD seed."""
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
    chain: List[int] = rng.permutation(10)[:7].tolist()

    # Train 2 substrates once per seed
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
    print(f"[Seed {seed}] chain={chain} | Pur: 0Lbl={pur_0:.1f}% | Lex={pur_lg:.1f}%", flush=True)

    sub_specs = [
        ("0Lbl_FoldiakEI_SDR", sub_0, True),
        ("LexiconGrounded", sub_lg, False),
    ]

    seed_out: Dict[str, Any] = {name: {} for name, _, _ in sub_specs}

    for sub_name, sub_cur, use_peer in sub_specs:
        hp = SpikingHippocampalPAULAGraph(sub_cur, stop_thresh=0.63, seed=seed)
        S_tr = hp.encode_words_binary_sdr(X_tr, batch_size=64)
        S_te = hp.encode_words_binary_sdr(X_te, batch_size=64)

        def _train_edges(
            edges: Sequence[Tuple[int, int]],
            *,
            epochs: int = 42,
            update_stop: bool = True,
            reset: bool = True,
        ) -> None:
            su_list = [S_tr[tr_by_d[u]] for u, _ in edges]
            sv_list = [S_tr[tr_by_d[v]] for _, v in edges]
            hp.train_adjacent_pairs_online(
                su_list,
                sv_list,
                epochs=epochs,
                n_per_pair=64,
                peer_cleanup=use_peer,
                update_stop=update_stop,
                reset=reset,
                seed=seed + len(edges) * 17,
            )

        # --- Part 1 & Part 2: 7-Item Transitive Inference + SWR Consolidation + 5-Way Lesions ---
        _train_edges([(chain[i], chain[i + 1]) for i in range(6)], epochs=42, update_stop=True, reset=True)
        stop_probs = hp.measure_stop_probs([S_te[te_by_d[d]] for d in chain])
        stop_extra = {
            "o_stop_terminal_prob": float(stop_probs[-1]),
            "o_stop_interior_prob": float(np.mean(stop_probs[:-1])),
        }

        ctrl_res = hp.evaluate_transitive_chain(
            S_te, te_by_d, chain, mode="control_1step", n_hops=6, n_q=40, seed=seed + 11
        )
        ctrl_res.update(stop_extra)
        hp.consolidate_swr_sleep(epochs=45, n_ripples=192, n_hops=6, seed=seed + 22)

        alg_res = hp.evaluate_transitive_chain(
            S_te, te_by_d, chain, mode="algebraic", n_hops=6, n_q=40, seed=seed + 33
        )
        alg_res.update(stop_extra)
        geom_res = hp.evaluate_transitive_chain(
            S_te, te_by_d, chain, mode="geometric", n_hops=6, n_q=40, seed=seed + 44
        )
        geom_res.update(stop_extra)

        ti_res: Dict[str, Dict[str, float]] = {
            "Algebraic_Online_Replay": alg_res,
            "Geometric_1Step_SWR_Sleep": geom_res,
            "Control_1Step_No_SWR_Sleep": ctrl_res,
        }
        lesion_res: Dict[str, Dict[str, float]] = {}
        for lname, lmode in LESION_SPECS:
            lesion_res[lname] = hp.evaluate_transitive_chain(
                S_te, te_by_d, chain, mode="algebraic", n_hops=6, n_q=40, lesion_mode=lmode, seed=seed + 55
            )

        print(
            f"  [S{seed}] {sub_name:18s} TI | Alg NonAdj={alg_res['non_adj_acc']:.1f}% Int={alg_res['interior_acc']:.1f}% r_lat={alg_res['latency_distance_corr']:.2f} "
            f"| SWR-1Step={geom_res['non_adj_acc']:.1f}% (Ctrl={ctrl_res['non_adj_acc']:.1f}%) "
            f"| O_stop term/int={stop_extra['o_stop_terminal_prob']:.2f}/{stop_extra['o_stop_interior_prob']:.2f}",
            flush=True,
        )

        # --- Part 3: Disjoint-Graph Bridge Stitching (C -> D, 0% Retraining of Chain 1/2) ---
        ch6 = chain[:6]
        _train_edges([(ch6[0], ch6[1]), (ch6[1], ch6[2]), (ch6[3], ch6[4]), (ch6[4], ch6[5])], epochs=42, reset=True)

        def _cross_chain_acc(mode: str, q_seed: int) -> float:
            rng_q = np.random.default_rng(q_seed)
            accs: List[float] = []
            for i in (0, 1, 2):
                for j in (3, 4, 5):
                    if i == 2 and j == 3:
                        continue
                    ui = rng_q.choice(te_by_d[ch6[i]], size=40, replace=True)
                    vi = rng_q.choice(te_by_d[ch6[j]], size=40, replace=True)
                    su, sv = S_te[ui], S_te[vi]
                    if mode == "algebraic":
                        sf = hp.run_algebraic_replay_batch(su, sv, n_hops=5)["hit_score"]
                        sr = hp.run_algebraic_replay_batch(sv, su, n_hops=5)["hit_score"]
                    else:
                        sf = hp.run_geometric_1step_batch(su, sv, use_sr=True)["score"]
                        sr = hp.run_geometric_1step_batch(sv, su, use_sr=True)["score"]
                    accs.append(
                        float(((sf > sr).to(torch.float32) + 0.5 * (sf == sr).to(torch.float32)).mean().item()) * 100.0
                    )
            return float(np.mean(accs))

        br_before = _cross_chain_acc("algebraic", seed + 100)
        _train_edges([(ch6[2], ch6[3])], epochs=18, update_stop=True, reset=False)
        br_after_alg = _cross_chain_acc("algebraic", seed + 101)
        hp.consolidate_swr_sleep(epochs=45, n_ripples=192, n_hops=5, seed=seed + 102)
        br_after_geom = _cross_chain_acc("geometric", seed + 103)

        bridge_res = {
            "bridge_before_algebraic_acc": br_before,
            "bridge_after_algebraic_0retrain_acc": br_after_alg,
            "bridge_after_geometric_swr_1step_acc": br_after_geom,
            "insight_gain_alg": br_after_alg - br_before,
            "insight_gain_swr_geom": br_after_geom - br_before,
        }
        print(
            f"  [S{seed}] {sub_name:18s} Bridge | Before={br_before:.1f}% -> AfterAlg(0-ret)={br_after_alg:.1f}% "
            f"-> AfterSWR1Step={br_after_geom:.1f}%",
            flush=True,
        )

        # --- Part 4: 2D Branching Tree Reachability (Root -> L1 -> L2, Root -> R1 -> R2) ---
        root_d, l1_d, l2_d, r1_d, r2_d = chain[:5]
        _train_edges([(root_d, l1_d), (l1_d, l2_d), (root_d, r1_d), (r1_d, r2_d)], epochs=42, reset=True)
        hp.consolidate_swr_sleep(epochs=45, n_ripples=192, n_hops=4, seed=seed + 201)

        reach_pairs = [(root_d, l2_d), (root_d, r2_d)]
        cousin_pairs = [(l1_d, r2_d), (l2_d, r1_d), (r1_d, l2_d), (r2_d, l1_d)]

        def _tree_auroc(mode: str, q_seed: int) -> float:
            rng_t = np.random.default_rng(q_seed)
            pos_s, neg_s = [], []
            for p_list, bucket in ((reach_pairs, pos_s), (cousin_pairs, neg_s)):
                for u_d, v_d in p_list:
                    ui = rng_t.choice(te_by_d[u_d], size=40, replace=True)
                    vi = rng_t.choice(te_by_d[v_d], size=40, replace=True)
                    su, sv = S_te[ui], S_te[vi]
                    sc = (
                        hp.run_algebraic_replay_batch(su, sv, n_hops=4)["hit_score"]
                        if mode == "algebraic"
                        else hp.run_geometric_1step_batch(su, sv, use_sr=True)["score"]
                    )
                    bucket.append(sc.cpu().numpy())
            return float(SymbolicAssemblyPAULASubstrate._binary_auroc(np.concatenate(pos_s), np.concatenate(neg_s)))

        tree_alg_auc = _tree_auroc("algebraic", seed + 301)
        tree_geom_auc = _tree_auroc("geometric", seed + 302)
        tree_res = {
            "tree_2hop_algebraic_auroc": tree_alg_auc,
            "tree_2hop_geometric_swr_auroc": tree_geom_auc,
        }
        print(
            f"  [S{seed}] {sub_name:18s} 2DTree | Descendant_vs_Cousin Alg_AUROC={tree_alg_auc:.3f} | SWR_1Step_AUROC={tree_geom_auc:.3f}",
            flush=True,
        )

        seed_out[sub_name] = {
            "ti": ti_res,
            "lesions": lesion_res,
            "bridge": bridge_res,
            "tree": tree_res,
        }

    dt_seed = time.perf_counter() - t0
    print(f"[Seed {seed}] Completed in {dt_seed:.1f}s", flush=True)
    return seed, seed_out


def run_exp15c() -> Dict[str, Any]:
    from frontier_lab.exp7c_hierarchical_alerm_world_model import summarize_dicts

    t0 = time.perf_counter()
    print(
        f"=== [Exp 15C Spiking Hippocampal-Cortical Relational Graph & SWR Consolidation (3-Worker Parallel)] Seeds={SEEDS} "
        f"(0% backprop, 0% SVD, 0% graph search, 0% rank labels, 0% stored SWR data) ===",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        seed_outputs = list(ex.map(_run_seed_worker, SEEDS))

    out_subs: Dict[str, Any] = {}
    for sub_name in SUBSTRATE_NAMES:
        ti_agg = {
            m_name: summarize_dicts([s_out[sub_name]["ti"][m_name] for _, s_out in sorted(seed_outputs)])
            for m_name, _, _ in TI_MODES
        }
        les_agg = {
            lname: summarize_dicts([s_out[sub_name]["lesions"][lname] for _, s_out in sorted(seed_outputs)])
            for lname, _ in LESION_SPECS
        }
        br_agg = summarize_dicts([s_out[sub_name]["bridge"] for _, s_out in sorted(seed_outputs)])
        tr_agg = summarize_dicts([s_out[sub_name]["tree"] for _, s_out in sorted(seed_outputs)])
        out_subs[sub_name] = {
            "transitive_inference_7item": ti_agg,
            "causal_lesions": les_agg,
            "disjoint_bridge_stitching": br_agg,
            "branching_2d_tree_reachability": tr_agg,
        }

    out = {
        "seeds": SEEDS,
        "substrates": out_subs,
        "total_time_s": round(time.perf_counter() - t0, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved Exp 15C results to {RESULTS_PATH} in {out['total_time_s']}s", flush=True)
    return out


if __name__ == "__main__":
    run_exp15c()
