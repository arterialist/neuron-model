"""Single Unified PAULAConnectome 3-Seed Real-Dataset Verification (`exp19`).

Verifies the Single Unified PAULA Connectome Standard across ALL 4 brain circuits:
  1. `PAULASpikingNetwork`: `hidden_0`, `readout`, `acc_err`, `lcne` hosted inside ONE `self.connectome`
     stepping on ONE clock (`acc_err -> lcne -> W_mod -> hidden.M_vector -> step_hlop_stc_neuromod`).
  2. `SymbolicAssemblyPAULASubstrate`: Stage-2 E-I assembly sheet hosted inside ONE `self.connectome`.
  3. `PurePAULAHippocampalCircuit`: `obs_gaba`, `ca3_rev`, `ca3_fwd`, `ca3_auto`, `goal_det` (plus fused `sym`)
     hosted inside ONE `self.connectome` on ONE global clock.
  4. `SpikingCognitivePAULACircuit`: `phase`, `wm`, `coinc`, `rel_3/6`, `acc_pos/neg_3/6`, `pfc` hosted inside
     ONE `self.connectome` stepping on ONE clock (`acc -> W_mod -> pfc.M_vector`).

Evaluates across 3 parallel seeds [11, 23, 44]:
  Part A: Real Continual Learning (SHD 10-task 20-cls, SHD Var[2,4,2,2], SHD Var[1,3,2,4], N-MNIST 5-task)
  Part B: Real Unseen-Speaker SHD Hippocampus (`LexiconGrounded` A=40, k=4 & `0Lbl_CausalStreaming_SpikingEI`
          A=320, k=24): 2D Tree, Symmetric Diamond (`T_rev=16`, `T_plan=72`, 4-way lesions), & 7-TI + SWR sleep
  Part C: Real Unseen-Speaker SHD Stage-3 Grammar (`ABBA` vs `ABAB` zero-shot MMN + lesions) & Cue-Free
          `ABA <-> ABB` `M_stress` Rule Switching (+ `no_acc_m_stress` lesion)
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
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp19_unified_connectome_verification.json"
CONDITIONS = ["LexiconGrounded", "0Lbl_CausalStreaming_SpikingEI"]


def _make_pure_cl_net(in_dim: int, num_classes: int, max_delay: int, seed: int):
    from frontier_lab.exp10d_disjoint_assembly_continual import _make_cil_net_v10
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    base = _make_cil_net_v10(
        "CL8_LiveHidden_DisjointAssemblyRecruit",
        in_dim=in_dim,
        num_classes=num_classes,
        max_delay=max_delay,
        seed=seed,
    )
    kw = dict(vars(base.cfg))
    kw["hlop_subspace_dim"] = 24
    kw["hlop_eta"] = 0.04
    kw["hlop_proj_strength"] = 0.80
    kw["hlop_online_streaming"] = True
    kw["auto_sleep_enabled"] = True
    cfg = PAULASpikingConfig(**kw)
    return PAULASpikingNetwork(in_dim, [256], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)


def _run_seed_worker(seed: int) -> Tuple[int, Dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

    import numpy as np
    import torch

    torch.set_num_threads(2)

    from frontier_lab.data_loaders import load_nmnist, load_shd
    from frontier_lab.paula_spiking_network import (
        PAULAConnectome,
        PurePAULAHippocampalCircuit,
        SpikingCognitivePAULACircuit,
        SymbolicAssemblyPAULASubstrate,
    )

    t0 = time.perf_counter()

    # Load real datasets
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    d_nm = load_nmnist(n_bins=30, max_per_class=400, seed=seed)

    # =========================================================================
    # Part A: Real Continual Learning (Unified PAULAConnectome LC-NE + STC HLOP)
    # =========================================================================
    cl_results: Dict[str, Dict[str, Any]] = {}
    m_tr10 = d50["y_train"] < 10
    m_te10 = d50["y_test"] < 10

    cl_benchmarks = [
        (
            "SHD_10task",
            d50["X_train"],
            d50["y_train"],
            d50["X_test"],
            d50["y_test"],
            20,
            12,
            [[2 * t, 2 * t + 1] for t in range(10)],
            6,
        ),
        (
            "SHD_Var2422",
            d50["X_train"][m_tr10],
            d50["y_train"][m_tr10],
            d50["X_test"][m_te10],
            d50["y_test"][m_te10],
            10,
            12,
            [[0, 1], [2, 3, 4, 5], [6, 7], [8, 9]],
            6,
        ),
        (
            "SHD_Var1324",
            d50["X_train"][m_tr10],
            d50["y_train"][m_tr10],
            d50["X_test"][m_te10],
            d50["y_test"][m_te10],
            10,
            12,
            [[0], [1, 2, 3], [4, 5], [6, 7, 8, 9]],
            6,
        ),
        (
            "NMNIST_5task",
            d_nm["X_train"],
            d_nm["y_train"],
            d_nm["X_test"],
            d_nm["y_test"],
            10,
            8,
            [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
            5,
        ),
    ]

    for b_idx, (b_name, X_btr, y_btr, X_bte, y_bte, n_cls, max_d, splits, epochs) in enumerate(cl_benchmarks):
        rng_b = np.random.default_rng(seed * 100 + b_idx)
        in_dim_b = int(X_btr.shape[2])
        net = _make_pure_cl_net(in_dim_b, n_cls, max_d, seed + b_idx)
        assert isinstance(net.connectome, PAULAConnectome)

        expected_starts: List[int] = []
        step = 0
        for clist in splits:
            expected_starts.append(step)
            tm = np.isin(y_btr, clist)
            xt, yt = X_btr[tm], y_btr[tm]
            for _ in range(epochs):
                p_ord = rng_b.permutation(len(xt))
                for s0 in range(0, len(xt), 32):
                    idx = p_ord[s0 : s0 + 32]
                    net.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))
                    step += 1

        acc = float((net.predict_scores(X_bte, batch_size=64).argmax(axis=1) == y_bte).mean() * 100.0)
        h0 = net.hidden_layers[0]
        used_hlop = int(h0._hlop_used)
        assert h0.H_sub is not None
        gram = h0.H_sub @ h0.H_sub.T
        orthonorm_err = float((gram - torch.eye(gram.shape[0])).abs().max().item())

        with torch.no_grad():
            xb_chk = torch.from_numpy(X_bte[:32]).to(dtype=torch.float32)
            V_chk, _, outs_chk, _ = net.forward_batch(xb_chk, record_traces=False, update_homeostasis=False, training=False)
            spikes_bin = all(
                bool(torch.all((o["O_seq"] == 0.0) | (o["O_seq"] == 1.0)).item())
                for o in outs_chk
                if "O_seq" in o
            )
            st_c = net.connectome.init_state(int(V_chk.shape[0]))
            I_ext_c = torch.zeros((int(V_chk.shape[0]), net.connectome.N), dtype=torch.float32)
            I_ext_c[:, net.connectome.slices["acc_err"]] = torch.relu(V_chk)
            for t_c in range(4):
                o_c = net.connectome.step_tick(st_c, t_c, I_ext=I_ext_c)
                spikes_bin = spikes_bin and bool(torch.all((o_c == 0.0) | (o_c == 1.0)).item())

        cl_results[b_name] = {
            "acc_pct": acc,
            "used_hlop": used_hlop,
            "n_triggers": len(net.auto_trigger_steps),
            "trigger_steps": list(net.auto_trigger_steps),
            "expected_starts": expected_starts[1:],
            "orthonorm_err": orthonorm_err,
            "all_spikes_binary": 1.0 if spikes_bin else 0.0,
        }

    # =========================================================================
    # Part B: Real Unseen-Speaker SHD Hippocampus (Unified PAULAConnectome)
    # =========================================================================
    X_tr, y_tr = d50["X_train"][m_tr10], d50["y_train"][m_tr10]
    X_te, y_te = d50["X_test"][m_te10], d50["y_test"][m_te10]
    tr_by_d = [np.flatnonzero(y_tr == d) for d in range(10)]
    te_by_d = [np.flatnonzero(y_te == d) for d in range(10)]

    rng = np.random.default_rng(seed)
    perm: List[int] = rng.permutation(10)[:7].tolist()

    # Condition 1: LexiconGrounded (A=40, k=4)
    sub_lg = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=256,
        n_assemblies=40,
        k_asm=4,
        tau_asm=0.20,
        use_hdp_lpl=True,
        use_ei_decorr=False,
        spiking_ei_stage2=False,
        flat_sdr=True,
        seed=seed,
    )
    sub_lg.train_sensory_unsupervised(X_tr, epochs=4, batch_size=64, seed=seed)
    sub_lg.train_assemblies_grounded(X_tr, y_tr, num_classes=10, epochs=12, batch_size=64, seed=seed)

    # Condition 2: 0Lbl_CausalStreaming_SpikingEI (A=320, k=24 on unified PAULAConnectome)
    sub_0 = SymbolicAssemblyPAULASubstrate(
        140,
        h_sens=256,
        n_assemblies=320,
        k_asm=24,
        tau_asm=0.60,
        use_hdp_lpl=True,
        use_ei_decorr=True,
        spiking_ei_stage2=True,
        flat_sdr=True,
        seed=seed,
    )
    assert isinstance(sub_0.connectome, PAULAConnectome)
    sub_0.train_sensory_unsupervised(X_tr, epochs=6, batch_size=64, seed=seed)
    sub_0.train_assemblies_unsupervised(X_tr, epochs=10, batch_size=64, seed=seed)

    def _encode_binary(sub: SymbolicAssemblyPAULASubstrate, X_arr: np.ndarray) -> torch.Tensor:
        outs = []
        with torch.no_grad():
            for s0 in range(0, len(X_arr), 128):
                xb = torch.from_numpy(X_arr[s0 : s0 + 128]).to(dtype=torch.float32)
                fn, _ = sub._extract_sens_feat_tensor(xb, training=False, update_mu=False)
                sp = (sub.discretize_feats(fn) > 0.0).to(torch.float32)
                outs.append(sp.cpu())
        return torch.cat(outs, dim=0)

    def _mean_binary_snr(S_te_mat: torch.Tensor) -> float:
        Sc = S_te_mat - S_te_mat.mean(dim=0, keepdim=True)
        sim = (Sc @ Sc.T) / float(max(1.0, S_te_mat.sum(dim=1).mean().item()))
        yt_t = torch.from_numpy(y_te[: len(S_te_mat)])
        same_m = (yt_t.unsqueeze(1) == yt_t.unsqueeze(0)) & (~torch.eye(len(S_te_mat), dtype=torch.bool))
        diff_m = yt_t.unsqueeze(1) != yt_t.unsqueeze(0)
        return float(sim[same_m].mean().item() / max(1e-6, sim[diff_m].abs().mean().item()))

    shd_out: Dict[str, Any] = {}
    for cond_name, sub_cur in (
        ("LexiconGrounded", sub_lg),
        ("0Lbl_CausalStreaming_SpikingEI", sub_0),
    ):
        S_tr = _encode_binary(sub_cur, X_tr)
        S_te = _encode_binary(sub_cur, X_te)
        A_dim = int(S_tr.shape[1])
        k_actual = float(S_tr.sum(dim=1).mean().item())
        snr_te = _mean_binary_snr(S_te[:600])

        refs: Dict[int, torch.Tensor] = {}
        for d in perm:
            refs[d] = S_te[te_by_d[d]].mean(dim=0)

        bin_ok = bool(torch.all((S_tr == 0.0) | (S_tr == 1.0)).item()) and bool(torch.all((S_te == 0.0) | (S_te == 1.0)).item())
        fin_ok = bool(torch.isfinite(S_tr).all().item()) and bool(torch.isfinite(S_te).all().item())

        # --- 1. 2D Depth-3 Tree ---
        t_edges = [
            (perm[0], perm[1]),
            (perm[0], perm[2]),
            (perm[1], perm[3]),
            (perm[1], perm[4]),
            (perm[2], perm[5]),
            (perm[2], perm[6]),
        ]
        hip_tree = PurePAULAHippocampalCircuit(A_dim, k_est=max(2.0, k_actual), seed=seed + 101)
        assert isinstance(hip_tree.connectome, PAULAConnectome)
        hip_tree.learn_transitions(
            [S_tr[tr_by_d[u]] for u, _ in t_edges],
            [S_tr[tr_by_d[v]] for _, v in t_edges],
            epochs=40,
            n_per_pair=24,
            lr=0.14,
            reset=True,
            seed=seed + 101,
        )

        reach_idx = {(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 3), (1, 4), (2, 5), (2, 6)}
        rng_t = np.random.default_rng(seed + 201)
        pos_sc, neg_sc = [], []
        for ui in range(7):
            for vi in range(7):
                if ui == vi:
                    continue
                su = S_te[rng_t.choice(te_by_d[perm[ui]], size=16, replace=True)]
                sv = S_te[rng_t.choice(te_by_d[perm[vi]], size=16, replace=True)]
                out = hip_tree.run_spiking_plan(su, sv, T_rev=16, T_plan=56)
                bin_ok = bin_ok and bool(torch.all((out["O_rev_seq"] == 0.0) | (out["O_rev_seq"] == 1.0)).item())
                bin_ok = bin_ok and bool(torch.all((out["O_plan_seq"] == 0.0) | (out["O_plan_seq"] == 1.0)).item())
                ap_ov = (su * out["V_apical"]).sum(dim=1) / torch.clamp(su.sum(dim=1), min=1.0)
                gd_hit = (out["goal_spikes"] > 0.0).to(torch.float32)
                sc = (0.5 * ap_ov + 0.5 * gd_hit).cpu().numpy()
                if (ui, vi) in reach_idx:
                    pos_sc.append(sc)
                else:
                    neg_sc.append(sc)
        tree_auroc = float(
            SymbolicAssemblyPAULASubstrate._binary_auroc(np.concatenate(pos_sc), np.concatenate(neg_sc))
        )

        m_b1 = torch.relu(refs[perm[1]] - refs[perm[2]])
        m_b2 = torch.relu(refs[perm[2]] - refs[perm[1]])

        def _tree_hop1(lm: Optional[str] = None) -> float:
            accs = []
            for leaf_i, mid_i in ((3, 1), (4, 1), (5, 2), (6, 2)):
                su = S_te[rng_t.choice(te_by_d[perm[0]], size=30, replace=True)]
                sv = S_te[rng_t.choice(te_by_d[perm[leaf_i]], size=30, replace=True)]
                out = hip_tree.run_spiking_plan(su, sv, T_rev=16, T_plan=64, lesion_mode=lm)
                osq = out["O_plan_seq"][1:24].sum(dim=0)
                s1 = (osq * m_b1.unsqueeze(0)).sum(dim=1) / torch.clamp(m_b1.sum(), min=1e-4)
                s2 = (osq * m_b2.unsqueeze(0)).sum(dim=1) / torch.clamp(m_b2.sum(), min=1e-4)
                win = (s1 > s2) if mid_i == 1 else (s2 > s1)
                accs.append(float((win.to(torch.float32) + 0.5 * (s1 == s2).to(torch.float32)).mean().item()) * 100.0)
            return float(np.mean(accs))

        tree_res = {
            "reachability_auroc": tree_auroc,
            "hop1_acc": _tree_hop1(None),
            "no_reverse_hop1_acc": _tree_hop1("no_reverse"),
            "no_nmda_hop1_acc": _tree_hop1("no_nmda_gating"),
        }

        # --- 2. Symmetric Diamond (T_rev=16 single theta half-cycle, T_plan=72, 2-orientation average) ---
        rng_d = np.random.default_rng(seed + 301)
        diam_buckets: Dict[str, List[float]] = {
            k_n: []
            for k_n in (
                "Open",
                "Open_Arr",
                "tOpen",
                "BlkS",
                "BlkS_Arr",
                "tBlkS",
                "BlkL",
                "BlkB_Arr",
                "NoRev",
                "NoNMDA",
                "NoFwd_Arr",
                "NoObs",
            )
        }
        for oi, (short_n, (b0, b1, b2)) in enumerate(
            [(perm[1], (perm[2], perm[3], perm[4])), (perm[2], (perm[1], perm[3], perm[4]))]
        ):
            S_n, G_n = perm[0], perm[5]
            d_edges = [(S_n, short_n), (short_n, G_n), (S_n, b0), (b0, b1), (b1, b2), (b2, G_n)]
            hip_d = PurePAULAHippocampalCircuit(A_dim, k_est=max(2.0, k_actual), seed=seed + 400 + oi)
            hip_d.learn_transitions(
                [S_tr[tr_by_d[u]] for u, _ in d_edges],
                [S_tr[tr_by_d[v]] for _, v in d_edges],
                epochs=40,
                n_per_pair=24,
                lr=0.14,
                reset=True,
                seed=seed + 400 + oi,
            )
            m_s = torch.relu(refs[short_n] - refs[b0])
            m_l = torch.relu(refs[b0] - refs[short_n])
            su = S_te[rng_d.choice(te_by_d[S_n], size=40, replace=True)]
            sg = S_te[rng_d.choice(te_by_d[G_n], size=40, replace=True)]
            o_s = S_te[rng_d.choice(te_by_d[short_n], size=40, replace=True)]
            o_l = S_te[rng_d.choice(te_by_d[b0], size=40, replace=True)]
            o_b = torch.clamp(o_s + o_l, 0.0, 1.0)

            for key_n, obs_t, lm, want_short in (
                ("Open", None, None, True),
                ("BlkS", o_s, None, False),
                ("BlkL", o_l, None, True),
                ("BlkB", o_b, None, True),
                ("NoRev", None, "no_reverse", True),
                ("NoNMDA", None, "no_nmda_gating", True),
                ("NoFwd", None, "no_fwd", True),
                ("NoObs", o_s, "no_obs_gaba", False),
            ):
                out = hip_d.run_spiking_plan(su, sg, O_obs=obs_t, T_rev=16, T_plan=72, lesion_mode=lm)
                bin_ok = bin_ok and bool(torch.all((out["O_plan_seq"] == 0.0) | (out["O_plan_seq"] == 1.0)).item())
                osq = out["O_plan_seq"][1:24].sum(dim=0)
                ss = (osq * m_s.unsqueeze(0)).sum(dim=1) / torch.clamp(m_s.sum(), min=1e-4)
                sl = (osq * m_l.unsqueeze(0)).sum(dim=1) / torch.clamp(m_l.sum(), min=1e-4)
                arr = float((out["goal_spikes"] > 0.0).to(torch.float32).mean().item()) * 100.0
                ft = out["first_hit_t"]
                ft_pos = ft[ft >= 0.0]
                t_mean = float(ft_pos.mean().item()) if len(ft_pos) > 0 else -1.0
                if key_n == "BlkB":
                    diam_buckets["BlkB_Arr"].append(arr)
                elif key_n == "NoFwd":
                    diam_buckets["NoFwd_Arr"].append(arr)
                else:
                    win = (ss > sl) if want_short else (sl > ss)
                    ch_pct = float((win.to(torch.float32) + 0.5 * (ss == sl).to(torch.float32)).mean().item()) * 100.0
                    diam_buckets[key_n].append(ch_pct)
                    if key_n == "Open":
                        diam_buckets["Open_Arr"].append(arr)
                        if t_mean >= 0.0:
                            diam_buckets["tOpen"].append(t_mean)
                    elif key_n == "BlkS":
                        diam_buckets["BlkS_Arr"].append(arr)
                        if t_mean >= 0.0:
                            diam_buckets["tBlkS"].append(t_mean)

        diam_res = {k: (float(np.mean(v)) if v else -1.0) for k, v in diam_buckets.items()}

        # --- 3. 7-item Transitive Inference (Awake_NA + SWR_1step on S_te samples) ---
        rng_ti = np.random.default_rng(seed + 701)
        ti_edges = [(perm[i], perm[i + 1]) for i in range(6)]
        hip_ti = PurePAULAHippocampalCircuit(A_dim, k_est=max(2.0, k_actual), seed=seed + 701)
        hip_ti.learn_transitions(
            [S_tr[tr_by_d[u]] for u, _ in ti_edges],
            [S_tr[tr_by_d[v]] for _, v in ti_edges],
            epochs=40,
            n_per_pair=24,
            lr=0.14,
            reset=True,
            seed=seed + 701,
        )
        ti_na_hits = []
        lat_d1, lat_d5 = [], []
        for i in range(7):
            for j in range(i + 1, 7):
                su_i = S_te[rng_ti.choice(te_by_d[perm[i]], size=16, replace=True)]
                su_j = S_te[rng_ti.choice(te_by_d[perm[j]], size=16, replace=True)]
                rf = hip_ti.run_spiking_plan(su_i, su_j, T_rev=0, T_plan=72, lesion_mode="no_reverse")
                rb = hip_ti.run_spiking_plan(su_j, su_i, T_rev=0, T_plan=72, lesion_mode="no_reverse")
                sf, sb = rf["goal_spikes"], rb["goal_spikes"]
                hit = float(((sf > sb).to(torch.float32) + 0.5 * (sf == sb).to(torch.float32)).mean().item()) * 100.0
                if j - i >= 2:
                    ti_na_hits.append(hit)
                tf = rf["first_hit_t"]
                tf_pos = tf[tf >= 0.0]
                if len(tf_pos) > 0:
                    if j - i == 1:
                        lat_d1.append(float(tf_pos.mean().item()))
                    elif j - i >= 5:
                        lat_d5.append(float(tf_pos.mean().item()))

        swr_st = hip_ti.sleep_swr_replay(n_episodes=400, T_swr=40, lr_swr=0.45, seed=seed + 701)
        S_te_perm = [S_te[te_by_d[d]] for d in perm]
        swr_1step = hip_ti.evaluate_swr_one_step_ti_samples(S_te_perm)

        lat_d1_m = float(np.mean(lat_d1)) if lat_d1 else -1.0
        lat_d5_m = float(np.mean(lat_d5)) if lat_d5 else -1.0
        ti_res = {
            "awake_non_adj_pct": float(np.mean(ti_na_hits)),
            "lat_d1": lat_d1_m,
            "lat_d5": lat_d5_m,
            "lat_slope_d5_minus_d1": (lat_d5_m - lat_d1_m) if (lat_d1_m >= 0.0 and lat_d5_m >= 0.0) else -1.0,
            "swr_1step_non_adj_pct": float(swr_1step),
            "swr_start_k": float(swr_st["mean_start_k"]),
        }

        shd_out[cond_name] = {
            "mean_k": k_actual,
            "binary_snr": snr_te,
            "binary_spikes_ok": 1.0 if bin_ok else 0.0,
            "finite_ok": 1.0 if fin_ok else 0.0,
            "tree": tree_res,
            "diamond": diam_res,
            "ti": ti_res,
        }
        print(
            f"[Seed {seed}] {cond_name:30s} k={k_actual:.1f} SNR={snr_te:.2f} | "
            f"Tree(AUROC={tree_auroc:.3f}, Hop1={tree_res['hop1_acc']:.1f}%, NoRev={tree_res['no_reverse_hop1_acc']:.1f}%) | "
            f"Diam(Open={diam_res['Open']:.1f}%[Arr={diam_res['Open_Arr']:.1f}%,t={diam_res['tOpen']:.1f}], "
            f"BlkS={diam_res['BlkS']:.1f}%[t={diam_res['tBlkS']:.1f}], BlkL={diam_res['BlkL']:.1f}%, BlkB={diam_res['BlkB_Arr']:.1f}%, "
            f"NoRev={diam_res['NoRev']:.1f}%, NoObs={diam_res['NoObs']:.1f}%) | "
            f"TI(Awk={ti_res['awake_non_adj_pct']:.1f}%, d5-d1={ti_res['lat_slope_d5_minus_d1']:.1f}, SWR1s={swr_1step:.1f}%)",
            flush=True,
        )

    # =========================================================================
    # Part C: Real Unseen-Speaker SHD Stage-3 Grammar & Rule Switching (Unified PAULAConnectome)
    # =========================================================================
    rng_g = np.random.default_rng(seed + 801)
    circ_mmn = SpikingCognitivePAULACircuit(
        sub_lg,
        n_wm_slots=3,
        t_word=14,
        calibrated_spiking=True,
        nmda_noise_floor=1.15,
        rel_lat_inh=0.28,
        seed=seed + 801,
    )
    assert isinstance(circ_mmn.connectome, PAULAConnectome)

    def _pick_shd_word(split_idx: List[np.ndarray], digit: int) -> np.ndarray:
        arr = split_idx[digit]
        idx = int(rng_g.choice(arr))
        return (X_tr if split_idx is tr_by_d else X_te)[idx]

    tr_abba = np.stack([
        np.concatenate(
            [
                _pick_shd_word(tr_by_d, int(a)),
                _pick_shd_word(tr_by_d, int(b)),
                _pick_shd_word(tr_by_d, int(b)),
                _pick_shd_word(tr_by_d, int(a)),
            ],
            axis=0,
        )
        for _ in range(40)
        for a, b in [rng_g.choice([0, 1, 2, 3, 4], size=2, replace=False)]
    ], axis=0)

    te_abba_l, te_abab_l = [], []
    for _ in range(32):
        a, b = rng_g.choice([5, 6, 7, 8, 9], size=2, replace=False)
        te_abba_l.append(
            np.concatenate(
                [_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(a))],
                axis=0,
            )
        )
        te_abab_l.append(
            np.concatenate(
                [_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b))],
                axis=0,
            )
        )
    te_abba = np.stack(te_abba_l, axis=0)
    te_abab = np.stack(te_abab_l, axis=0)

    # Verify strict binary spikes on unseen-speaker Stage-3 connectome
    Os_chk, On_chk = circ_mmn.encode_continuous_spike_stream(te_abba[:4], n_words=4)
    tr_chk = circ_mmn.run_spiking_trial(Os_chk, On_chk, n_rel=6)
    cog_bin_ok = all(
        bool(torch.all((tr_chk[k_n] == 0.0) | (tr_chk[k_n] == 1.0)).item())
        for k_n in ("O_wm", "O_D", "O_rel", "O_acc_pos", "O_acc_neg", "O_pfc")
    )

    circ_mmn.train_spiking_rule_unsupervised(tr_abba, n_words=4, rule_name="abba")
    mmn_intact = circ_mmn.evaluate_spiking_rule_mmn(te_abba, te_abab, n_words=4, rule_name="abba")
    mmn_nowm = circ_mmn.evaluate_spiking_rule_mmn(te_abba, te_abab, n_words=4, rule_name="abba", lesion_mode="no_wm")
    mmn_nonmda = circ_mmn.evaluate_spiking_rule_mmn(te_abba, te_abab, n_words=4, rule_name="abba", lesion_mode="no_nmda_coinc")

    # Continuous ABA <-> ABB cue-free M_stress rule switching on unseen-speaker SHD
    circ_sw = SpikingCognitivePAULACircuit(
        sub_lg,
        n_wm_slots=3,
        t_word=14,
        calibrated_spiking=True,
        nmda_noise_floor=1.15,
        rel_lat_inh=0.28,
        seed=seed + 802,
    )
    bl_sw = 30
    stream_l, p_aba_l, p_abb_l = [], [], []
    for r_sw in ("aba", "abb", "aba"):
        for _ in range(bl_sw):
            a, b = rng_g.choice(10, size=2, replace=False)
            seq_w = (
                [_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(a))]
                if r_sw == "aba"
                else [_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(b))]
            )
            stream_l.append(np.concatenate(seq_w, axis=0))
    for _ in range(20):
        a, b = rng_g.choice(10, size=2, replace=False)
        p_aba_l.append(np.concatenate([_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(a))], axis=0))
        p_abb_l.append(np.concatenate([_pick_shd_word(te_by_d, int(a)), _pick_shd_word(te_by_d, int(b)), _pick_shd_word(te_by_d, int(b))], axis=0))
    sw_intact = circ_sw.run_spiking_rule_switching_stream(
        np.stack(stream_l, axis=0), np.stack(p_aba_l, axis=0), np.stack(p_abb_l, axis=0), ("aba", "abb", "aba"), bl_sw
    )
    sw_lesion = circ_sw.run_spiking_rule_switching_stream(
        np.stack(stream_l, axis=0),
        np.stack(p_aba_l, axis=0),
        np.stack(p_abb_l, axis=0),
        ("aba", "abb", "aba"),
        bl_sw,
        lesion_mode="no_acc_m_stress",
    )

    stage3_out = {
        "binary_spikes_ok": 1.0 if cog_bin_ok else 0.0,
        "mmn_abba_vs_abab_auroc": float(mmn_intact["auroc"]),
        "mmn_no_wm_auroc": float(mmn_nowm["auroc"]),
        "mmn_no_nmda_auroc": float(mmn_nonmda["auroc"]),
        "switch_post_auroc": float(sw_intact["mean_post_switch_auroc"]),
        "switch_lesion_auroc": float(sw_lesion["mean_post_switch_auroc"]),
        "switch_burst_ratio": float(sw_intact["mean_burst_ratio"]),
        "switch_m_stress": float(sw_intact["mean_m_stress"]),
        "switch_lesion_m_stress": float(sw_lesion["mean_m_stress"]),
    }
    print(
        f"[Seed {seed}] Stage-3 SHD Unseen-Spk | bin={stage3_out['binary_spikes_ok']:.0f} "
        f"MMN={stage3_out['mmn_abba_vs_abab_auroc']:.3f} (noWM={stage3_out['mmn_no_wm_auroc']:.2f}, noNMDA={stage3_out['mmn_no_nmda_auroc']:.2f}) | "
        f"Switch Post={stage3_out['switch_post_auroc']:.3f} (noMstress={stage3_out['switch_lesion_auroc']:.3f}, burst={stage3_out['switch_burst_ratio']:.2f}x)",
        flush=True,
    )

    dt = time.perf_counter() - t0
    print(f"[Seed {seed}] Done in {dt:.1f}s | CL={ {k: round(v['acc_pct'],1) for k,v in cl_results.items()} }", flush=True)
    return seed, {"continual_learning": cl_results, "shd": shd_out, "stage3_shd": stage3_out, "elapsed_sec": dt}


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    per_seed: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as ex:
        for seed, out in ex.map(_run_seed_worker, SEEDS):
            per_seed[str(seed)] = out

    import numpy as np

    summary_cl: Dict[str, Any] = {}
    for b_name in ("SHD_10task", "SHD_Var2422", "SHD_Var1324", "NMNIST_5task"):
        rows = [per_seed[str(s)]["continual_learning"][b_name] for s in SEEDS]
        summary_cl[b_name] = {
            "acc_mean": float(np.mean([r["acc_pct"] for r in rows])),
            "acc_std": float(np.std([r["acc_pct"] for r in rows])),
            "used_hlop_mean": float(np.mean([r["used_hlop"] for r in rows])),
            "n_triggers_mean": float(np.mean([r["n_triggers"] for r in rows])),
            "orthonorm_err_max": float(np.max([r["orthonorm_err"] for r in rows])),
            "all_spikes_binary": float(np.min([r["all_spikes_binary"] for r in rows])),
        }

    summary_shd: Dict[str, Any] = {}
    for cond in CONDITIONS:
        c_rows = [per_seed[str(s)]["shd"][cond] for s in SEEDS]
        summary_shd[cond] = {
            "mean_k": float(np.mean([r["mean_k"] for r in c_rows])),
            "binary_snr": float(np.mean([r["binary_snr"] for r in c_rows])),
            "binary_spikes_ok": float(np.min([r["binary_spikes_ok"] for r in c_rows])),
            "finite_ok": float(np.min([r["finite_ok"] for r in c_rows])),
            "tree": {
                k: float(np.mean([r["tree"][k] for r in c_rows]))
                for k in c_rows[0]["tree"].keys()
            },
            "diamond": {
                k: float(np.mean([r["diamond"][k] for r in c_rows]))
                for k in c_rows[0]["diamond"].keys()
            },
            "ti": {
                k: float(np.mean([r["ti"][k] for r in c_rows]))
                for k in c_rows[0]["ti"].keys()
            },
        }

    s3_rows = [per_seed[str(s)]["stage3_shd"] for s in SEEDS]
    summary_stage3 = {k: float(np.mean([r[k] for r in s3_rows])) for k in s3_rows[0].keys()}
    summary_stage3["binary_spikes_ok"] = float(np.min([r["binary_spikes_ok"] for r in s3_rows]))

    elapsed = time.perf_counter() - t0
    payload = {
        "seeds": SEEDS,
        "elapsed_sec": elapsed,
        "summary_continual_learning": summary_cl,
        "summary_shd": summary_shd,
        "summary_stage3_shd": summary_stage3,
        "per_seed": per_seed,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== UNIFIED SINGLE-CONNECTOME VERIFICATION SUMMARY (3 SEEDS) ===")
    print("Part A - Real Continual Learning (Unified PAULAConnectome LC-NE -> W_mod -> M_vector -> STC HLOP):")
    for b_name, v in summary_cl.items():
        print(
            f"  {b_name:14s}: acc={v['acc_mean']:.2f}% +- {v['acc_std']:.2f}% | "
            f"used_hlop={v['used_hlop_mean']:.1f}/24 | trig={v['n_triggers_mean']:.1f} | "
            f"ortho_err={v['orthonorm_err_max']:.2e} | bin_ok={v['all_spikes_binary']:.0f}"
        )
    print("Part B - Real Unseen-Speaker SHD Hippocampus (Unified PAULAConnectome, T_rev=16):")
    for cond, v in summary_shd.items():
        tr, dm, ti = v["tree"], v["diamond"], v["ti"]
        print(
            f"  {cond:30s}: bin_ok={v['binary_spikes_ok']:.0f} fin_ok={v['finite_ok']:.0f} k={v['mean_k']:.1f} SNR={v['binary_snr']:.2f}\n"
            f"    2D Tree : AUROC={tr['reachability_auroc']:.3f} Hop1={tr['hop1_acc']:.1f}% NoRev={tr['no_reverse_hop1_acc']:.1f}% NoNMDA={tr['no_nmda_hop1_acc']:.1f}%\n"
            f"    Diamond : Open={dm['Open']:.1f}% (Arr={dm['Open_Arr']:.1f}%, t={dm['tOpen']:.1f}) | "
            f"BlkS={dm['BlkS']:.1f}% (Arr={dm['BlkS_Arr']:.1f}%, t={dm['tBlkS']:.1f}) | BlkL={dm['BlkL']:.1f}% | BlkB={dm['BlkB_Arr']:.1f}%\n"
            f"    Lesions : NoRev={dm['NoRev']:.1f}% | NoNMDA={dm['NoNMDA']:.1f}% | NoFwd={dm['NoFwd_Arr']:.1f}% | NoObs={dm['NoObs']:.1f}%\n"
            f"    7-TI    : Awake_NA={ti['awake_non_adj_pct']:.1f}% (t_d1={ti['lat_d1']:.1f}, t_d5={ti['lat_d5']:.1f}, slope={ti['lat_slope_d5_minus_d1']:.1f}) | "
            f"SWR_1step={ti['swr_1step_non_adj_pct']:.1f}%"
        )
    print("Part C - Real Unseen-Speaker SHD Stage-3 Grammar & Switching (Unified PAULAConnectome):")
    print(
        f"  bin_ok={summary_stage3['binary_spikes_ok']:.0f} | Zero-Shot MMN AUROC={summary_stage3['mmn_abba_vs_abab_auroc']:.3f} "
        f"(no_wm={summary_stage3['mmn_no_wm_auroc']:.2f}, no_nmda={summary_stage3['mmn_no_nmda_auroc']:.2f}) | "
        f"Switch Post-AUROC={summary_stage3['switch_post_auroc']:.3f} "
        f"(no_m_stress={summary_stage3['switch_lesion_auroc']:.3f}, burst={summary_stage3['switch_burst_ratio']:.2f}x)"
    )
    print(f"Saved results to {RESULTS_PATH} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
