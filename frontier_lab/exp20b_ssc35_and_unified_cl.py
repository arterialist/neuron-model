"""Experiment 20B: Pushing 35-Class SSC Frontier & Unified Single-Connectome Boundary-Free + Cross-Domain CL.

Two pillars inside ONE unified single-clock PAULAConnectome:
  Part 1 (`--part ssc_val`, `--part ssc_full`):
    Full 35-class Spiking Speech Commands (75,466 train / 9,981 val / 20,382 test, 0% backprop, 0% aug).
    Val-before-test ladder strictly selects best regime on `X_valid` before 3-seed test + causal lesions.
  Part 2 (`--part cl`):
    True boundary-free, zero-replay continual learning (0% task IDs, 0% replay, 0% task hooks)
    via unified `acc_err -> lcne -> W_mod -> hidden.M_vector -> Frey-Morris H_tag STC HLOP` across 3 seeds [11, 23, 44]:
      1. `SHD_10task` (20 classes, 2/task)
      2. `SSC14_7task` (14 classes, 2/task)
      3. `DVSGesture_5task` (10 gesture classes 0..9, 2/task)
      4. `CrossDomain_SHD_to_NMNIST_10task` (SHD audio digits 0..9 -> DVS N-MNIST visual digits 10..19 inside ONE connectome!)
    Plus causal lesions (`Lesion_No_LCNE_STC`, `Lesion_Naive_Live`).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import torch

from frontier_lab.data_loaders import load_dvs_gesture, load_nmnist, load_shd, load_ssc
from frontier_lab.exp7a_deep_paula_shd_nmnist import _hard_gate_metrics, _probe_linear_sep, summarize_dicts
from frontier_lab.exp7b_zero_replay_continual_paula import compute_forgetting
from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
SSC_VAL_PATH = Path(__file__).resolve().parent / "results" / "exp20b_ssc_val_ladder.json"
SSC_FULL_PATH = Path(__file__).resolve().parent / "results" / "exp20b_ssc_full.json"
CL_PATH = Path(__file__).resolve().parent / "results" / "exp20b_unified_cl.json"
COMBINED_PATH = Path(__file__).resolve().parent / "results" / "exp20b_ssc35_and_unified_cl.json"


def _raw_nwin_sep(X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray, num_classes: int) -> float:
    tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), 4, axis=1)], axis=1)
    ev_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_ev.astype(np.float32), 4, axis=1)], axis=1)
    return _probe_linear_sep(tr_raw, y_tr, ev_raw, y_ev, num_classes=num_classes, alpha=2.0)


def _make_ssc_cfg(
    rung: str, *, max_delay: int = 20, use_rust_kernel: bool = True
) -> Tuple[List[int], PAULASpikingConfig, Dict[str, Any]]:
    base_kw = dict(
        delta_decay=0.95,
        heterogeneous_decay=True,
        decay_min=0.80,
        decay_max=0.97,
        gamma_e=0.85,
        lambda_param=10.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=max_delay,
        homeostatic_r=True,
        f_target=0.10,
        k_homeo=1.6,
        ei_shunting=True,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        sfa_enabled=True,
        sfa_inc=0.25,
        sfa_decay=0.90,
        sfa_resonant=True,
        sfa_res_a=0.35,
        psi_width=0.70,
        psi_spike_boost=1.0,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        rec_density=0.25,
        rec_radius=0.75,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_decay_vec=(0.0, 0.45),
        nmda_bipolar_kappa=0.55,
        lpl_aux_weight=0.25,
        lpl_decorr_weight=0.20,
        lpl_mode="homeostatic_decorr",
        lpl_unsup_only=True,
        retro_rms_norm=True,
        retro_target_rms=0.08,
        eta_post=0.015,
        eta_delay=0.05,
        eta_rec=0.010,
        eta_ro=0.025,
        wd_ro=0.02,
        rh_decay=0.05,
        use_rust_kernel=use_rust_kernel,
    )

    if rung == "S0_Ref_K0_384":
        return [384], PAULASpikingConfig(**base_kw, n_ro_windows=4, retrograde_credit="aligned_retro"), {
            "hidden_dims": [384], "n_ro_windows": 4, "batch_size": 256, "epochs": 12, "unsup_cap": 24000, "credit": "aligned_retro"
        }

    kp_kw = dict(base_kw)
    kp_kw.update(
        n_ro_windows=6,
        ro_scale_norm=False,
        ro_cosine_homeo=False,
        ro_label_smooth=0.05,
        f_target=0.14,
        eta_post=0.010,
        eta_rec=0.008,
        eta_delay=0.05,
        eta_ro=0.025,
        wd_ro=0.012,
        rh_decay=0.05,
        retrograde_credit="kolen_pollack_retro",
        kp_rms_matched=True,
        online_ei_decorr=True,
        eta_decorr=0.02,
        alpha_decorr=0.35,
    )

    if rung == "S1_KP_Decorr_512_6Win":
        return [512], PAULASpikingConfig(**kp_kw), {
            "hidden_dims": [512], "n_ro_windows": 6, "batch_size": 256, "epochs": 12, "unsup_cap": 24000, "credit": "kolen_pollack_rms+ei_decorr+6win"
        }

    if rung == "S2_KP_Decorr_768_6Win":
        kp768_kw = dict(kp_kw, alpha_decorr=0.25)
        return [768], PAULASpikingConfig(**kp768_kw), {
            "hidden_dims": [768], "n_ro_windows": 6, "batch_size": 256, "epochs": 12, "unsup_cap": 24000, "credit": "kolen_pollack_rms+ei_decorr+6win"
        }

    raise ValueError(f"Unknown SSC rung: {rung}")


def _train_eval_ssc(
    rung: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    seed: int,
    eval_lesions: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    dev = device if device is not None else torch.device("cpu")
    hdims, cfg, meta = _make_ssc_cfg(rung, max_delay=20, use_rust_kernel=(dev.type == "cpu"))
    t0 = time.perf_counter()
    net = PAULASpikingNetwork(
        in_dim=int(X_tr.shape[2]),
        hidden_dims=hdims,
        num_classes=35,
        cfg=cfg,
        learn_hidden=True,
        hid_init_scale=4.2,
        seed=seed,
        device=dev,
    )
    rng = np.random.default_rng(seed)
    u_cap = int(meta["unsup_cap"])
    idx_u = rng.choice(len(X_tr), size=min(u_cap, len(X_tr)), replace=False)
    net.pretrain_predictive_unsupervised(X_tr[idx_u], epochs=3, batch_size=int(meta["batch_size"]), lr_scale=0.6, seed=seed)

    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
    epochs = int(meta["epochs"])
    batch_size = int(meta["batch_size"])
    sp_last, m_last = 0.0, 0.0
    for ep in range(epochs):
        lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(max(1, epochs)))))
        perm = rng.permutation(len(X_t))
        ep_sp, ep_m = [], []
        for s0 in range(0, len(X_t), batch_size):
            idx = perm[s0 : s0 + batch_size]
            st = net.train_step_online(X_t[idx], y_t[idx], lr_scale=lrs)
            ep_sp.append(st["spikes"])
            ep_m.append(st["hidden_m"])
        sp_last = float(np.mean(ep_sp))
        m_last = float(np.mean(ep_m))

    scores = net.predict_scores(X_ev, batch_size=128)
    acc = float((scores.argmax(axis=1) == y_ev).mean() * 100.0)
    with torch.no_grad():
        xb_chk = torch.from_numpy(np.asarray(X_ev[:32], dtype=np.float32)).to(net.device)
        V_chk, _, outs_chk, _ = net.forward_batch(xb_chk, record_traces=False, update_homeostasis=False, training=False)
        bin_ok = bool(torch.isfinite(V_chk).all().item()) and all(
            bool(torch.all((o["O_seq"] == 0.0) | (o["O_seq"] == 1.0)).item()) for o in outs_chk if "O_seq" in o
        )

    kp_ro_cos = 0.0
    if net.hidden_layers:
        w_f = net.readout_layer.u_i_info
        w_b = net.readout_layer.u_i_retro
        kp_ro_cos = float(torch.nn.functional.cosine_similarity(w_f.reshape(1, -1), w_b.reshape(1, -1)).item())

    rec: Dict[str, Any] = {
        "acc": acc,
        "mean_spikes": sp_last,
        "acc_per_spike": float(acc / max(1e-6, sp_last)),
        "hidden_m": m_last,
        "kp_ro_cos": kp_ro_cos,
        "all_spikes_binary": 1.0 if bin_ok else 0.0,
        "time_s": round(time.perf_counter() - t0, 1),
    }

    rng_hg = np.random.default_rng(seed + 1234)
    i_tr_h = rng_hg.choice(len(X_tr), size=min(6000, len(X_tr)), replace=False)
    i_ev_h = rng_hg.choice(len(X_ev), size=min(4000, len(X_ev)), replace=False)
    sep_raw = _raw_nwin_sep(X_tr[i_tr_h], y_tr[i_tr_h], X_ev[i_ev_h], y_ev[i_ev_h], num_classes=35)
    gate = _hard_gate_metrics(
        net, X_tr[i_tr_h], y_tr[i_tr_h], X_ev[i_ev_h], y_ev[i_ev_h], num_classes=35, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed
    )
    rec.update(gate)

    if eval_lesions:
        rec["gain_10x"] = float((net.predict_scores(X_ev * 10.0, batch_size=128).argmax(axis=1) == y_ev).mean() * 100.0)
        rec["gain_01x"] = float((net.predict_scores(X_ev * 0.1, batch_size=128).argmax(axis=1) == y_ev).mean() * 100.0)
        rec["time_reversed"] = float((net.predict_scores(X_ev[:, ::-1, :].copy(), batch_size=128).argmax(axis=1) == y_ev).mean() * 100.0)
        saved_delays = [lyr.delays.detach().clone() for lyr in net.hidden_layers]
        for lyr in net.hidden_layers:
            flat = lyr.delays.reshape(-1)
            perm_d = torch.from_numpy(rng_hg.permutation(flat.numel())).to(device=flat.device, dtype=torch.long)
            lyr.delays.copy_(flat[perm_d].view_as(lyr.delays))
            lyr._dirty_bins = True
        rec["shuffled_delays"] = float((net.predict_scores(X_ev, batch_size=128).argmax(axis=1) == y_ev).mean() * 100.0)
        for lyr, d_orig in zip(net.hidden_layers, saved_delays):
            lyr.delays.copy_(d_orig)
            lyr._dirty_bins = True
    return rec


def _ssc_val_worker(args: Tuple[str, str]) -> Tuple[str, Dict[str, Any]]:
    rung, dev_str = args
    dev = torch.device(dev_str)
    if dev.type == "cpu":
        torch.set_num_threads(2)

    d = load_ssc(n_bins=50, n_channels=140, max_time=1.0)
    rec = _train_eval_ssc(rung, d["X_train"], d["y_train"], d["X_valid"], d["y_valid"], seed=11, eval_lesions=False, device=dev)
    return rung, rec


def run_ssc_val(*, dev_str: str = "cpu") -> Dict[str, Any]:
    rungs = [
        "S0_Ref_K0_384",
        "S1_KP_Decorr_512_6Win",
        "S2_KP_Decorr_768_6Win",
    ]
    print(f"=== [Exp 20B SSC-35 Val Ladder | device={dev_str}] X_train(75,466) -> X_valid(9,981), Seed=11 ===", flush=True)
    ladder: Dict[str, Any] = {}
    if SSC_VAL_PATH.exists():
        prev = json.loads(SSC_VAL_PATH.read_text()).get("ladder", {})
        if "S0_Ref_K0_384" in prev:
            ladder["S0_Ref_K0_384"] = prev["S0_Ref_K0_384"]
            r0 = ladder["S0_Ref_K0_384"]
            print(
                f"  {'S0_Ref_K0_384':36s}: val_acc={r0['acc']:.2f}% | sep_hid={r0['sep_hidden']:.2f}% | sp={r0['mean_spikes']:.2f} | (cached)",
                flush=True,
            )

    SSC_VAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    kp_cands = ["S1_KP_Decorr_512_6Win", "S2_KP_Decorr_768_6Win"]

    def _save_val_inc() -> Dict[str, Any]:
        avail_kp = [c for c in kp_cands if c in ladder]
        top_kp_cur = max(avail_kp, key=lambda r: ladder[r]["acc"]) if avail_kp else "S0_Ref_K0_384"
        s0_acc = float(ladder["S0_Ref_K0_384"]["acc"]) if "S0_Ref_K0_384" in ladder else 0.0
        summary_cur = {
            "seed": 11,
            "s0_val_acc": s0_acc,
            "top_ssc_kp": top_kp_cur,
            "top_ssc_val_acc": float(ladder[top_kp_cur]["acc"]) if top_kp_cur in ladder else 0.0,
            "ladder": ladder,
        }
        SSC_VAL_PATH.write_text(json.dumps(summary_cur, indent=2))
        return summary_cur

    todo = [r for r in rungs if r not in ladder]
    if dev_str != "cpu":
        for r in todo:
            rung, rec = _ssc_val_worker((r, dev_str))
            ladder[rung] = rec
            _save_val_inc()
            print(
                f"  {rung:36s}: val_acc={rec['acc']:.2f}% | sep_hid={rec['sep_hidden']:.2f}% | sp={rec['mean_spikes']:.2f} | cos={rec['kp_ro_cos']:.3f} | t={rec['time_s']}s",
                flush=True,
            )
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
            futs = [ex.submit(_ssc_val_worker, (r, dev_str)) for r in todo]
            for fut in as_completed(futs):
                rung, rec = fut.result()
                ladder[rung] = rec
                _save_val_inc()
                print(
                    f"  {rung:36s}: val_acc={rec['acc']:.2f}% | sep_hid={rec['sep_hidden']:.2f}% | sp={rec['mean_spikes']:.2f} | cos={rec['kp_ro_cos']:.3f} | t={rec['time_s']}s",
                    flush=True,
                )

    summary = _save_val_inc()
    print(f"Saved SSC Val Ladder -> top_kp={summary['top_ssc_kp']} ({summary['top_ssc_val_acc']:.2f}%) vs S0={summary['s0_val_acc']:.2f}%", flush=True)
    return summary


def _ssc_full_seed_worker(args: Tuple[int, str, str]) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    seed, top_kp, dev_str = args
    dev = torch.device(dev_str)
    if dev.type == "cpu":
        torch.set_num_threads(2)

    d = load_ssc(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr, X_te, y_te = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    res = {
        "S0_Ref_K0_384": _train_eval_ssc("S0_Ref_K0_384", X_tr, y_tr, X_te, y_te, seed=seed, eval_lesions=False, device=dev),
        "Top_KP": _train_eval_ssc(top_kp, X_tr, y_tr, X_te, y_te, seed=seed, eval_lesions=True, device=dev),
    }
    print(
        f"[SSC Seed {seed} | {dev.type}] S0={res['S0_Ref_K0_384']['acc']:.2f}% | "
        f"TopKP({top_kp})={res['Top_KP']['acc']:.2f}% (cos={res['Top_KP']['kp_ro_cos']:.3f}, shufD={res['Top_KP']['shuffled_delays']:.2f}%, "
        f"tRev={res['Top_KP']['time_reversed']:.2f}%, g10x={res['Top_KP']['gain_10x']:.2f}%, "
        f"sep_hid={res['Top_KP']['sep_hidden']:.2f}%)",
        flush=True,
    )
    return seed, res


def run_ssc_full(*, dev_str: str = "cpu") -> Dict[str, Any]:
    t0 = time.perf_counter()
    val_sum = json.loads(SSC_VAL_PATH.read_text()) if SSC_VAL_PATH.exists() else run_ssc_val(dev_str=dev_str)
    top_kp = str(val_sum["top_ssc_kp"])
    per_rung_rows: Dict[str, List[Dict[str, float]]] = {}
    per_seed: Dict[str, Any] = {}

    def _record_seed(s: int, res: Dict[str, Dict[str, Any]]) -> None:
        per_seed[str(s)] = res
        for rk, rdict in res.items():
            per_rung_rows.setdefault(rk, []).append({k: float(v) for k, v in rdict.items() if isinstance(v, (int, float, bool))})
        out_inc = {
            "seeds": SEEDS,
            "locked_val": val_sum,
            "rungs": {rk: summarize_dicts(rows) for rk, rows in per_rung_rows.items()},
            "per_seed": per_seed,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
        }
        SSC_FULL_PATH.write_text(json.dumps(out_inc, indent=2))
        save_combined()

    if dev_str != "cpu":
        for seed in SEEDS:
            _, res = _ssc_full_seed_worker((seed, top_kp, dev_str))
            _record_seed(seed, res)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as ex:
            futs = [ex.submit(_ssc_full_seed_worker, (s, top_kp, dev_str)) for s in SEEDS]
            for fut in as_completed(futs):
                seed, res = fut.result()
                _record_seed(seed, res)

    out = json.loads(SSC_FULL_PATH.read_text())
    print("\n=== EXP 20B SSC-35 FULL TEST SUMMARY (3 SEEDS) ===", flush=True)
    for rk, sdict in out["rungs"].items():
        print(f"  {rk:26s}: acc={sdict['acc']['mean']:.2f}% +- {sdict['acc']['std']:.2f}% | sp={sdict['mean_spikes']['mean']:.2f}", flush=True)
    return out


def _make_cl_net(in_dim: int, num_classes: int, max_delay: int, rung: str, seed: int) -> PAULASpikingNetwork:
    use_lcne = rung == "Unified_LCNE_STC"
    use_cons = rung in ("Unified_LCNE_STC", "Lesion_No_LCNE_STC")
    cfg = PAULASpikingConfig(
        delta_decay=0.95,
        heterogeneous_decay=True,
        decay_min=0.80,
        decay_max=0.97,
        gamma_e=0.85,
        lambda_param=10.0,
        r_base=0.35,
        b_base=0.80,
        c=4,
        max_delay=max_delay,
        homeostatic_r=True,
        f_target=0.10,
        k_homeo=1.8,
        ei_shunting=True,
        g_shunt=1.6,
        beta_inh=0.55,
        w_lat_inh=0.15,
        eligibility_traces=True,
        delay_elig_mode="spike_age",
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        n_ro_windows=4,
        eta_post=0.005,
        eta_delay=0.02,
        eta_rec=0.004,
        eta_ro=0.035,
        wd_ro=0.015,
        rh_decay=0.02,
        dendritic_kwta_frac=0.20,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_decay=0.25,
        metaplastic_consolidation=use_cons,
        alpha_consol=3.0 if use_cons else 0.0,
        beta_consol=20.0 if use_cons else 0.0,
        cil_mode=True,
        ro_norm_homeostasis=True,
        cil_comp_thresh=0.35,
        cil_neg_scale=0.30,
        cil_drift_free=use_cons,
        beta_col_shield=28.0 if use_cons else 0.0,
        neuron_consolidation=use_cons,
        alpha_neuron_consol=0.22 if use_cons else 0.0,
        beta_neuron_consol=24.0 if use_cons else 0.0,
        novelty_recruit_bonus=0.14 if use_cons else 0.0,
        neuron_alloc_temp=2.5 if use_cons else 0.0,
        cil_ro_hid_shield=use_cons,
        lpl_aux_weight=0.25,
        lpl_decorr_weight=0.20,
        lpl_mode="homeostatic_decorr",
        lpl_unsup_only=True,
        hlop_subspace_dim=48,
        hlop_eta=0.04,
        hlop_proj_strength=0.85 if use_lcne else 0.0,
        hlop_online_streaming=use_lcne,
        use_rust_kernel=True,
    )
    return PAULASpikingNetwork(in_dim, [384], num_classes, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed)


def _eval_cl_stream(
    name: str,
    task_batches_tr: List[Tuple[np.ndarray, np.ndarray, List[int], int]],
    X_te_by_task: List[Tuple[np.ndarray, np.ndarray]],
    *,
    in_dim: int,
    num_classes: int,
    max_delay: int,
    rung: str,
    seed: int,
    batch_size: int = 32,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed + 909)
    net = _make_cl_net(in_dim, num_classes, max_delay, rung, seed)
    assert isinstance(net.connectome, PAULAConnectome)

    x_t0, _, _, _ = task_batches_tr[0]
    net.pretrain_predictive_unsupervised(x_t0, epochs=4, batch_size=min(64, max(16, len(x_t0))), seed=seed)

    n_tasks = len(task_batches_tr)
    R = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    # Single flat continual stream per task block (ZERO boundary calls; only train_step_online)
    for tid, (xt, yt, _cl, n_ep) in enumerate(task_batches_tr):
        for _ in range(n_ep):
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), batch_size):
                idx = perm[s0 : s0 + batch_size]
                net.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))

        for ev_t in range(tid + 1):
            xev, yev = X_te_by_task[ev_t]
            preds = net.predict_scores(xev, batch_size=64).argmax(axis=1)
            R[tid, ev_t] = float((preds == yev).mean() * 100.0)

    h0 = net.hidden_layers[0]
    ortho_err = 0.0
    if h0.H_sub is not None:
        gram = h0.H_sub @ h0.H_sub.T
        ortho_err = float((gram - torch.eye(gram.shape[0])).abs().max().item())

    with torch.no_grad():
        x_chk = torch.from_numpy(X_te_by_task[-1][0][:16].astype(np.float32))
        _, _, outs, _ = net.forward_batch(x_chk, training=False)
        bin_ok = all(bool(torch.all((o["O_seq"] == 0.0) | (o["O_seq"] == 1.0)).item()) for o in outs if "O_seq" in o)

    final_accs = R[n_tasks - 1, :].tolist()
    out: Dict[str, Any] = {
        "cl_acc": float(np.mean(final_accs)),
        "cl_forget": float(compute_forgetting(R)),
        "task0_final": float(final_accs[0]),
        "per_task_final": final_accs,
        "used_hlop_dims": float(h0._hlop_used),
        "n_lcne_triggers": float(len(net.auto_trigger_steps)),
        "orthonorm_err": ortho_err,
        "all_spikes_binary": 1.0 if bin_ok else 0.0,
    }
    if name == "CrossDomain_SHD_to_NMNIST_10task":
        out["shd_retention_acc"] = float(np.mean(final_accs[:5]))
        out["nmnist_final_acc"] = float(np.mean(final_accs[5:]))
    return out


def _cl_seed_worker(seed: int) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"
    torch.set_num_threads(2)

    d_shd80 = load_shd(n_bins=80, n_channels=140, max_time=1.0)
    d_shd40 = load_shd(n_bins=40, n_channels=140, max_time=1.0)
    d_ssc = load_ssc(n_bins=50, n_channels=140, max_time=1.0)
    d_dvsg = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    d_nm = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=seed)

    rng = np.random.default_rng(seed)
    res: Dict[str, Dict[str, Any]] = {}
    rungs = ["Unified_LCNE_STC", "Lesion_No_LCNE_STC", "Lesion_Naive_Live"]

    # 1. SHD_10task
    shd_tr = [(d_shd80["X_train"][np.isin(d_shd80["y_train"], [2*t, 2*t+1])], d_shd80["y_train"][np.isin(d_shd80["y_train"], [2*t, 2*t+1])], [2*t, 2*t+1], 8) for t in range(10)]
    shd_te = [(d_shd80["X_test"][np.isin(d_shd80["y_test"], [2*t, 2*t+1])], d_shd80["y_test"][np.isin(d_shd80["y_test"], [2*t, 2*t+1])]) for t in range(10)]
    res["SHD_10task"] = {rk: _eval_cl_stream("SHD_10task", shd_tr, shd_te, in_dim=140, num_classes=20, max_delay=20, rung=rk, seed=seed, batch_size=32) for rk in rungs}

    # 2. SSC14_7task (capped 900 train/cls, 250 test/cls)
    ssc_tr_l, ssc_te_l = [], []
    for t in range(7):
        cl = [2*t, 2*t+1]
        itr = np.concatenate([rng.choice(np.flatnonzero(d_ssc["y_train"] == c), size=min(900, np.sum(d_ssc["y_train"] == c)), replace=False) for c in cl])
        ite = np.concatenate([rng.choice(np.flatnonzero(d_ssc["y_test"] == c), size=min(250, np.sum(d_ssc["y_test"] == c)), replace=False) for c in cl])
        ssc_tr_l.append((d_ssc["X_train"][itr].astype(np.float32), d_ssc["y_train"][itr], cl, 6))
        ssc_te_l.append((d_ssc["X_test"][ite].astype(np.float32), d_ssc["y_test"][ite]))
    res["SSC14_7task"] = {rk: _eval_cl_stream("SSC14_7task", ssc_tr_l, ssc_te_l, in_dim=140, num_classes=14, max_delay=18, rung=rk, seed=seed, batch_size=64) for rk in rungs}

    # 3. DVSGesture_5task (classes 0..9, 2/task)
    dvsg_tr = [(d_dvsg["X_train"][np.isin(d_dvsg["y_train"], [2*t, 2*t+1])].astype(np.float32), d_dvsg["y_train"][np.isin(d_dvsg["y_train"], [2*t, 2*t+1])], [2*t, 2*t+1], 14) for t in range(5)]
    dvsg_te = [(d_dvsg["X_test"][np.isin(d_dvsg["y_test"], [2*t, 2*t+1])].astype(np.float32), d_dvsg["y_test"][np.isin(d_dvsg["y_test"], [2*t, 2*t+1])]) for t in range(5)]
    res["DVSGesture_5task"] = {rk: _eval_cl_stream("DVSGesture_5task", dvsg_tr, dvsg_te, in_dim=512, num_classes=10, max_delay=16, rung=rk, seed=seed, batch_size=32) for rk in rungs}

    # 4. CrossDomain_SHD_to_NMNIST_10task inside ONE unified 718-ch connectome!
    # Audio slice [0:140] + Visual slice [140:718], shared 384-neuron hidden sheet + 20-class readout + LC-NE
    D_total = 140 + int(d_nm["X_train"].shape[2])  # 140 + 578 = 718
    cd_tr, cd_te = [], []
    for t in range(5):
        cl = [2*t, 2*t+1]
        mtr = np.isin(d_shd40["y_train"], cl)
        mte = np.isin(d_shd40["y_test"], cl)
        xtr_pad = np.zeros((int(mtr.sum()), 40, D_total), dtype=np.float32)
        xtr_pad[:, :, :140] = d_shd40["X_train"][mtr]
        xte_pad = np.zeros((int(mte.sum()), 40, D_total), dtype=np.float32)
        xte_pad[:, :, :140] = d_shd40["X_test"][mte]
        cd_tr.append((xtr_pad, d_shd40["y_train"][mtr], cl, 8))
        cd_te.append((xte_pad, d_shd40["y_test"][mte]))
    for t in range(5):
        cl = [2*t, 2*t+1]
        mtr = np.isin(d_nm["y_train"], cl)
        mte = np.isin(d_nm["y_test"], cl)
        xtr_pad = np.zeros((int(mtr.sum()), 30, D_total), dtype=np.float32)
        xtr_pad[:, :, 140:] = d_nm["X_train"][mtr]
        xte_pad = np.zeros((int(mte.sum()), 30, D_total), dtype=np.float32)
        xte_pad[:, :, 140:] = d_nm["X_test"][mte]
        cd_tr.append((xtr_pad, d_nm["y_train"][mtr] + 10, [c + 10 for c in cl], 8))
        cd_te.append((xte_pad, d_nm["y_test"][mte] + 10))
    res["CrossDomain_SHD_to_NMNIST_10task"] = {
        rk: _eval_cl_stream("CrossDomain_SHD_to_NMNIST_10task", cd_tr, cd_te, in_dim=D_total, num_classes=20, max_delay=14, rung=rk, seed=seed, batch_size=32)
        for rk in rungs
    }

    print(
        f"[CL Seed {seed}] SHD={res['SHD_10task']['Unified_LCNE_STC']['cl_acc']:.2f}% (naive={res['SHD_10task']['Lesion_Naive_Live']['cl_acc']:.2f}%) | "
        f"SSC14={res['SSC14_7task']['Unified_LCNE_STC']['cl_acc']:.2f}% | "
        f"DVSG={res['DVSGesture_5task']['Unified_LCNE_STC']['cl_acc']:.2f}% | "
        f"SHD->NMNIST={res['CrossDomain_SHD_to_NMNIST_10task']['Unified_LCNE_STC']['cl_acc']:.2f}% "
        f"(SHD_ret={res['CrossDomain_SHD_to_NMNIST_10task']['Unified_LCNE_STC']['shd_retention_acc']:.2f}%, "
        f"NMNIST={res['CrossDomain_SHD_to_NMNIST_10task']['Unified_LCNE_STC']['nmnist_final_acc']:.2f}% vs naive SHD_ret={res['CrossDomain_SHD_to_NMNIST_10task']['Lesion_Naive_Live']['shd_retention_acc']:.2f}%)",
        flush=True,
    )
    return seed, res


def run_cl_suite() -> Dict[str, Any]:
    t0 = time.perf_counter()
    agg: Dict[str, Dict[str, List[Dict[str, float]]]] = {}
    per_seed: Dict[str, Any] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as ex:
        futs = [ex.submit(_cl_seed_worker, s) for s in SEEDS]
        for fut in as_completed(futs):
            seed, res = fut.result()
            per_seed[str(seed)] = res
            for b_name, rmap in res.items():
                agg.setdefault(b_name, {})
                for rk, rdict in rmap.items():
                    agg[b_name].setdefault(rk, []).append({k: float(v) for k, v in rdict.items() if isinstance(v, (int, float, bool))})

    summary = {
        "seeds": SEEDS,
        "benchmarks": {
            b_name: {rk: summarize_dicts(rows) for rk, rows in rmap.items()} for b_name, rmap in agg.items()
        },
        "per_seed": per_seed,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    CL_PATH.write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 20B UNIFIED BOUNDARY-FREE & CROSS-DOMAIN CL SUMMARY (3 SEEDS) ===", flush=True)
    for b_name, rmap in summary["benchmarks"].items():
        print(f"  [{b_name}]", flush=True)
        for rk, sd in rmap.items():
            extra = ""
            if "shd_retention_acc" in sd:
                extra = f" | SHD_ret={sd['shd_retention_acc']['mean']:.2f}% NMNIST={sd['nmnist_final_acc']['mean']:.2f}%"
            print(
                f"    {rk:20s}: acc={sd['cl_acc']['mean']:.2f}% +- {sd['cl_acc']['std']:.2f}% | "
                f"forget={sd['cl_forget']['mean']:.2f}% | used_hlop={sd['used_hlop_dims']['mean']:.1f} trig={sd['n_lcne_triggers']['mean']:.1f}{extra}",
                flush=True,
            )
    return summary


def save_combined() -> None:
    out: Dict[str, Any] = {"seeds": SEEDS}
    if SSC_FULL_PATH.exists():
        out["ssc_35class"] = json.loads(SSC_FULL_PATH.read_text())
    elif SSC_VAL_PATH.exists():
        out["ssc_val"] = json.loads(SSC_VAL_PATH.read_text())
    if CL_PATH.exists():
        out["unified_continual_learning"] = json.loads(CL_PATH.read_text())
    COMBINED_PATH.write_text(json.dumps(out, indent=2))
    print(f"Saved combined Exp 20B results to {COMBINED_PATH}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("ssc_val", "ssc_full", "cl", "all"), default="all")
    p.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = p.parse_args()
    dev_str = "mps" if (args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available())) else "cpu"
    if args.part in ("ssc_val", "all"):
        run_ssc_val(dev_str=dev_str)
    if args.part in ("ssc_full", "all"):
        run_ssc_full(dev_str=dev_str)
    if args.part in ("cl", "all"):
        run_cl_suite()
    save_combined()
