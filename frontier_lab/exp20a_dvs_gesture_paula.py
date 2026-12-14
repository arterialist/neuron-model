"""Experiment 20A: IBM DVS128 Gesture (11-Class) on Pure 0%-Backprop PAULA + ALERM.

Follows the official CVPR 2017 subject-disjoint split (users 1..23 train, 24..29 test),
strict validation-before-test discipline (`user 20..23` held-out validation ladder in `--mode val`
before touching `X_test` in `--mode full`), 3 seeds [11, 23, 44], strict B=1 online streaming,
and 5 causal lesions/invariance checks (shuffled delays, time reversal, frozen hidden, 10x/0.1x gain).

0% backpropagation, 0% data augmentation, 0% test-set leakage, strictly binary spikes {0, 1}.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import torch

from frontier_lab.data_loaders import load_dvs_gesture
from frontier_lab.exp7a_deep_paula_shd_nmnist import _hard_gate_metrics, _probe_linear_sep, summarize_dicts
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

SEEDS = [11, 23, 44]
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp20a_val_ladder.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp20a_dvs_gesture_paula.json"


def _raw_nwin_sep(
    X_tr: np.ndarray, y_tr: np.ndarray, X_ev: np.ndarray, y_ev: np.ndarray, num_classes: int, n_win: int = 4
) -> float:
    tr_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_tr.astype(np.float32), n_win, axis=1)], axis=1)
    ev_raw = np.concatenate([c.mean(axis=1) for c in np.array_split(X_ev.astype(np.float32), n_win, axis=1)], axis=1)
    return _probe_linear_sep(tr_raw, y_tr, ev_raw, y_ev, num_classes=num_classes, alpha=2.0)


def _make_cfg_exp20a(
    rung: str,
    *,
    max_delay: int = 20,
    use_rust_kernel: bool = True,
) -> Tuple[List[int], PAULASpikingConfig, bool, Dict[str, Any]]:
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
        input_shunt_norm=True,
        input_shunt_eps=0.05,
        sfa_enabled=True,
        sfa_inc=0.20,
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
        eta_ro=0.030,
        wd_ro=0.012,
        rh_decay=0.05,
        ro_scale_norm=True,
        use_rust_kernel=use_rust_kernel,
    )

    if rung == "D0_Raw_OnlinePAULAReadout":
        c = PAULASpikingConfig(**base_kw, n_ro_windows=4, retrograde_credit="aligned_retro")
        c.homeostatic_r = False
        c.ei_shunting = False
        c.heterogeneous_lambda = False
        c.heterogeneous_decay = False
        c.sfa_enabled = False
        c.sfa_resonant = False
        c.recurrent_ei = False
        c.plastic_delays = False
        c.n_branches = 1
        c.dendritic_nonlin = "none"
        c.dendritic_decay_vec = None
        c.lpl_aux_weight = 0.0
        c.retro_rms_norm = False
        return [], c, False, {"hidden_dims": [], "n_ro_windows": 4, "credit": "none"}

    if rung == "D1_PAULA_384_4Win_Aligned":
        c = PAULASpikingConfig(**base_kw, n_ro_windows=4, retrograde_credit="aligned_retro")
        return [384], c, True, {"hidden_dims": [384], "n_ro_windows": 4, "credit": "aligned_retro"}

    if rung == "D2_PAULA_512_6Win_Cosine_Aligned":
        kw = dict(base_kw)
        kw.update(
            n_ro_windows=6,
            ro_cosine_homeo=True,
            ro_cosine_gain=12.0,
            ro_label_smooth=0.03,
            wd_ro=0.010,
            eta_ro=0.032,
            retrograde_credit="aligned_retro",
        )
        c = PAULASpikingConfig(**kw)
        return [512], c, True, {"hidden_dims": [512], "n_ro_windows": 6, "credit": "aligned_retro+cosine12"}

    if rung == "D3_PAULA_2L_384_Multiscale_Aligned":
        kw = dict(base_kw)
        kw.update(
            r_base=0.28,
            b_base=0.68,
            n_ro_windows=4,
            multiscale_readout=True,
            deep_init_mult=2.2,
            retrograde_credit="aligned_retro",
        )
        c = PAULASpikingConfig(**kw)
        return [384, 384], c, True, {"hidden_dims": [384, 384], "n_ro_windows": 4, "credit": "aligned_retro+ms"}

    if rung == "D4_PAULA_512_KP_Matched":
        kw = dict(base_kw)
        kw.update(
            n_ro_windows=6,
            ro_cosine_homeo=True,
            ro_cosine_gain=12.0,
            ro_label_smooth=0.03,
            wd_ro=0.015,
            eta_ro=0.032,
            retrograde_credit="kolen_pollack_retro",
            kp_rms_matched=True,
            synaptic_scaling_homeo=True,
            f_target=0.09,
            syn_scale_eta=0.025,
            k_homeo=2.2,
        )
        c = PAULASpikingConfig(**kw)
        return [512], c, True, {"hidden_dims": [512], "n_ro_windows": 6, "credit": "kolen_pollack_rms+synscale"}

    raise ValueError(f"Unknown Exp 20A rung: {rung}")


def _verify_binary_spikes(net: PAULASpikingNetwork, X_sample: np.ndarray) -> float:
    with torch.no_grad():
        xb = torch.from_numpy(np.asarray(X_sample[: min(32, len(X_sample))], dtype=np.float32)).to(net.device)
        V_ro, _, outs, _ = net.forward_batch(xb, record_traces=False, update_homeostasis=False, training=False)
        ok = bool(torch.isfinite(V_ro).all().item())
        for o in outs:
            if "O_seq" in o:
                osq = o["O_seq"]
                ok = ok and bool(torch.all((osq == 0.0) | (osq == 1.0)).item())
        if net._has_lcne_slice and net.connectome is not None:
            st_c = net.connectome.init_state(int(xb.shape[0]))
            I_ext_c = torch.zeros((int(xb.shape[0]), net.connectome.N), dtype=torch.float32, device=net.device)
            I_ext_c[:, net.connectome.slices["acc_err"]] = torch.relu(V_ro)
            for t_c in range(4):
                o_c = net.connectome.step_tick(st_c, t_c, I_ext=I_ext_c)
                ok = ok and bool(torch.all((o_c == 0.0) | (o_c == 1.0)).item())
        return 1.0 if ok else 0.0


def _eval_causal_lesions(
    net: PAULASpikingNetwork,
    X_te: np.ndarray,
    y_te: np.ndarray,
    *,
    seed: int,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["gain_10x"] = float((net.predict_scores(X_te * 10.0, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    out["gain_01x"] = float((net.predict_scores(X_te * 0.1, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    out["time_reversed"] = float((net.predict_scores(X_te[:, ::-1, :].copy(), batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)

    # Shuffled delay lesion: save learned delays, permute them uniformly per layer, eval, restore
    saved_delays = [lyr.delays.detach().clone() for lyr in net.hidden_layers]
    rng = np.random.default_rng(seed + 888)
    for lyr in net.hidden_layers:
        flat = lyr.delays.reshape(-1)
        perm = torch.from_numpy(rng.permutation(flat.numel())).to(device=flat.device, dtype=torch.long)
        lyr.delays.copy_(flat[perm].view_as(lyr.delays))
        lyr._dirty_bins = True
    out["shuffled_delays"] = float((net.predict_scores(X_te, batch_size=64).argmax(axis=1) == y_te).mean() * 100.0)
    for lyr, d_orig in zip(net.hidden_layers, saved_delays):
        lyr.delays.copy_(d_orig)
        lyr._dirty_bins = True
    return out


def _train_eval_dvs(
    rung: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    unsup_epochs: int,
    epochs: int,
    batch_size: int,
    seed: int,
    sep_raw: float,
    b1_mode: bool = False,
    learn_hidden_override: Optional[bool] = None,
    run_lesions: bool = False,
    device: Optional[torch.device] = None,
) -> Tuple[PAULASpikingNetwork, Dict[str, Any]]:
    dev = device if device is not None else torch.device("cpu")
    use_rust = dev.type == "cpu"
    hdims, cfg, learn_h, meta = _make_cfg_exp20a(rung, max_delay=20, use_rust_kernel=use_rust)
    if learn_hidden_override is not None:
        learn_h = bool(learn_hidden_override)
    if b1_mode:
        cfg.sfa_resonant = False
        cfg.lpl_aux_weight = 0.0
        cfg.eta_post = 0.010
        cfg.eta_delay = 0.03
        cfg.eta_ro = 0.020

    t0 = time.perf_counter()
    net = PAULASpikingNetwork(
        in_dim=int(X_tr.shape[2]),
        hidden_dims=hdims,
        num_classes=11,
        cfg=cfg,
        learn_hidden=learn_h,
        hid_init_scale=4.2,
        seed=seed,
        device=dev,
    )
    if hdims and unsup_epochs > 0 and learn_h:
        net.pretrain_predictive_unsupervised(X_tr, epochs=unsup_epochs, batch_size=max(32, batch_size), lr_scale=0.6, seed=seed)

    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))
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

    scores = net.predict_scores(X_ev, batch_size=64)
    acc = float((scores.argmax(axis=1) == y_ev).mean() * 100.0)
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
        "all_spikes_binary": _verify_binary_spikes(net, X_ev),
        "time_s": round(time.perf_counter() - t0, 1),
    }
    if hdims:
        gate = _hard_gate_metrics(net, X_tr, y_tr, X_ev, y_ev, num_classes=11, sep_raw=sep_raw, mean_spikes=sp_last, seed=seed)
        rec.update(gate)
    if run_lesions:
        rec.update(_eval_causal_lesions(net, X_ev, y_ev, seed=seed))
    return net, rec


def _val_worker(args: Tuple[str, int, float]) -> Tuple[str, Dict[str, Any]]:
    rung, seed, sep_raw = args
    torch.set_num_threads(2)

    d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    X_tr, y_tr = d["X_train_sub"].astype(np.float32), d["y_train_sub"]
    X_va, y_va = d["X_val"].astype(np.float32), d["y_val"]
    _, rec = _train_eval_dvs(
        rung, X_tr, y_tr, X_va, y_va, unsup_epochs=5, epochs=22, batch_size=32, seed=seed, sep_raw=sep_raw
    )
    return rung, rec


def run_val_ladder() -> Dict[str, Any]:
    d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    sep_raw = _raw_nwin_sep(
        d["X_train_sub"].astype(np.float32), d["y_train_sub"], d["X_val"].astype(np.float32), d["y_val"], num_classes=11
    )
    rungs = [
        "D0_Raw_OnlinePAULAReadout",
        "D1_PAULA_384_4Win_Aligned",
        "D2_PAULA_512_6Win_Cosine_Aligned",
        "D3_PAULA_2L_384_Multiscale_Aligned",
        "D4_PAULA_512_KP_Matched",
    ]
    print(f"=== [Exp 20A DVS128 Gesture Val Ladder] users_val={np.unique(d['user_val']).tolist()} raw_sep={sep_raw:.2f}% ===", flush=True)
    ladder: Dict[str, Dict[str, Any]] = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as ex:
        futs = [ex.submit(_val_worker, (r, 11, sep_raw)) for r in rungs]
        for fut in as_completed(futs):
            rung, rec = fut.result()
            ladder[rung] = rec
            print(f"  {rung:36s}: val_acc={rec['acc']:.2f}% | sp={rec['mean_spikes']:.2f} | bin={rec['all_spikes_binary']} | t={rec['time_s']}s", flush=True)

    aligned_cands = ["D1_PAULA_384_4Win_Aligned", "D2_PAULA_512_6Win_Cosine_Aligned", "D3_PAULA_2L_384_Multiscale_Aligned"]
    top_aligned = max(aligned_cands, key=lambda r: ladder[r]["acc"])
    summary = {
        "seed": 11,
        "sep_raw_val": sep_raw,
        "top_aligned": top_aligned,
        "top_aligned_val_acc": float(ladder[top_aligned]["acc"]),
        "kp_rung": "D4_PAULA_512_KP_Matched",
        "kp_val_acc": float(ladder["D4_PAULA_512_KP_Matched"]["acc"]),
        "ladder": ladder,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Saved Exp 20A Val Ladder -> top_aligned={top_aligned} ({summary['top_aligned_val_acc']:.2f}%), KP={summary['kp_val_acc']:.2f}%", flush=True)
    return summary


def _full_seed_worker(args: Tuple[int, str, str, bool]) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    seed, top_aligned, dev_str, include_b1 = args
    dev = torch.device(dev_str)
    if dev.type == "cpu":
        torch.set_num_threads(2)

    d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"]
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"]
    sep_raw = _raw_nwin_sep(X_tr, y_tr, X_te, y_te, num_classes=11, n_win=4)

    res: Dict[str, Dict[str, Any]] = {}
    _, res["D0_Raw_OnlinePAULAReadout"] = _train_eval_dvs(
        "D0_Raw_OnlinePAULAReadout", X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=22, batch_size=32, seed=seed, sep_raw=sep_raw, device=dev
    )
    _, res["Top_Aligned"] = _train_eval_dvs(
        top_aligned, X_tr, y_tr, X_te, y_te, unsup_epochs=5, epochs=22, batch_size=32, seed=seed, sep_raw=sep_raw, run_lesions=True, device=dev
    )
    _, res["Top_KP"] = _train_eval_dvs(
        "D4_PAULA_512_KP_Matched", X_tr, y_tr, X_te, y_te, unsup_epochs=5, epochs=22, batch_size=32, seed=seed, sep_raw=sep_raw, run_lesions=True, device=dev
    )
    _, res["Lesion_FrozenHidden"] = _train_eval_dvs(
        top_aligned, X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=22, batch_size=32, seed=seed, sep_raw=sep_raw, learn_hidden_override=False, device=dev
    )
    if include_b1:
        _, res["B1_Streaming_Aligned"] = _train_eval_dvs(
            top_aligned, X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=6, batch_size=1, seed=seed, sep_raw=sep_raw, b1_mode=True, device=torch.device("cpu")
        )
        _, res["B1_Streaming_KP"] = _train_eval_dvs(
            "D4_PAULA_512_KP_Matched", X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=6, batch_size=1, seed=seed, sep_raw=sep_raw, b1_mode=True, device=torch.device("cpu")
        )
    b1_msg = (
        f" | B1_Align={res['B1_Streaming_Aligned']['acc']:.2f}% | B1_KP={res['B1_Streaming_KP']['acc']:.2f}%"
        if include_b1
        else ""
    )
    print(
        f"[Seed {seed} | {dev.type}] D0={res['D0_Raw_OnlinePAULAReadout']['acc']:.2f}% | "
        f"TopAligned={res['Top_Aligned']['acc']:.2f}% (shufD={res['Top_Aligned']['shuffled_delays']:.2f}%, "
        f"tRev={res['Top_Aligned']['time_reversed']:.2f}%, g10x={res['Top_Aligned']['gain_10x']:.2f}%, "
        f"g01x={res['Top_Aligned']['gain_01x']:.2f}%) | "
        f"KP={res['Top_KP']['acc']:.2f}% | Frozen={res['Lesion_FrozenHidden']['acc']:.2f}%{b1_msg}",
        flush=True,
    )
    return seed, res


def _b1_seed_worker(args: Tuple[int, str]) -> Tuple[int, Dict[str, Dict[str, Any]]]:
    seed, top_aligned = args
    torch.set_num_threads(2)
    d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"]
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"]
    sep_raw = _raw_nwin_sep(X_tr, y_tr, X_te, y_te, num_classes=11, n_win=4)
    res: Dict[str, Dict[str, Any]] = {}
    _, res["B1_Streaming_Aligned"] = _train_eval_dvs(
        top_aligned, X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=6, batch_size=1, seed=seed, sep_raw=sep_raw, b1_mode=True, device=torch.device("cpu")
    )
    _, res["B1_Streaming_KP"] = _train_eval_dvs(
        "D4_PAULA_512_KP_Matched", X_tr, y_tr, X_te, y_te, unsup_epochs=0, epochs=6, batch_size=1, seed=seed, sep_raw=sep_raw, b1_mode=True, device=torch.device("cpu")
    )
    print(
        f"[B=1 Seed {seed}] B1_Align={res['B1_Streaming_Aligned']['acc']:.2f}% (sp={res['B1_Streaming_Aligned']['mean_spikes']:.2f}, t={res['B1_Streaming_Aligned']['time_s']}s) | "
        f"B1_KP={res['B1_Streaming_KP']['acc']:.2f}% (cos={res['B1_Streaming_KP']['kp_ro_cos']:.3f}, t={res['B1_Streaming_KP']['time_s']}s)",
        flush=True,
    )
    return seed, res


def _rebuild_rungs_from_per_seed(per_seed: Dict[str, Any]) -> Dict[str, Any]:
    per_rung_rows: Dict[str, List[Dict[str, float]]] = {}
    for s in SEEDS:
        res = per_seed.get(str(s), {})
        for rk, rdict in res.items():
            per_rung_rows.setdefault(rk, []).append({k: float(v) for k, v in rdict.items() if isinstance(v, (int, float, bool))})
    return {rk: summarize_dicts(rows) for rk, rows in per_rung_rows.items()}


def run_full_benchmark(*, include_b1: bool = True, dev_str: str = "cpu") -> Dict[str, Any]:
    t0 = time.perf_counter()
    val_sum = json.loads(VAL_RESULTS_PATH.read_text()) if VAL_RESULTS_PATH.exists() else run_val_ladder()
    top_aligned = str(val_sum["top_aligned"])

    d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
    sep_raw_test = _raw_nwin_sep(d["X_train"].astype(np.float32), d["y_train"], d["X_test"].astype(np.float32), d["y_test"], num_classes=11)

    per_seed: Dict[str, Any] = {}
    if dev_str != "cpu":
        for seed in SEEDS:
            _, res = _full_seed_worker((seed, top_aligned, dev_str, include_b1))
            per_seed[str(seed)] = res
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as ex:
            futs = [ex.submit(_full_seed_worker, (s, top_aligned, dev_str, include_b1)) for s in SEEDS]
            for fut in as_completed(futs):
                seed, res = fut.result()
                per_seed[str(seed)] = res

    summary = {
        "dataset": "IBM DVS128 Gesture (11 classes, user 1..23 train / user 24..29 test)",
        "seeds": SEEDS,
        "sep_raw_test": sep_raw_test,
        "locked_val": val_sum,
        "rungs": _rebuild_rungs_from_per_seed(per_seed),
        "per_seed": per_seed,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print("\n=== EXP 20A DVS128 GESTURE SUMMARY (3 SEEDS) ===", flush=True)
    for rk, sdict in summary["rungs"].items():
        print(f"  {rk:26s}: acc={sdict['acc']['mean']:.2f}% +- {sdict['acc']['std']:.2f}% | bin={sdict['all_spikes_binary']['mean']:.1f}", flush=True)
    print(f"Saved Exp 20A results to {FULL_RESULTS_PATH} in {summary['elapsed_sec']}s", flush=True)
    return summary


def run_b1_cpu() -> Dict[str, Any]:
    t0 = time.perf_counter()
    val_sum = json.loads(VAL_RESULTS_PATH.read_text()) if VAL_RESULTS_PATH.exists() else run_val_ladder()
    top_aligned = str(val_sum["top_aligned"])
    if FULL_RESULTS_PATH.exists():
        summary = json.loads(FULL_RESULTS_PATH.read_text())
    else:
        d = load_dvs_gesture(n_bins=50, pool=8, max_time_s=2.0)
        summary = {
            "dataset": "IBM DVS128 Gesture (11 classes, user 1..23 train / user 24..29 test)",
            "seeds": SEEDS,
            "sep_raw_test": _raw_nwin_sep(d["X_train"].astype(np.float32), d["y_train"], d["X_test"].astype(np.float32), d["y_test"], num_classes=11),
            "locked_val": val_sum,
            "per_seed": {},
        }

    per_seed = summary.setdefault("per_seed", {})
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(SEEDS), mp_context=ctx) as ex:
        futs = [ex.submit(_b1_seed_worker, (s, top_aligned)) for s in SEEDS]
        for fut in as_completed(futs):
            seed, res = fut.result()
            per_seed.setdefault(str(seed), {}).update(res)

    summary["rungs"] = _rebuild_rungs_from_per_seed(per_seed)
    summary["b1_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    FULL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"Merged B=1 streaming into {FULL_RESULTS_PATH} in {summary['b1_elapsed_sec']}s", flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("val", "full", "full_mps", "b1_cpu", "all"), default="all")
    p.add_argument("--device", choices=("auto", "mps", "cpu"), default="auto")
    args = p.parse_args()
    auto_dev = "mps" if (args.device == "mps" or (args.device == "auto" and torch.backends.mps.is_available())) else "cpu"
    if args.mode in ("val", "all"):
        run_val_ladder()
    if args.mode == "full_mps":
        run_full_benchmark(include_b1=False, dev_str="mps" if torch.backends.mps.is_available() else "cpu")
    elif args.mode == "b1_cpu":
        run_b1_cpu()
    elif args.mode in ("full", "all"):
        run_full_benchmark(include_b1=True, dev_str=auto_dev)
