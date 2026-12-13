"""Phase 3A (`I3A`) Engine: Real-Time Engram Crystallization, Representational Drift, & Causal STC Pinning.

Tracks trajectories across t = 0..10 (init -> 5 SHD audio tasks -> 5 N-MNIST visual tasks) for:
  1. PAULA_Unified_CL (intact LC-NE + Frey-Morris STC + HLOP, 0% replay, 0% task IDs)
  2. Lesion_No_STC_PAULA (identical PAULA connectome & k-WTA & cil_mode with STC/HLOP ablated)
  3. BP_Sequential_Sparse (matched rate-sparse Backprop RSNN trained sequentially, 0% replay)

Also includes a fast inference-only `k-WTA` Pareto firewall sweep (`k_frac in {0.10, 0.20, 0.35, 0.50, 1.00}`)
used in Phase 3B Part 2 without duplicating PAULA training.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

NEURON_MODEL_ROOT = Path(__file__).resolve().parents[2]
INTERP_DIR = Path(__file__).resolve().parents[1]
for _p in (str(NEURON_MODEL_ROOT), str(INTERP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from frontier_lab.exp20b_ssc35_and_unified_cl import _make_cl_net  # noqa: E402
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork  # noqa: E402
from src.i2a_engine import (  # noqa: E402
    UnifiedMultiDomainEvaluator,
    _per_task_acc,
    decode_static_memory_inventory,
)
from src.models import BackpropRecurrentSNN, set_thread_caps  # noqa: E402


def _extract_static_weights(model: Any, d_audio: int = 140) -> Dict[str, np.ndarray]:
    """Extract static readout [N, 20], task [N, 10], domain score, sensory audio weights, and STC tags (ZERO data)."""
    is_paula = isinstance(model, PAULASpikingNetwork)
    if is_paula:
        ro = model.readout_layer
        w_ro = (ro.u_i_info if ro.cfg.metaplastic_consolidation else (ro.u_i_info + ro.u_i_plast)).detach().cpu().numpy()
        N = model.hidden_layers[0].out_dim
        hl = model.hidden_layers[0]
        w_in = (hl.u_i_info if hl.cfg.metaplastic_consolidation else (hl.u_i_info + hl.u_i_plast)).detach().cpu().numpy()
        w_in_aud = w_in.reshape(hl.in_dim, N, hl.n_branches)[:d_audio].reshape(-1).copy()
        u_p = hl.u_i_plast.detach().cpu().numpy().reshape(hl.in_dim, N, hl.n_branches)
        stc_a = np.abs(u_p[:d_audio]).sum(axis=(0, 2))
        stc_v = np.abs(u_p[d_audio:]).sum(axis=(0, 2))
        d_stc = (stc_a - stc_v) / (stc_a + stc_v + 1e-8)
    else:
        w_ro = model.ro.weight.detach().cpu().numpy().T
        N = model.hidden_dim
        w_in = model.fc_in.weight.detach().cpu().numpy().T
        w_in_aud = w_in[:d_audio].reshape(-1).copy()
        d_stc = np.zeros(N, dtype=np.float64)

    W_ro_win = w_ro.reshape(4, N, 20)
    W_ro_sum = W_ro_win.sum(axis=0)  # [N, 20]
    W_ro_mid = W_ro_win[1:3].sum(axis=0)  # [N, 20]

    s_cls = W_ro_sum - (W_ro_sum.sum(axis=1, keepdims=True) - W_ro_sum) / 19.0
    s_cls_mid = W_ro_mid - (W_ro_mid.sum(axis=1, keepdims=True) - W_ro_mid) / 19.0
    W_task = np.stack([W_ro_sum[:, 2 * t : 2 * t + 2].mean(axis=1) for t in range(10)], axis=1)
    s_task = W_task - (W_task.sum(axis=1, keepdims=True) - W_task) / 9.0
    d_ro = W_ro_sum[:, :10].mean(axis=1) - W_ro_sum[:, 10:].mean(axis=1)

    return {
        "W_ro_full": w_ro.copy(),
        "W_ro_sum": W_ro_sum.copy(),
        "W_in_aud": w_in_aud,
        "s_cls": s_cls,
        "s_cls_mid": s_cls_mid,
        "s_task": s_task,
        "d_ro": d_ro,
        "d_stc": d_stc,
    }


def _top_engram_sets(score_mat: np.ndarray, classes: Sequence[int], frac: float = 0.10) -> Dict[int, set]:
    N = score_mat.shape[0]
    k = max(4, int(round(frac * N)))
    return {int(c): set(np.argsort(score_mat[:, c])[-k:].tolist()) for c in classes}


def _mean_jaccard(sets_a: Dict[int, set], sets_b: Dict[int, set]) -> float:
    vals = []
    for c in sets_a:
        u = len(sets_a[c] | sets_b[c])
        vals.append(len(sets_a[c] & sets_b[c]) / float(max(1, u)))
    return float(np.mean(vals))


def _activity_dprime(O_seq: np.ndarray, y: np.ndarray, classes: Sequence[int]) -> np.ndarray:
    sp = O_seq.sum(axis=1)  # [B, N]
    N = sp.shape[1]
    out = np.zeros((N, max(classes) + 1), dtype=np.float64)
    for c in classes:
        mc = y == c
        mo = ~mc
        if np.any(mc) and np.any(mo):
            mu_c = sp[mc].mean(axis=0)
            mu_o = sp[mo].mean(axis=0)
            v_c = sp[mc].var(axis=0)
            v_o = sp[mo].var(axis=0)
            out[:, c] = (mu_c - mu_o) / np.sqrt(0.5 * (v_c + v_o) + 1e-4)
    return out


def _cosine_cols(A: np.ndarray, B: np.ndarray) -> float:
    num = np.sum(A * B, axis=0)
    den = (np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0)) + 1e-8
    return float(np.mean(num / den))


def _cosine_vec(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8))


def _quick_task_ablation_10(
    ev: UnifiedMultiDomainEvaluator,
    s_task: np.ndarray,
    active_tasks: Sequence[int],
    *,
    frac: float = 0.10,
) -> Dict[str, Any]:
    """Run exact 10% static-engram somatic ablation across active_tasks."""
    N = ev.N
    m = max(1, int(round(frac * N)))
    sc_a0, _ = ev.rollout_domain("audio")
    sc_v0, _ = ev.rollout_domain("visual")
    base_tasks = _per_task_acc(sc_a0.argmax(axis=1), ev.y_aud, sc_v0.argmax(axis=1), ev.y_vis)

    tgt_all, col_all, col_abs_all = [], [], []
    tgt_shd, col_shd = [], []
    for t in active_tasks:
        top_idx = np.argsort(s_task[:, t])[-m:]
        mask = torch.zeros(N, dtype=torch.bool)
        mask[top_idx] = True
        sa, _ = ev.rollout_domain("audio", ablate_mask=mask)
        sv, _ = ev.rollout_domain("visual", ablate_mask=mask)
        tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
        diff = base_tasks - tk
        others = [j for j in active_tasks if j != t]
        tgt_all.append(float(diff[t]))
        c_drop = float(np.mean(diff[others])) if others else 0.0
        c_abs = float(np.mean(np.abs(diff[others]))) if others else 0.0
        col_all.append(c_drop)
        col_abs_all.append(c_abs)
        if t < 5:
            tgt_shd.append(float(diff[t]))
            col_shd.append(c_drop)

    tm = float(np.mean(tgt_all))
    cm = float(np.mean(col_all))
    cab = float(np.mean(col_abs_all))
    out: Dict[str, Any] = {
        "target_task_drop": tm,
        "other_col_drop": cm,
        "other_abs_change": cab,
        "task_sr10": float(tm / max(0.5, cm)),
        "task_sr10_abs": float(tm / max(0.5, cab)),
    }
    if tgt_shd:
        ts = float(np.mean(tgt_shd))
        cs = float(np.mean(col_shd))
        out["shd_target_drop"] = ts
        out["shd_sr10"] = float(ts / max(0.5, cs))
    return out


def run_kwta_pareto_sweep(
    model: Any,
    data: Dict[str, Any],
    *,
    k_fracs: Sequence[float] = (0.10, 0.20, 0.35, 0.50, 1.00),
    steer_gain: float = 6.0,
    engram_frac: float = 0.15,
    seed: int = 11,
) -> Dict[str, Any]:
    """Causal dissection of the k-WTA Hijack Firewall Pareto frontier (works identically on PAULA & Backprop RSNN!)."""
    ev = UnifiedMultiDomainEvaluator(model, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"])
    sw = _extract_static_weights(model, d_audio=data["d_audio"])
    s_task = sw["s_task"]
    s_cls_mid = sw["s_cls_mid"]
    N = ev.N
    m_st = max(1, int(round(engram_frac * N)))
    Ta, Tv = ev.I_aud.shape[1], ev.I_vis.shape[1]
    wa0, wa1 = Ta // 4, (3 * Ta) // 4
    wv0, wv1 = Tv // 4, (3 * Tv) // 4
    I_std_a = max(1e-4, float(ev.I_aud.std().item()))
    I_std_v = max(1e-4, float(ev.I_vis.std().item()))
    da, dv = float(steer_gain) * I_std_a, float(steer_gain) * I_std_v
    rng = np.random.default_rng(seed + 8800)
    rand_draws = [rng.choice(N, size=m_st, replace=False) for _ in range(3)]

    def _rollout_with_kwta(
        domain: str,
        kw_k: int,
        *,
        ablate_mask: Optional[torch.Tensor] = None,
        I_delta: Optional[torch.Tensor] = None,
        return_spikes: bool = False,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if ev.is_paula:
            old_k = ev.kwta_k
            ev.kwta_k = int(kw_k)
            try:
                return ev.rollout_domain(domain, ablate_mask=ablate_mask, I_delta=I_delta, return_spikes=return_spikes)
            finally:
                ev.kwta_k = old_k
        # Backprop RSNN with optional post-hoc somatic k-WTA gate (identical top-k margin rule to PAULA!)
        I_base = ev.I_aud if domain == "audio" else ev.I_vis
        if I_delta is not None:
            I_base = I_base + I_delta
        B, T, H = I_base.shape
        keep_mask = (~ablate_mask.to(dtype=torch.bool)).to(torch.float32).unsqueeze(0) if ablate_mask is not None else None
        mem = torch.zeros((B, H), dtype=torch.float32)
        spk = torch.zeros((B, H), dtype=torch.float32)
        spk_list = []
        with torch.no_grad():
            for t in range(T):
                cur_t = I_base[:, t, :] + spk @ ev.w_rec
                mem = ev.beta * mem + (1.0 - ev.beta) * cur_t
                if keep_mask is not None:
                    mem = mem * keep_mask
                fired = mem >= 1.0
                if keep_mask is not None:
                    fired = fired & (keep_mask > 0.5)
                if kw_k > 0:
                    counts = fired.sum(dim=1)
                    if bool((counts > kw_k).any().item()):
                        margins = torch.where(fired, mem - 1.0, torch.full_like(mem, -1e9))
                        topk_idx = torch.topk(margins, k=kw_k, dim=1, largest=True).indices
                        keep_kw = torch.zeros_like(fired).scatter_(1, topk_idx, True)
                        fired = torch.where((counts > kw_k).unsqueeze(1), fired & keep_kw, fired)
                spk = fired.to(torch.float32)
                mem = mem * (1.0 - spk)
                spk_list.append(spk)
            O_seq = torch.stack(spk_list, dim=1)
            chunks = torch.chunk(O_seq, ev.model.n_ro_windows, dim=1)
            feat = torch.cat([c.mean(dim=1) for c in chunks], dim=1)
            logits = ev.model.ro(feat).numpy()
        return logits, (O_seq.numpy() if return_spikes else None)

    def _cos_rec(p0: np.ndarray, p1: np.ndarray) -> float:
        num = np.sum(p0 * p1, axis=1)
        den = (np.linalg.norm(p0, axis=1) * np.linalg.norm(p1, axis=1)) + 1e-8
        return float(np.mean(num / den))

    pareto: Dict[str, Any] = {}
    for kf in k_fracs:
        kw_k = 0 if float(kf) >= 0.999 else max(1, int(round(float(kf) * N)))
        sa0, Oa0 = _rollout_with_kwta("audio", kw_k, return_spikes=True)
        sv0, Ov0 = _rollout_with_kwta("visual", kw_k, return_spikes=True)
        assert Oa0 is not None and Ov0 is not None
        pa0, pv0 = sa0.argmax(axis=1), sv0.argmax(axis=1)
        base_tk = _per_task_acc(pa0, ev.y_aud, pv0, ev.y_vis)
        base_sp_a = float(Oa0.sum(axis=1).mean())
        base_sp_v = float(Ov0.sum(axis=1).mean())
        post_a0 = Oa0[:, wa1:, :].mean(axis=1)
        post_v0 = Ov0[:, wv1:, :].mean(axis=1)

        # 1. Task-level 10% surgical erasure at this k-WTA setting
        m10 = max(1, int(round(0.10 * N)))
        t_drops, c_drops, c_abs = [], [], []
        for t in range(10):
            mask = torch.zeros(N, dtype=torch.bool)
            mask[np.argsort(s_task[:, t])[-m10:]] = True
            sa, _ = _rollout_with_kwta("audio", kw_k, ablate_mask=mask)
            sv, _ = _rollout_with_kwta("visual", kw_k, ablate_mask=mask)
            tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
            diff = base_tk - tk
            t_drops.append(float(diff[t]))
            c_drops.append(float(np.mean(np.delete(diff, t))))
            c_abs.append(float(np.mean(np.abs(np.delete(diff, t)))))

        # 2. Mid-stream steering at steer_gain (6.0 sigma) + norm-matched random control
        st_w, st_cr, st_ov, st_prec, st_sp, st_rec = [], [], [], [], [], []
        for c in range(20):
            top_idx = np.argsort(s_cls_mid[:, c])[-m_st:]
            Ia_d = torch.zeros_like(ev.I_aud); Ia_d[:, wa0:wa1, top_idx] = da
            Iv_d = torch.zeros_like(ev.I_vis); Iv_d[:, wv0:wv1, top_idx] = dv
            sa_s, Oa_s = _rollout_with_kwta("audio", kw_k, I_delta=Ia_d, return_spikes=True)
            sv_s, Ov_s = _rollout_with_kwta("visual", kw_k, I_delta=Iv_d, return_spikes=True)
            assert Oa_s is not None and Ov_s is not None
            psa, psv = sa_s.argmax(axis=1), sv_s.argmax(axis=1)
            st_sp.append(0.5 * ((float(Oa_s.sum(axis=1).mean()) - base_sp_a) + (float(Ov_s.sum(axis=1).mean()) - base_sp_v)))
            st_rec.append(0.5 * (_cos_rec(post_a0, Oa_s[:, wa1:, :].mean(axis=1)) + _cos_rec(post_v0, Ov_s[:, wv1:, :].mean(axis=1))))
            ea = (ev.y_aud != c) & (pa0 != c)
            evm = (ev.y_vis != c) & (pv0 != c)
            fa_t = 100.0 * float((psa[ea] == c).mean()) if np.any(ea) else 0.0
            fv_t = 100.0 * float((psv[evm] == c).mean()) if np.any(evm) else 0.0
            fa_a = 100.0 * float((psa[ea] != pa0[ea]).mean()) if np.any(ea) else 0.0
            fv_a = 100.0 * float((psv[evm] != pv0[evm]).mean()) if np.any(evm) else 0.0
            st_w.append(fa_t if c < 10 else fv_t)
            st_cr.append(fv_t if c < 10 else fa_t)
            ov_t = 0.5 * (fa_t + fv_t)
            ov_a = 0.5 * (fa_a + fv_a)
            st_ov.append(ov_t)
            st_prec.append(100.0 * ov_t / max(1e-3, ov_a) if ov_a > 1e-3 else 0.0)

        rnd_ov = []
        for r_idx in rand_draws:
            Ia_d = torch.zeros_like(ev.I_aud); Ia_d[:, wa0:wa1, r_idx] = da
            Iv_d = torch.zeros_like(ev.I_vis); Iv_d[:, wv0:wv1, r_idx] = dv
            sa_r, _ = _rollout_with_kwta("audio", kw_k, I_delta=Ia_d)
            sv_r, _ = _rollout_with_kwta("visual", kw_k, I_delta=Iv_d)
            pra, prv = sa_r.argmax(axis=1), sv_r.argmax(axis=1)
            for c in range(20):
                ea = (ev.y_aud != c) & (pa0 != c)
                evm = (ev.y_vis != c) & (pv0 != c)
                fa_t = 100.0 * float((pra[ea] == c).mean()) if np.any(ea) else 0.0
                fv_t = 100.0 * float((prv[evm] == c).mean()) if np.any(evm) else 0.0
                rnd_ov.append(0.5 * (fa_t + fv_t))

        tm_d = float(np.mean(t_drops))
        cm_d = float(np.mean(c_drops))
        ca_d = float(np.mean(c_abs))
        pareto[f"{float(kf):.2f}"] = {
            "k_frac": float(kf),
            "kwta_k": int(kw_k),
            "cl_acc": float(np.mean(base_tk)),
            "shd_acc": float(np.mean(base_tk[:5])),
            "nmnist_acc": float(np.mean(base_tk[5:])),
            "mean_spikes_avg": 0.5 * (base_sp_a + base_sp_v),
            "task10_target_drop": tm_d,
            "task10_col_drop": cm_d,
            "task10_sr_abs": float(tm_d / max(0.5, ca_d)),
            "steer6_within_flip": float(np.mean(st_w)),
            "steer6_cross_hijack": float(np.mean(st_cr)),
            "steer6_overall_flip": float(np.mean(st_ov)),
            "steer6_precision": float(np.mean(st_prec)),
            "steer6_extra_spikes": float(np.mean(st_sp)),
            "steer6_post_cos": float(np.mean(st_rec)),
            "steer6_rand_flip": float(np.mean(rnd_ov)),
        }
    return pareto


def run_crystallization_trajectory(
    family: str,
    data: Dict[str, Any],
    *,
    width: int,
    seed: int,
    epochs_per_task: int = 4,
    batch_size: int = 64,
    run_kwta_pareto_at_end: bool = False,
) -> Dict[str, Any]:
    """Train one sequential SHD -> N-MNIST trajectory, logging crystallization, drift, & STC pinning at t=0..10."""
    set_thread_caps()
    rng = np.random.default_rng(seed + 909)
    d_total = data["d_total"]
    d_audio = data["d_audio"]

    if family == "PAULA_Unified_CL":
        base = _make_cl_net(d_total, 20, 12, "Unified_LCNE_STC", seed)
        model: Any = PAULASpikingNetwork(d_total, [int(width)], 20, cfg=PAULASpikingConfig(**vars(base.cfg)), learn_hidden=True, hid_init_scale=4.2, seed=seed)
        model.pretrain_predictive_unsupervised(data["tasks_tr"][0][0], epochs=3, batch_size=batch_size, seed=seed)
        opt = None
    elif family == "Lesion_No_STC_PAULA":
        base = _make_cl_net(d_total, 20, 12, "Lesion_Naive_Live", seed)
        model = PAULASpikingNetwork(d_total, [int(width)], 20, cfg=PAULASpikingConfig(**vars(base.cfg)), learn_hidden=True, hid_init_scale=4.2, seed=seed)
        model.pretrain_predictive_unsupervised(data["tasks_tr"][0][0], epochs=3, batch_size=batch_size, seed=seed)
        opt = None
    elif family == "BP_Sequential_Sparse":
        torch.manual_seed(seed)
        model = BackpropRecurrentSNN(d_total, int(width), 20, n_ro_windows=4, seed=seed)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    else:
        raise ValueError(f"Unknown family: {family}")

    is_paula = isinstance(model, PAULASpikingNetwork)
    causal_milestones = {1, 3, 5, 7, 10}
    trajectory: List[Dict[str, Any]] = []

    ref_t5: Optional[Dict[str, Any]] = None

    def _measure_snapshot(step_t: int) -> Dict[str, Any]:
        nonlocal ref_t5
        if not is_paula:
            model.eval()
        ev = UnifiedMultiDomainEvaluator(model, data["X_te_aud"], data["y_te_aud"], data["X_te_vis"], data["y_te_vis"])
        sa, Oa = ev.rollout_domain("audio", return_spikes=True)
        sv, Ov = ev.rollout_domain("visual", return_spikes=True)
        assert Oa is not None and Ov is not None
        tk = _per_task_acc(sa.argmax(axis=1), ev.y_aud, sv.argmax(axis=1), ev.y_vis)
        shd_acc = float(np.mean(tk[:5]))
        nm_acc = float(np.mean(tk[5:]))
        seen_acc = float(np.mean(tk[:step_t])) if step_t > 0 else float(np.mean(tk))

        sw = _extract_static_weights(model, d_audio=d_audio)
        r_aud = Oa.mean(axis=(0, 1))
        r_vis = Ov.mean(axis=(0, 1))
        emp_lbl = ((r_aud - r_vis) > 0.0).astype(np.int64)
        active = (r_aud + r_vis) > 1e-4

        def _auc(sc: np.ndarray) -> float:
            if np.std(sc[active]) < 1e-10 or len(np.unique(emp_lbl[active])) < 2:
                return 0.5
            return float(roc_auc_score(emp_lbl[active], sc[active]))

        dom_auc_ro = _auc(sw["d_ro"])
        dom_auc_stc = _auc(sw["d_stc"]) if is_paula else None

        # Static engram sets & activity engrams for Domain 1 (SHD classes 0..9)
        E_st_shd = _top_engram_sets(sw["s_cls"], range(10), frac=0.10)
        s_act_shd = _activity_dprime(Oa, ev.y_aud, range(10))
        E_ac_shd = _top_engram_sets(s_act_shd, range(10), frac=0.10)
        O_shd_rate = Oa.mean(axis=1)  # [B_aud, N]

        snap: Dict[str, Any] = {
            "t": int(step_t),
            "shd_acc": shd_acc,
            "nmnist_acc": nm_acc,
            "all_acc": 0.5 * (shd_acc + nm_acc),
            "seen_acc": seen_acc,
            "per_task_acc": [round(float(x), 2) for x in tk],
            "mean_spikes_audio": float(Oa.sum(axis=1).mean()),
            "mean_spikes_visual": float(Ov.sum(axis=1).mean()),
            "static_ro_dom_auroc": dom_auc_ro,
            "static_stc_dom_auroc": dom_auc_stc,
            "shd_static_engram_snr": float(np.mean([np.sort(sw["s_cls"][:, c])[-max(4, int(0.10 * width)):].mean() for c in range(10)])),
        }

        if step_t == 5:
            ref_t5 = {
                "shd_acc": shd_acc,
                "E_st_shd": E_st_shd,
                "E_ac_shd": E_ac_shd,
                "W_ro_shd": sw["W_ro_full"][:, :10].copy(),
                "W_in_aud": sw["W_in_aud"].copy(),
                "O_shd_rate": O_shd_rate.copy(),
            }

        if ref_t5 is not None and step_t >= 5:
            # Measure exact Domain-1 engram drift & representational drift after Domain 2 tasks!
            num_r = np.sum(O_shd_rate * ref_t5["O_shd_rate"], axis=1)
            den_r = (np.linalg.norm(O_shd_rate, axis=1) * np.linalg.norm(ref_t5["O_shd_rate"], axis=1)) + 1e-8
            snap["shd_forgetting_vs_t5"] = float(ref_t5["shd_acc"] - shd_acc)
            snap["shd_static_engram_jaccard_vs_t5"] = _mean_jaccard(E_st_shd, ref_t5["E_st_shd"])
            snap["shd_activity_engram_jaccard_vs_t5"] = _mean_jaccard(E_ac_shd, ref_t5["E_ac_shd"])
            snap["shd_w_ro_cosine_vs_t5"] = _cosine_cols(sw["W_ro_full"][:, :10], ref_t5["W_ro_shd"])
            snap["shd_w_in_cosine_vs_t5"] = _cosine_vec(sw["W_in_aud"], ref_t5["W_in_aud"])
            snap["shd_hidden_rep_cosine_vs_t5"] = float(np.mean(num_r / den_r))

        if step_t in causal_milestones:
            snap["causal_ablation_10"] = _quick_task_ablation_10(ev, sw["s_task"], list(range(step_t)), frac=0.10)

        return snap

    # t = 0 snapshot (before supervised learning)
    trajectory.append(_measure_snapshot(0))

    # Sequential training over tasks 0..9 (Tasks 0..4 = SHD audio, Tasks 5..9 = N-MNIST visual)
    for tid, (xt, yt, _cl, _n_ep) in enumerate(data["tasks_tr"]):
        if is_paula:
            for _ in range(epochs_per_task):
                perm = rng.permutation(len(xt))
                for s0 in range(0, len(xt), batch_size):
                    idx = perm[s0 : s0 + batch_size]
                    model.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))
        else:
            assert opt is not None
            model.train()
            X_t = torch.from_numpy(xt)
            y_t = torch.from_numpy(yt)
            t_rate = 4.2 / float(X_t.shape[1])
            for _ in range(epochs_per_task):
                perm = rng.permutation(len(X_t))
                for s0 in range(0, len(X_t), batch_size):
                    idx = perm[s0 : s0 + batch_size]
                    opt.zero_grad()
                    logits, spk = model.forward_with_spikes(X_t[idx])
                    loss_ce = F.cross_entropy(logits, y_t[idx])
                    mr = spk.mean()
                    loss = loss_ce + 0.28 * (mr + 4.0 * F.relu(mr - t_rate))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            model.eval()

        trajectory.append(_measure_snapshot(tid + 1))

    out: Dict[str, Any] = {
        "family": family,
        "width": int(width),
        "seed": int(seed),
        "trajectory": trajectory,
        "final": trajectory[-1],
        "t5_shd_acc": float(trajectory[5]["shd_acc"]),
    }
    if run_kwta_pareto_at_end:
        out["kwta_pareto"] = run_kwta_pareto_sweep(model, data, seed=seed)
    return out
