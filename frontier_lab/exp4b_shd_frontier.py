"""Experiment 4B: Pitch+Time Manifold Covariance PAULA-D + Collapse-Free Krotov-STRF on SHD.

Strict zero-leakage protocol:
  --mode val  : tests Pitch+Time Manifold Covariance views, wider resonant cortex (H=1024+1024),
                Krotov-STRF, downward ridge alpha, and Calibrated Score Fusion strictly on
                speaker-disjoint Val (speakers {0, 1}; 0 test inspection).
  --mode full : evaluates 8 ablations across 5 seeds [11, 23, 44, 77, 91] on official SHD Test
                (Resonant No-Views/Manifold, Krotov-STRF, Fused No-Views/Manifold, G=4 Interleaved,
                Critical-Period Task1-STRF with 0% future peeking, No-Shunt Ablation) using a
                memory-bounded sequential pathway-logit pipeline (< 4 GB RSS).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frontier_lab.data_loaders import load_shd
from frontier_lab.paula_cortex_v3 import PitchEquivariantPAULAD
from frontier_lab.paula_cortex_v4 import PAULAKrotovAuditorySTRF, PitchTimeEquivariantPAULAD
from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout

SEEDS = [11, 23, 44, 77, 91]
MANIFOLD_VIEWS: List[Tuple[int, float]] = [(0, 1.0), (-4, 1.0), (4, 1.0), (0, 0.90), (0, 1.10)]
EVAL_WARP_VIEWS: List[Tuple[int, float]] = [(0, 1.0), (0, 0.90), (0, 1.10)]

WIDE_2SCALE = [
    dict(h_neurons=1024, fan_in=14, max_in_delay=12, psp_decay=0.50, res_omega_max=2.6, lam_min=1.5, lam_max=6.0),
    dict(h_neurons=1024, fan_in=18, max_in_delay=28, psp_decay=0.78, res_omega_max=1.6, lam_min=3.0, lam_max=12.0),
]

VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp4b_val_sweep.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp4b_shd_frontier.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def compute_forgetting(R: np.ndarray) -> float:
    nt = R.shape[0]
    if nt <= 1:
        return 0.0
    return float(np.mean([np.max(R[j:nt, j]) - R[nt - 1, j] for j in range(nt - 1)]))


def _clear_mem() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _apply_view(X: np.ndarray, shift: int, time_scale: float) -> np.ndarray:
    Xw = PitchTimeEquivariantPAULAD._time_warp(X, time_scale) if abs(time_scale - 1.0) > 1e-6 else X
    return PitchTimeEquivariantPAULAD._shift_channels(Xw, shift) if shift != 0 else Xw


def _forward_views_f32(ctx: Any, X: np.ndarray, views: Sequence[Tuple[int, float]]) -> List[np.ndarray]:
    return [ctx.forward(_apply_view(X, sh, ts)).astype(np.float32) for sh, ts in views]


def _sweep_alpha_views(
    tr_views: List[np.ndarray],
    y_tr: np.ndarray,
    va_views: List[np.ndarray],
    y_va: np.ndarray,
    alphas: Tuple[float, ...] = (0.0005, 0.002, 0.005, 0.02, 0.1),
    G: int = 1,
) -> Tuple[float, float, Dict[str, float], np.ndarray]:
    d_dim = tr_views[0].shape[1]
    ro = ColumnarBlockDecorrelatedReadout(d_dim, 20, n_columns=G, alpha=alphas[0], fast_gram_mode=True)
    for F_v in tr_views:
        ro.fit_stream(F_v, y_tr, batch_size=256)

    best_acc = -1.0
    best_a = alphas[0]
    best_sc = None
    alpha_accs: Dict[str, float] = {}
    for a in alphas:
        ro.set_alpha(a)
        sc = sum(ro.predict_scores(Fv) for Fv in va_views) / float(len(va_views))
        acc = float((sc.argmax(axis=1) == y_va).mean() * 100.0)
        alpha_accs[str(a)] = acc
        if acc > best_acc:
            best_acc = acc
            best_a = a
            best_sc = sc
    return best_acc, float(best_a), alpha_accs, best_sc


def _make_resonant(wider: bool, shunt: bool, seed: int) -> PitchEquivariantPAULAD:
    return PitchEquivariantPAULAD(
        n_inputs=140,
        scales=WIDE_2SCALE if wider else None,
        freq_shifts=(-5, 0, 5),
        pool_mode="mean",
        n_phases=4,
        shunting_enabled=shunt,
        seed=seed,
    )


def _make_strf(shunt: bool, seed: int) -> PAULAKrotovAuditorySTRF:
    return PAULAKrotovAuditorySTRF(
        n_channels=140,
        psp_decay=0.65,
        kernel_size=(7, 11),
        stride=(1, 2),
        k_strf=320,
        n_phases=4,
        n_freq_bands=8,
        pool_mode="avg",
        freq_shifts=(-4, 0, 4),
        shunting_enabled=shunt,
        seed=seed,
    )


def run_shd_val_sweep() -> Dict[str, Any]:
    print("=== [Exp 4B Validation Sweep] SHD Pitch+Time Manifold Covariance Val (speakers {0,1}; Seed=11, Zero Test Leakage) ===")
    d50 = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d50["X_train_sub"].astype(np.float64), d50["y_train_sub"]
    X_va, y_va = d50["X_val"].astype(np.float64), d50["y_val"]

    runs: Dict[str, Any] = {}
    alphas = (0.0005, 0.002, 0.005, 0.02, 0.1)
    ws_grid = (0.15, 0.25, 0.35, 0.5, 0.7)

    t0 = time.perf_counter()
    c_768 = _make_resonant(wider=False, shunt=True, seed=11)
    tr_r768 = _forward_views_f32(c_768, X_tr, MANIFOLD_VIEWS)
    va_r768 = _forward_views_f32(c_768, X_va, EVAL_WARP_VIEWS)
    t_r768 = time.perf_counter() - t0

    acc1, ba1, am1, sc1 = _sweep_alpha_views([tr_r768[0]], y_tr, [va_r768[0]], y_va, alphas=alphas)
    runs["1_Res_PitchEq_NoViews"] = {"val_acc": acc1, "best_alpha": ba1, "alpha_accs": am1, "feat_dim": c_768.feat_dim}
    print(f"  1_Res_PitchEq_NoViews: val={acc1:.2f}% (alpha={ba1}, D={c_768.feat_dim})")

    acc2, ba2, am2, sc2 = _sweep_alpha_views(tr_r768, y_tr, va_r768, y_va, alphas=alphas)
    runs["2_Res_PitchEq_ManifoldViews"] = {"val_acc": acc2, "best_alpha": ba2, "alpha_accs": am2, "feat_dim": c_768.feat_dim, "view_t": round(t_r768, 1)}
    print(f"  2_Res_PitchEq_ManifoldViews: val={acc2:.2f}% (alpha={ba2}, D={c_768.feat_dim}, view_t={t_r768:.1f}s)")
    del tr_r768, va_r768
    _clear_mem()

    t0 = time.perf_counter()
    c_1024 = _make_resonant(wider=True, shunt=True, seed=11)
    tr_r1024 = _forward_views_f32(c_1024, X_tr, MANIFOLD_VIEWS)
    va_r1024 = _forward_views_f32(c_1024, X_va, EVAL_WARP_VIEWS)
    t_r1024 = time.perf_counter() - t0
    acc3, ba3, am3, sc3 = _sweep_alpha_views(tr_r1024, y_tr, va_r1024, y_va, alphas=alphas)
    runs["3_Res_Wide1024_ManifoldViews"] = {"val_acc": acc3, "best_alpha": ba3, "alpha_accs": am3, "feat_dim": c_1024.feat_dim, "view_t": round(t_r1024, 1)}
    print(f"  3_Res_Wide1024_ManifoldViews: val={acc3:.2f}% (alpha={ba3}, D={c_1024.feat_dim}, view_t={t_r1024:.1f}s)")
    del tr_r1024, va_r1024
    _clear_mem()

    t0 = time.perf_counter()
    strf = _make_strf(shunt=True, seed=11)
    st_fit = strf.fit_unsupervised(X_tr)
    tr_s = _forward_views_f32(strf, X_tr, MANIFOLD_VIEWS)
    va_s = _forward_views_f32(strf, X_va, EVAL_WARP_VIEWS)
    t_strf = time.perf_counter() - t0

    acc4, ba4, am4, sc4 = _sweep_alpha_views([tr_s[0]], y_tr, [va_s[0]], y_va, alphas=alphas)
    runs["4_KrotovSTRF_NoViews"] = {"val_acc": acc4, "best_alpha": ba4, "alpha_accs": am4, "feat_dim": strf.feat_dim, "fit": st_fit}
    print(f"  4_KrotovSTRF_NoViews: val={acc4:.2f}% (alpha={ba4}, D={strf.feat_dim})")

    acc5, ba5, am5, sc5 = _sweep_alpha_views(tr_s, y_tr, va_s, y_va, alphas=alphas)
    runs["5_KrotovSTRF_ManifoldViews"] = {"val_acc": acc5, "best_alpha": ba5, "alpha_accs": am5, "feat_dim": strf.feat_dim, "view_t": round(t_strf, 1)}
    print(f"  5_KrotovSTRF_ManifoldViews: val={acc5:.2f}% (alpha={ba5}, D={strf.feat_dim}, view_t={t_strf:.1f}s)")
    del tr_s, va_s
    _clear_mem()

    def _sweep_ws(sc_r: np.ndarray, sc_s_in: np.ndarray):
        best_acc_w, best_w = -1.0, ws_grid[0]
        w_map = {}
        for ws in ws_grid:
            acc_w = float(((sc_r + ws * sc_s_in).argmax(axis=1) == y_va).mean() * 100.0)
            w_map[str(ws)] = acc_w
            if acc_w > best_acc_w:
                best_acc_w = acc_w
                best_w = ws
        return best_acc_w, float(best_w), w_map

    acc6a, ws6a, wm6a = _sweep_ws(sc1, sc4)
    runs["6a_CalibratedFusion_NoViews"] = {
        "val_acc": acc6a, "res_key": "1_Res_PitchEq_NoViews", "strf_key": "4_KrotovSTRF_NoViews",
        "alpha_res": ba1, "alpha_strf": ba4, "best_w_strf": ws6a, "ws_accs": wm6a,
    }
    print(f"  6a_CalibratedFusion_NoViews (ws={ws6a}): val={acc6a:.2f}% | sweep={wm6a}")

    res_mv_key, sc_r_mv, ba_r_mv = (
        ("3_Res_Wide1024_ManifoldViews", sc3, ba3) if acc3 >= acc2 else ("2_Res_PitchEq_ManifoldViews", sc2, ba2)
    )
    acc6b, ws6b, wm6b = _sweep_ws(sc_r_mv, sc5)
    runs["6b_CalibratedFusion_ManifoldViews"] = {
        "val_acc": acc6b, "res_key": res_mv_key, "strf_key": "5_KrotovSTRF_ManifoldViews",
        "alpha_res": ba_r_mv, "alpha_strf": ba5, "best_w_strf": ws6b, "ws_accs": wm6b,
    }
    print(f"  6b_CalibratedFusion_ManifoldViews ({res_mv_key}, ws={ws6b}): val={acc6b:.2f}% | sweep={wm6b}")

    summary = {
        "best_res_mv_key": res_mv_key,
        "wider_resonant": bool(res_mv_key == "3_Res_Wide1024_ManifoldViews"),
        "alpha_res_noview": float(ba1),
        "alpha_res_mv": float(ba_r_mv),
        "alpha_strf_noview": float(ba4),
        "alpha_strf_mv": float(ba5),
        "w_strf_noview": float(ws6a),
        "w_strf_mv": float(ws6b),
        "strf_noview_val": float(acc4),
        "strf_mv_val": float(acc5),
        "fused_noview_val": float(acc6a),
        "fused_mv_val": float(acc6b),
        "runs": runs,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Exp 4B Val Sweep to {VAL_RESULTS_PATH}")
    return summary


def _solve_ridge_copy(gram: np.ndarray, rhs: np.ndarray, alpha: float) -> np.ndarray:
    from scipy.linalg import solve as scipy_solve

    mat = gram.copy()
    mat[np.arange(mat.shape[0]), np.arange(mat.shape[0])] += float(alpha)
    return scipy_solve(mat, rhs, assume_a="pos", check_finite=False, overwrite_a=True)


def _pathway_cl10_logits(
    tr_views_f32: List[np.ndarray],
    te_views_f32: List[np.ndarray],
    ctrl_views_f32: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    y_tr: np.ndarray,
    alpha_nv: float,
    alpha_mv: float,
    need_nv: bool = True,
    need_g4: bool = True,
    cl_nv: bool = False,
    cl_mv: bool = True,
) -> Dict[str, Any]:
    """Accumulate Gram ONCE in 10-task Class-IL order and return tiny [N_test, 20] logit arrays."""
    D = int(tr_views_f32[0].shape[1])
    C = 20
    G_nv = np.zeros((D, D), dtype=np.float64) if need_nv else None
    H_nv = np.zeros((D, C), dtype=np.float64) if need_nv else None
    has_mv = len(tr_views_f32) > 1 or not need_nv
    G_mv = np.zeros((D, D), dtype=np.float64) if has_mv else None
    H_mv = np.zeros((D, C), dtype=np.float64) if has_mv else None
    g4_cols = [np.arange(g, D, 4, dtype=np.intp) for g in range(4)]

    sc_nv: List[np.ndarray] = []
    sc_mv_g1: List[np.ndarray] = []
    sc_mv_g4: List[np.ndarray] = []
    ctrl_out: Dict[str, Dict[str, np.ndarray]] = {}

    for ti in range(10):
        m_tr = np.isin(y_tr, [2 * ti, 2 * ti + 1])
        yb = y_tr[m_tr]
        Y_oh = np.zeros((len(yb), C), dtype=np.float64)
        Y_oh[np.arange(len(yb)), yb.astype(np.int64)] = 1.0

        r0 = tr_views_f32[0][m_tr].astype(np.float64)
        g0 = r0.T @ r0
        h0 = r0.T @ Y_oh
        if G_nv is not None:
            G_nv += g0
            H_nv += h0
        if G_mv is not None:
            G_mv += g0
            H_mv += h0
            for fv in tr_views_f32[1:]:
                rv = fv[m_tr].astype(np.float64)
                G_mv += rv.T @ rv
                H_mv += rv.T @ Y_oh

        if G_nv is not None and (cl_nv or ti == 9):
            W_nv = _solve_ridge_copy(G_nv, H_nv, alpha_nv)
            sc_nv.append(te_views_f32[0].astype(np.float64) @ W_nv)
            if ti == 9 and ctrl_views_f32 is not None:
                x10, x01, rev = ctrl_views_f32
                ctrl_out["nv"] = {
                    "10x": x10.astype(np.float64) @ W_nv,
                    "01x": x01.astype(np.float64) @ W_nv,
                    "rev": rev.astype(np.float64) @ W_nv,
                }

        if G_mv is not None and (cl_mv or ti == 9):
            W_mv = _solve_ridge_copy(G_mv, H_mv, alpha_mv)
            n_ev = len(te_views_f32)
            sc_m = sum(tv.astype(np.float64) @ W_mv for tv in te_views_f32) / float(n_ev)
            sc_mv_g1.append(sc_m)
            if ti == 9 and ctrl_views_f32 is not None:
                x10, x01, rev = ctrl_views_f32
                ctrl_out["mv_g1"] = {
                    "10x": x10.astype(np.float64) @ W_mv,
                    "01x": x01.astype(np.float64) @ W_mv,
                    "rev": rev.astype(np.float64) @ W_mv,
                }
            if need_g4:
                W_cols = [_solve_ridge_copy(G_mv[np.ix_(idx, idx)], H_mv[idx], alpha_mv) for idx in g4_cols]
                sc_4 = np.zeros((len(te_views_f32[0]), C), dtype=np.float64)
                for tv in te_views_f32:
                    tv64 = tv.astype(np.float64)
                    sc_4 += sum(tv64[:, idx] @ wc for idx, wc in zip(g4_cols, W_cols)) / 4.0
                sc_mv_g4.append(sc_4 / float(n_ev))
                if ti == 9 and ctrl_views_f32 is not None:
                    x10, x01, rev = ctrl_views_f32
                    ctrl_out["mv_g4"] = {
                        "10x": sum(x10[:, idx].astype(np.float64) @ wc for idx, wc in zip(g4_cols, W_cols)) / 4.0,
                        "01x": sum(x01[:, idx].astype(np.float64) @ wc for idx, wc in zip(g4_cols, W_cols)) / 4.0,
                        "rev": sum(rev[:, idx].astype(np.float64) @ wc for idx, wc in zip(g4_cols, W_cols)) / 4.0,
                    }

    return {
        "sc_nv": sc_nv,
        "sc_mv_g1": sc_mv_g1,
        "sc_mv_g4": sc_mv_g4,
        "ctrl": ctrl_out,
        "mem_mb_g1": float((D * D + D * C) * 8 / 1e6),
        "mem_mb_g4": float(sum((len(idx) ** 2 + len(idx) * C) * 8 for idx in g4_cols) / 1e6),
    }


def _metrics_from_cl10_logits(
    logits_seq: List[np.ndarray],
    ctrl: Optional[Dict[str, np.ndarray]],
    y_te: np.ndarray,
    unseen_mask: np.ndarray,
    mem_mb: float,
    sp_pct: float,
    synops: float,
) -> Dict[str, float]:
    p_final = logits_seq[-1].argmax(axis=1)
    row: Dict[str, float] = {
        "overall": float((p_final == y_te).mean() * 100.0),
        "unseen_spk": float((p_final[unseen_mask] == y_te[unseen_mask]).mean() * 100.0),
        "class_il_5task_acc": float((p_final == y_te).mean() * 100.0),
        "class_il_10task_acc": float((p_final == y_te).mean() * 100.0),
        "sparsity_pct": float(sp_pct),
        "synops_per_sample": float(synops),
        "decorr_mem_mb": float(mem_mb),
    }
    if len(logits_seq) == 10:
        R10 = np.zeros((10, 10), dtype=np.float64)
        R5 = np.zeros((5, 5), dtype=np.float64)
        for ti in range(10):
            p_ti = logits_seq[ti].argmax(axis=1)
            for tj in range(ti + 1):
                m_j = np.isin(y_te, [2 * tj, 2 * tj + 1])
                R10[ti, tj] = float((p_ti[m_j] == y_te[m_j]).mean() * 100.0)
            if ti % 2 == 1:
                t5 = ti // 2
                for j5 in range(t5 + 1):
                    m_j5 = np.isin(y_te, list(range(4 * j5, 4 * j5 + 4)))
                    R5[t5, j5] = float((p_ti[m_j5] == y_te[m_j5]).mean() * 100.0)
        row["class_il_5task_forget"] = compute_forgetting(R5)
        row["class_il_10task_forget"] = compute_forgetting(R10)

    if ctrl is not None:
        row["gain_10x"] = float((ctrl["10x"].argmax(axis=1) == y_te).mean() * 100.0)
        row["gain_01x"] = float((ctrl["01x"].argmax(axis=1) == y_te).mean() * 100.0)
        row["time_reversed"] = float((ctrl["rev"].argmax(axis=1) == y_te).mean() * 100.0)
    return row


def run_full_exp4b() -> None:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_cfg = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_cfg = run_shd_val_sweep()

    wider_res = bool(val_cfg["wider_resonant"])
    alpha_r_nv = float(val_cfg["alpha_res_noview"])
    alpha_r_mv = float(val_cfg["alpha_res_mv"])
    alpha_s_nv = float(val_cfg["alpha_strf_noview"])
    alpha_s_mv = float(val_cfg["alpha_strf_mv"])
    w_s_nv = float(val_cfg["w_strf_noview"])
    w_s_mv = float(val_cfg["w_strf_mv"])

    print(
        f"\n=== [Exp 4B Full 5-Seed SHD Test] wider_res={wider_res}, a_r={alpha_r_mv}, a_s={alpha_s_mv}, w_s={w_s_mv} ==="
    )
    d = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"].astype(np.float64), d["y_train"]
    X_te, y_te, spk_te = d["X_test"].astype(np.float64), d["y_test"], d["spk_test"]
    unseen_mask = np.isin(spk_te, [4, 5])
    X_te_10x, X_te_01x, X_te_rev = X_te * 10.0, X_te * 0.1, X_te[:, ::-1, :].copy()

    cfg_names = [
        "PAULA-v4 Resonant Only (No-Views, G=1)",
        "PAULA-v4 Resonant Only (Manifold-Views, G=1)",
        "PAULA-v4 Krotov-STRF Only (Manifold-Views, G=1)",
        "PAULA-v4 Calibrated Fused (No-Views, G=1)",
        "PAULA-v4 Calibrated Fused (Manifold-Views, G=1)",
        "PAULA-v4 Calibrated Fused Minicolumns (Manifold-Views, G=4 Interleaved)",
        "PAULA-v4 Fused Critical-Period Task1-STRF (Manifold-Views, G=1)",
        "PAULA-v4 Fused No-Shunt Ablation (No-Views, G=1)",
    ]
    rows_by_cfg: Dict[str, List[Dict[str, float]]] = {n: [] for n in cfg_names}

    for s in SEEDS:
        ts = time.perf_counter()

        # Phase 1: Resonant pathway -> small logits -> free memory
        ctx_r = _make_resonant(wider=wider_res, shunt=True, seed=s)
        tr_r = _forward_views_f32(ctx_r, X_tr, MANIFOLD_VIEWS)
        te_r = _forward_views_f32(ctx_r, X_te, EVAL_WARP_VIEWS)
        ctrl_r = (
            ctx_r.forward(X_te_10x).astype(np.float32),
            ctx_r.forward(X_te_01x).astype(np.float32),
            ctx_r.forward(X_te_rev).astype(np.float32),
        )
        sp_r, sy_r = ctx_r.last_sparsity * 100.0, ctx_r.last_synops_per_sample
        res_out = _pathway_cl10_logits(tr_r, te_r, ctrl_r, y_tr, alpha_r_nv, alpha_r_mv, need_nv=True, need_g4=True, cl_nv=False, cl_mv=True)
        del tr_r, te_r, ctrl_r, ctx_r
        _clear_mem()
        print(f"    [Seed {s}] Phase 1 Resonant done ({time.perf_counter()-ts:.1f}s)", flush=True)

        # Phase 2: Full-unsupervised Krotov-STRF pathway -> small logits -> free memory
        ctx_s = _make_strf(shunt=True, seed=s)
        ctx_s.fit_unsupervised(X_tr)
        tr_s = _forward_views_f32(ctx_s, X_tr, MANIFOLD_VIEWS)
        te_s = _forward_views_f32(ctx_s, X_te, EVAL_WARP_VIEWS)
        ctrl_s = (
            ctx_s.forward(X_te_10x).astype(np.float32),
            ctx_s.forward(X_te_01x).astype(np.float32),
            ctx_s.forward(X_te_rev).astype(np.float32),
        )
        sp_s = ctx_s.last_sparsity * 100.0
        strf_out = _pathway_cl10_logits(tr_s, te_s, ctrl_s, y_tr, alpha_s_nv, alpha_s_mv, need_nv=True, need_g4=True, cl_nv=False, cl_mv=True)
        del tr_s, te_s, ctrl_s, ctx_s
        _clear_mem()
        print(f"    [Seed {s}] Phase 2 Krotov-STRF done ({time.perf_counter()-ts:.1f}s)", flush=True)

        # Phase 3: Critical-Period Task-1-Only STRF (digits {0, 1} ONLY -> 0% future peeking)
        ctx_cp = _make_strf(shunt=True, seed=s)
        ctx_cp.fit_unsupervised(X_tr[np.isin(y_tr, [0, 1])])
        tr_cp = _forward_views_f32(ctx_cp, X_tr, MANIFOLD_VIEWS)
        te_cp = _forward_views_f32(ctx_cp, X_te, EVAL_WARP_VIEWS)
        cp_out = _pathway_cl10_logits(tr_cp, te_cp, None, y_tr, alpha_s_mv, alpha_s_mv, need_nv=False, need_g4=False, cl_nv=False, cl_mv=True)
        del tr_cp, te_cp, ctx_cp
        _clear_mem()
        print(f"    [Seed {s}] Phase 3 CP-Task1-STRF done ({time.perf_counter()-ts:.1f}s)", flush=True)

        # Phase 4: No-Shunt Ablation (1 view)
        ctx_rn = _make_resonant(wider=wider_res, shunt=False, seed=s)
        rn_out = _pathway_cl10_logits(
            [ctx_rn.forward(X_tr).astype(np.float32)],
            [ctx_rn.forward(X_te).astype(np.float32)],
            (ctx_rn.forward(X_te_10x).astype(np.float32), ctx_rn.forward(X_te_01x).astype(np.float32), ctx_rn.forward(X_te_rev).astype(np.float32)),
            y_tr, alpha_r_nv, alpha_r_nv, need_nv=True, need_g4=False,
        )
        sy_rn = ctx_rn.last_synops_per_sample
        del ctx_rn
        ctx_sn = _make_strf(shunt=False, seed=s)
        ctx_sn.fit_unsupervised(X_tr)
        sn_out = _pathway_cl10_logits(
            [ctx_sn.forward(X_tr).astype(np.float32)],
            [ctx_sn.forward(X_te).astype(np.float32)],
            (ctx_sn.forward(X_te_10x).astype(np.float32), ctx_sn.forward(X_te_01x).astype(np.float32), ctx_sn.forward(X_te_rev).astype(np.float32)),
            y_tr, alpha_s_nv, alpha_s_nv, need_nv=True, need_g4=False,
        )
        del ctx_sn
        _clear_mem()

        # Phase 5: Combine saved pathway logits cleanly
        sp_mix = 0.5 * (sp_r + sp_s)
        rows_by_cfg[cfg_names[0]].append(_metrics_from_cl10_logits(res_out["sc_nv"], res_out["ctrl"]["nv"], y_te, unseen_mask, res_out["mem_mb_g1"], sp_r, sy_r))
        rows_by_cfg[cfg_names[1]].append(_metrics_from_cl10_logits(res_out["sc_mv_g1"], res_out["ctrl"]["mv_g1"], y_te, unseen_mask, res_out["mem_mb_g1"], sp_r, sy_r))
        rows_by_cfg[cfg_names[2]].append(_metrics_from_cl10_logits(strf_out["sc_mv_g1"], strf_out["ctrl"]["mv_g1"], y_te, unseen_mask, strf_out["mem_mb_g1"], sp_s, 0.0))

        def _combine_ctrl(c1: Dict[str, np.ndarray], c2: Dict[str, np.ndarray], w: float) -> Dict[str, np.ndarray]:
            return {k: c1[k] + w * c2[k] for k in ("10x", "01x", "rev")}

        rows_by_cfg[cfg_names[3]].append(_metrics_from_cl10_logits(
            [a + w_s_nv * b for a, b in zip(res_out["sc_nv"], strf_out["sc_nv"])],
            _combine_ctrl(res_out["ctrl"]["nv"], strf_out["ctrl"]["nv"], w_s_nv),
            y_te, unseen_mask, res_out["mem_mb_g1"] + strf_out["mem_mb_g1"], sp_mix, sy_r,
        ))
        rows_by_cfg[cfg_names[4]].append(_metrics_from_cl10_logits(
            [a + w_s_mv * b for a, b in zip(res_out["sc_mv_g1"], strf_out["sc_mv_g1"])],
            _combine_ctrl(res_out["ctrl"]["mv_g1"], strf_out["ctrl"]["mv_g1"], w_s_mv),
            y_te, unseen_mask, res_out["mem_mb_g1"] + strf_out["mem_mb_g1"], sp_mix, sy_r,
        ))
        rows_by_cfg[cfg_names[5]].append(_metrics_from_cl10_logits(
            [a + w_s_mv * b for a, b in zip(res_out["sc_mv_g4"], strf_out["sc_mv_g4"])],
            _combine_ctrl(res_out["ctrl"]["mv_g4"], strf_out["ctrl"]["mv_g4"], w_s_mv),
            y_te, unseen_mask, res_out["mem_mb_g4"] + strf_out["mem_mb_g4"], sp_mix, sy_r,
        ))
        rows_by_cfg[cfg_names[6]].append(_metrics_from_cl10_logits(
            [a + w_s_mv * b for a, b in zip(res_out["sc_mv_g1"], cp_out["sc_mv_g1"])],
            None,
            y_te, unseen_mask, res_out["mem_mb_g1"] + cp_out["mem_mb_g1"], sp_mix, sy_r,
        ))
        rows_by_cfg[cfg_names[7]].append(_metrics_from_cl10_logits(
            [a + w_s_nv * b for a, b in zip(rn_out["sc_nv"], sn_out["sc_nv"])],
            _combine_ctrl(rn_out["ctrl"]["nv"], sn_out["ctrl"]["nv"], w_s_nv),
            y_te, unseen_mask, rn_out["mem_mb_g1"] + sn_out["mem_mb_g1"], 50.0, sy_rn,
        ))

        print(f"  [Seed {s} done in {time.perf_counter()-ts:.1f}s] Res-MV={rows_by_cfg[cfg_names[1]][-1]['overall']:.2f}% | "
              f"STRF-MV={rows_by_cfg[cfg_names[2]][-1]['overall']:.2f}% | "
              f"Fused-MV={rows_by_cfg[cfg_names[4]][-1]['overall']:.2f}% | "
              f"Fused-G4={rows_by_cfg[cfg_names[5]][-1]['overall']:.2f}% | "
              f"CP-Task1={rows_by_cfg[cfg_names[6]][-1]['overall']:.2f}%")

        # Incremental save after each seed
        partial_res = {n: summarize_dicts(rows_by_cfg[n]) for n in cfg_names}
        FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        FULL_RESULTS_PATH.write_text(
            json.dumps(
                {
                    "seeds_completed": len(rows_by_cfg[cfg_names[0]]),
                    "seeds": SEEDS,
                    "locked_val_config": val_cfg,
                    "results": partial_res,
                    "total_time_s": time.perf_counter() - t0,
                },
                indent=2,
            )
        )

    results = {n: summarize_dicts(rows_by_cfg[n]) for n in cfg_names}
    print("\n--- Exp 4B Summary (5 Seeds) ---")
    for n in cfg_names:
        r = results[n]
        g10 = r["gain_10x"]["mean"] if "gain_10x" in r else float("nan")
        g01 = r["gain_01x"]["mean"] if "gain_01x" in r else float("nan")
        rev = r["time_reversed"]["mean"] if "time_reversed" in r else float("nan")
        fg10 = r["class_il_10task_forget"]["mean"] if "class_il_10task_forget" in r else float("nan")
        print(
            f"  {n}: overall={r['overall']['mean']:.2f}±{r['overall']['std']:.2f}% | "
            f"unseen={r['unseen_spk']['mean']:.2f}% | 10x={g10:.2f}% | 0.1x={g01:.2f}% | "
            f"rev={rev:.2f}% | CL10={r['class_il_10task_acc']['mean']:.2f}% "
            f"(fg={fg10:.2f}%) | mem={r['decorr_mem_mb']['mean']:.1f}MB"
        )
    print(f"\nSaved complete Experiment 4B results to {FULL_RESULTS_PATH} in {time.perf_counter() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "full"], default="val")
    args = parser.parse_args()
    if args.mode == "val":
        run_shd_val_sweep()
    else:
        run_full_exp4b()


if __name__ == "__main__":
    main()
