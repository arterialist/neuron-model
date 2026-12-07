"""Experiment 4A: Backprop-Free Vision SOTA (CIFAR-10/100, FashionMNIST) & True Continual
Hidden Plasticity (Oracle vs Critical-Period vs Continual Neurogenesis vs Naive Drift).

Strict zero-leakage protocol:
  --mode val  : tunes architecture, pooling, ridge alpha, and bilateral equivariance ONLY on
                CIFAR-10 45k/5k train/val split (never touches test_batch).
  --mode full : evaluates the locked validation configuration across 3 seeds [11, 23, 44]
                on Part A (CIFAR-10, CIFAR-100, FashionMNIST + V2 & 10x/0.1x ablations)
                and Part B (4-way continual hidden plasticity on CIFAR-10, CIFAR-100, and
                Cross-Domain FashionMNIST->MNIST 20-class stream, 0% replay, 0% backprop).
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from frontier_lab.paula_cortex_v4 import ContinualPAULAKrotovCortex, PAULAMultiScaleKrotovCortex
from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout

SEEDS = [11, 23, 44]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
VAL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp4a_val_sweep.json"
FULL_RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp4a_vision_sota_and_continual_hidden.json"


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


def _load_idx_dataset(folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = DATA_DIR / folder / "raw"

    def _imgs(p: Path) -> np.ndarray:
        with open(p, "rb") as f:
            _, n, r, c = struct.unpack(">IIII", f.read(16))
            arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 1, r, c)
        return arr.astype(np.float32) / 255.0

    def _lbls(p: Path) -> np.ndarray:
        with open(p, "rb") as f:
            _, n = struct.unpack(">II", f.read(8))
            return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)[:n]

    return (
        _imgs(raw / "train-images-idx3-ubyte"),
        _lbls(raw / "train-labels-idx1-ubyte"),
        _imgs(raw / "t10k-images-idx3-ubyte"),
        _lbls(raw / "t10k-labels-idx1-ubyte"),
    )


def _load_cifar10() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = DATA_DIR / "cifar-10-batches-py"
    xs, ys = [], []
    for b in range(1, 6):
        with open(root / f"data_batch_{b}", "rb") as f:
            d = pickle.load(f, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0)
        ys.append(np.array(d[b"labels"], dtype=np.int64))
    with open(root / "test_batch", "rb") as f:
        dt = pickle.load(f, encoding="bytes")
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        dt[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0,
        np.array(dt[b"labels"], dtype=np.int64),
    )


def _load_cifar100() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    root = DATA_DIR / "cifar-100-python"
    with open(root / "train", "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(root / "test", "rb") as f:
        te = pickle.load(f, encoding="bytes")
    return (
        tr[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0,
        np.array(tr[b"fine_labels"], dtype=np.int64),
        te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0,
        np.array(te[b"fine_labels"], dtype=np.int64),
    )


def run_cifar10_val_sweep() -> Dict[str, Any]:
    print("=== [Exp 4A Validation Sweep] CIFAR-10 45k train / 5k val (Seed=11, Zero Test Leakage) ===")
    X_all, y_all, _, _ = _load_cifar10()
    rng = np.random.default_rng(11)
    # Stratified 45k / 5k split
    tr_idx, va_idx = [], []
    for c in range(10):
        c_idx = np.flatnonzero(y_all == c)
        rng.shuffle(c_idx)
        va_idx.append(c_idx[:500])
        tr_idx.append(c_idx[500:])
    tr_idx = np.concatenate(tr_idx)
    va_idx = np.concatenate(va_idx)
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_va, y_va = X_all[va_idx], y_all[va_idx]

    results: Dict[str, Any] = {}
    alphas = [0.0005, 0.001, 0.002, 0.005, 0.02, 0.05]

    def _eval_cortex(
        name: str,
        ctx: PAULAMultiScaleKrotovCortex,
        flip_train: bool = False,
        flip_eval: bool = False,
        G: int = 1,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        F_va = ctx.extract_features_f32(X_va, batch_size=256, bilateral_eval=flip_eval)
        ro = ColumnarBlockDecorrelatedReadout(ctx.feat_dim, 10, n_columns=G, alpha=alphas[0], fast_gram_mode=True)
        ctx.fit_readout_streaming(ro, X_tr, y_tr, batch_size=256, bilateral_flip_train=flip_train)

        alpha_accs = {}
        best_acc = -1.0
        best_a = alphas[0]
        for a in alphas:
            ro.set_alpha(a)
            acc = float((ro.predict_scores(F_va).argmax(axis=1) == y_va).mean() * 100.0)
            alpha_accs[str(a)] = acc
            if acc > best_acc:
                best_acc = acc
                best_a = a
        dt = time.perf_counter() - t0
        del F_va, ro
        _clear_mem()
        rec = {
            "feat_dim": int(ctx.feat_dim),
            "best_val_acc": best_acc,
            "best_alpha": best_a,
            "alpha_accs": alpha_accs,
            "G": G,
            "flip_train": flip_train,
            "flip_eval": flip_eval,
            "time_s": dt,
        }
        results[name] = rec
        print(f"  {name}: best_val={best_acc:.2f}% (alpha={best_a}, D={ctx.feat_dim}, G={G}, t={dt:.1f}s)")
        return rec

    # 1. Architecture hierarchy ablation (with grid_sizes=(2,), pool_mode="avg")
    ctx_v1 = PAULAMultiScaleKrotovCortex(in_channels=3, stream_specs=((6, 1600),), use_v2=False, seed=11)
    ctx_v1.fit_unsupervised(X_tr)
    _eval_cortex("1_V1_mid(6x6,k=1600)", ctx_v1)
    del ctx_v1
    _clear_mem()

    ctx_ms = PAULAMultiScaleKrotovCortex(in_channels=3, stream_specs=((6, 1600), (4, 800)), use_v2=False, seed=11)
    ctx_ms.fit_unsupervised(X_tr)
    _eval_cortex("2_V1_mid+V1_fine(6x6+4x4)", ctx_ms)
    del ctx_ms
    _clear_mem()

    ctx_full = PAULAMultiScaleKrotovCortex(
        in_channels=3, stream_specs=((6, 1600), (4, 800)), use_v2=True, k2=800, c_lat=64, seed=11
    )
    fit_stats = ctx_full.fit_unsupervised(X_tr)
    print(f"  Fit stats (full): {fit_stats}")
    _eval_cortex("3_V1_mid+V1_fine+WhitenedV2(avg,grid=2)", ctx_full)

    # 2. Pool mode sweep (reusing fitted ctx_full weights)
    for pm in ("l2", "avg_max_blend"):
        ctx_full.pool_mode = pm
        _eval_cortex(f"4_Full_pool={pm}(grid=2)", ctx_full)

    # 3. Safe grid sizes sweep on best pool mode (G=1 capped at D<=16,000; grid=3 uses G=4 minicolumns)
    best_pm = max(
        ["avg", "l2", "avg_max_blend"],
        key=lambda pm: results["3_V1_mid+V1_fine+WhitenedV2(avg,grid=2)" if pm == "avg" else f"4_Full_pool={pm}(grid=2)"]["best_val_acc"],
    )
    ctx_full.pool_mode = best_pm
    for gs, lbl, g_cols in [((1, 2), "grid=1+2", 1), ((3,), "grid=3_G4", 4)]:
        ctx_full.grid_sizes = gs
        grid_cells = sum(g * g for g in gs)
        ctx_full.feat_dim = sum(k * grid_cells for _, k in ctx_full.stream_specs) + ctx_full.k2 * grid_cells
        _eval_cortex(f"5_Full_pool={best_pm}_{lbl}", ctx_full, G=g_cols)

    # Pick winning G=1 grid (D <= 16,000) before bilateral equivariance test
    cand_g1_keys = [
        k for k in results
        if k.startswith(("3_", "4_", "5_")) and results[k]["G"] == 1
    ]
    best_no_flip_key = max(cand_g1_keys, key=lambda k: results[k]["best_val_acc"])
    best_cfg = results[best_no_flip_key]
    win_gs = (1, 2) if "grid=1+2" in best_no_flip_key else (2,)

    ctx_full.pool_mode = best_pm
    ctx_full.grid_sizes = win_gs
    grid_cells = sum(g * g for g in win_gs)
    ctx_full.feat_dim = sum(k * grid_cells for _, k in ctx_full.stream_specs) + ctx_full.k2 * grid_cells

    # 4. Bilateral flip equivariance & Minicolumns G=4
    _eval_cortex(f"6_Full_BilateralFlip_{best_pm}_g{win_gs}", ctx_full, flip_train=True, flip_eval=True, G=1)
    _eval_cortex(f"7_Full_MinicolumnsG4_{best_pm}_g{win_gs}", ctx_full, flip_train=True, flip_eval=True, G=4)

    summary = {
        "best_no_flip_key": best_no_flip_key,
        "best_no_flip_val": float(best_cfg["best_val_acc"]),
        "winning_pool_mode": best_pm,
        "winning_grid_sizes": list(win_gs),
        "best_flip_val": float(results[f"6_Full_BilateralFlip_{best_pm}_g{win_gs}"]["best_val_acc"]),
        "best_flip_alpha": results[f"6_Full_BilateralFlip_{best_pm}_g{win_gs}"]["best_alpha"],
        "best_no_flip_alpha": best_cfg["best_alpha"],
        "runs": results,
    }
    VAL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    VAL_RESULTS_PATH.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved Exp 4A Val Sweep to {VAL_RESULTS_PATH}")
    print(f"Summary: no_flip={summary['best_no_flip_val']:.2f}% | flip={summary['best_flip_val']:.2f}% | pool={best_pm} | grid={win_gs}")
    return summary


def _solve_ridge(mat_f64: np.ndarray, rhs_f64: np.ndarray, alpha: float) -> np.ndarray:
    from scipy.linalg import solve as scipy_solve

    n = mat_f64.shape[0]
    mat_f64[np.arange(n), np.arange(n)] += float(alpha)
    return scipy_solve(mat_f64, rhs_f64, assume_a="pos", check_finite=False, overwrite_a=True)


def _eval_part_a_dataset(
    ds_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    in_ch: int,
    n_classes: int,
    cl_tasks: List[int],
    pool_mode: str,
    grid_sizes: Tuple[int, ...],
    alpha_no_flip: float,
    alpha_g1: float,
    alpha_g4: float,
) -> Dict[str, Any]:
    """Evaluate all 4 Part-A variants in a SINGLE pass per seed (algebraically identical)."""
    print(f"\n--- [Exp 4A Part A: {ds_name}] ({n_classes} classes, in_ch={in_ch}) ---")
    X_te_10x = X_te * 10.0
    X_te_01x = X_te * 0.1
    nt_max = max(cl_tasks)
    variant_names = [
        "PAULA-v4 MS+V2 (No-Flip, G=1)",
        "PAULA-v4 MS+V2 (Bilateral, G=1)",
        "PAULA-v4 MS+V2 (Bilateral, G=4 Interleaved)",
        "PAULA-v4 V1-MS Only (Bilateral, G=1)",
    ]
    rows_by_v: Dict[str, List[Dict[str, float]]] = {v: [] for v in variant_names}

    for s in SEEDS:
        t0 = time.perf_counter()
        ctx = PAULAMultiScaleKrotovCortex(
            in_channels=in_ch,
            stream_specs=((6, 1600), (4, 800)),
            use_v2=True,
            k2=800,
            c_lat=64,
            grid_sizes=grid_sizes,
            pool_mode=pool_mode,
            shunting_enabled=True,
            seed=s,
        )
        ctx.fit_unsupervised(X_tr)
        D = ctx.feat_dim
        grid_cells = sum(g * g for g in grid_sizes)
        d_v1 = sum(k * grid_cells for _, k in ctx.stream_specs)
        # MS+V2 has 3 unit-L2 blocks -> vec = [b0,b1,b2]/sqrt(3); V1-MS Only has 2 -> sqrt(1.5)*vec[:, :d_v1]
        v1_scale = float(np.sqrt(1.5))

        F_te_orig = ctx.extract_features_f32(X_te, batch_size=256, bilateral_eval=False)
        F_te_bilat = ctx.extract_features_f32(X_te, batch_size=256, bilateral_eval=True)
        F_te_v1 = (v1_scale * F_te_bilat[:, :d_v1]).astype(np.float32)

        F_10x_orig = ctx.extract_features_f32(X_te_10x, batch_size=256, bilateral_eval=False)
        F_10x_bilat = ctx.extract_features_f32(X_te_10x, batch_size=256, bilateral_eval=True)
        F_01x_orig = ctx.extract_features_f32(X_te_01x, batch_size=256, bilateral_eval=False)
        F_01x_bilat = ctx.extract_features_f32(X_te_01x, batch_size=256, bilateral_eval=True)

        # Accumulate G_orig, G_flip in float32 (~2.05 GB total for D=16000) across single Class-IL stream
        G_orig = np.zeros((D, D), dtype=np.float32)
        G_flip = np.zeros((D, D), dtype=np.float32)
        H_orig = np.zeros((D, n_classes), dtype=np.float64)
        H_flip = np.zeros((D, n_classes), dtype=np.float64)
        G_cols_idx = [np.arange(g, D, 4, dtype=np.intp) for g in range(4)]

        cl_flagship_names = [variant_names[1], variant_names[2]]
        R_mats = {v: {nt: np.zeros((nt, nt), dtype=np.float64) for nt in cl_tasks} for v in cl_flagship_names}
        sp_vals: List[float] = []
        step_max = n_classes // nt_max
        W_last: Dict[str, Any] = {}
        p_final_map: Dict[str, np.ndarray] = {}

        for ti in range(nt_max):
            cls_t = list(range(ti * step_max, (ti + 1) * step_max))
            m_tr = np.isin(y_tr, cls_t)
            x_t = torch.from_numpy(np.asarray(X_tr[m_tr], dtype=np.float32))
            y_t = np.asarray(y_tr[m_tr], dtype=np.int64)

            g_o_dev = torch.zeros((D, D), dtype=torch.float32, device=ctx.device)
            g_f_dev = torch.zeros((D, D), dtype=torch.float32, device=ctx.device)
            h_o_dev = torch.zeros((D, n_classes), dtype=torch.float32, device=ctx.device)
            h_f_dev = torch.zeros((D, n_classes), dtype=torch.float32, device=ctx.device)
            for s0 in range(0, len(x_t), 256):
                xb = x_t[s0 : s0 + 256]
                yb_t = torch.from_numpy(y_t[s0 : s0 + 256]).to(ctx.device)
                y_oh = torch.nn.functional.one_hot(yb_t, num_classes=n_classes).to(torch.float32)
                fb_o, sp = ctx.extract_batch_tensor(xb)
                fb_f, _ = ctx.extract_batch_tensor(torch.flip(xb, dims=[3]))
                sp_vals.append(sp)
                g_o_dev.addmm_(fb_o.T, fb_o)
                h_o_dev.addmm_(fb_o.T, y_oh)
                g_f_dev.addmm_(fb_f.T, fb_f)
                h_f_dev.addmm_(fb_f.T, y_oh)

            G_orig += g_o_dev.cpu().numpy()
            G_flip += g_f_dev.cpu().numpy()
            H_orig += h_o_dev.cpu().numpy().astype(np.float64)
            H_flip += h_f_dev.cpu().numpy().astype(np.float64)
            del g_o_dev, g_f_dev, h_o_dev, h_f_dev
            _clear_mem()

            # Solve intermediate Class-IL checkpoints for flagship G=1 and G=4 Interleaved;
            # solve No-Flip & V1-MS controls once at ti == nt_max - 1 (exact order-invariance).
            mat_bi = G_orig.astype(np.float64)
            mat_bi += G_flip
            H_bi = H_orig + H_flip
            W_bi = _solve_ridge(mat_bi, H_bi.copy(), alpha_g1)
            del mat_bi
            p_bi = (F_te_bilat.astype(np.float64) @ W_bi).argmax(axis=1)

            W_cols = []
            sc_col = np.zeros((len(y_te), n_classes), dtype=np.float64)
            for idx_g in G_cols_idx:
                mg = (G_orig[np.ix_(idx_g, idx_g)].astype(np.float64) + G_flip[np.ix_(idx_g, idx_g)].astype(np.float64))
                wg = _solve_ridge(mg, H_bi[idx_g].copy(), alpha_g4)
                W_cols.append(wg)
                sc_col += F_te_bilat[:, idx_g].astype(np.float64) @ wg
            p_col = (sc_col / 4.0).argmax(axis=1)

            flagship_preds = {variant_names[1]: p_bi, variant_names[2]: p_col}
            for nt in cl_tasks:
                ratio = nt_max // nt
                if (ti + 1) % ratio == 0:
                    t_idx = (ti + 1) // ratio - 1
                    step_nt = n_classes // nt
                    for tj in range(t_idx + 1):
                        cls_j = list(range(tj * step_nt, (tj + 1) * step_nt))
                        m_j = np.isin(y_te, cls_j)
                        for vn in cl_flagship_names:
                            R_mats[vn][nt][t_idx, tj] = float((flagship_preds[vn][m_j] == y_te[m_j]).mean() * 100.0)

            if nt_max >= 20 and (ti + 1) % 5 == 0:
                print(f"    [{ds_name} seed={s} task {ti+1}/{nt_max}] Bilat(G=1)={float((p_bi == y_te).mean() * 100.0):.2f}%")

            if ti == nt_max - 1:
                W_nof = _solve_ridge(G_orig.astype(np.float64), H_orig.copy(), alpha_no_flip)
                p_nof = (F_te_orig.astype(np.float64) @ W_nof).argmax(axis=1)
                mat_v1 = 1.5 * (G_orig[:d_v1, :d_v1].astype(np.float64) + G_flip[:d_v1, :d_v1].astype(np.float64))
                W_v1 = _solve_ridge(mat_v1, v1_scale * H_bi[:d_v1], alpha_g1)
                del mat_v1
                p_v1 = (F_te_v1.astype(np.float64) @ W_v1).argmax(axis=1)
                W_last = {"nof": W_nof, "bi": W_bi, "cols": W_cols, "v1": W_v1}
                p_final_map = {
                    variant_names[0]: p_nof,
                    variant_names[1]: p_bi,
                    variant_names[2]: p_col,
                    variant_names[3]: p_v1,
                }

        # Evaluate 10x / 0.1x illumination invariance on final weights
        p10_nof = (F_10x_orig.astype(np.float64) @ W_last["nof"]).argmax(axis=1)
        p01_nof = (F_01x_orig.astype(np.float64) @ W_last["nof"]).argmax(axis=1)
        p10_bi = (F_10x_bilat.astype(np.float64) @ W_last["bi"]).argmax(axis=1)
        p01_bi = (F_01x_bilat.astype(np.float64) @ W_last["bi"]).argmax(axis=1)
        p10_v1 = ((v1_scale * F_10x_bilat[:, :d_v1]).astype(np.float64) @ W_last["v1"]).argmax(axis=1)
        p01_v1 = ((v1_scale * F_01x_bilat[:, :d_v1]).astype(np.float64) @ W_last["v1"]).argmax(axis=1)

        sc10_col = sum(F_10x_bilat[:, idx_g].astype(np.float64) @ wg for idx_g, wg in zip(G_cols_idx, W_last["cols"])) / 4.0
        sc01_col = sum(F_01x_bilat[:, idx_g].astype(np.float64) @ wg for idx_g, wg in zip(G_cols_idx, W_last["cols"])) / 4.0
        p10_col, p01_col = sc10_col.argmax(axis=1), sc01_col.argmax(axis=1)

        inv_map = {
            variant_names[0]: (p10_nof, p01_nof, (D * D + D * n_classes) * 8 / 1e6, p_final_map[variant_names[0]]),
            variant_names[1]: (p10_bi, p01_bi, (D * D + D * n_classes) * 8 / 1e6, p_final_map[variant_names[1]]),
            variant_names[2]: (p10_col, p01_col, sum((len(idx_g) ** 2 + len(idx_g) * n_classes) * 8 for idx_g in G_cols_idx) / 1e6, p_final_map[variant_names[2]]),
            variant_names[3]: (p10_v1, p01_v1, (d_v1 * d_v1 + d_v1 * n_classes) * 8 / 1e6, p_final_map[variant_names[3]]),
        }
        dt = time.perf_counter() - t0
        sp_pct = float(np.mean(sp_vals) * 100.0)
        for vn in variant_names:
            p10_v, p01_v, mem_mb, p_fin = inv_map[vn]
            row: Dict[str, float] = {
                "offline_acc": float((p_fin == y_te).mean() * 100.0),
                "gain_10x": float((p10_v == y_te).mean() * 100.0),
                "gain_01x": float((p01_v == y_te).mean() * 100.0),
                "sparsity_pct": sp_pct,
                "decorr_mem_mb": float(mem_mb),
                "seed_time_s": dt,
            }
            for nt in cl_tasks:
                row[f"cl{nt}_acc"] = row["offline_acc"]
                if vn in cl_flagship_names:
                    row[f"cl{nt}_forget"] = compute_forgetting(R_mats[vn][nt])
            rows_by_v[vn].append(row)

        print(f"  [Seed {s} done in {dt:.1f}s] MS+V2-Bilat(G=1)={rows_by_v[variant_names[1]][-1]['offline_acc']:.2f}% | "
              f"G=4-Interleaved={rows_by_v[variant_names[2]][-1]['offline_acc']:.2f}% | "
              f"NoFlip={rows_by_v[variant_names[0]][-1]['offline_acc']:.2f}% | "
              f"V1-MS={rows_by_v[variant_names[3]][-1]['offline_acc']:.2f}%")

        del F_te_orig, F_te_bilat, F_te_v1, F_10x_orig, F_10x_bilat, F_01x_orig, F_01x_bilat
        del G_orig, G_flip, H_orig, H_flip, W_last, ctx
        _clear_mem()

    ds_out: Dict[str, Any] = {}
    for vn in variant_names:
        ds_out[vn] = summarize_dicts(rows_by_v[vn])
        r = ds_out[vn]
        cl_str = " | ".join(
            f"CL{nt}={r[f'cl{nt}_acc']['mean']:.2f}%"
            + (f" (fg={r[f'cl{nt}_forget']['mean']:.2f}%)" if f"cl{nt}_forget" in r else "")
            for nt in cl_tasks
        )
        print(
            f"  SUMMARY {vn}: off={r['offline_acc']['mean']:.2f}±{r['offline_acc']['std']:.2f}% | "
            f"10x={r['gain_10x']['mean']:.2f}% | 0.1x={r['gain_01x']['mean']:.2f}% | "
            f"{cl_str} | mem={r['decorr_mem_mb']['mean']:.1f}MB"
        )
    return ds_out


def _eval_part_b_continual_stream(
    stream_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    in_ch: int,
    n_classes: int,
    task_classes: List[List[int]],
    k_total: int = 1200,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    print(f"\n--- [Exp 4A Part B: True Continual Hidden Plasticity — {stream_name}] ---")
    n_tasks = len(task_classes)
    modes = ["oracle", "critical_period", "neurogenesis", "naive_drift"]
    out: Dict[str, Any] = {}

    for mode in modes:
        rows = []
        for s in SEEDS:
            t0 = time.perf_counter()
            model = ContinualPAULAKrotovCortex(
                in_channels=in_ch,
                n_classes=n_classes,
                n_tasks=n_tasks,
                mode=mode,
                k_total=k_total,
                alpha=alpha,
                alpha_res=0.05,
                residual_scale=0.5,
                seed=s,
            )
            if mode == "oracle":
                model.fit_oracle_unsupervised(X_tr)

            R_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            te_cache: Dict[int, np.ndarray] = {}
            novelties = []
            w0_after_t0 = None
            max_drift = 0.0
            p_final = None
            for ti, cls_t in enumerate(task_classes):
                m_tr = np.isin(y_tr, cls_t)
                st = model.observe_and_train_task(ti, X_tr[m_tr], y_tr[m_tr])
                if ti == 0:
                    w0_after_t0 = model.cohorts[0]["w"].detach().cpu().clone()
                elif mode in ("critical_period", "neurogenesis") and w0_after_t0 is not None:
                    drift = float((model.cohorts[0]["w"].detach().cpu() - w0_after_t0).abs().max().item())
                    max_drift = max(max_drift, drift)
                elif mode == "naive_drift" and w0_after_t0 is not None:
                    drift = float((model.cohorts[0]["w"].detach().cpu() - w0_after_t0).norm().item())
                    max_drift = max(max_drift, drift)
                if st["mean_novelty"] > 0:
                    novelties.append(st["mean_novelty"])

                p_te = model.predict_scores_cached(X_te, te_cache).argmax(axis=1)
                p_final = p_te
                for tj in range(ti + 1):
                    m_j = np.isin(y_te, task_classes[tj])
                    R_mat[ti, tj] = float((p_te[m_j] == y_te[m_j]).mean() * 100.0)

            final_acc = float((p_final == y_te).mean() * 100.0)
            m_task0 = np.isin(y_te, task_classes[0])
            task0_final = float((p_final[m_task0] == y_te[m_task0]).mean() * 100.0)
            total_k = sum(int(c["w"].shape[0]) for c in model.cohorts)
            rows.append({
                "final_acc": final_acc,
                "forgetting": compute_forgetting(R_mat),
                "task0_final_acc": task0_final,
                "cohort0_drift": max_drift,
                "mean_novelty": float(np.mean(novelties)) if novelties else 0.0,
                "total_filters": float(total_k),
                "time_s": time.perf_counter() - t0,
            })
            del model
            _clear_mem()

        out[mode] = summarize_dicts(rows)
        r = out[mode]
        print(
            f"  mode={mode:15s}: final={r['final_acc']['mean']:.2f}±{r['final_acc']['std']:.2f}% | "
            f"forget={r['forgetting']['mean']:.2f}% | task0={r['task0_final_acc']['mean']:.2f}% | "
            f"c0_drift={r['cohort0_drift']['mean']:.4g} | k={r['total_filters']['mean']:.0f}"
        )
    return out


def run_full_exp4a(part: str = "all") -> None:
    t0 = time.perf_counter()
    if VAL_RESULTS_PATH.exists():
        val_cfg = json.loads(VAL_RESULTS_PATH.read_text())
    else:
        val_cfg = run_cifar10_val_sweep()

    pool_mode = str(val_cfg["winning_pool_mode"])
    grid_sizes = tuple(int(g) for g in val_cfg["winning_grid_sizes"])
    alpha_no_flip = float(val_cfg["best_no_flip_alpha"])
    alpha_g1 = float(val_cfg["best_flip_alpha"])
    alpha_g4 = float(val_cfg["runs"].get(f"7_Full_MinicolumnsG4_{pool_mode}_g{grid_sizes}", {}).get("best_alpha", alpha_g1))

    FULL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if FULL_RESULTS_PATH.exists():
        payload = json.loads(FULL_RESULTS_PATH.read_text())
    else:
        payload = {"part_a": {}, "part_b_continual_hidden": {}}

    payload["seeds"] = SEEDS
    payload["locked_val_config"] = {
        "pool_mode": pool_mode,
        "grid_sizes": list(grid_sizes),
        "alpha_no_flip": alpha_no_flip,
        "alpha_g1": alpha_g1,
        "alpha_g4": alpha_g4,
        "val_no_flip_acc": val_cfg["best_no_flip_val"],
        "val_flip_acc": val_cfg["best_flip_val"],
    }

    # Load datasets
    X_c10_tr, y_c10_tr, X_c10_te, y_c10_te = _load_cifar10()
    X_c100_tr, y_c100_tr, X_c100_te, y_c100_te = _load_cifar100()
    X_fm_tr, y_fm_tr, X_fm_te, y_fm_te = _load_idx_dataset("FashionMNIST")
    X_mn_tr, y_mn_tr, X_mn_te, y_mn_te = _load_idx_dataset("mnist")

    if part in ("all", "part_b"):
        payload.setdefault("part_b_continual_hidden", {})
        payload["part_b_continual_hidden"]["CIFAR-10_5task"] = _eval_part_b_continual_stream(
            "CIFAR-10 (5 Tasks)", X_c10_tr, y_c10_tr, X_c10_te, y_c10_te,
            in_ch=3, n_classes=10, task_classes=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]],
            k_total=1200, alpha=0.01,
        )
        FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))

        c100_tasks = [list(range(t * 10, (t + 1) * 10)) for t in range(10)]
        payload["part_b_continual_hidden"]["CIFAR-100_10task"] = _eval_part_b_continual_stream(
            "CIFAR-100 (10 Tasks)", X_c100_tr, y_c100_tr, X_c100_te, y_c100_te,
            in_ch=3, n_classes=100, task_classes=c100_tasks, k_total=1200, alpha=0.01,
        )
        FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))

        X_cd_tr = np.concatenate([X_fm_tr, X_mn_tr], axis=0)
        y_cd_tr = np.concatenate([y_fm_tr, y_mn_tr + 10], axis=0)
        X_cd_te = np.concatenate([X_fm_te, X_mn_te], axis=0)
        y_cd_te = np.concatenate([y_fm_te, y_mn_te + 10], axis=0)
        payload["part_b_continual_hidden"]["FashionMNIST_to_MNIST_20class"] = _eval_part_b_continual_stream(
            "FashionMNIST->MNIST (4 Tasks, 20 Classes)", X_cd_tr, y_cd_tr, X_cd_te, y_cd_te,
            in_ch=1, n_classes=20,
            task_classes=[[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13, 14], [15, 16, 17, 18, 19]],
            k_total=800, alpha=0.01,
        )
        FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))

    if part in ("all", "part_a"):
        payload.setdefault("part_a", {})
        payload["part_a"]["FashionMNIST"] = _eval_part_a_dataset(
            "FashionMNIST", X_fm_tr, y_fm_tr, X_fm_te, y_fm_te,
            in_ch=1, n_classes=10, cl_tasks=[5], pool_mode=pool_mode, grid_sizes=grid_sizes,
            alpha_no_flip=alpha_no_flip, alpha_g1=alpha_g1, alpha_g4=alpha_g4,
        )
        FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))

        payload["part_a"]["CIFAR-10"] = _eval_part_a_dataset(
            "CIFAR-10", X_c10_tr, y_c10_tr, X_c10_te, y_c10_te,
            in_ch=3, n_classes=10, cl_tasks=[5], pool_mode=pool_mode, grid_sizes=grid_sizes,
            alpha_no_flip=alpha_no_flip, alpha_g1=alpha_g1, alpha_g4=alpha_g4,
        )
        FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))

        payload["part_a"]["CIFAR-100"] = _eval_part_a_dataset(
            "CIFAR-100", X_c100_tr, y_c100_tr, X_c100_te, y_c100_te,
            in_ch=3, n_classes=100, cl_tasks=[10, 20], pool_mode=pool_mode, grid_sizes=grid_sizes,
            alpha_no_flip=alpha_no_flip, alpha_g1=alpha_g1, alpha_g4=alpha_g4,
        )

    payload[f"time_{part}_s"] = time.perf_counter() - t0
    FULL_RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Experiment 4A ({part}) results to {FULL_RESULTS_PATH} in {payload[f'time_{part}_s']:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val", "full"], default="val")
    parser.add_argument("--part", choices=["all", "part_a", "part_b"], default="all")
    args = parser.parse_args()
    if args.mode == "val":
        run_cifar10_val_sweep()
    else:
        run_full_exp4a(part=args.part)


if __name__ == "__main__":
    main()
