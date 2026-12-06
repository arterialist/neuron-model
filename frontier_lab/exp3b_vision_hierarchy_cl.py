"""Experiment 3B: Broad Vision & 100-Class Zero-Replay Continual Learning
(FashionMNIST, CIFAR-10, and CIFAR-100 across 3 seeds, 0% Backprop, 0% Replay).

Evaluates PAULAKrotovVisionCortex (LGN Patch-ZCA + Divisive Shunting + Krotov Runner-Up WTA)
paired with ColumnarBlockDecorrelatedReadout (fast exact-covariance minicolumns) against
Random-Gaussian ZCA, No-Shunt Ablation, and Standard Backprop ConvNet (Adam, 0% replay).
"""

from __future__ import annotations

import json
import pickle
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from frontier_lab.paula_cortex_v3 import PAULAKrotovVisionCortex, get_compute_device
from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout

SEEDS = [11, 23, 44]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp3b_vision_hierarchy_cl.json"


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


def _load_fmnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = DATA_DIR / "FashionMNIST" / "raw"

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


class BackpropConvNet(nn.Module):
    def __init__(self, in_ch: int, n_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, 192, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(192 * 4, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        mh = max(1, h.shape[2] // 2)
        mw = max(1, h.shape[3] // 2)
        q = torch.cat([
            h[:, :, :mh, :mw].mean(dim=(2, 3)),
            h[:, :, :mh, mw:].mean(dim=(2, 3)),
            h[:, :, mh:, :mw].mean(dim=(2, 3)),
            h[:, :, mh:, mw:].mean(dim=(2, 3)),
        ], dim=1)
        return self.head(q)


def _train_convnet(
    model: BackpropConvNet,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    epochs: int = 10,
    lr: float = 2e-3,
    bs: int = 512,
) -> BackpropConvNet:
    dev = get_compute_device()
    model.to(dev)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            idx = perm[s : s + bs]
            xb = torch.from_numpy(X[idx]).to(dev)
            yb = torch.from_numpy(y[idx]).to(dev)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def _eval_convnet(model: BackpropConvNet, X: np.ndarray, bs: int = 512) -> np.ndarray:
    dev = next(model.parameters()).device
    model.eval()
    preds = []
    for s in range(0, len(X), bs):
        xb = torch.from_numpy(X[s : s + bs]).to(dev)
        preds.append(model(xb).argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def _eval_paula_class_il(
    F_tr: np.ndarray, y_tr: np.ndarray, F_te: np.ndarray, y_te: np.ndarray,
    n_classes: int, n_tasks: int, G: int, alpha: float,
) -> Dict[str, float]:
    ro = ColumnarBlockDecorrelatedReadout(F_tr.shape[1], n_classes, n_columns=G, alpha=alpha, fast_gram_mode=True)
    step = n_classes // n_tasks
    R_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    for ti in range(n_tasks):
        cls_t = list(range(ti * step, (ti + 1) * step))
        m_tr = np.isin(y_tr, cls_t)
        ro.fit_stream(F_tr[m_tr], y_tr[m_tr])
        p_te = ro.predict_scores(F_te).argmax(axis=1)
        for tj in range(ti + 1):
            cls_j = list(range(tj * step, (tj + 1) * step))
            m_j = np.isin(y_te, cls_j)
            R_mat[ti, tj] = float((p_te[m_j] == y_te[m_j]).mean() * 100.0)
    final_acc = float((ro.predict_scores(F_te).argmax(axis=1) == y_te).mean() * 100.0)
    return {"final_acc": final_acc, "forgetting": compute_forgetting(R_mat)}


def _eval_convnet_class_il(
    in_ch: int, n_classes: int, X_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray, n_tasks: int, seed: int, epochs_per_task: int = 6,
) -> Dict[str, float]:
    model = BackpropConvNet(in_ch, n_classes)
    step = n_classes // n_tasks
    R_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    for ti in range(n_tasks):
        cls_t = list(range(ti * step, (ti + 1) * step))
        m_tr = np.isin(y_tr, cls_t)
        _train_convnet(model, X_tr[m_tr], y_tr[m_tr], seed=seed + ti, epochs=epochs_per_task)
        p_te = _eval_convnet(model, X_te)
        for tj in range(ti + 1):
            cls_j = list(range(tj * step, (tj + 1) * step))
            m_j = np.isin(y_te, cls_j)
            R_mat[ti, tj] = float((p_te[m_j] == y_te[m_j]).mean() * 100.0)
    final_acc = float((_eval_convnet(model, X_te) == y_te).mean() * 100.0)
    return {"final_acc": final_acc, "forgetting": compute_forgetting(R_mat)}


def run_vision_dataset(
    ds_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    n_classes: int,
    in_ch: int,
    cl_tasks_list: List[int],
    k1: int,
    k2: int,
    alpha_v1: float,
    alpha_v1v2: float,
    conv_epochs: int = 8,
) -> Dict[str, Any]:
    print(f"\n=== [Exp 3B - {ds_name}] train={X_tr.shape}, test={X_te.shape}, classes={n_classes} ===")
    X_te_10x = X_te * 10.0
    X_te_01x = X_te * 0.1

    groups: Dict[str, List[Dict[str, float]]] = {}
    for k in (
        f"PAULA Krotov-WTA V1 (k1={k1}, G=1)",
        f"PAULA Krotov-WTA V1+V2 (k1={k1}, k2={k2}, G=1)",
        f"PAULA Krotov-WTA V1+V2 Minicolumns (G=4)",
        f"PAULA Random-Gaussian ZCA (k1={k1}, G=1)",
        f"PAULA No-Shunt Ablation (k1={k1}, G=1)",
        "Backprop ConvNet (Adam, 0% replay)",
    ):
        groups[k] = []

    for s in SEEDS:
        # 1 & 2. Single-pass PAULA Krotov-WTA V1 & V1+V2 extraction (shared V1 + hierarchical V2)
        t0 = time.perf_counter()
        ctx_v12 = PAULAKrotovVisionCortex(
            in_channels=in_ch, patch_size=6, k1=k1, k2=k2, use_v2=True,
            shunting_enabled=True, krotov_epochs=6, freeze_random=False, seed=s,
        )
        ctx_v12.fit_unsupervised(X_tr, n_patches=60000)
        Fv1_tr, F12_tr = ctx_v12.extract_features(X_tr, batch_size=256, return_v1_too=True)
        Fv1_te, F12_te = ctx_v12.extract_features(X_te, batch_size=256, return_v1_too=True)
        Fv1_10, F12_10 = ctx_v12.extract_features(X_te_10x, batch_size=256, return_v1_too=True)
        Fv1_01, F12_01 = ctx_v12.extract_features(X_te_01x, batch_size=256, return_v1_too=True)
        sp_v12 = ctx_v12.last_sparsity * 100.0
        dt_feat = time.perf_counter() - t0

        t_ro1 = time.perf_counter()
        ro_v1 = ColumnarBlockDecorrelatedReadout(Fv1_tr.shape[1], n_classes, n_columns=1, alpha=alpha_v1, fast_gram_mode=True)
        ro_v1.fit_stream(Fv1_tr, y_tr)
        row_v1 = {
            "offline_acc": float((ro_v1.predict_scores(Fv1_te).argmax(1) == y_te).mean() * 100.0),
            "gain_10x": float((ro_v1.predict_scores(Fv1_10).argmax(1) == y_te).mean() * 100.0),
            "gain_01x": float((ro_v1.predict_scores(Fv1_01).argmax(1) == y_te).mean() * 100.0),
            "sparsity_pct": sp_v12,
            "mem_mb": ro_v1.memory_bytes / 1e6,
            "time_s": dt_feat + (time.perf_counter() - t_ro1),
        }
        for nt in cl_tasks_list:
            cl = _eval_paula_class_il(Fv1_tr, y_tr, Fv1_te, y_te, n_classes, nt, G=1, alpha=alpha_v1)
            row_v1[f"cl_{nt}task_acc"] = cl["final_acc"]
            row_v1[f"cl_{nt}task_forget"] = cl["forgetting"]
        groups[f"PAULA Krotov-WTA V1 (k1={k1}, G=1)"].append(row_v1)

        for label, G_val in [
            (f"PAULA Krotov-WTA V1+V2 (k1={k1}, k2={k2}, G=1)", 1),
            ("PAULA Krotov-WTA V1+V2 Minicolumns (G=4)", 4),
        ]:
            t_ro = time.perf_counter()
            ro = ColumnarBlockDecorrelatedReadout(F12_tr.shape[1], n_classes, n_columns=G_val, alpha=alpha_v1v2, fast_gram_mode=True)
            ro.fit_stream(F12_tr, y_tr)
            row = {
                "offline_acc": float((ro.predict_scores(F12_te).argmax(1) == y_te).mean() * 100.0),
                "gain_10x": float((ro.predict_scores(F12_10).argmax(1) == y_te).mean() * 100.0),
                "gain_01x": float((ro.predict_scores(F12_01).argmax(1) == y_te).mean() * 100.0),
                "sparsity_pct": sp_v12,
                "mem_mb": ro.memory_bytes / 1e6,
                "time_s": dt_feat + (time.perf_counter() - t_ro),
            }
            for nt in cl_tasks_list:
                cl = _eval_paula_class_il(F12_tr, y_tr, F12_te, y_te, n_classes, nt, G=G_val, alpha=alpha_v1v2)
                row[f"cl_{nt}task_acc"] = cl["final_acc"]
                row[f"cl_{nt}task_forget"] = cl["forgetting"]
            groups[label].append(row)

        # 3. Random-Gaussian ZCA Ablation
        t0 = time.perf_counter()
        ctx_rnd = PAULAKrotovVisionCortex(
            in_channels=in_ch, patch_size=6, k1=k1, use_v2=False,
            shunting_enabled=True, krotov_epochs=0, freeze_random=True, seed=s,
        )
        ctx_rnd.fit_unsupervised(X_tr, n_patches=60000)
        Fr_tr = ctx_rnd.extract_features(X_tr, batch_size=256)
        Fr_te = ctx_rnd.extract_features(X_te, batch_size=256)
        ro_r = ColumnarBlockDecorrelatedReadout(Fr_tr.shape[1], n_classes, n_columns=1, alpha=alpha_v1, fast_gram_mode=True)
        ro_r.fit_stream(Fr_tr, y_tr)
        row_r = {
            "offline_acc": float((ro_r.predict_scores(Fr_te).argmax(1) == y_te).mean() * 100.0),
            "sparsity_pct": ctx_rnd.last_sparsity * 100.0,
            "mem_mb": ro_r.memory_bytes / 1e6,
            "time_s": time.perf_counter() - t0,
        }
        for nt in cl_tasks_list:
            cl = _eval_paula_class_il(Fr_tr, y_tr, Fr_te, y_te, n_classes, nt, G=1, alpha=alpha_v1)
            row_r[f"cl_{nt}task_acc"] = cl["final_acc"]
            row_r[f"cl_{nt}task_forget"] = cl["forgetting"]
        groups[f"PAULA Random-Gaussian ZCA (k1={k1}, G=1)"].append(row_r)

        # 4. No-Shunt Ablation
        t0 = time.perf_counter()
        ctx_ns = PAULAKrotovVisionCortex(
            in_channels=in_ch, patch_size=6, k1=k1, use_v2=False,
            shunting_enabled=False, krotov_epochs=6, freeze_random=False, seed=s,
        )
        ctx_ns.fit_unsupervised(X_tr, n_patches=60000)
        Fns_tr = ctx_ns.extract_features(X_tr, batch_size=256)
        Fns_te = ctx_ns.extract_features(X_te, batch_size=256)
        Fns_10 = ctx_ns.extract_features(X_te_10x, batch_size=256)
        Fns_01 = ctx_ns.extract_features(X_te_01x, batch_size=256)
        ro_ns = ColumnarBlockDecorrelatedReadout(Fns_tr.shape[1], n_classes, n_columns=1, alpha=10.0, fast_gram_mode=True)
        ro_ns.fit_stream(Fns_tr, y_tr)
        groups[f"PAULA No-Shunt Ablation (k1={k1}, G=1)"].append({
            "offline_acc": float((ro_ns.predict_scores(Fns_te).argmax(1) == y_te).mean() * 100.0),
            "gain_10x": float((ro_ns.predict_scores(Fns_10).argmax(1) == y_te).mean() * 100.0),
            "gain_01x": float((ro_ns.predict_scores(Fns_01).argmax(1) == y_te).mean() * 100.0),
            "time_s": time.perf_counter() - t0,
        })

        # 5. Backprop ConvNet (Adam, 0% replay)
        t0 = time.perf_counter()
        cn_off = _train_convnet(BackpropConvNet(in_ch, n_classes), X_tr, y_tr, seed=s, epochs=conv_epochs)
        row_cn = {
            "offline_acc": float((_eval_convnet(cn_off, X_te) == y_te).mean() * 100.0),
            "gain_10x": float((_eval_convnet(cn_off, X_te_10x) == y_te).mean() * 100.0),
            "gain_01x": float((_eval_convnet(cn_off, X_te_01x) == y_te).mean() * 100.0),
        }
        for nt in cl_tasks_list:
            ep_t = 4 if nt >= 10 else 5
            cl_cn = _eval_convnet_class_il(in_ch, n_classes, X_tr, y_tr, X_te, y_te, n_tasks=nt, seed=s, epochs_per_task=ep_t)
            row_cn[f"cl_{nt}task_acc"] = cl_cn["final_acc"]
            row_cn[f"cl_{nt}task_forget"] = cl_cn["forgetting"]
        row_cn["time_s"] = time.perf_counter() - t0
        groups["Backprop ConvNet (Adam, 0% replay)"].append(row_cn)
        print(f"  [{ds_name} seed={s}] V1={row_v1['offline_acc']:.2f}% | V1+V2(G1)={groups[f'PAULA Krotov-WTA V1+V2 (k1={k1}, k2={k2}, G=1)'][-1]['offline_acc']:.2f}% | Rnd={row_r['offline_acc']:.2f}% | ConvNet={row_cn['offline_acc']:.2f}%", flush=True)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    summary = {k: summarize_dicts(v) for k, v in groups.items()}
    for k, m in summary.items():
        parts = [f"{mk}={mv['mean']:.2f}±{mv['std']:.2f}" for mk, mv in m.items() if mk not in ("time_s", "mem_mb")]
        print(f"  {k}: " + " | ".join(parts))
    return summary


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    Xf_tr, yf_tr, Xf_te, yf_te = _load_fmnist()
    Xc10_tr, yc10_tr, Xc10_te, yc10_te = _load_cifar10()
    Xc100_tr, yc100_tr, Xc100_te, yc100_te = _load_cifar100()

    out: Dict[str, Any] = {"seeds": SEEDS}
    if RESULTS_PATH.exists():
        try:
            prev = json.loads(RESULTS_PATH.read_text())
            if prev.get("seeds") == SEEDS:
                for dk in ("fashion_mnist", "cifar10", "cifar100"):
                    if dk in prev:
                        out[dk] = prev[dk]
                        print(f"[Resume] Loaded completed {dk} from {RESULTS_PATH}", flush=True)
        except Exception:
            pass

    if "fashion_mnist" not in out:
        out["fashion_mnist"] = run_vision_dataset(
            "FashionMNIST", Xf_tr, yf_tr, Xf_te, yf_te,
            n_classes=10, in_ch=1, cl_tasks_list=[5], k1=800, k2=384, alpha_v1=0.002, alpha_v1v2=0.0005, conv_epochs=8,
        )
        out["total_time_s"] = time.perf_counter() - t0
        RESULTS_PATH.write_text(json.dumps(out, indent=2))

    if "cifar10" not in out:
        out["cifar10"] = run_vision_dataset(
            "CIFAR-10", Xc10_tr, yc10_tr, Xc10_te, yc10_te,
            n_classes=10, in_ch=3, cl_tasks_list=[5], k1=1200, k2=512, alpha_v1=0.002, alpha_v1v2=0.0005, conv_epochs=10,
        )
        out["total_time_s"] = time.perf_counter() - t0
        RESULTS_PATH.write_text(json.dumps(out, indent=2))

    if "cifar100" not in out:
        out["cifar100"] = run_vision_dataset(
            "CIFAR-100", Xc100_tr, yc100_tr, Xc100_te, yc100_te,
            n_classes=100, in_ch=3, cl_tasks_list=[10, 20], k1=1200, k2=512, alpha_v1=0.002, alpha_v1v2=0.0005, conv_epochs=10,
        )
        out["total_time_s"] = time.perf_counter() - t0
        RESULTS_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Vision Hierarchy & 100-Class CL results to {RESULTS_PATH} in {out['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
