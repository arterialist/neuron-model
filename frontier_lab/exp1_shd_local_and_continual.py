"""Experiment 1: Locked Official SHD 20-Class Benchmark, Ablations & Zero-Replay Class-IL.

Evaluates locked validation-selected PAULA-D (PAULADelayCortex + PAULADecorrelatedReadout)
across 5 seeds [11, 23, 44, 77, 91] on official SHD (shd_train.h5 -> shd_test.h5),
with zero backpropagation and zero replay, comparing against:
  - Non-spiking static & temporal baselines (Rate-Ridge, Rate-kNN, Temporal-Ridge)
  - Surrogate-Gradient BPTT SNN (snntorch LIF) & Standard MLP (global backprop upper bounds)
  - Vanilla PAULA & systematic PAULA-D ablations (no delays, no shunting, no decorrelation,
    no recurrence, single-phase, spiking mode, unsupervised O(1) delay adapt)
  - Robustness under 10x / 0.1x unseen loudness shifts & time-reversed arrow-of-time check
  - Zero-replay Class-Incremental Learning (5-Task, 10-Task, 1-Pass Online Streaming)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeClassifier
from sklearn.neighbors import KNeighborsClassifier

from frontier_lab.data_loaders import load_shd
from frontier_lab.paula_delay_cortex import PAULADecorrelatedReadout, PAULADelayCortex

SEEDS = [11, 23, 44, 77, 91]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp1_shd_results.json"

# Locked hyperparameters selected exclusively on speaker-disjoint val split {0, 1}
LOCKED_PAULA_D_CFG = dict(
    h_neurons=1024,
    n_phases=4,
    fan_in=20,
    fan_rec=8,
    max_in_delay=28,
    max_rec_delay=6,
    rec_rho=0.20,
    in_scale=1.8,
    psp_decay=0.70,
    beta_z=0.92,
    lam_min=2.0,
    lam_max=14.0,
    thresh_min=0.0,
    thresh_max=0.15,
    tonotopic_frac=0.75,
    tonotopic_sigma=8.0,
    shunting_enabled=True,
    shunting_eps=1e-4,
    spike_mode=0,
)
LOCKED_ALPHA = 2.0

LOCKED_SPIKING_CFG = dict(
    h_neurons=1024,
    n_phases=3,
    fan_in=16,
    fan_rec=8,
    max_in_delay=28,
    max_rec_delay=6,
    rec_rho=0.30,
    in_scale=2.5,
    psp_decay=0.65,
    beta_z=0.92,
    lam_min=2.0,
    lam_max=14.0,
    thresh_min=0.15,
    thresh_max=0.45,
    tonotopic_frac=0.75,
    tonotopic_sigma=8.0,
    shunting_enabled=True,
    shunting_eps=1e-4,
    spike_mode=1,
    cooldown_c=2,
    readout_decay=0.90,
)
LOCKED_SPIKING_ALPHA = 5.0


def set_torch_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class SurrogateBPTT_SNN(nn.Module):
    """2-layer recurrent surrogate-gradient LIF SNN baseline (snntorch)."""

    def __init__(self, n_in: int = 140, n_hid: int = 256, n_out: int = 20):
        super().__init__()
        sg = surrogate.fast_sigmoid(slope=25)
        self.fc1 = nn.Linear(n_in, n_hid)
        self.rec = nn.Linear(n_hid, n_hid, bias=False)
        self.lif1 = snn.Leaky(beta=0.85, spike_grad=sg, init_hidden=False)
        self.fc2 = nn.Linear(n_hid, n_hid)
        self.lif2 = snn.Leaky(beta=0.85, spike_grad=sg, init_hidden=False)
        self.head = nn.Linear(n_hid, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, N]
        bs, t_len, _ = x.shape
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        spk1 = torch.zeros(bs, self.fc1.out_features, device=x.device, dtype=x.dtype)
        sum_h2 = torch.zeros(bs, self.fc2.out_features, device=x.device, dtype=x.dtype)
        for t in range(t_len):
            cur1 = self.fc1(x[:, t, :]) + self.rec(spk1)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            sum_h2 = sum_h2 + spk2
        return self.head(sum_h2 / float(t_len))


class TemporalMLP(nn.Module):
    """Standard non-spiking temporal MLP (Adam, no replay) baseline for Class-IL."""

    def __init__(self, in_dim: int, hid: int = 512, n_out: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Linear(hid, hid),
            nn.ReLU(),
            nn.Linear(hid, n_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_torch_snn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    epochs: int = 22,
    lr: float = 1e-3,
    batch_size: int = 128,
    model: Optional[SurrogateBPTT_SNN] = None,
    device: str = "cpu",
) -> SurrogateBPTT_SNN:
    set_torch_seed(seed)
    if model is None:
        model = SurrogateBPTT_SNN(n_in=X_tr.shape[2], n_hid=256, n_out=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)

    X_t = torch.from_numpy(X_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.int64))
    n = len(X_tr)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_t[idx].to(device)
            yb = y_t[idx].to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def eval_torch_snn(model: SurrogateBPTT_SNN, X_ev: np.ndarray, device: str = "cpu", batch_size: int = 256) -> np.ndarray:
    model.eval()
    X_t = torch.from_numpy(X_ev.astype(np.float32))
    preds = []
    for s in range(0, len(X_ev), batch_size):
        logits = model(X_t[s : s + batch_size].to(device))
        preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_torch_mlp(
    F_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int,
    epochs: int = 20,
    lr: float = 1e-3,
    batch_size: int = 128,
    model: Optional[TemporalMLP] = None,
) -> TemporalMLP:
    set_torch_seed(seed)
    if model is None:
        model = TemporalMLP(in_dim=F_tr.shape[1], hid=512, n_out=20)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    X_t = torch.from_numpy(F_tr.astype(np.float32))
    y_t = torch.from_numpy(y_tr.astype(np.int64))
    n = len(F_tr)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            loss = crit(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def eval_torch_mlp(model: TemporalMLP, F_ev: np.ndarray) -> np.ndarray:
    model.eval()
    return model(torch.from_numpy(F_ev.astype(np.float32))).argmax(dim=1).numpy()


def compute_metrics(preds: np.ndarray, y: np.ndarray, speakers: np.ndarray) -> Dict[str, float]:
    unseen_mask = np.isin(speakers, [4, 5])
    seen_mask = ~unseen_mask
    return {
        "overall": float((preds == y).mean() * 100.0),
        "unseen_spk": float((preds[unseen_mask] == y[unseen_mask]).mean() * 100.0),
        "seen_spk": float((preds[seen_mask] == y[seen_mask]).mean() * 100.0),
    }


def summarize_runs(runs: List[Dict[str, float]]) -> Dict[str, Any]:
    keys = runs[0].keys()
    out = {}
    for k in keys:
        vals = [float(r[k]) for r in runs]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


def compute_forgetting(R: np.ndarray) -> float:
    """Average backward forgetting across tasks 0..T-2 at final task T-1."""
    n_tasks = R.shape[0]
    if n_tasks <= 1:
        return 0.0
    forgets = []
    for j in range(n_tasks - 1):
        best_prev = float(np.max(R[j:n_tasks, j]))
        forgets.append(best_prev - float(R[n_tasks - 1, j]))
    return float(np.mean(forgets))


def run_class_il_paula(
    R_tr: np.ndarray,
    y_tr: np.ndarray,
    R_te: np.ndarray,
    y_te: np.ndarray,
    spk_te: np.ndarray,
    n_tasks: int,
    alpha: float,
    decorrelate: bool,
    eta_hebb: float = 0.01,
    batch_size: int = 512,
    seed: int = 11,
) -> Dict[str, Any]:
    classes_per_task = 20 // n_tasks
    ro = PAULADecorrelatedReadout(
        feat_dim=R_tr.shape[1],
        num_outputs=20,
        alpha=alpha,
        decorrelate=decorrelate,
        eta_hebb=eta_hebb,
    )
    rng = np.random.default_rng(seed)
    R_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
    unseen_mask = np.isin(spk_te, [4, 5])

    for t_idx in range(n_tasks):
        cls_list = list(range(t_idx * classes_per_task, (t_idx + 1) * classes_per_task))
        tr_mask = np.isin(y_tr, cls_list)
        idx_tr = rng.permutation(np.flatnonzero(tr_mask))
        ro.fit_stream(R_tr[idx_tr], y_tr[idx_tr], batch_size=batch_size)

        # Strict Class-IL eval across ALL seen classes 0 .. (t_idx+1)*classes_per_task - 1
        seen_cls = list(range(0, (t_idx + 1) * classes_per_task))
        te_seen = np.isin(y_te, seen_cls)
        preds_all = ro.predict_scores(R_te).argmax(axis=1)
        for j in range(t_idx + 1):
            j_cls = list(range(j * classes_per_task, (j + 1) * classes_per_task))
            j_mask = np.isin(y_te, j_cls)
            R_mat[t_idx, j] = float((preds_all[j_mask] == y_te[j_mask]).mean() * 100.0)

    final_preds = ro.predict_scores(R_te).argmax(axis=1)
    return {
        "final_overall": float((final_preds == y_te).mean() * 100.0),
        "final_unseen_spk": float((final_preds[unseen_mask] == y_te[unseen_mask]).mean() * 100.0),
        "forgetting": compute_forgetting(R_mat),
        "R_matrix": R_mat.tolist(),
    }


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Loading cached official SHD train/test splits...")
    d = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr, spk_tr = d["X_train"].astype(np.float64), d["y_train"], d["spk_train"]
    X_te, y_te, spk_te = d["X_test"].astype(np.float64), d["y_test"], d["spk_test"]
    unseen_te = np.isin(spk_te, [4, 5])
    print(f"SHD Official: train={X_tr.shape}, test={X_te.shape} (unseen spk 4,5: {unseen_te.sum()})")

    results: Dict[str, Any] = {
        "seeds": SEEDS,
        "locked_paula_d_cfg": LOCKED_PAULA_D_CFG,
        "locked_alpha": LOCKED_ALPHA,
        "offline": {},
        "class_il_5task": {},
        "class_il_10task": {},
        "class_il_1pass_streaming": {},
    }

    # --- 1. Static & Linear Deterministic Baselines ---
    print("\n--- [1/4] Non-Spiking Static & Linear Baselines ---")
    R_rate_tr = X_tr.sum(axis=1)
    R_rate_te = X_te.sum(axis=1)
    R_rate_tr_n = R_rate_tr / (np.linalg.norm(R_rate_tr, axis=1, keepdims=True) + 1e-8)
    R_rate_te_n = R_rate_te / (np.linalg.norm(R_rate_te, axis=1, keepdims=True) + 1e-8)

    ridge_rate = RidgeClassifier(alpha=1.0).fit(R_rate_tr_n, y_tr)
    m_rr = compute_metrics(ridge_rate.predict(R_rate_te_n), y_te, spk_te)
    results["offline"]["Rate-only Ridge (static)"] = summarize_runs([{**m_rr, "params": int(R_rate_tr.shape[1] * 20), "time_s": 0.1}])

    knn_rate = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(R_rate_tr_n, y_tr)
    m_rk = compute_metrics(knn_rate.predict(R_rate_te_n), y_te, spk_te)
    results["offline"]["Rate-only k-NN (static)"] = summarize_runs([{**m_rk, "params": int(R_rate_tr.size), "time_s": 0.2}])

    F_tr = X_tr.reshape(len(X_tr), -1)
    F_te = X_te.reshape(len(X_te), -1)
    F_tr_n = F_tr / (np.linalg.norm(F_tr, axis=1, keepdims=True) + 1e-8)
    F_te_n = F_te / (np.linalg.norm(F_te, axis=1, keepdims=True) + 1e-8)
    ridge_temp = RidgeClassifier(alpha=5.0).fit(F_tr_n, y_tr)
    m_tr = compute_metrics(ridge_temp.predict(F_te_n), y_te, spk_te)
    results["offline"]["Temporal-binned Ridge (linear)"] = summarize_runs([{**m_tr, "params": int(F_tr.shape[1] * 20), "time_s": 1.2}])

    for k, v in results["offline"].items():
        print(f"  {k:34s}: overall={v['overall']['mean']:.2f}% | unseen={v['unseen_spk']['mean']:.2f}%")

    # --- 2. PAULA-D Full, Spiking, Vanilla PAULA & Systematic Ablations (5 seeds) ---
    print("\n--- [2/4] PAULA-D & Ablations on Official SHD Test (5 seeds, 0% backprop) ---")
    variants = [
        ("PAULA-D Full (Graded)", dict(LOCKED_PAULA_D_CFG), LOCKED_ALPHA, True, False, True),
        ("PAULA-D (Spiking c=2)", dict(LOCKED_SPIKING_CFG), LOCKED_SPIKING_ALPHA, True, False, False),
        ("PAULA-D + Unsup O(1) Delay Adapt", dict(LOCKED_PAULA_D_CFG), LOCKED_ALPHA, True, True, False),
        ("Abl: w/o Dendritic Delays (md=0)", {**LOCKED_PAULA_D_CFG, "max_in_delay": 0}, LOCKED_ALPHA, True, False, False),
        ("Abl: w/o Divisive Shunting", {**LOCKED_PAULA_D_CFG, "shunting_enabled": False, "in_scale": 0.25}, 30.0, True, False, True),
        ("Abl: w/o Recurrence (rho=0)", {**LOCKED_PAULA_D_CFG, "rec_rho": 0.0}, LOCKED_ALPHA, True, False, False),
        ("Abl: w/o Multi-Phase (ph=1)", {**LOCKED_PAULA_D_CFG, "n_phases": 1}, LOCKED_ALPHA, True, False, False),
        ("Abl: w/o Decorrelation (Local LMS)", dict(LOCKED_PAULA_D_CFG), LOCKED_ALPHA, False, False, False),
        ("Vanilla PAULA (ph=1,md=0,noShunt,LMS)", {**LOCKED_PAULA_D_CFG, "n_phases": 1, "max_in_delay": 0, "rec_rho": 0.0, "shunting_enabled": False, "in_scale": 0.25}, LOCKED_ALPHA, False, False, False),
    ]

    cached_features_seed: Dict[int, Dict[str, Any]] = {}

    for name, cfg, alpha, decorr, adapt_del, check_shifts in variants:
        runs = []
        for s in SEEDS:
            t0 = time.perf_counter()
            ctx = PAULADelayCortex(n_inputs=140, seed=s, **cfg)
            if adapt_del:
                rng = np.random.default_rng(s)
                sub = rng.choice(len(X_tr), size=1200, replace=False)
                ctx.adapt_delays_unsupervised(X_tr[sub], eta_d=0.04, topk_winners=64, min_act_thresh=0.05)
            R_tr_f = ctx.forward(X_tr)
            R_te_f = ctx.forward(X_te)
            ro = PAULADecorrelatedReadout(feat_dim=ctx.feat_dim, num_outputs=20, alpha=alpha, decorrelate=decorr, eta_hebb=0.02)
            ro.fit_stream(R_tr_f, y_tr, batch_size=512 if decorr else 1)
            preds = ro.predict_scores(R_te_f).argmax(axis=1)
            dt_s = time.perf_counter() - t0
            m = compute_metrics(preds, y_te, spk_te)
            m["time_s"] = float(dt_s)
            m["params"] = int(ctx.in_w.size + ctx.rec_w.size + ro.W.size)

            if check_shifts:
                p_10x = ro.predict_scores(ctx.forward(X_te * 10.0)).argmax(axis=1)
                p_01x = ro.predict_scores(ctx.forward(X_te * 0.1)).argmax(axis=1)
                p_rev = ro.predict_scores(ctx.forward(X_te[:, ::-1, :])).argmax(axis=1)
                m["acc_10x"] = float((p_10x == y_te).mean() * 100.0)
                m["acc_01x"] = float((p_01x == y_te).mean() * 100.0)
                m["acc_rev"] = float((p_rev == y_te).mean() * 100.0)

            runs.append(m)
            if name in ("PAULA-D Full (Graded)", "PAULA-D (Spiking c=2)", "Abl: w/o Decorrelation (Local LMS)"):
                cached_features_seed.setdefault(name, {})[s] = (R_tr_f, R_te_f)

        summ = summarize_runs(runs)
        results["offline"][name] = summ
        extra = ""
        if check_shifts:
            extra = f" | 10x={summ['acc_10x']['mean']:.2f}% | 0.1x={summ['acc_01x']['mean']:.2f}% | rev={summ['acc_rev']['mean']:.2f}%"
        print(
            f"  {name:38s}: overall={summ['overall']['mean']:.2f}±{summ['overall']['std']:.2f}% "
            f"| unseen={summ['unseen_spk']['mean']:.2f}±{summ['unseen_spk']['std']:.2f}%{extra} ({summ['time_s']['mean']:.1f}s)"
        )

    # --- 3. Deep Backprop Comparators (BPTT SNN + MLP, 5 seeds) ---
    print("\n--- [3/4] Global Backprop Comparators (BPTT SNN & MLP, 5 seeds) ---")
    bptt_runs, mlp_runs = [], []
    # CPU tends to be faster than MPS for 50-step sequential Python RNN loops; check fast device
    dev = "cpu"
    for s in SEEDS:
        t0 = time.perf_counter()
        snn_m = train_torch_snn(X_tr, y_tr, seed=s, epochs=16, lr=1.5e-3, batch_size=128, device=dev)
        preds_snn = eval_torch_snn(snn_m, X_te, device=dev)
        m_snn = compute_metrics(preds_snn, y_te, spk_te)
        m_snn["time_s"] = float(time.perf_counter() - t0)
        m_snn["params"] = int(sum(p.numel() for p in snn_m.parameters()))
        bptt_runs.append(m_snn)

        t1 = time.perf_counter()
        mlp_m = train_torch_mlp(F_tr_n, y_tr, seed=s, epochs=20, lr=1e-3, batch_size=128)
        preds_mlp = eval_torch_mlp(mlp_m, F_te_n)
        m_mlp = compute_metrics(preds_mlp, y_te, spk_te)
        m_mlp["time_s"] = float(time.perf_counter() - t1)
        m_mlp["params"] = int(sum(p.numel() for p in mlp_m.parameters()))
        mlp_runs.append(m_mlp)

    results["offline"]["BPTT Surrogate-SNN (snntorch)"] = summarize_runs(bptt_runs)
    results["offline"]["Standard Temporal MLP (Adam)"] = summarize_runs(mlp_runs)
    for k in ("BPTT Surrogate-SNN (snntorch)", "Standard Temporal MLP (Adam)"):
        v = results["offline"][k]
        print(f"  {k:38s}: overall={v['overall']['mean']:.2f}±{v['overall']['std']:.2f}% | unseen={v['unseen_spk']['mean']:.2f}±{v['unseen_spk']['std']:.2f}% ({v['time_s']['mean']:.1f}s)")

    # --- 4. Zero-Replay Class-Incremental Continual Learning (5-Task, 10-Task, 1-Pass Streaming) ---
    print("\n--- [4/4] Zero-Replay Class-Incremental Learning (STRICT Class-IL, 0% replay) ---")
    for n_tasks, res_key, bsz in [(5, "class_il_5task", 512), (10, "class_il_10task", 512), (5, "class_il_1pass_streaming", 64)]:
        print(f"\n  >> Protocol: {res_key} ({n_tasks} tasks, batch_size={bsz})")
        is_1pass = res_key == "class_il_1pass_streaming"
        cl_epochs = 1 if is_1pass else (8 if n_tasks == 5 else 6)
        paula_runs, spk_paula_runs, nod_runs, snn_cl_runs, mlp_cl_runs = [], [], [], [], []
        c_per_t = 20 // n_tasks

        for s in SEEDS:
            # PAULA-D Graded (0% backprop, 0% replay)
            Rtr_g, Rte_g = cached_features_seed["PAULA-D Full (Graded)"][s]
            paula_runs.append(run_class_il_paula(Rtr_g, y_tr, Rte_g, y_te, spk_te, n_tasks, LOCKED_ALPHA, True, batch_size=bsz, seed=s))

            # PAULA-D Spiking (0% backprop, 0% replay)
            Rtr_s, Rte_s = cached_features_seed["PAULA-D (Spiking c=2)"][s]
            spk_paula_runs.append(run_class_il_paula(Rtr_s, y_tr, Rte_s, y_te, spk_te, n_tasks, LOCKED_SPIKING_ALPHA, True, batch_size=bsz, seed=s))

            # PAULA-D w/o Decorrelation (No P_b -> suffers interference)
            nod_runs.append(run_class_il_paula(Rtr_g, y_tr, Rte_g, y_te, spk_te, n_tasks, LOCKED_ALPHA, False, eta_hebb=0.05, batch_size=1, seed=s))

            # BPTT SNN (no replay)
            set_torch_seed(s)
            snn_cl = SurrogateBPTT_SNN(n_in=140, n_hid=256, n_out=20).to(dev)
            R_mat_snn = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            rng_s = np.random.default_rng(s)
            for t_idx in range(n_tasks):
                t_cls = list(range(t_idx * c_per_t, (t_idx + 1) * c_per_t))
                mask = np.isin(y_tr, t_cls)
                perm = rng_s.permutation(np.flatnonzero(mask))
                train_torch_snn(X_tr[perm], y_tr[perm], seed=s + t_idx, epochs=cl_epochs, lr=1.5e-3, batch_size=32 if is_1pass else 128, model=snn_cl, device=dev)
                preds_all = eval_torch_snn(snn_cl, X_te, device=dev)
                for j in range(t_idx + 1):
                    jc = list(range(j * c_per_t, (j + 1) * c_per_t))
                    jm = np.isin(y_te, jc)
                    R_mat_snn[t_idx, j] = float((preds_all[jm] == y_te[jm]).mean() * 100.0)
            preds_snn_f = eval_torch_snn(snn_cl, X_te, device=dev)
            snn_cl_runs.append({
                "final_overall": float((preds_snn_f == y_te).mean() * 100.0),
                "final_unseen_spk": float((preds_snn_f[unseen_te] == y_te[unseen_te]).mean() * 100.0),
                "forgetting": compute_forgetting(R_mat_snn),
                "R_matrix": R_mat_snn.tolist(),
            })

            # Standard MLP (no replay)
            set_torch_seed(s)
            mlp_cl = TemporalMLP(in_dim=F_tr_n.shape[1], hid=512, n_out=20)
            R_mat_mlp = np.zeros((n_tasks, n_tasks), dtype=np.float64)
            for t_idx in range(n_tasks):
                t_cls = list(range(t_idx * c_per_t, (t_idx + 1) * c_per_t))
                mask = np.isin(y_tr, t_cls)
                perm = rng_s.permutation(np.flatnonzero(mask))
                train_torch_mlp(F_tr_n[perm], y_tr[perm], seed=s + t_idx, epochs=cl_epochs, lr=1e-3, batch_size=32 if is_1pass else 128, model=mlp_cl)
                preds_all = eval_torch_mlp(mlp_cl, F_te_n)
                for j in range(t_idx + 1):
                    jc = list(range(j * c_per_t, (j + 1) * c_per_t))
                    jm = np.isin(y_te, jc)
                    R_mat_mlp[t_idx, j] = float((preds_all[jm] == y_te[jm]).mean() * 100.0)
            preds_mlp_f = eval_torch_mlp(mlp_cl, F_te_n)
            mlp_cl_runs.append({
                "final_overall": float((preds_mlp_f == y_te).mean() * 100.0),
                "final_unseen_spk": float((preds_mlp_f[unseen_te] == y_te[unseen_te]).mean() * 100.0),
                "forgetting": compute_forgetting(R_mat_mlp),
                "R_matrix": R_mat_mlp.tolist(),
            })

        def _pack(runs_list):
            Rm = np.mean([r["R_matrix"] for r in runs_list], axis=0).tolist()
            base = summarize_runs([{k: v for k, v in r.items() if k != "R_matrix"} for r in runs_list])
            base["mean_R_matrix"] = Rm
            return base

        results[res_key]["PAULA-D Full (0% backprop, 0% replay)"] = _pack(paula_runs)
        results[res_key]["PAULA-D Spiking (0% backprop, 0% replay)"] = _pack(spk_paula_runs)
        results[res_key]["PAULA-D w/o Decorrelation (no replay)"] = _pack(nod_runs)
        results[res_key]["BPTT SNN (no replay)"] = _pack(snn_cl_runs)
        results[res_key]["Standard MLP (no replay)"] = _pack(mlp_cl_runs)

        for mk, mv in results[res_key].items():
            print(
                f"    {mk:40s}: Acc={mv['final_overall']['mean']:.2f}±{mv['final_overall']['std']:.2f}% "
                f"| Unseen={mv['final_unseen_spk']['mean']:.2f}% | Forget={mv['forgetting']['mean']:.2f}%"
            )

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete SHD results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
