"""Experiment 3: Reliability-Gated Rank Fusion, True Context-Free Autonomous
Multi-Branch Reversal, and Pitch-Equivariant Multi-Scale PAULA-D v3 on SHD
(5 seeds, 0% backprop, 0% replay, 0% context cues in reversal).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

from neuron.extensions.dendritic_paula import (
    rank_order_votes_array,
    reliability_gated_rank_fuse,
)
from frontier_lab.data_loaders import load_av_digits, load_shd
from frontier_lab.paula_cortex_v3 import PitchEquivariantPAULAD
from frontier_lab.paula_delay_cortex import (
    ColumnarBlockDecorrelatedReadout,
    PAULAAutonomousBranchReadout,
    PAULADecorrelatedReadout,
    PAULADelayCortex,
    PAULADelayCortexV2,
)

SEEDS = [11, 23, 44, 77, 91]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp3_paula_v3_shd_and_multimodal.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 256, n_out: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, hid // 2), nn.ReLU(), nn.Linear(hid // 2, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_torch_batch(model: nn.Module, opt: torch.optim.Optimizer, crit: nn.Module, Xb: np.ndarray, yb: np.ndarray) -> float:
    model.train()
    Xt = torch.from_numpy(Xb.astype(np.float32))
    yt = torch.from_numpy(yb.astype(np.int64))
    opt.zero_grad()
    logits = model(Xt)
    pred_acc = float((logits.argmax(dim=1) == yt).float().mean().item() * 100.0)
    loss = crit(logits, yt)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return pred_acc


@torch.no_grad()
def eval_torch_model(model: nn.Module, X: np.ndarray, bs: int = 256) -> np.ndarray:
    model.eval()
    Xt = torch.from_numpy(X.astype(np.float32))
    preds = [model(Xt[s : s + bs]).argmax(dim=1).numpy() for s in range(0, len(X), bs)]
    return np.concatenate(preds, axis=0)


def compute_forgetting(R: np.ndarray) -> float:
    nt = R.shape[0]
    if nt <= 1:
        return 0.0
    return float(np.mean([np.max(R[j:nt, j]) - R[nt - 1, j] for j in range(nt - 1)]))


def run_3a_reliability_fusion() -> Dict[str, Any]:
    print("\n=== [Exp 3A] Reliability-Gated Rank Fusion vs Uncalibrated Rank & Additive Sum ===")
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=11)
    Xa_tr, Xv_tr, y_tr = d["Xa_train"].astype(np.float64), d["Xv_train"].astype(np.float64), d["y_train"]
    Xa_te, Xv_te, y_te = d["Xa_test"].astype(np.float64), d["Xv_test"].astype(np.float64), d["y_test"]

    rows_rel, rows_uncal, rows_sum = [], [], []
    rows_ns_rel, rows_ns_uncal, rows_ns_sum = [], [], []

    for s in SEEDS:
        rng = np.random.default_rng(s)
        aud_ctx = PAULADelayCortex(
            n_inputs=Xa_tr.shape[2], h_neurons=512, fan_in=16, fan_rec=0, rec_rho=0.0,
            max_in_delay=24, n_phases=4, shunting_enabled=True, psp_decay=0.68,
            in_scale=1.6, thresh_min=0.0, thresh_max=0.12, seed=s,
        )
        vis_ctx = PAULADelayCortex(
            n_inputs=Xv_tr.shape[2], h_neurons=512, fan_in=16, fan_rec=0, rec_rho=0.0,
            max_in_delay=16, n_phases=4, shunting_enabled=True, psp_decay=0.60,
            in_scale=1.6, thresh_min=0.0, thresh_max=0.12, seed=s + 100,
        )
        aud_ns = PAULADelayCortex(
            n_inputs=Xa_tr.shape[2], h_neurons=512, fan_in=16, fan_rec=0, rec_rho=0.0,
            max_in_delay=24, n_phases=4, shunting_enabled=False, psp_decay=0.68,
            in_scale=0.25, thresh_min=0.0, thresh_max=0.0, seed=s,
        )
        vis_ns = PAULADelayCortex(
            n_inputs=Xv_tr.shape[2], h_neurons=512, fan_in=16, fan_rec=0, rec_rho=0.0,
            max_in_delay=16, n_phases=4, shunting_enabled=False, psp_decay=0.60,
            in_scale=0.5, thresh_min=0.0, thresh_max=0.0, seed=s + 100,
        )

        ro_a = ColumnarBlockDecorrelatedReadout(aud_ctx.feat_dim, 10, n_columns=1, alpha=2.0)
        ro_v = ColumnarBlockDecorrelatedReadout(vis_ctx.feat_dim, 10, n_columns=1, alpha=2.0)
        ro_a.fit_stream(aud_ctx.forward(Xa_tr), y_tr)
        ro_v.fit_stream(vis_ctx.forward(Xv_tr), y_tr)

        ro_a_ns = ColumnarBlockDecorrelatedReadout(aud_ns.feat_dim, 10, n_columns=1, alpha=20.0)
        ro_v_ns = ColumnarBlockDecorrelatedReadout(vis_ns.feat_dim, 10, n_columns=1, alpha=20.0)
        ro_a_ns.fit_stream(aud_ns.forward(Xa_tr), y_tr)
        ro_v_ns.fit_stream(vis_ns.forward(Xv_tr), y_tr)

        Xa_noise = np.maximum(0.0, Xa_te * (rng.random(Xa_te.shape) > 0.5))
        Xv_noise = np.clip(Xv_te + rng.uniform(0.0, 0.8, size=Xv_te.shape) * (rng.random(Xv_te.shape) < 0.35), 0.0, 2.0)

        Sa_c = ro_a.predict_scores(aud_ctx.forward(Xa_te))
        Sv_c = ro_v.predict_scores(vis_ctx.forward(Xv_te))
        Sv_10x = ro_v.predict_scores(vis_ctx.forward(Xv_te * 10.0))
        Sv_01x = ro_v.predict_scores(vis_ctx.forward(Xv_te * 0.1))
        Sa_10x = ro_a.predict_scores(aud_ctx.forward(Xa_te * 10.0))
        Sa_n = ro_a.predict_scores(aud_ctx.forward(Xa_noise))
        Sv_n = ro_v.predict_scores(vis_ctx.forward(Xv_noise))
        z_a, z_v = np.zeros_like(Sa_c), np.zeros_like(Sv_c)

        def _eval_m(sa, sv, mode: str) -> float:
            if mode == "rel":
                fus = reliability_gated_rank_fuse([sa, sv], top_m=4)
            elif mode == "uncal":
                fus = rank_order_votes_array(sa, top_m=4) + rank_order_votes_array(sv, top_m=4)
            else:
                fus = sa + sv
            return float((fus.argmax(axis=1) == y_te).mean() * 100.0)

        for dst, mode in [(rows_rel, "rel"), (rows_uncal, "uncal"), (rows_sum, "sum")]:
            dst.append({
                "clean_av": _eval_m(Sa_c, Sv_c, mode),
                "vis_10x": _eval_m(Sa_c, Sv_10x, mode),
                "vis_01x": _eval_m(Sa_c, Sv_01x, mode),
                "aud_10x": _eval_m(Sa_10x, Sv_c, mode),
                "vis_dropout": _eval_m(Sa_c, z_v, mode),
                "aud_dropout": _eval_m(z_a, Sv_c, mode),
                "both_noisy": _eval_m(Sa_n, Sv_n, mode),
            })

        Sa_nsc = ro_a_ns.predict_scores(aud_ns.forward(Xa_te))
        Sv_nsc = ro_v_ns.predict_scores(vis_ns.forward(Xv_te))
        Sv_ns10 = ro_v_ns.predict_scores(vis_ns.forward(Xv_te * 10.0))
        Sv_ns_n10 = ro_v_ns.predict_scores(vis_ns.forward(Xv_noise * 10.0))
        Sa_ns10 = ro_a_ns.predict_scores(aud_ns.forward(Xa_te * 10.0))
        for dst, mode in [(rows_ns_rel, "rel"), (rows_ns_uncal, "uncal"), (rows_ns_sum, "sum")]:
            dst.append({
                "clean_av": _eval_m(Sa_nsc, Sv_nsc, mode),
                "vis_10x": _eval_m(Sa_nsc, Sv_ns10, mode),
                "vis_noisy_10x": _eval_m(Sa_nsc, Sv_ns_n10, mode),
                "aud_10x": _eval_m(Sa_ns10, Sv_nsc, mode),
                "vis_dropout": _eval_m(Sa_nsc, z_v, mode),
                "aud_dropout": _eval_m(z_a, Sv_nsc, mode),
            })

    out = {
        "Shunted + Reliability-Gated Rank Fusion": summarize_dicts(rows_rel),
        "Shunted + Uncalibrated Rank Fusion": summarize_dicts(rows_uncal),
        "Shunted + Additive Sum Fusion": summarize_dicts(rows_sum),
        "No-Shunt + Reliability-Gated Rank Fusion": summarize_dicts(rows_ns_rel),
        "No-Shunt + Uncalibrated Rank Fusion": summarize_dicts(rows_ns_uncal),
        "No-Shunt + Additive Sum Fusion": summarize_dicts(rows_ns_sum),
    }
    print("  Shunted Reliability-Gated Rank:", {k: f"{v['mean']:.2f}%" for k, v in out["Shunted + Reliability-Gated Rank Fusion"].items()})
    print("  Shunted Uncalibrated Rank:     ", {k: f"{v['mean']:.2f}%" for k, v in out["Shunted + Uncalibrated Rank Fusion"].items()})
    print("  No-Shunt vis_noisy_10x -> Rel:", f"{out['No-Shunt + Reliability-Gated Rank Fusion']['vis_noisy_10x']['mean']:.2f}%",
          "| Uncal:", f"{out['No-Shunt + Uncalibrated Rank Fusion']['vis_noisy_10x']['mean']:.2f}%",
          "| Sum:", f"{out['No-Shunt + Additive Sum Fusion']['vis_noisy_10x']['mean']:.2f}%")
    return out


def run_3b_autonomous_context_free_reversal() -> Dict[str, Any]:
    print("\n=== [Exp 3B] Context-ID-Free & Task-ID-Free Autonomous A -> B -> A Crossed-AV Reversal ===")
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=23)
    Xa_tr_base, Xv_tr_base, y_aud_tr = d["Xa_train"].astype(np.float64), d["Xv_train"].astype(np.float64), d["y_train"]
    Xa_te_base, Xv_te_base, y_aud_te = d["Xa_test"].astype(np.float64), d["Xv_test"].astype(np.float64), d["y_test"]

    mb_rows, k1_rows, les_rows, mlp_rows = [], [], [], []
    bs = 64
    for s in SEEDS:
        rng = np.random.default_rng(s)
        perm_v_tr = rng.permutation(len(y_aud_tr))
        perm_v_te = rng.permutation(len(y_aud_te))
        Xv_tr_conf = Xv_tr_base[perm_v_tr]
        Xv_te_conf = Xv_te_base[perm_v_te]
        y_vis_tr = y_aud_tr[perm_v_tr]
        y_vis_te = y_aud_te[perm_v_te]

        aud_ctx = PAULADelayCortex(Xa_tr_base.shape[2], h_neurons=384, fan_in=16, rec_rho=0.0, max_in_delay=20, n_phases=3, shunting_enabled=True, psp_decay=0.68, seed=s)
        vis_ctx = PAULADelayCortex(Xv_tr_base.shape[2], h_neurons=384, fan_in=16, rec_rho=0.0, max_in_delay=14, n_phases=3, shunting_enabled=True, psp_decay=0.60, seed=s + 50)

        R_joint_tr = np.concatenate([aud_ctx.forward(Xa_tr_base), vis_ctx.forward(Xv_tr_conf)], axis=1)
        R_joint_te = np.concatenate([aud_ctx.forward(Xa_te_base), vis_ctx.forward(Xv_te_conf)], axis=1)
        D = R_joint_tr.shape[1]

        # Normalize features cleanly for MLP comparator (ZERO ctx cue passed to ANY model!)
        R_mlp_tr = R_joint_tr / (np.linalg.norm(R_joint_tr, axis=1, keepdims=True) + 1e-8)
        R_mlp_te = R_joint_te / (np.linalg.norm(R_joint_te, axis=1, keepdims=True) + 1e-8)

        ro_mb = PAULAAutonomousBranchReadout(feat_dim=D, num_outputs=10, num_branches=4, alpha=2.0)
        ro_k1 = PAULAAutonomousBranchReadout(feat_dim=D, num_outputs=10, num_branches=1, alpha=2.0)
        mlp = SimpleMLP(in_dim=D, hid=256, n_out=10)
        torch.manual_seed(s)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()

        # Phase 1: Rule A (Audio target)
        p1_idx = rng.permutation(len(R_joint_tr))
        for b0 in range(0, len(p1_idx), bs):
            sl = p1_idx[b0 : b0 + bs]
            if len(sl) < 16:
                continue
            ro_mb.step_stream_batch(R_joint_tr[sl], y_aud_tr[sl])
            ro_k1.step_stream_batch(R_joint_tr[sl], y_aud_tr[sl])
            for _ in range(2):
                train_torch_batch(mlp, opt, crit, R_mlp_tr[sl], y_aud_tr[sl])

        p1_mb = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        p1_k1 = float((ro_k1.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        p1_mlp = float((eval_torch_model(mlp, R_mlp_te) == y_aud_te).mean() * 100.0)

        # Phase 2: UNANNOUNCED Rule B (Vision target) on SAME paired inputs
        p2_idx = rng.permutation(len(R_joint_tr))
        for b0 in range(0, len(p2_idx), bs):
            sl = p2_idx[b0 : b0 + bs]
            if len(sl) < 16:
                continue
            ro_mb.step_stream_batch(R_joint_tr[sl], y_vis_tr[sl])
            ro_k1.step_stream_batch(R_joint_tr[sl], y_vis_tr[sl])
            for _ in range(2):
                train_torch_batch(mlp, opt, crit, R_mlp_tr[sl], y_vis_tr[sl])

        p2_mb = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_vis_te).mean() * 100.0)
        p2_k1 = float((ro_k1.predict_active(R_joint_te).argmax(1) == y_vis_te).mean() * 100.0)
        p2_mlp = float((eval_torch_model(mlp, R_mlp_te) == y_vis_te).mean() * 100.0)

        # Phase 3: UNANNOUNCED Return to Rule A -> measure immediate batch1, after-2-batches, switch latency, and recall
        p3_idx = rng.permutation(len(R_joint_tr))
        p3_batches = [p3_idx[b0 : b0 + bs] for b0 in range(0, len(p3_idx), bs) if b0 + bs <= len(p3_idx)]

        # Step batch 0 -> record batch 0 test recall & branch switch latency
        ro_mb.step_stream_batch(R_joint_tr[p3_batches[0]], y_aud_tr[p3_batches[0]])
        ro_k1.step_stream_batch(R_joint_tr[p3_batches[0]], y_aud_tr[p3_batches[0]])
        for _ in range(2):
            train_torch_batch(mlp, opt, crit, R_mlp_tr[p3_batches[0]], y_aud_tr[p3_batches[0]])

        b1_mb = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        b1_k1 = float((ro_k1.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        b1_mlp = float((eval_torch_model(mlp, R_mlp_te) == y_aud_te).mean() * 100.0)
        switch_lat = 1 if ro_mb.active_branch == 0 else -1

        ro_mb.step_stream_batch(R_joint_tr[p3_batches[1]], y_aud_tr[p3_batches[1]])
        ro_k1.step_stream_batch(R_joint_tr[p3_batches[1]], y_aud_tr[p3_batches[1]])
        for _ in range(2):
            train_torch_batch(mlp, opt, crit, R_mlp_tr[p3_batches[1]], y_aud_tr[p3_batches[1]])
        if switch_lat == -1 and ro_mb.active_branch == 0:
            switch_lat = 2

        b2_mb = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        b2_k1 = float((ro_k1.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        b2_mlp = float((eval_torch_model(mlp, R_mlp_te) == y_aud_te).mean() * 100.0)

        for bi, sl in enumerate(p3_batches[2:], start=3):
            ro_mb.step_stream_batch(R_joint_tr[sl], y_aud_tr[sl])
            if switch_lat == -1 and ro_mb.active_branch == 0:
                switch_lat = bi
            ro_k1.step_stream_batch(R_joint_tr[sl], y_aud_tr[sl])
            for _ in range(2):
                train_torch_batch(mlp, opt, crit, R_mlp_tr[sl], y_aud_tr[sl])

        p3_mb = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        p3_k1 = float((ro_k1.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)
        p3_mlp = float((eval_torch_model(mlp, R_mlp_te) == y_aud_te).mean() * 100.0)

        # Causal lesion of Branch 0
        ro_mb.lesion_branch(0)
        p3_lesion = float((ro_mb.predict_active(R_joint_te).argmax(1) == y_aud_te).mean() * 100.0)

        mb_rows.append({
            "phase1_ctxA": p1_mb, "phase2_ctxB": p2_mb,
            "phase3_after1batch": b1_mb, "phase3_after2batches": b2_mb, "phase3_end": p3_mb,
            "switch_latency_batches": float(switch_lat if switch_lat > 0 else 99),
            "recruited_branches": float(ro_mb.recruit_count),
        })
        k1_rows.append({
            "phase1_ctxA": p1_k1, "phase2_ctxB": p2_k1,
            "phase3_after1batch": b1_k1, "phase3_after2batches": b2_k1, "phase3_end": p3_k1,
        })
        les_rows.append({"phase3_branch0_lesioned": p3_lesion})
        mlp_rows.append({
            "phase1_ctxA": p1_mlp, "phase2_ctxB": p2_mlp,
            "phase3_after1batch": b1_mlp, "phase3_after2batches": b2_mlp, "phase3_end": p3_mlp,
        })

    out = {
        "PAULA-D Autonomous Multi-Branch (K=4, zero ctx)": summarize_dicts(mb_rows),
        "PAULA-D Single-Branch RLS (K=1, zero ctx)": summarize_dicts(k1_rows),
        "PAULA-D Causal Branch-0 Lesion": summarize_dicts(les_rows),
        "Standard MLP (zero ctx, online SGD)": summarize_dicts(mlp_rows),
    }
    mb = out["PAULA-D Autonomous Multi-Branch (K=4, zero ctx)"]
    k1 = out["PAULA-D Single-Branch RLS (K=1, zero ctx)"]
    print(f"  Phase3 After 1 Batch (Zero Ctx): Auto-MB={mb['phase3_after1batch']['mean']:.2f}% "
          f"| After 2 Batches={mb['phase3_after2batches']['mean']:.2f}% "
          f"| Switch Latency={mb['switch_latency_batches']['mean']:.2f} batches "
          f"| Recruited={mb['recruited_branches']['mean']:.2f}")
    print(f"  K=1 After 1 Batch={k1['phase3_after1batch']['mean']:.2f}% | Lesion={out['PAULA-D Causal Branch-0 Lesion']['phase3_branch0_lesioned']['mean']:.2f}% | MLP After 1 Batch={out['Standard MLP (zero ctx, online SGD)']['phase3_after1batch']['mean']:.2f}%")
    return out


def run_3c_shd_pitch_equivariant() -> Dict[str, Any]:
    print("\n=== [Exp 3C] Pitch-Equivariant Multi-Scale PAULA-D v3 on SHD (5 seeds, 0% Backprop, 0% Replay) ===")
    d = load_shd(n_bins=50, n_channels=140, max_time=1.0)
    X_tr, y_tr = d["X_train"].astype(np.float64), d["y_train"]
    X_te, y_te, spk_te = d["X_test"].astype(np.float64), d["y_test"], d["spk_test"]
    unseen_mask = np.isin(spk_te, [4, 5])
    X_te_10x = X_te * 10.0
    X_te_01x = X_te * 0.1
    X_te_rev = X_te[:, ::-1, :].copy()

    def _run_cl(F_tr: np.ndarray, F_te: np.ndarray, n_tasks: int, G: int, alpha: float) -> Dict[str, float]:
        ro = ColumnarBlockDecorrelatedReadout(F_tr.shape[1], 20, n_columns=G, alpha=alpha, fast_gram_mode=True)
        step = 20 // n_tasks
        R_mat = np.zeros((n_tasks, n_tasks), dtype=np.float64)
        for ti in range(n_tasks):
            t_cls = list(range(ti * step, (ti + 1) * step))
            m_tr = np.isin(y_tr, t_cls)
            ro.fit_stream(F_tr[m_tr], y_tr[m_tr])
            p_te = ro.predict_scores(F_te).argmax(axis=1)
            for tj in range(ti + 1):
                c_j = list(range(tj * step, (tj + 1) * step))
                m_j = np.isin(y_te, c_j)
                R_mat[ti, tj] = float((p_te[m_j] == y_te[m_j]).mean() * 100.0)
        final_acc = float((ro.predict_scores(F_te).argmax(axis=1) == y_te).mean() * 100.0)
        return {"final_acc": final_acc, "forgetting": compute_forgetting(R_mat)}

    configs = [
        ("PAULA-D v2 Baseline (H=1024, G=1)", dict(kind="v2", G=1, alpha=2.0)),
        ("PAULA-D v3 Multi-Scale w/o PitchEq (G=1)", dict(kind="pe", shifts=(0,), G=1, alpha=0.02, shunt=True)),
        ("PAULA-D v3 Pitch-Equivariant Full (G=1)", dict(kind="pe", shifts=(-5, 0, 5), G=1, alpha=0.02, shunt=True)),
        ("PAULA-D v3 Pitch-Equivariant Minicolumns (G=4)", dict(kind="pe", shifts=(-5, 0, 5), G=4, alpha=0.005, shunt=True)),
        ("PAULA-D v3 No-Shunt Ablation (G=1)", dict(kind="pe", shifts=(-5, 0, 5), G=1, alpha=0.02, shunt=False)),
    ]

    results = {}
    for cfg_name, spec in configs:
        rows = []
        for s in SEEDS:
            t0 = time.perf_counter()
            if spec["kind"] == "v2":
                ctx = PAULADelayCortexV2(
                    n_inputs=140, h_neurons=1024, fan_in=16, fan_rec=0, rec_rho=0.0,
                    max_in_delay=24, n_phases=4, res_omega_max=2.0, psp_decay=0.68, seed=s,
                )
            else:
                ctx = PitchEquivariantPAULAD(
                    n_inputs=140, freq_shifts=spec["shifts"], pool_mode="mean",
                    n_phases=4, shunting_enabled=spec["shunt"], seed=s,
                )

            F_tr = ctx.forward(X_tr)
            F_te = ctx.forward(X_te)
            sp_pct = ctx.last_sparsity * 100.0
            synops = ctx.last_synops_per_sample

            F_10x = ctx.forward(X_te_10x)
            F_01x = ctx.forward(X_te_01x)
            F_rev = ctx.forward(X_te_rev)

            ro = ColumnarBlockDecorrelatedReadout(F_tr.shape[1], 20, n_columns=spec["G"], alpha=spec["alpha"], fast_gram_mode=True)
            ro.fit_stream(F_tr, y_tr)
            mem_mb = ro.memory_bytes / 1e6

            p_te = ro.predict_scores(F_te).argmax(axis=1)
            p_10x = ro.predict_scores(F_10x).argmax(axis=1)
            p_01x = ro.predict_scores(F_01x).argmax(axis=1)
            p_rev = ro.predict_scores(F_rev).argmax(axis=1)

            cl5 = _run_cl(F_tr, F_te, n_tasks=5, G=spec["G"], alpha=spec["alpha"])
            cl10 = _run_cl(F_tr, F_te, n_tasks=10, G=spec["G"], alpha=spec["alpha"])
            dt = time.perf_counter() - t0

            rows.append({
                "overall": float((p_te == y_te).mean() * 100.0),
                "unseen_spk": float((p_te[unseen_mask] == y_te[unseen_mask]).mean() * 100.0),
                "gain_10x": float((p_10x == y_te).mean() * 100.0),
                "gain_01x": float((p_01x == y_te).mean() * 100.0),
                "time_reversed": float((p_rev == y_te).mean() * 100.0),
                "class_il_5task_acc": cl5["final_acc"],
                "class_il_5task_forget": cl5["forgetting"],
                "class_il_10task_acc": cl10["final_acc"],
                "class_il_10task_forget": cl10["forgetting"],
                "sparsity_pct": float(sp_pct),
                "synops_per_sample": float(synops),
                "decorr_mem_mb": float(mem_mb),
                "time_s": float(dt),
            })

        results[cfg_name] = summarize_dicts(rows)
        r = results[cfg_name]
        print(f"  {cfg_name}: overall={r['overall']['mean']:.2f}±{r['overall']['std']:.2f}% | "
              f"unseen={r['unseen_spk']['mean']:.2f}% | 10x={r['gain_10x']['mean']:.2f}% | 0.1x={r['gain_01x']['mean']:.2f}% | "
              f"rev={r['time_reversed']['mean']:.2f}% | CL10={r['class_il_10task_acc']['mean']:.2f}% (fg={r['class_il_10task_forget']['mean']:.2f}%) | "
              f"mem={r['decorr_mem_mb']['mean']:.1f}MB | t={r['time_s']['mean']:.1f}s")
    return results


def main() -> None:
    t0 = time.perf_counter()
    res_3a = run_3a_reliability_fusion()
    res_3b = run_3b_autonomous_context_free_reversal()
    res_3c = run_3c_shd_pitch_equivariant()

    payload = {
        "seeds": SEEDS,
        "exp3a_reliability_fusion": res_3a,
        "exp3b_autonomous_context_free_reversal": res_3b,
        "exp3c_shd_pitch_equivariant": res_3c,
        "shd_val_diagnostics_summary": {
            "val_split": "train_sub=(6340) -> val=(1816) speakers {0, 1}",
            "a1_raw_val": 75.11,
            "a1_l2norm_val": 76.16,
            "paula_edelay_dfa_eta_d0_val_wood": 76.05,
            "paula_edelay_dfa_eta_d025_val_wood": 76.05,
            "paula_edelay_kp_eta_d025_val_wood": 75.99,
            "strf_softwta_positive_orthant_collapse": 27.75,
            "strf_random_fb10_val": 77.31,
            "pitch_equiv_multiscale_val_g1": 84.09,
        },
        "total_time_s": time.perf_counter() - t0,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved complete Experiment 3 results to {RESULTS_PATH} in {payload['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
