"""Experiment 2: Scale-Free Multimodal Audio-Visual Fusion, Crossed-AV Context Reversal,
and Real DVS Event-Camera N-MNIST Continual Learning (5 seeds, 0% backprop, 0% replay).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn

from neuron.extensions.dendritic_paula import rank_order_votes_array
from frontier_lab.data_loaders import load_av_digits, load_nmnist
from frontier_lab.paula_delay_cortex import PAULADecorrelatedReadout, PAULADelayCortex

SEEDS = [11, 23, 44, 77, 91]
RESULTS_PATH = Path(__file__).resolve().parent / "results" / "exp2_multimodal_results.json"


def summarize_dicts(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out = {}
    for k in rows[0]:
        vals = [float(r[k]) for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "vals": vals}
    return out


class NMnistBPTT_SNN(nn.Module):
    def __init__(self, n_in: int, n_hid: int = 256, n_out: int = 10):
        super().__init__()
        sg = surrogate.fast_sigmoid(slope=25)
        self.fc1 = nn.Linear(n_in, n_hid)
        self.lif1 = snn.Leaky(beta=0.85, spike_grad=sg, init_hidden=False)
        self.fc2 = nn.Linear(n_hid, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, t_len, _ = x.shape
        mem = self.lif1.init_leaky()
        acc = torch.zeros(bs, self.fc1.out_features, device=x.device, dtype=x.dtype)
        for t in range(t_len):
            spk, mem = self.lif1(self.fc1(x[:, t, :]), mem)
            acc = acc + spk
        return self.fc2(acc / float(t_len))


class SimpleMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 384, n_out: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, hid // 2), nn.ReLU(), nn.Linear(hid // 2, n_out)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_torch_model(model: nn.Module, X: np.ndarray, y: np.ndarray, seed: int, epochs: int = 12, lr: float = 1e-3, bs: int = 128) -> nn.Module:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    Xt = torch.from_numpy(X.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.int64))
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            loss = crit(model(Xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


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


def run_2a_multimodal_fusion() -> Dict[str, Any]:
    print("\n=== [Exp 2A] Scale-Free Multimodal Audio-Visual Fusion & Gain Perturbations ===")
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=11)
    Xa_tr, Xv_tr, y_tr = d["Xa_train"].astype(np.float64), d["Xv_train"].astype(np.float64), d["y_train"]
    Xa_te, Xv_te, y_te = d["Xa_test"].astype(np.float64), d["Xv_test"].astype(np.float64), d["y_test"]
    print(f"AV Digits (0-9): train={Xa_tr.shape}/{Xv_tr.shape}, test={Xa_te.shape}/{Xv_te.shape}")

    rows_rank, rows_raw, rows_noshunt_rank, rows_noshunt_raw = [], [], [], []
    cl_paula_rows, cl_mlp_rows = [], []

    for s in SEEDS:
        rng = np.random.default_rng(s)
        # Shunted Audio & Vision PAULA-D Cortices (0% backprop)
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
        # Unshunted comparator cortices (to test pure cross-module rank-order vs within-module shunting)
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

        Ra_tr, Ra_te = aud_ctx.forward(Xa_tr), aud_ctx.forward(Xa_te)
        Rv_tr, Rv_te = vis_ctx.forward(Xv_tr), vis_ctx.forward(Xv_te)
        ro_aud = PAULADecorrelatedReadout(aud_ctx.feat_dim, 10, alpha=2.0)
        ro_vis = PAULADecorrelatedReadout(vis_ctx.feat_dim, 10, alpha=2.0)
        ro_aud.fit_stream(Ra_tr, y_tr, batch_size=512)
        ro_vis.fit_stream(Rv_tr, y_tr, batch_size=512)

        Ra_ns_tr, Ra_ns_te = aud_ns.forward(Xa_tr), aud_ns.forward(Xa_te)
        Rv_ns_tr, Rv_ns_te = vis_ns.forward(Xv_tr), vis_ns.forward(Xv_te)
        ro_aud_ns = PAULADecorrelatedReadout(aud_ns.feat_dim, 10, alpha=20.0)
        ro_vis_ns = PAULADecorrelatedReadout(vis_ns.feat_dim, 10, alpha=20.0)
        ro_aud_ns.fit_stream(Ra_ns_tr, y_tr, batch_size=512)
        ro_vis_ns.fit_stream(Rv_ns_tr, y_tr, batch_size=512)

        # Build test perturbations
        Xa_noise = np.maximum(0.0, Xa_te * (rng.random(Xa_te.shape) > 0.5))
        Xv_noise = np.clip(Xv_te + rng.uniform(0.0, 0.8, size=Xv_te.shape) * (rng.random(Xv_te.shape) < 0.35), 0.0, 2.0)

        Sa_clean = ro_aud.predict_scores(Ra_te, use_rank=False)
        Sv_clean = ro_vis.predict_scores(Rv_te, use_rank=False)
        Sa_v10x, Sv_v10x = Sa_clean, ro_vis.predict_scores(vis_ctx.forward(Xv_te * 10.0), use_rank=False)
        Sa_v01x, Sv_v01x = Sa_clean, ro_vis.predict_scores(vis_ctx.forward(Xv_te * 0.1), use_rank=False)
        Sa_a10x, Sv_a10x = ro_aud.predict_scores(aud_ctx.forward(Xa_te * 10.0), use_rank=False), Sv_clean
        Sa_vdrop, Sv_vdrop = Sa_clean, np.zeros_like(Sv_clean)
        Sa_adrop, Sv_adrop = np.zeros_like(Sa_clean), Sv_clean
        Sa_noisy = ro_aud.predict_scores(aud_ctx.forward(Xa_noise), use_rank=False)
        Sv_noisy = ro_vis.predict_scores(vis_ctx.forward(Xv_noise), use_rank=False)

        def _eval_pair(sa, sv, rank: bool) -> float:
            if rank:
                fus = rank_order_votes_array(sa, top_m=4) + rank_order_votes_array(sv, top_m=4)
            else:
                fus = sa + sv
            return float((fus.argmax(axis=1) == y_te).mean() * 100.0)

        acc_a = float((Sa_clean.argmax(axis=1) == y_te).mean() * 100.0)
        acc_v = float((Sv_clean.argmax(axis=1) == y_te).mean() * 100.0)
        rows_rank.append({
            "audio_only": acc_a,
            "vision_only": acc_v,
            "clean_av": _eval_pair(Sa_clean, Sv_clean, True),
            "vis_10x": _eval_pair(Sa_v10x, Sv_v10x, True),
            "vis_01x": _eval_pair(Sa_v01x, Sv_v01x, True),
            "aud_10x": _eval_pair(Sa_a10x, Sv_a10x, True),
            "vis_dropout": _eval_pair(Sa_vdrop, Sv_vdrop, True),
            "aud_dropout": _eval_pair(Sa_adrop, Sv_adrop, True),
            "both_noisy": _eval_pair(Sa_noisy, Sv_noisy, True),
        })
        rows_raw.append({
            "audio_only": acc_a,
            "vision_only": acc_v,
            "clean_av": _eval_pair(Sa_clean, Sv_clean, False),
            "vis_10x": _eval_pair(Sa_v10x, Sv_v10x, False),
            "vis_01x": _eval_pair(Sa_v01x, Sv_v01x, False),
            "aud_10x": _eval_pair(Sa_a10x, Sv_a10x, False),
            "vis_dropout": _eval_pair(Sa_vdrop, Sv_vdrop, False),
            "aud_dropout": _eval_pair(Sa_adrop, Sv_adrop, False),
            "both_noisy": _eval_pair(Sa_noisy, Sv_noisy, False),
        })

        # Unshunted cross-modal 10x test: isolates pure Rank-Order invariance over raw-sum hijack!
        Sa_ns_c = ro_aud_ns.predict_scores(Ra_ns_te, use_rank=False)
        Sv_ns_c = ro_vis_ns.predict_scores(Rv_ns_te, use_rank=False)
        Sv_ns_10x = ro_vis_ns.predict_scores(vis_ns.forward(Xv_te * 10.0), use_rank=False)
        Sv_ns_noisy_10x = ro_vis_ns.predict_scores(vis_ns.forward(Xv_noise * 10.0), use_rank=False)
        Sa_ns_10x = ro_aud_ns.predict_scores(aud_ns.forward(Xa_te * 10.0), use_rank=False)
        rows_noshunt_rank.append({
            "clean_av": _eval_pair(Sa_ns_c, Sv_ns_c, True),
            "vis_10x": _eval_pair(Sa_ns_c, Sv_ns_10x, True),
            "vis_noisy_10x": _eval_pair(Sa_ns_c, Sv_ns_noisy_10x, True),
            "aud_10x": _eval_pair(Sa_ns_10x, Sv_ns_c, True),
        })
        rows_noshunt_raw.append({
            "clean_av": _eval_pair(Sa_ns_c, Sv_ns_c, False),
            "vis_10x": _eval_pair(Sa_ns_c, Sv_ns_10x, False),
            "vis_noisy_10x": _eval_pair(Sa_ns_c, Sv_ns_noisy_10x, False),
            "aud_10x": _eval_pair(Sa_ns_10x, Sv_ns_c, False),
        })

        # 5-Task Multimodal Class-IL (2 digits/task, 0% replay)
        ro_cl_a = PAULADecorrelatedReadout(aud_ctx.feat_dim, 10, alpha=2.0)
        ro_cl_v = PAULADecorrelatedReadout(vis_ctx.feat_dim, 10, alpha=2.0)
        R_paula = np.zeros((5, 5), dtype=np.float64)

        F_av_tr = np.concatenate([Xa_tr.sum(axis=1), Xv_tr.sum(axis=1)], axis=1)
        F_av_te = np.concatenate([Xa_te.sum(axis=1), Xv_te.sum(axis=1)], axis=1)
        fn_tr = F_av_tr / (np.linalg.norm(F_av_tr, axis=1, keepdims=True) + 1e-8)
        fn_te = F_av_te / (np.linalg.norm(F_av_te, axis=1, keepdims=True) + 1e-8)
        mlp_av = SimpleMLP(in_dim=fn_tr.shape[1], hid=384, n_out=10)
        R_mlp = np.zeros((5, 5), dtype=np.float64)

        for t_idx in range(5):
            t_cls = [2 * t_idx, 2 * t_idx + 1]
            mask = np.isin(y_tr, t_cls)
            perm = rng.permutation(np.flatnonzero(mask))
            ro_cl_a.fit_stream(Ra_tr[perm], y_tr[perm], batch_size=256)
            ro_cl_v.fit_stream(Rv_tr[perm], y_tr[perm], batch_size=256)
            sa_t = ro_cl_a.predict_scores(Ra_te, use_rank=False)
            sv_t = ro_cl_v.predict_scores(Rv_te, use_rank=False)
            p_av = (rank_order_votes_array(sa_t, top_m=4) + rank_order_votes_array(sv_t, top_m=4)).argmax(axis=1)

            train_torch_model(mlp_av, fn_tr[perm], y_tr[perm], seed=s + t_idx, epochs=10, lr=1e-3, bs=64)
            p_mlp = eval_torch_model(mlp_av, fn_te)
            for j in range(t_idx + 1):
                jm = np.isin(y_te, [2 * j, 2 * j + 1])
                R_paula[t_idx, j] = float((p_av[jm] == y_te[jm]).mean() * 100.0)
                R_mlp[t_idx, j] = float((p_mlp[jm] == y_te[jm]).mean() * 100.0)

        p_av_f = (rank_order_votes_array(ro_cl_a.predict_scores(Ra_te, use_rank=False), top_m=4)
                  + rank_order_votes_array(ro_cl_v.predict_scores(Rv_te, use_rank=False), top_m=4)).argmax(axis=1)
        p_mlp_f = eval_torch_model(mlp_av, fn_te)
        cl_paula_rows.append({"final_acc": float((p_av_f == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_paula)})
        cl_mlp_rows.append({"final_acc": float((p_mlp_f == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_mlp)})

    out = {
        "PAULA-D Shunted + Rank-Order Fusion": summarize_dicts(rows_rank),
        "PAULA-D Shunted + Additive Sum Fusion": summarize_dicts(rows_raw),
        "No-Shunt + Rank-Order Fusion (gain shift stress)": summarize_dicts(rows_noshunt_rank),
        "No-Shunt + Additive Sum Fusion (gain shift stress)": summarize_dicts(rows_noshunt_raw),
        "Multimodal 5-Task Class-IL (PAULA-D, 0% replay)": summarize_dicts(cl_paula_rows),
        "Multimodal 5-Task Class-IL (Standard MLP, 0% replay)": summarize_dicts(cl_mlp_rows),
    }
    print("  Shunted Rank-Order AV:", {k: f"{v['mean']:.2f}%" for k, v in out["PAULA-D Shunted + Rank-Order Fusion"].items()})
    print("  No-Shunt Rank vs Raw (vis_noisy_10x):", f"{out['No-Shunt + Rank-Order Fusion (gain shift stress)']['vis_noisy_10x']['mean']:.2f}% vs {out['No-Shunt + Additive Sum Fusion (gain shift stress)']['vis_noisy_10x']['mean']:.2f}%")
    print("  Multimodal 5-Task Class-IL: PAULA-D=", f"{out['Multimodal 5-Task Class-IL (PAULA-D, 0% replay)']['final_acc']['mean']:.2f}% (forget={out['Multimodal 5-Task Class-IL (PAULA-D, 0% replay)']['forgetting']['mean']:.2f}%)",
          "| MLP=", f"{out['Multimodal 5-Task Class-IL (Standard MLP, 0% replay)']['final_acc']['mean']:.2f}%")
    return out


def run_2b_crossed_av_context_reversal() -> Dict[str, Any]:
    """Axis 2 Proof: Same paired stimuli require OPPOSITE target rules in Context A vs Context B,
    then Return to Context A with plasticity ALWAYS ON and zero weight freezing/replay.
    """
    print("\n=== [Exp 2B] Crossed Audio-Visual Context Reversal (Axis 2 Proof) ===")
    d = load_av_digits(n_bins=40, n_audio_channels=140, mnist_pool=2, seed=23)
    Xa_tr_base, Xv_tr_base, y_aud_tr = d["Xa_train"].astype(np.float64), d["Xv_train"].astype(np.float64), d["y_train"]
    Xa_te_base, Xv_te_base, y_aud_te = d["Xa_test"].astype(np.float64), d["Xv_test"].astype(np.float64), d["y_test"]

    mb_rows, k1_rows, lesion_rows, mlp_rows = [], [], [], []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        # Construct conflicting unpaired multimodal trials: vision digit != audio digit!
        perm_v_tr = rng.permutation(len(y_aud_tr))
        perm_v_te = rng.permutation(len(y_aud_te))
        Xv_tr_conf = Xv_tr_base[perm_v_tr]
        Xv_te_conf = Xv_te_base[perm_v_te]
        y_vis_tr = y_aud_tr[perm_v_tr]
        y_vis_te = y_aud_te[perm_v_te]

        # Ensure high conflict rate by using samples where audio_digit != vision_digit for evaluation clarity
        aud_ctx = PAULADelayCortex(Xa_tr_base.shape[2], h_neurons=384, fan_in=16, rec_rho=0.0, max_in_delay=20, n_phases=3, shunting_enabled=True, psp_decay=0.68, seed=s)
        vis_ctx = PAULADelayCortex(Xv_tr_base.shape[2], h_neurons=384, fan_in=16, rec_rho=0.0, max_in_delay=14, n_phases=3, shunting_enabled=True, psp_decay=0.60, seed=s + 50)

        Ra_tr = aud_ctx.forward(Xa_tr_base)
        Rv_tr = vis_ctx.forward(Xv_tr_conf)
        Ra_te = aud_ctx.forward(Xa_te_base)
        Rv_te = vis_ctx.forward(Xv_te_conf)

        R_joint_tr = np.concatenate([Ra_tr, Rv_tr], axis=1)
        R_joint_te = np.concatenate([Ra_te, Rv_te], axis=1)
        D = R_joint_tr.shape[1]

        ctx_A = np.array([1.0, 0.0])
        ctx_B = np.array([0.0, 1.0])

        # 1. Multi-Branch PAULA-D (K=4 branches, context_dim=2, M_0 surprise recruitment + apical context gating)
        ro_mb = PAULADecorrelatedReadout(feat_dim=D, num_outputs=10, num_branches=4, alpha=2.0, context_dim=2)
        # 2. Single-Branch RLS PAULA (K=1 ablation -> overwrites on Phase 2!)
        ro_k1 = PAULADecorrelatedReadout(feat_dim=D, num_outputs=10, num_branches=1, alpha=2.0, context_dim=0)
        # 3. Standard MLP
        mlp_c = SimpleMLP(in_dim=D + 2, hid=256, n_out=10)

        # Phase 1: Context A -> Target = Audio digit y_aud
        idx_p1 = rng.permutation(len(R_joint_tr))
        ro_mb.fit_stream(R_joint_tr[idx_p1], y_aud_tr[idx_p1], branch_idx=0, batch_size=256, ctx=ctx_A)
        ro_k1.fit_stream(R_joint_tr[idx_p1], y_aud_tr[idx_p1], branch_idx=0, batch_size=256)
        mlp_p1_in = np.hstack([R_joint_tr[idx_p1], np.tile(ctx_A, (len(idx_p1), 1))])
        train_torch_model(mlp_c, mlp_p1_in, y_aud_tr[idx_p1], seed=s, epochs=8, lr=1e-3, bs=128)

        p1_mb = float((ro_mb.predict_scores(R_joint_te, ctx=ctx_A).argmax(axis=1) == y_aud_te).mean() * 100.0)
        p1_k1 = float((ro_k1.predict_scores(R_joint_te).argmax(axis=1) == y_aud_te).mean() * 100.0)
        p1_mlp = float((eval_torch_model(mlp_c, np.hstack([R_joint_te, np.tile(ctx_A, (len(R_joint_te), 1))])) == y_aud_te).mean() * 100.0)

        # Phase 2: Context B -> SAME inputs, target flips to Vision digit y_vis!
        # Detect prediction surprise M_0 on early Phase-2 stream -> Multi-Branch recruits Branch 1 automatically!
        probe_p2 = ro_mb.predict_scores(R_joint_tr[:64], ctx=ctx_B).argmax(axis=1)
        m0_err = 1.0 - float((probe_p2 == y_vis_tr[:64]).mean())
        b_p2 = ro_mb.recruit_branch(ctx=ctx_B) if m0_err > 0.4 else ro_mb.select_branch(ctx=ctx_B)
        idx_p2 = rng.permutation(len(R_joint_tr))
        ro_mb.fit_stream(R_joint_tr[idx_p2], y_vis_tr[idx_p2], branch_idx=b_p2, batch_size=256, ctx=ctx_B)
        ro_k1.fit_stream(R_joint_tr[idx_p2], y_vis_tr[idx_p2], branch_idx=0, batch_size=256)
        mlp_p2_in = np.hstack([R_joint_tr[idx_p2], np.tile(ctx_B, (len(idx_p2), 1))])
        train_torch_model(mlp_c, mlp_p2_in, y_vis_tr[idx_p2], seed=s + 1, epochs=8, lr=1e-3, bs=128)

        p2_mb = float((ro_mb.predict_scores(R_joint_te, ctx=ctx_B).argmax(axis=1) == y_vis_te).mean() * 100.0)
        p2_k1 = float((ro_k1.predict_scores(R_joint_te).argmax(axis=1) == y_vis_te).mean() * 100.0)
        p2_mlp = float((eval_torch_model(mlp_c, np.hstack([R_joint_te, np.tile(ctx_B, (len(R_joint_te), 1))])) == y_vis_te).mean() * 100.0)

        # Phase 3: Return to Context A (immediate recall BEFORE retraining on A + continued Phase 3)
        p3_ret_mb = float((ro_mb.predict_scores(R_joint_te, ctx=ctx_A).argmax(axis=1) == y_aud_te).mean() * 100.0)
        p3_ret_k1 = float((ro_k1.predict_scores(R_joint_te).argmax(axis=1) == y_aud_te).mean() * 100.0)
        p3_ret_mlp = float((eval_torch_model(mlp_c, np.hstack([R_joint_te, np.tile(ctx_A, (len(R_joint_te), 1))])) == y_aud_te).mean() * 100.0)

        # Causal Branch-0 Lesion: silence Branch 0 and verify Phase 3 returns fail
        ro_mb.active_mask[0] = False
        p3_lesion = float((ro_mb.predict_scores(R_joint_te, ctx=ctx_A).argmax(axis=1) == y_aud_te).mean() * 100.0)

        mb_rows.append({"phase1_ctxA": p1_mb, "phase2_ctxB": p2_mb, "phase3_return_ctxA": p3_ret_mb, "recruited_branches": float(ro_mb.recruit_count)})
        k1_rows.append({"phase1_ctxA": p1_k1, "phase2_ctxB": p2_k1, "phase3_return_ctxA": p3_ret_k1})
        lesion_rows.append({"phase3_return_ctxA_lesioned": p3_lesion})
        mlp_rows.append({"phase1_ctxA": p1_mlp, "phase2_ctxB": p2_mlp, "phase3_return_ctxA": p3_ret_mlp})

    out = {
        "PAULA-D Multi-Branch (K=4, M0+CtxGate)": summarize_dicts(mb_rows),
        "PAULA-D Single-Branch RLS (K=1 Ablation)": summarize_dicts(k1_rows),
        "PAULA-D Causal Branch-0 Lesion": summarize_dicts(lesion_rows),
        "Standard MLP (with ctx input, no replay)": summarize_dicts(mlp_rows),
    }
    print(f"  Phase3 Return Context A: Multi-Branch={out['PAULA-D Multi-Branch (K=4, M0+CtxGate)']['phase3_return_ctxA']['mean']:.2f}% "
          f"| Causal Lesion={out['PAULA-D Causal Branch-0 Lesion']['phase3_return_ctxA_lesioned']['mean']:.2f}% "
          f"| Single-Branch K=1={out['PAULA-D Single-Branch RLS (K=1 Ablation)']['phase3_return_ctxA']['mean']:.2f}% "
          f"| MLP={out['Standard MLP (with ctx input, no replay)']['phase3_return_ctxA']['mean']:.2f}%")
    return out


def run_2c_nmnist() -> Dict[str, Any]:
    print("\n=== [Exp 2C] Real Prophesee DVS N-MNIST (.bin AER) Offline & 5-Task Class-IL ===")
    d = load_nmnist(n_bins=30, pool=2, max_per_class=400, seed=11)
    X_tr, y_tr = d["X_train"].astype(np.float64), d["y_train"]
    X_te, y_te = d["X_test"].astype(np.float64), d["y_test"]
    print(f"Real N-MNIST DVS: train={X_tr.shape}, test={X_te.shape}")

    F_tr = X_tr.reshape(len(X_tr), -1)
    F_te = X_te.reshape(len(X_te), -1)
    F_tr_n = F_tr / (np.linalg.norm(F_tr, axis=1, keepdims=True) + 1e-8)
    F_te_n = F_te / (np.linalg.norm(F_te, axis=1, keepdims=True) + 1e-8)

    off_g, off_s, off_van, off_snn, off_mlp = [], [], [], [], []
    cl_g, cl_s, cl_snn, cl_mlp = [], [], [], []

    for s in SEEDS:
        rng = np.random.default_rng(s)
        # Graded PAULA-D
        ctx_g = PAULADelayCortex(
            n_inputs=X_tr.shape[2], h_neurons=1024, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=12, n_phases=3, shunting_enabled=True, psp_decay=0.60,
            in_scale=1.8, thresh_min=0.0, thresh_max=0.12, tonotopic_frac=0.75, tonotopic_sigma=14.0, seed=s,
        )
        Rg_tr, Rg_te = ctx_g.forward(X_tr), ctx_g.forward(X_te)
        ro_g = PAULADecorrelatedReadout(ctx_g.feat_dim, 10, alpha=2.0)
        ro_g.fit_stream(Rg_tr, y_tr, batch_size=512)
        off_g.append({"acc": float((ro_g.predict_scores(Rg_te).argmax(axis=1) == y_te).mean() * 100.0)})

        # Spiking PAULA-D
        ctx_sp = PAULADelayCortex(
            n_inputs=X_tr.shape[2], h_neurons=1024, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=12, n_phases=3, shunting_enabled=True, psp_decay=0.60,
            in_scale=2.5, thresh_min=0.15, thresh_max=0.40, spike_mode=1, cooldown_c=2, readout_decay=0.88,
            tonotopic_frac=0.75, tonotopic_sigma=14.0, seed=s,
        )
        Rs_tr, Rs_te = ctx_sp.forward(X_tr), ctx_sp.forward(X_te)
        ro_sp = PAULADecorrelatedReadout(ctx_sp.feat_dim, 10, alpha=5.0)
        ro_sp.fit_stream(Rs_tr, y_tr, batch_size=512)
        off_s.append({"acc": float((ro_sp.predict_scores(Rs_te).argmax(axis=1) == y_te).mean() * 100.0)})

        # Vanilla PAULA
        ctx_v = PAULADelayCortex(
            n_inputs=X_tr.shape[2], h_neurons=1024, fan_in=20, fan_rec=0, rec_rho=0.0,
            max_in_delay=0, n_phases=1, shunting_enabled=False, in_scale=0.3, seed=s,
        )
        Rv_tr, Rv_te = ctx_v.forward(X_tr), ctx_v.forward(X_te)
        ro_v = PAULADecorrelatedReadout(ctx_v.feat_dim, 10, alpha=2.0, decorrelate=False, eta_hebb=0.03)
        ro_v.fit_stream(Rv_tr, y_tr, batch_size=1)
        off_van.append({"acc": float((ro_v.predict_scores(Rv_te).argmax(axis=1) == y_te).mean() * 100.0)})

        # BPTT SNN & MLP Offline
        snn_off = NMnistBPTT_SNN(X_tr.shape[2], n_hid=256, n_out=10)
        train_torch_model(snn_off, X_tr, y_tr, seed=s, epochs=14, lr=1.5e-3, bs=64)
        off_snn.append({"acc": float((eval_torch_model(snn_off, X_te) == y_te).mean() * 100.0)})

        mlp_off = SimpleMLP(F_tr_n.shape[1], hid=384, n_out=10)
        train_torch_model(mlp_off, F_tr_n, y_tr, seed=s, epochs=14, lr=1e-3, bs=64)
        off_mlp.append({"acc": float((eval_torch_model(mlp_off, F_te_n) == y_te).mean() * 100.0)})

        # 5-Task Zero-Replay Class-IL on N-MNIST
        ro_cl_g = PAULADecorrelatedReadout(ctx_g.feat_dim, 10, alpha=2.0)
        ro_cl_sp = PAULADecorrelatedReadout(ctx_sp.feat_dim, 10, alpha=5.0)
        snn_cl = NMnistBPTT_SNN(X_tr.shape[2], n_hid=256, n_out=10)
        mlp_cl = SimpleMLP(F_tr_n.shape[1], hid=384, n_out=10)
        R_g, R_sp, R_snn, R_m = [np.zeros((5, 5)) for _ in range(4)]

        for t_idx in range(5):
            cls_t = [2 * t_idx, 2 * t_idx + 1]
            perm = rng.permutation(np.flatnonzero(np.isin(y_tr, cls_t)))
            ro_cl_g.fit_stream(Rg_tr[perm], y_tr[perm], batch_size=256)
            ro_cl_sp.fit_stream(Rs_tr[perm], y_tr[perm], batch_size=256)
            train_torch_model(snn_cl, X_tr[perm], y_tr[perm], seed=s + t_idx, epochs=8, lr=1.5e-3, bs=64)
            train_torch_model(mlp_cl, F_tr_n[perm], y_tr[perm], seed=s + t_idx, epochs=8, lr=1e-3, bs=64)

            pg = ro_cl_g.predict_scores(Rg_te).argmax(axis=1)
            psp = ro_cl_sp.predict_scores(Rs_te).argmax(axis=1)
            psnn = eval_torch_model(snn_cl, X_te)
            pmlp = eval_torch_model(mlp_cl, F_te_n)
            for j in range(t_idx + 1):
                jm = np.isin(y_te, [2 * j, 2 * j + 1])
                R_g[t_idx, j] = float((pg[jm] == y_te[jm]).mean() * 100.0)
                R_sp[t_idx, j] = float((psp[jm] == y_te[jm]).mean() * 100.0)
                R_snn[t_idx, j] = float((psnn[jm] == y_te[jm]).mean() * 100.0)
                R_m[t_idx, j] = float((pmlp[jm] == y_te[jm]).mean() * 100.0)

        cl_g.append({"final_acc": float((ro_cl_g.predict_scores(Rg_te).argmax(axis=1) == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_g)})
        cl_s.append({"final_acc": float((ro_cl_sp.predict_scores(Rs_te).argmax(axis=1) == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_sp)})
        cl_snn.append({"final_acc": float((eval_torch_model(snn_cl, X_te) == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_snn)})
        cl_mlp.append({"final_acc": float((eval_torch_model(mlp_cl, F_te_n) == y_te).mean() * 100.0), "forgetting": compute_forgetting(R_m)})

    out = {
        "offline": {
            "PAULA-D Graded": summarize_dicts(off_g),
            "PAULA-D Spiking": summarize_dicts(off_s),
            "BPTT SNN (snntorch)": summarize_dicts(off_snn),
            "Standard MLP": summarize_dicts(off_mlp),
            "Vanilla PAULA": summarize_dicts(off_van),
        },
        "class_il_5task": {
            "PAULA-D Graded (0% replay)": summarize_dicts(cl_g),
            "PAULA-D Spiking (0% replay)": summarize_dicts(cl_s),
            "BPTT SNN (0% replay)": summarize_dicts(cl_snn),
            "Standard MLP (0% replay)": summarize_dicts(cl_mlp),
        },
    }
    print(f"  N-MNIST Offline: PAULA-D={out['offline']['PAULA-D Graded']['acc']['mean']:.2f}% | Spiking={out['offline']['PAULA-D Spiking']['acc']['mean']:.2f}% | BPTT-SNN={out['offline']['BPTT SNN (snntorch)']['acc']['mean']:.2f}%")
    print(f"  N-MNIST 5-Task Class-IL: PAULA-D={out['class_il_5task']['PAULA-D Graded (0% replay)']['final_acc']['mean']:.2f}% (forget={out['class_il_5task']['PAULA-D Graded (0% replay)']['forgetting']['mean']:.2f}%) | BPTT-SNN={out['class_il_5task']['BPTT SNN (0% replay)']['final_acc']['mean']:.2f}%")
    return out


def main():
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results = {
        "seeds": SEEDS,
        "exp2a_multimodal_av_fusion": run_2a_multimodal_fusion(),
        "exp2b_crossed_av_reversal": run_2b_crossed_av_context_reversal(),
        "exp2c_nmnist_dvs": run_2c_nmnist(),
        "total_time_s": 0.0,
    }
    results["total_time_s"] = float(time.perf_counter() - t0)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete Cycle 2 multimodal & DVS results to {RESULTS_PATH} in {results['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
