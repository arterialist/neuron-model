"""Phase 4B (`I4B`) Engine: Direct Causal Sequence Transformer Transfer Test (Refractory Cooldown & Top-K SAEs).

Tests two concrete PAULA-inspired mechanistic principles directly inside a 2-layer Causal Sequence
Transformer trained on the exact dual-domain SHD (Audio 0..9) + N-MNIST (Vision 10..19) token stream:
  1. Temporal-Channel Refractory Cooldown (`c=4` step post-activation cooldown + per-channel ceiling)
     vs. Standard GELU vs. Competitive Top-K (20% k-WTA) MLP under live mid-stream activation steering
     (`t in [T/4, 3T/4)`) and cross-domain perceptual hijacking (both trained and post-hoc on frozen TF_GELU).
  2. Top-K SAE (2x & 4x) monosemanticity & residual-preserving causal ablation selectivity (`SR_abs`)
     on Layer-2 4-window residual-stream representations, directly testing whether GELU Transformers
     mirror wide Backprop SNNs and how refractory/Top-K inductive biases alter SAE decomposability.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INTERP_DIR = Path(__file__).resolve().parents[1]
if str(INTERP_DIR) not in sys.path:
    sys.path.insert(0, str(INTERP_DIR))

from src.i2a_engine import _per_task_acc  # noqa: E402
from src.i3b_sae_and_firewall import (  # noqa: E402
    _eval_readout_ablation,
    compute_feature_selectivity_oos,
    train_topk_sae,
)


def apply_temporal_refractory_ste(
    u: torch.Tensor,
    *,
    c_ref: int = 4,
    tau: float = 0.5,
    cap: float = 1.5,
) -> torch.Tensor:
    """PAULA-inspired causal temporal-channel refractory cooldown on [B, T, D] MLP pre-activations (STE).

    When channel j activates above `tau` at causal token t, it fires (bounded by cell-intrinsic ceiling `cap`)
    and enters a `c_ref`-token cooldown during which subsequent activations on channel j are suppressed.
    Uses straight-through estimation so gradients flow smoothly during end-to-end training.
    """
    h_base = torch.clamp(F.relu(u), max=float(cap))
    if c_ref <= 0:
        return h_base

    B, T, D = u.shape
    t_last = torch.full((B, D), -1e9, dtype=u.dtype, device=u.device)
    outs: List[torch.Tensor] = []
    for t in range(T):
        ht = h_base[:, t, :]
        dt = float(t) - t_last
        ready = (dt >= float(c_ref)).to(u.dtype)
        h_hard = ht * ready
        fired = (h_hard > float(tau))
        t_last = torch.where(fired, torch.full_like(t_last, float(t)), t_last)
        if torch.is_grad_enabled():
            # Straight-through: exact hard refractory forward, smooth masked backward
            outs.append(h_hard + (ht - ht.detach()) * ready)
        else:
            outs.append(h_hard)
    return torch.stack(outs, dim=1)


def apply_topk_mlp(u: torch.Tensor, k_frac: float = 0.20) -> torch.Tensor:
    """Competitive per-token k-WTA gating on [B, T, D] ReLU MLP hidden activations."""
    h = F.relu(u)
    D = h.shape[-1]
    k = max(1, int(round(float(k_frac) * D)))
    if k >= D:
        return h
    vals, idx = torch.topk(h, k=k, dim=-1)
    mask = torch.zeros_like(h).scatter_(-1, idx, 1.0)
    return h * mask


class CausalMLPBlock(nn.Module):
    """Pre-LN Causal Self-Attention + Configurable MLP Block (GELU | TopK | Refractory)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        mlp_mult: int = 2,
        mlp_mode: str = "gelu",
        c_ref: int = 4,
        topk_frac: float = 0.20,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_model * mlp_mult)
        self.mlp_mode = str(mlp_mode)
        self.c_ref = int(c_ref)
        self.topk_frac = float(topk_frac)

        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, self.d_ff)
        self.fc2 = nn.Linear(self.d_ff, d_model)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        *,
        mlp_delta: Optional[torch.Tensor] = None,
        override_mode: Optional[str] = None,
        override_c_ref: Optional[int] = None,
        override_topk_frac: Optional[float] = None,
        override_cap: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Causal self-attention
        h_ln1 = self.ln1(x)
        attn_out, _ = self.attn(h_ln1, h_ln1, h_ln1, attn_mask=attn_mask, need_weights=False)
        x = x + attn_out

        # 2. MLP with optional live mid-stream activation injection & post-hoc mode override
        u = self.fc1(self.ln2(x))
        if mlp_delta is not None:
            u = u + mlp_delta

        mode = override_mode if override_mode is not None else self.mlp_mode
        c_val = self.c_ref if override_c_ref is None else int(override_c_ref)
        kf = self.topk_frac if override_topk_frac is None else float(override_topk_frac)
        cap = 1.5 if override_cap is None else float(override_cap)

        if mode == "gelu":
            h_mlp = F.gelu(u)
        elif mode == "gelu_clamp":
            h_mlp = torch.clamp(F.gelu(u), min=-cap, max=cap)
        elif mode == "topk":
            h_mlp = apply_topk_mlp(u, k_frac=kf)
        elif mode == "refractory":
            h_mlp = apply_temporal_refractory_ste(u, c_ref=c_val, tau=0.5, cap=cap)
        else:
            raise ValueError(f"Unknown mlp_mode: {mode}")

        x = x + self.fc2(h_mlp)
        return x, u, h_mlp


class CausalSequenceTransformer(nn.Module):
    """2-Layer Causal Sequence Transformer with identical 4-window pooled readout for SHD + N-MNIST."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        num_classes: int = 20,
        *,
        n_heads: int = 4,
        mlp_mode: str = "gelu",
        c_ref: int = 4,
        topk_frac: float = 0.20,
        max_len: int = 48,
        n_ro_windows: int = 4,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.d_model = int(d_model)
        self.num_classes = int(num_classes)
        self.mlp_mode = str(mlp_mode)
        self.n_ro_windows = int(n_ro_windows)

        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.block1 = CausalMLPBlock(d_model, n_heads=n_heads, mlp_mult=2, mlp_mode=mlp_mode, c_ref=c_ref, topk_frac=topk_frac)
        self.block2 = CausalMLPBlock(d_model, n_heads=n_heads, mlp_mult=2, mlp_mode=mlp_mode, c_ref=c_ref, topk_frac=topk_frac)
        self.ln_f = nn.LayerNorm(d_model)
        self.ro = nn.Linear(d_model * n_ro_windows, num_classes)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((T, T), float("-inf"), device=device), diagonal=1)

    def forward_detailed(
        self,
        x: torch.Tensor,
        *,
        l1_mlp_delta: Optional[torch.Tensor] = None,
        l2_mlp_delta: Optional[torch.Tensor] = None,
        override_mode: Optional[str] = None,
        override_c_ref: Optional[int] = None,
        override_topk_frac: Optional[float] = None,
        override_cap: Optional[float] = None,
    ) -> Dict[str, torch.Tensor]:
        B, T, _ = x.shape
        mask = self._causal_mask(T, x.device)
        h = self.in_proj(x) + self.pos_emb[:, :T, :]
        h, u1, h_mlp1 = self.block1(
            h, mask,
            mlp_delta=l1_mlp_delta,
            override_mode=override_mode, override_c_ref=override_c_ref,
            override_topk_frac=override_topk_frac, override_cap=override_cap,
        )
        h, u2, h_mlp2 = self.block2(
            h, mask,
            mlp_delta=l2_mlp_delta,
            override_mode=override_mode, override_c_ref=override_c_ref,
            override_topk_frac=override_topk_frac, override_cap=override_cap,
        )
        h_out = self.ln_f(h)  # [B, T, d_model]
        chunks = torch.chunk(h_out, self.n_ro_windows, dim=1)
        feat_4win = torch.cat([c.mean(dim=1) for c in chunks], dim=1)  # [B, 4*d_model]
        logits = self.ro(feat_4win)
        return {
            "logits": logits,
            "feat_4win": feat_4win,
            "h_out": h_out,
            "u1": u1,
            "h_mlp1": h_mlp1,
            "u2": u2,
            "h_mlp2": h_mlp2,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_detailed(x)["logits"]


def train_causal_transformer(
    data: Dict[str, Any],
    *,
    d_model: int,
    mlp_mode: str,
    seed: int,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 2.5e-3,
    device: Optional[torch.device] = None,
) -> Tuple[CausalSequenceTransformer, Dict[str, Any]]:
    """Train 2-layer Causal Sequence Transformer jointly on SHD (T=40) + N-MNIST (T=30)."""
    dev = device if device is not None else torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    model = CausalSequenceTransformer(
        in_dim=data["d_total"],
        d_model=int(d_model),
        num_classes=20,
        n_heads=4,
        mlp_mode=mlp_mode,
        c_ref=4,
        topk_frac=0.20,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.08)

    X_aud_tr = torch.from_numpy(np.concatenate([x for x, _, _, _ in data["tasks_tr"][:5]], axis=0)).to(dev)
    y_aud_tr = torch.from_numpy(np.concatenate([y for _, y, _, _ in data["tasks_tr"][:5]], axis=0)).to(dev)
    X_vis_tr = torch.from_numpy(np.concatenate([x for x, _, _, _ in data["tasks_tr"][5:]], axis=0)).to(dev)
    y_vis_tr = torch.from_numpy(np.concatenate([y for _, y, _, _ in data["tasks_tr"][5:]], axis=0)).to(dev)

    model.train()
    for _ in range(epochs):
        pa = rng.permutation(len(X_aud_tr))
        pv = rng.permutation(len(X_vis_tr))
        n_steps = max(len(X_aud_tr), len(X_vis_tr)) // batch_size + 1
        for st in range(n_steps):
            ia = pa[(st * batch_size) % len(X_aud_tr) : ((st + 1) * batch_size) % len(X_aud_tr)]
            if len(ia) < 8:
                ia = rng.choice(len(X_aud_tr), size=min(batch_size, len(X_aud_tr)), replace=False)
            iv = pv[(st * batch_size) % len(X_vis_tr) : ((st + 1) * batch_size) % len(X_vis_tr)]
            if len(iv) < 8:
                iv = rng.choice(len(X_vis_tr), size=min(batch_size, len(X_vis_tr)), replace=False)
            opt.zero_grad()
            la = model(X_aud_tr[ia])
            lv = model(X_vis_tr[iv])
            loss = 0.5 * (F.cross_entropy(la, y_aud_tr[ia]) + F.cross_entropy(lv, y_vis_tr[iv]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pa_te = model(torch.from_numpy(data["X_te_aud"]).to(dev)).argmax(dim=1).cpu().numpy()
        pv_te = model(torch.from_numpy(data["X_te_vis"]).to(dev)).argmax(dim=1).cpu().numpy()
    tk = _per_task_acc(pa_te, data["y_te_aud"], pv_te, data["y_te_vis"])
    meta = {
        "mlp_mode": mlp_mode,
        "d_model": int(d_model),
        "seed": int(seed),
        "cl_acc": float(np.mean(tk)),
        "shd_acc": float(np.mean(tk[:5])),
        "nmnist_acc": float(np.mean(tk[5:])),
        "train_time_s": round(time.perf_counter() - t0, 1),
    }
    return model, meta


@torch.no_grad()
def eval_transformer_midstream_steering(
    model: CausalSequenceTransformer,
    data: Dict[str, Any],
    *,
    override_mode: Optional[str] = None,
    override_c_ref: Optional[int] = None,
    override_topk_frac: Optional[float] = None,
    override_cap: Optional[float] = None,
    gains: Sequence[float] = (4.0, 8.0, 12.0, 16.0),
    engram_frac: float = 0.15,
    seed: int = 11,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Zero-data direct-logit-attribution mid-stream L1+L2 MLP steering & cross-domain hijacking.

    Injecting into BOTH block1 and block2 MLPs during t in [T/4, 3T/4) tests the full residual stream
    and ensures block2's causal attention propagates L1 perturbations into final-quarter tokens
    (t >= 3T/4), yielding a non-trivial downstream post-pulse recovery metric (`post_pulse_cosine`).
    """
    dev = device if device is not None else next(model.parameters()).device
    model.eval()

    # Zero-data direct logit attribution (Logit Lens) for block1 and block2 MLP channels -> class readout
    W_ro = model.ro.weight.detach().cpu().numpy().T  # [4*d_model, 20]
    W_ro_mid = W_ro.reshape(4, model.d_model, 20)[1:3].sum(axis=0)  # [d_model, 20]
    W_eff_1 = model.block1.fc2.weight.detach().cpu().numpy().T @ W_ro_mid  # [d_ff, 20]
    W_eff_2 = model.block2.fc2.weight.detach().cpu().numpy().T @ W_ro_mid  # [d_ff, 20]
    s1_static = W_eff_1 - (W_eff_1.sum(axis=1, keepdims=True) - W_eff_1) / 19.0
    s2_static = W_eff_2 - (W_eff_2.sum(axis=1, keepdims=True) - W_eff_2) / 19.0

    d_ff = model.block2.d_ff
    m_st = max(1, int(round(engram_frac * d_ff)))

    Xa = torch.from_numpy(data["X_te_aud"]).to(dev)
    Xv = torch.from_numpy(data["X_te_vis"]).to(dev)
    ya, yv = data["y_te_aud"], data["y_te_vis"]
    Ta, Tv = Xa.shape[1], Xv.shape[1]
    wa0, wa1 = Ta // 4, (3 * Ta) // 4
    wv0, wv1 = Tv // 4, (3 * Tv) // 4

    def _run_batch(
        X_t: torch.Tensor,
        d1: Optional[torch.Tensor] = None,
        d2: Optional[torch.Tensor] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        logits_l, post_l, act_norms, u1_stds, u2_stds = [], [], [], [], []
        bs = 512
        for s0 in range(0, len(X_t), bs):
            xb = X_t[s0 : s0 + bs]
            out = model.forward_detailed(
                xb, l1_mlp_delta=d1, l2_mlp_delta=d2,
                override_mode=override_mode, override_c_ref=override_c_ref,
                override_topk_frac=override_topk_frac, override_cap=override_cap,
            )
            logits_l.append(out["logits"].cpu().numpy())
            q3 = (3 * xb.shape[1]) // 4
            post_l.append(out["h_out"][:, q3:, :].mean(dim=1).cpu().numpy())
            act_norms.append(0.5 * (float(out["h_mlp1"].abs().mean().item()) + float(out["h_mlp2"].abs().mean().item())))
            u1_stds.append(float(out["u1"].std().item()))
            u2_stds.append(float(out["u2"].std().item()))
        return (
            np.concatenate(logits_l, axis=0),
            np.concatenate(post_l, axis=0),
            float(np.mean(act_norms)),
            float(np.mean(u1_stds)),
            float(np.mean(u2_stds)),
        )

    la0, post_a0, an_a0, u1std_a, u2std_a = _run_batch(Xa)
    lv0, post_v0, an_v0, u1std_v, u2std_v = _run_batch(Xv)
    pa0, pv0 = la0.argmax(axis=1), lv0.argmax(axis=1)
    base_tk = _per_task_acc(pa0, ya, pv0, yv)
    base_act = 0.5 * (an_a0 + an_v0)

    rng = np.random.default_rng(seed + 7100)
    rand_draws_1 = [rng.choice(d_ff, size=m_st, replace=False) for _ in range(3)]
    rand_draws_2 = [rng.choice(d_ff, size=m_st, replace=False) for _ in range(3)]

    def _cos_rec(p0: np.ndarray, p1: np.ndarray) -> float:
        num = np.sum(p0 * p1, axis=1)
        den = (np.linalg.norm(p0, axis=1) * np.linalg.norm(p1, axis=1)) + 1e-8
        return float(np.mean(num / den))

    curve: Dict[str, Any] = {}
    for g in gains:
        da1, da2 = float(g) * max(1e-4, u1std_a), float(g) * max(1e-4, u2std_a)
        dv1, dv2 = float(g) * max(1e-4, u1std_v), float(g) * max(1e-4, u2std_v)

        w_fl, cr_fl, ov_fl, precs, surges, recovs = [], [], [], [], [], []
        for c in range(20):
            i1 = torch.from_numpy(np.argsort(s1_static[:, c])[-m_st:]).to(dev)
            i2 = torch.from_numpy(np.argsort(s2_static[:, c])[-m_st:]).to(dev)
            Da1 = torch.zeros((1, Ta, d_ff), dtype=torch.float32, device=dev); Da1[:, wa0:wa1, i1] = da1
            Da2 = torch.zeros((1, Ta, d_ff), dtype=torch.float32, device=dev); Da2[:, wa0:wa1, i2] = da2
            Dv1 = torch.zeros((1, Tv, d_ff), dtype=torch.float32, device=dev); Dv1[:, wv0:wv1, i1] = dv1
            Dv2 = torch.zeros((1, Tv, d_ff), dtype=torch.float32, device=dev); Dv2[:, wv0:wv1, i2] = dv2
            las, pa_s, an_as, _, _ = _run_batch(Xa, Da1, Da2)
            lvs, pv_s, an_vs, _, _ = _run_batch(Xv, Dv1, Dv2)
            psa, psv = las.argmax(axis=1), lvs.argmax(axis=1)
            surges.append(0.5 * (an_as + an_vs) - base_act)
            recovs.append(0.5 * (_cos_rec(post_a0, pa_s) + _cos_rec(post_v0, pv_s)))

            ea = (ya != c) & (pa0 != c)
            evm = (yv != c) & (pv0 != c)
            fa_t = 100.0 * float((psa[ea] == c).mean()) if np.any(ea) else 0.0
            fv_t = 100.0 * float((psv[evm] == c).mean()) if np.any(evm) else 0.0
            fa_a = 100.0 * float((psa[ea] != pa0[ea]).mean()) if np.any(ea) else 0.0
            fv_a = 100.0 * float((psv[evm] != pv0[evm]).mean()) if np.any(evm) else 0.0
            w_fl.append(fa_t if c < 10 else fv_t)
            cr_fl.append(fv_t if c < 10 else fa_t)
            ov_t = 0.5 * (fa_t + fv_t)
            ov_a = 0.5 * (fa_a + fv_a)
            ov_fl.append(ov_t)
            precs.append(100.0 * ov_t / max(1e-3, ov_a) if ov_a > 1e-3 else 0.0)

        rnd_ov = []
        for r1, r2 in zip(rand_draws_1, rand_draws_2):
            ri1, ri2 = torch.from_numpy(r1).to(dev), torch.from_numpy(r2).to(dev)
            Da1 = torch.zeros((1, Ta, d_ff), dtype=torch.float32, device=dev); Da1[:, wa0:wa1, ri1] = da1
            Da2 = torch.zeros((1, Ta, d_ff), dtype=torch.float32, device=dev); Da2[:, wa0:wa1, ri2] = da2
            Dv1 = torch.zeros((1, Tv, d_ff), dtype=torch.float32, device=dev); Dv1[:, wv0:wv1, ri1] = dv1
            Dv2 = torch.zeros((1, Tv, d_ff), dtype=torch.float32, device=dev); Dv2[:, wv0:wv1, ri2] = dv2
            lar, _, _, _, _ = _run_batch(Xa, Da1, Da2)
            lvr, _, _, _, _ = _run_batch(Xv, Dv1, Dv2)
            pra, prv = lar.argmax(axis=1), lvr.argmax(axis=1)
            for c in range(20):
                ea = (ya != c) & (pa0 != c)
                evm = (yv != c) & (pv0 != c)
                fa_t = 100.0 * float((pra[ea] == c).mean()) if np.any(ea) else 0.0
                fv_t = 100.0 * float((prv[evm] == c).mean()) if np.any(evm) else 0.0
                rnd_ov.append(0.5 * (fa_t + fv_t))

        curve[f"{g:.1f}"] = {
            "gain": float(g),
            "within_flip": float(np.mean(w_fl)),
            "cross_hijack": float(np.mean(cr_fl)),
            "overall_flip": float(np.mean(ov_fl)),
            "steering_precision": float(np.mean(precs)),
            "act_surge": float(np.mean(surges)),
            "post_pulse_cosine": float(np.mean(recovs)),
            "random_flip": float(np.mean(rnd_ov)),
        }

    return {
        "cl_acc": float(np.mean(base_tk)),
        "shd_acc": float(np.mean(base_tk[:5])),
        "nmnist_acc": float(np.mean(base_tk[5:])),
        "base_mlp_act": base_act,
        "curve": curve,
    }


def eval_transformer_sae_bridge(
    model: CausalSequenceTransformer,
    data: Dict[str, Any],
    *,
    seed: int = 11,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run exact residual-preserving Top-K SAE (2x & 4x) decomposability test on Transformer 4-window features."""
    dev = device if device is not None else next(model.parameters()).device
    model.eval()

    @torch.no_grad()
    def _extract_feats(X_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        fs, ls = [], []
        Xt = torch.from_numpy(X_np).to(dev)
        for s0 in range(0, len(Xt), 256):
            out = model.forward_detailed(Xt[s0 : s0 + 256])
            fs.append(out["feat_4win"].cpu().numpy())
            ls.append(out["logits"].cpu().numpy())
        return np.concatenate(fs, axis=0).astype(np.float32), np.concatenate(ls, axis=0).astype(np.float32)

    X_aud_tr = np.concatenate([x for x, _, _, _ in data["tasks_tr"][:5]], axis=0)
    y_aud_tr = np.concatenate([y for _, y, _, _ in data["tasks_tr"][:5]], axis=0)
    X_vis_tr = np.concatenate([x for x, _, _, _ in data["tasks_tr"][5:]], axis=0)
    y_vis_tr = np.concatenate([y for _, y, _, _ in data["tasks_tr"][5:]], axis=0)

    Fa_tr, _ = _extract_feats(X_aud_tr)
    Fv_tr, _ = _extract_feats(X_vis_tr)
    Fa_te, La_te = _extract_feats(data["X_te_aud"])
    Fv_te, Lv_te = _extract_feats(data["X_te_vis"])

    F_tr = np.concatenate([Fa_tr, Fv_tr], axis=0)
    y_tr = np.concatenate([y_aud_tr, y_vis_tr], axis=0)
    F_te = np.concatenate([Fa_te, Fv_te], axis=0)
    y_te = np.concatenate([data["y_te_aud"], data["y_te_vis"]], axis=0)
    L_te = np.concatenate([La_te, Lv_te], axis=0)

    W_eff = model.ro.weight.detach().cpu().numpy().T.astype(np.float32)
    b_eff = model.ro.bias.detach().cpu().numpy().astype(np.float32)
    equiv_err = float(np.max(np.abs((F_te @ W_eff + b_eff[None, :]) - L_te)))
    assert equiv_err < 1e-3, f"Transformer readout equiv failed: {equiv_err}"

    base_acc = float((L_te.argmax(axis=1) == y_te).mean() * 100.0)
    m_eq = max(4, int(round(0.10 * F_tr.shape[1])))

    # ReLU-rectified raw feature selectivity (since LayerNorm features can be negative, shift or abs for SI!)
    raw_sel, s_raw_act, raw_active = compute_feature_selectivity_oos(np.maximum(0.0, F_tr), y_tr, np.maximum(0.0, F_te), y_te, num_classes=20)
    s_raw_static = W_eff - (W_eff.sum(axis=1, keepdims=True) - W_eff) / 19.0
    raw_abl_act = _eval_readout_ablation(F_te, y_te, W_eff, b_eff, s_raw_act, m=m_eq, seed=seed)
    raw_abl_static = _eval_readout_ablation(F_te, y_te, W_eff, b_eff, s_raw_static, m=m_eq, seed=seed)

    sae_out: Dict[str, Any] = {}
    for exp in (2, 4):
        sae = train_topk_sae(F_tr, F_te, expansion=exp, k_frac_in=0.05, epochs=22, batch_size=512, lr=3.5e-3, seed=seed + exp * 100, device=dev)
        rec_acc = float(((sae["Fhat_te"] @ W_eff + b_eff[None, :]).argmax(axis=1) == y_te).mean() * 100.0)
        sae_sel, s_sae_act, sae_active = compute_feature_selectivity_oos(sae["Z_tr"], y_tr, sae["Z_te"], y_te, num_classes=20)
        W_sae_ro = sae["W_dec"] @ W_eff
        s_sae_static = W_sae_ro - (W_sae_ro.sum(axis=1, keepdims=True) - W_sae_ro) / 19.0
        abl_act = _eval_readout_ablation(F_te, y_te, W_eff, b_eff, s_sae_act, m=m_eq, Z_te=sae["Z_te"], W_dec=sae["W_dec"], active_mask=sae_active, seed=seed)
        abl_st = _eval_readout_ablation(F_te, y_te, W_eff, b_eff, s_sae_static, m=m_eq, Z_te=sae["Z_te"], W_dec=sae["W_dec"], active_mask=sae_active, seed=seed)
        sae_out[f"{exp}x"] = {
            "fve": sae["fve"],
            "rec_test_acc": rec_acc,
            "selectivity": sae_sel,
            "ablation_eq_act": abl_act,
            "ablation_eq_static": abl_st,
        }

    return {
        "base_acc": base_acc,
        "readout_equiv_err": equiv_err,
        "raw_selectivity": raw_sel,
        "raw_abl_act": raw_abl_act,
        "raw_abl_static": raw_abl_static,
        "sae": sae_out,
    }
