"""Automated pytest verification suite for Phase 4 (`I4A` refractory scaling & `I4B` causal Transformer bridge)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

INTERP_DIR = Path(__file__).resolve().parents[1]
NEURON_MODEL_ROOT = INTERP_DIR.parent
for _p in (str(INTERP_DIR), str(NEURON_MODEL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.exp_i4a_refractory_scaling import eval_biophysical_firewall_point
from src.i2a_engine import UnifiedMultiDomainEvaluator
from src.i3a_crystallization import _extract_static_weights
from src.i4b_transformer_bridge import (
    CausalSequenceTransformer,
    apply_temporal_refractory_ste,
    apply_topk_mlp,
)
from src.models import BackpropRecurrentSNN


def test_i4b_transformer_strict_causality_all_modes() -> None:
    """Perturbing future tokens t > t0 must cause strictly 0.0 change in prefix hidden/MLP states."""
    torch.manual_seed(17)
    B, T, D_in = 4, 16, 24
    x0 = torch.randn(B, T, D_in)
    x1 = x0.clone()
    t0 = 7
    x1[:, t0 + 1 :, :] = torch.randn(B, T - t0 - 1, D_in) * 5.0

    for mode in ("gelu", "topk", "refractory"):
        model = CausalSequenceTransformer(in_dim=D_in, d_model=32, num_classes=20, n_heads=4, mlp_mode=mode, c_ref=4)
        model.eval()
        with torch.no_grad():
            o0 = model.forward_detailed(x0)
            o1 = model.forward_detailed(x1)
        for key in ("h_out", "u2", "h_mlp2"):
            diff = float((o0[key][:, : t0 + 1, :] - o1[key][:, : t0 + 1, :]).abs().max().item())
            assert diff < 1e-6, f"Causality leaked in mode={mode} key={key}: max_diff={diff}"


def test_i4b_temporal_refractory_exact_cooldown_and_ste_grad() -> None:
    """Verify exact c_ref-step cooldown, ceiling cap, c_ref=0 identity, and finite STE gradients."""
    u = torch.full((2, 12, 4), 2.5, requires_grad=True)
    h4 = apply_temporal_refractory_ste(u, c_ref=4, tau=0.5, cap=1.5)
    # Must fire strictly at t=0, 4, 8 and be 0.0 at all intermediate cooldown tokens
    expected_active = {0, 4, 8}
    for t in range(12):
        val = float(h4[0, t, 0].item())
        if t in expected_active:
            assert abs(val - 1.5) < 1e-6, f"Expected cap=1.5 at t={t}, got {val}"
        else:
            assert abs(val) < 1e-6, f"Expected 0.0 during cooldown at t={t}, got {val}"

    # Verify non-zero finite STE gradient at ready tokens when u < cap
    u_lin = torch.full((2, 12, 4), 1.0, requires_grad=True)
    h_lin = apply_temporal_refractory_ste(u_lin, c_ref=4, tau=0.5, cap=1.5)
    h_lin.sum().backward()
    assert u_lin.grad is not None and torch.isfinite(u_lin.grad).all()
    assert float(u_lin.grad[0, 0, 0].item()) > 0.5
    assert abs(float(u_lin.grad[0, 1, 0].item())) < 1e-6

    # c_ref=0 must equal clamp(relu(u), max=cap)
    u_mix = torch.tensor([[[-1.0, 0.2, 1.0, 4.0]]])
    h0 = apply_temporal_refractory_ste(u_mix, c_ref=0, tau=0.5, cap=1.5)
    ref = torch.clamp(torch.relu(u_mix), max=1.5)
    assert torch.allclose(h0, ref, atol=1e-6)


def test_i4b_topk_mlp_exact_sparsity_and_readout_equivalence() -> None:
    """Top-K MLP must keep exactly k active channels per token and readout must match linear head."""
    torch.manual_seed(29)
    u = torch.rand(3, 10, 40) + 0.1  # strictly positive
    h = apply_topk_mlp(u, k_frac=0.20)  # k = 8
    nnz = (h > 0).sum(dim=-1)
    assert torch.all(nnz == 8)

    model = CausalSequenceTransformer(in_dim=24, d_model=32, num_classes=20, n_heads=4, mlp_mode="refractory", c_ref=4)
    model.eval()
    x = torch.randn(5, 16, 24)
    with torch.no_grad():
        out = model.forward_detailed(x)
        W = model.ro.weight.T
        b = model.ro.bias
        logits_lin = out["feat_4win"] @ W + b
    assert float((logits_lin - out["logits"]).abs().max().item()) < 1e-5


def test_i4a_refractory_monotonic_spike_budget_and_native_equivalence() -> None:
    """Verify I4A biophysical evaluator matches native Backprop at c=0 and strictly caps spikes as c increases."""
    rng = np.random.default_rng(31)
    model = BackpropRecurrentSNN(in_dim=40, hidden_dim=32, num_classes=20, n_ro_windows=4, seed=11)
    model.eval()
    X_aud = (rng.random((40, 20, 40)) > 0.75).astype(np.float32)
    X_vis = (rng.random((40, 20, 40)) > 0.75).astype(np.float32)
    y_aud = np.repeat(np.arange(10), 4).astype(np.int64)
    y_vis = np.repeat(np.arange(10, 20), 4).astype(np.int64)

    ev = UnifiedMultiDomainEvaluator(model, X_aud, y_aud, X_vis, y_vis)
    sw = _extract_static_weights(model, d_audio=20)
    p0 = eval_biophysical_firewall_point(ev, sw["s_cls_mid"], c_ref=0, use_shunt=False, use_cosine_ro=False, gain=6.0, seed=11)
    p4 = eval_biophysical_firewall_point(ev, sw["s_cls_mid"], c_ref=4, use_shunt=False, use_cosine_ro=False, gain=6.0, seed=11)

    with torch.no_grad():
        pa = model(torch.from_numpy(X_aud)).argmax(dim=1).numpy()
        pv = model(torch.from_numpy(X_vis)).argmax(dim=1).numpy()
    ref_acc = 0.5 * (float((pa == y_aud).mean() * 100.0) + float((pv == y_vis).mean() * 100.0))
    assert abs(p0["cl_acc"] - ref_acc) < 1e-4
    # Refractory period c=4 must strictly reduce or cap base spikes and extra steering spike burst
    assert p4["base_spikes"] <= p0["base_spikes"] + 1e-5
    assert p4["extra_spikes"] <= p0["extra_spikes"] + 1e-5
