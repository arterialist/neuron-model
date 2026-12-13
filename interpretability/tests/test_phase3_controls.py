"""Automated pytest verification suite for Phase 3 (`I3A` crystallization & `I3B` SAE / k-WTA firewall)."""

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

from src.i3a_crystallization import _cosine_cols, _mean_jaccard, _top_engram_sets, run_kwta_pareto_sweep
from src.i3b_sae_and_firewall import (
    _eval_readout_ablation,
    compute_feature_selectivity_oos,
    train_topk_sae,
)
from src.models import BackpropRecurrentSNN


def test_sae_residual_preserving_ablation_zero_baseline_error() -> None:
    """When ablating zero features (or zero-activity features), residual-preserving SAE ablation must have 0.0 drop."""
    rng = np.random.default_rng(7)
    F_tr = np.maximum(0.0, rng.normal(0.5, 0.3, size=(256, 32))).astype(np.float32)
    F_te = np.maximum(0.0, rng.normal(0.5, 0.3, size=(120, 32))).astype(np.float32)
    W_eff = rng.normal(0.0, 0.2, size=(32, 10)).astype(np.float32)
    b_eff = np.zeros(10, dtype=np.float32)
    y_te = (F_te @ W_eff).argmax(axis=1)

    sae = train_topk_sae(F_tr, F_te, expansion=2, k_frac_in=0.25, epochs=5, batch_size=64, seed=11, device=torch.device("cpu"))
    assert sae["Z_te"].shape == (120, 64)
    assert sae["W_dec"].shape == (64, 32)
    # Verify unit-norm decoder atoms
    norms = np.linalg.norm(sae["W_dec"], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    # Zero-activity latent mask must cause strictly 0.0000 drop
    Z_zero = np.zeros_like(sae["Z_te"])
    res = _eval_readout_ablation(
        F_te, y_te, W_eff, b_eff, np.ones((64, 10)), m=6, Z_te=Z_zero, W_dec=sae["W_dec"], seed=11
    )
    assert abs(res["target_drop"]) < 1e-6
    assert abs(res["col_drop"]) < 1e-6
    assert abs(res["ablated_energy_frac"]) < 1e-6


def test_oos_feature_selectivity_separates_monosemantic_vs_uniform() -> None:
    """Pure class-indicator features must get SI=1.0 and k_eff=1.0; uniform features get SI=0.0, k_eff=C."""
    C = 10
    B = 200
    y = np.repeat(np.arange(C), B // C)
    Z_mono = np.zeros((B, C), dtype=np.float32)
    Z_mono[np.arange(B), y] = 1.0
    m_mono, _, _ = compute_feature_selectivity_oos(Z_mono, y, Z_mono, y, num_classes=C)
    assert abs(m_mono["si_mean"] - 1.0) < 1e-5
    assert abs(m_mono["keff_mean"] - 1.0) < 1e-5
    assert abs(m_mono["mono_frac_si05"] - 1.0) < 1e-5

    Z_unif = np.ones((B, C), dtype=np.float32)
    m_unif, _, _ = compute_feature_selectivity_oos(Z_unif, y, Z_unif, y, num_classes=C)
    assert abs(m_unif["si_mean"]) < 1e-5
    assert abs(m_unif["keff_mean"] - float(C)) < 1e-4


def test_engram_stability_jaccard_and_cosine_invariants() -> None:
    rng = np.random.default_rng(13)
    A = rng.normal(size=(64, 10))
    sets = _top_engram_sets(A, range(10), frac=0.10)
    assert abs(_mean_jaccard(sets, sets) - 1.0) < 1e-9
    assert abs(_cosine_cols(A, A) - 1.0) < 1e-6
    assert abs(_cosine_cols(A, -A) + 1.0) < 1e-6


def test_kwta_pareto_k100_matches_native_backprop() -> None:
    """At k_frac=1.00 (k-WTA off), run_kwta_pareto_sweep must match native BackpropRecurrentSNN accuracy exactly."""
    rng = np.random.default_rng(21)
    model = BackpropRecurrentSNN(in_dim=40, hidden_dim=32, num_classes=20, n_ro_windows=4, seed=11)
    model.eval()
    X_aud = (rng.random((40, 16, 40)) > 0.8).astype(np.float32)
    X_vis = (rng.random((40, 16, 40)) > 0.8).astype(np.float32)
    y_aud = np.repeat(np.arange(10), 4).astype(np.int64)
    y_vis = np.repeat(np.arange(10, 20), 4).astype(np.int64)
    data = {"d_audio": 20, "X_te_aud": X_aud, "y_te_aud": y_aud, "X_te_vis": X_vis, "y_te_vis": y_vis}

    pareto = run_kwta_pareto_sweep(model, data, k_fracs=(0.20, 1.00), steer_gain=2.0, seed=11)
    with torch.no_grad():
        pa = model(torch.from_numpy(X_aud)).argmax(dim=1).numpy()
        pv = model(torch.from_numpy(X_vis)).argmax(dim=1).numpy()
    ref_acc = 0.5 * (float((pa == y_aud).mean() * 100.0) + float((pv == y_vis).mean() * 100.0))
    assert abs(pareto["1.00"]["cl_acc"] - ref_acc) < 1e-4
    # Post-hoc 20% k-WTA must never emit more spikes than k=100%
    assert pareto["0.20"]["mean_spikes_avg"] <= pareto["1.00"]["mean_spikes_avg"] + 1e-5
