"""Automated pytest verification suite for Phase 1B & Phase 2 causal interpretability invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

INTERP_DIR = Path(__file__).resolve().parents[1]
NEURON_MODEL_ROOT = INTERP_DIR.parent
for _p in (str(INTERP_DIR), str(NEURON_MODEL_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src.interventions import (
    FastBPCausalEvaluator,
    FastPAULACausalEvaluator,
    _one_vs_rest_metrics,
    verify_paula_evaluator_equivalence,
)
from src.i2a_engine import (
    UnifiedMultiDomainEvaluator,
    decode_static_memory_inventory,
    pool_nmnist_to_128,
)
from src.models import BackpropRecurrentSNN, make_paula_shd_config
from frontier_lab.exp20b_ssc35_and_unified_cl import _make_cl_net
from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork


def test_anti_collapse_one_vs_rest_balanced_accuracy() -> None:
    """Verify trivial all-target-class prediction scores 50.0% balanced accuracy (never inflated)."""
    rng = np.random.default_rng(7)
    y = rng.integers(0, 20, size=400)
    preds_all_zero = np.zeros_like(y)
    base_cls = np.full(20, 80.0)
    m = _one_vs_rest_metrics(preds_all_zero, y, 0, base_cls)
    assert abs(m["target_recall"] - 100.0) < 1e-6
    assert abs(m["target_fpr"] - 100.0) < 1e-6
    assert abs(m["target_balanced_acc"] - 50.0) < 1e-6


def test_paula_phase1b_evaluator_exact_equivalence() -> None:
    """FastPAULACausalEvaluator must match PAULASpikingNetwork.predict_scores within 1e-4."""
    cfg = make_paula_shd_config(max_delay=8)
    net = PAULASpikingNetwork(in_dim=32, hidden_dims=[48], num_classes=10, cfg=cfg, learn_hidden=True, seed=11)
    rng = np.random.default_rng(11)
    X = (rng.random((24, 20, 32)) > 0.85).astype(np.float32)
    y = rng.integers(0, 10, size=24)
    diff = verify_paula_evaluator_equivalence(net, X, y)
    assert diff < 1e-4, f"PAULA Phase 1B evaluator mismatch: {diff}"


def test_bp_evaluator_exact_equivalence() -> None:
    """FastBPCausalEvaluator must match BackpropRecurrentSNN.forward within 1e-4."""
    model = BackpropRecurrentSNN(in_dim=32, hidden_dim=48, num_classes=10, n_ro_windows=4, seed=11)
    model.eval()
    rng = np.random.default_rng(11)
    X = (rng.random((24, 20, 32)) > 0.85).astype(np.float32)
    y = rng.integers(0, 10, size=24)
    ev = FastBPCausalEvaluator(model, X, y)
    sc_fast = ev.predict_scores_masked(None)
    with torch.no_grad():
        sc_ref = model(torch.from_numpy(X)).numpy()
    assert float(np.max(np.abs(sc_fast - sc_ref))) < 1e-4


def test_unified_multidomain_paula_evaluator_exact_with_cil_and_kwta() -> None:
    """UnifiedMultiDomainEvaluator must match PAULASpikingNetwork with cil_mode=True and kwta_k>0 to < 1e-4."""
    base = _make_cl_net(64, 20, 6, "Unified_LCNE_STC", 11)
    cfg = PAULASpikingConfig(**vars(base.cfg))
    net = PAULASpikingNetwork(in_dim=64, hidden_dims=[48], num_classes=20, cfg=cfg, learn_hidden=True, seed=11)
    rng = np.random.default_rng(19)
    X_aud = np.zeros((16, 20, 64), dtype=np.float32)
    X_aud[:, :, :32] = (rng.random((16, 20, 32)) > 0.82).astype(np.float32)
    X_vis = np.zeros((16, 16, 64), dtype=np.float32)
    X_vis[:, :, 32:] = (rng.random((16, 16, 32)) > 0.82).astype(np.float32)
    y_aud = rng.integers(0, 10, size=16)
    y_vis = rng.integers(10, 20, size=16)
    # Run 2 online steps so STC tags & HLOP state are non-trivial
    net.train_step_online(torch.from_numpy(X_aud), torch.from_numpy(y_aud))
    net.train_step_online(torch.from_numpy(X_vis), torch.from_numpy(y_vis))

    ev = UnifiedMultiDomainEvaluator(net, X_aud, y_aud, X_vis, y_vis)
    diff = ev.verify_equivalence(X_aud, X_vis)
    assert diff < 1e-4, f"Unified PAULA evaluator mismatch: {diff}"

    # Verify zero-data static inventory runs cleanly without NaNs and produces valid shuffled null
    inv, scores = decode_static_memory_inventory(net, ev, d_audio=32, seed=11)
    assert 0.0 <= inv["static_ro_dom_auroc"] <= 1.0
    assert 0.0 <= inv["static_stc_dom_auroc"] <= 1.0
    assert 0.25 <= inv["shuffled_dom_auroc_null"] <= 0.75
    assert scores["s_static_cls"].shape == (48, 20)
    assert scores["s_static_task"].shape == (48, 10)


def test_ablation_zero_mask_silences_exact_neurons() -> None:
    """Silencing a mask of hidden neurons must produce strictly zero spikes on those neurons."""
    base = _make_cl_net(64, 20, 6, "Unified_LCNE_STC", 11)
    net = PAULASpikingNetwork(in_dim=64, hidden_dims=[40], num_classes=20, cfg=PAULASpikingConfig(**vars(base.cfg)), seed=11)
    rng = np.random.default_rng(23)
    X_aud = (rng.random((12, 16, 64)) > 0.8).astype(np.float32)
    X_vis = (rng.random((12, 16, 64)) > 0.8).astype(np.float32)
    ev = UnifiedMultiDomainEvaluator(net, X_aud, np.zeros(12, dtype=np.int64), X_vis, np.full(12, 10, dtype=np.int64))
    mask = torch.zeros(40, dtype=torch.bool)
    mask[[0, 5, 11, 22, 39]] = True
    _, O_seq = ev.rollout_domain("audio", ablate_mask=mask, return_spikes=True)
    assert O_seq is not None
    assert float(O_seq[:, :, [0, 5, 11, 22, 39]].sum()) == 0.0


def test_pool_nmnist_to_128_shape_and_binary() -> None:
    rng = np.random.default_rng(5)
    X = (rng.random((8, 10, 578)) > 0.9).astype(np.float32)
    Y = pool_nmnist_to_128(X)
    assert Y.shape == (8, 10, 128)
    assert set(np.unique(Y).tolist()).issubset({0.0, 1.0})
