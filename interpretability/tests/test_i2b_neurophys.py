"""Automated pytest verification suite for Phase 2B (`I2B`) ARC-AGI-3 neurophysiology & counterfactual controls."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("arc_agi")

INTERP_DIR = Path(__file__).resolve().parents[1]
if str(INTERP_DIR) not in sys.path:
    sys.path.insert(0, str(INTERP_DIR))

from src.i2b_arc_neurophys import (
    NeurophysRecorder,
    PAULAARCAgentV12,
    PAULAARCV12Config,
    BlindObservation,
    auroc_binary,
    balanced_acc_and_macro_f1,
    restore_agent,
    snapshot_agent,
)


def test_auroc_binary_exact_and_chance() -> None:
    y = np.array([0, 0, 0, 1, 1, 1])
    assert abs(auroc_binary(y, np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])) - 1.0) < 1e-9
    assert abs(auroc_binary(y, np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])) - 0.0) < 1e-9
    assert abs(auroc_binary(y, np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-9
    assert auroc_binary(np.ones(5, dtype=np.int64), np.arange(5, dtype=float)) is None


def test_balanced_acc_anti_collapse() -> None:
    y = np.array([1] * 90 + [2] * 10)
    preds_all_1 = np.ones_like(y)
    acc, bal, f1 = balanced_acc_and_macro_f1(y, preds_all_1)
    assert abs(acc - 90.0) < 1e-6
    assert abs(bal - 50.0) < 1e-6
    assert f1 < 55.0


def test_snapshot_restore_and_recorder_zero_perturbation() -> None:
    """Verify snapshot/restore produces bit-identical actions and NeurophysRecorder is strictly non-invasive."""
    rng = np.random.default_rng(42)
    frames = [rng.integers(0, 16, size=(64, 64), dtype=np.uint8) for _ in range(4)]
    obs_seq = [
        BlindObservation(
            frame=f,
            available_actions=(1, 2, 3, 4, 6),
            state="NOT_FINISHED",
            levels_completed=0,
            win_levels=5,
            step_idx=i,
        )
        for i, f in enumerate(frames)
    ]

    a_plain = PAULAARCAgentV12(PAULAARCV12Config(seed=11, lesion_mode="none"))
    a_rec = PAULAARCAgentV12(PAULAARCV12Config(seed=11, lesion_mode="none"))
    rec = NeurophysRecorder(a_rec, clock_shield_delib=False)

    acts_plain, acts_rec = [], []
    snap = None
    for i, obs in enumerate(obs_seq):
        if i == 2:
            snap = snapshot_agent(a_rec)
        acts_plain.append(a_plain.act(obs))
        rec.begin_action()
        acts_rec.append(a_rec.act(obs))
    assert acts_plain == acts_rec, "NeurophysRecorder perturbed live agent decisions!"

    # Now restore to step 2 and re-run steps 2 & 3 -> must match bit-for-bit!
    assert snap is not None
    restore_agent(a_rec, snap)
    acts_replay = []
    for obs in obs_seq[2:]:
        rec.begin_action()
        acts_replay.append(a_rec.act(obs))
    rec.uninstall()
    assert acts_replay == acts_rec[2:], "snapshot/restore failed exact determinism!"
