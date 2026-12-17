"""Integer certificates and excluded electrical tests. No incidence study codes."""
from itertools import product

import numpy as np
import pytest

from frontier_lab.event_prediction.saturated import (
    attainable, count_word, decision_depth, margin_width, profile, thresholds,
)
from neuron.streams.interference import PERIOD, deliver
from neuron.streams.temporal_readout import CASES, temporal_readout


def test_sweeps_including_a_partial_first_descent():
    for r in range(1, 81):
        for Q in (r, r+1, r+5, 3*r+1):
            c = count_word(r, Q)
            assert len(c.signs) <= Q+2*r
            assert len(c.after) == r and set(c.cutoffs) == set(range(1, r+1))
            measured = list(thresholds(r, Q, c.threshold, c.signs))
            assert tuple(measured[i] for i in c.after) == c.cutoffs
    assert count_word(4, 9).after == (0, 3, 6, 9)
    for r, Q in [(0, 4), (5, 4), (True, 1), (2, 1.5)]:
        with pytest.raises(ValueError):
            count_word(r, Q)


def test_count_by_actual_individual_values():
    for Q in range(1, 11):
        for r in range(1, Q+1):
            c = count_word(r, Q)
            for F in range(r+1):
                contacts = [Q]*F+[0]*(r-F)
                readings = [int(sum(contacts) >= c.threshold)]
                for sign in c.signs:
                    step = 1 if sign == "U" else -1
                    contacts = [min(Q, max(0, x+step)) for x in contacts]
                    readings.append(int(sum(contacts) >= c.threshold))
                assert sum(readings[k] for k in c.after) == F
                assert tuple(readings[k] for k in c.after) == tuple(int(F >= j) for j in c.cutoffs)


def test_exhaustive_finite_relaxation():
    for Q in range(1, 11):
        for r in range(1, 16):
            feasible = any(len(attainable(r, Q, t)) == r for t in range(1, r*Q+1))
            assert feasible == (r <= Q)
    assert count_word(2, 4).signs == "D" and count_word(4, 4).signs == "UDD"
    assert count_word(2, 4).threshold == 4 and count_word(4, 4).threshold == 7


def test_adaptive_limits_and_margin():
    outcomes = {t: h for t in range(1, 50) if (h := decision_depth(7, 7, t)) is not None}
    assert outcomes == {13: 5, 19: 4, 25: 4, 31: 4, 37: 5}
    assert decision_depth(4, 4, 7) == 3
    assert decision_depth(5, 4, 7) is None
    for r in range(1, 10):
        assert margin_width(r, r) == 1
        assert margin_width(r+1, r) == 0
    assert margin_width(8, 10) == 2
    assert profile(4, 4, 7) == (3, 4, 3, 2)


def cyclic():
    return tuple((j, (j+1) % 8) for j in range(8))


def fixture(lesion="intact", width=4, lag=4):
    # Cyclic support, omitted from all study families. Arbitrary current.
    net = temporal_readout(cyclic(), lag, level=5, initial=tuple(range(2, 10)),
                           width=width, lesion=lesion)
    x = np.random.default_rng(23564).integers(2, size=(45, 4), dtype=np.uint8)
    return net, x


def test_recipients_every_tick_and_skew():
    for lesion, width in product(CASES, (2, 4)):
        b, x = fixture(lesion, width)
        out = deliver(b.graph.compile(), x, start=0).spikes()
        report = out[:, b.report]
        plus = int(lesion == "disperse")
        assert not report[np.arange(len(out)) % PERIOD != 6].any()
        for i, cell in enumerate(b.past, 1):
            steps = i*(PERIOD+plus)
            np.testing.assert_array_equal(out[steps:, cell], report[:-steps])
            assert not out[:steps, cell].any()
        mass = report if lesion == "immediate" else report+out[:, b.past].sum(1)
        expected = mass[:-1, None] > np.arange(width)
        np.testing.assert_array_equal(out[1:, b.recipient], expected)
        if lesion == "disperse":
            assert not out[:, b.recipient[1:]].any()
            assert out[8::PERIOD, b.recipient[0]].any()
        if lesion == "severed":
            assert not report.any()
        if lesion == "intact":
            assert report.any() and not report[6::PERIOD].all()
            assert out[:, b.recipient[1]].any()


def test_prefix_branches_pending_releases_and_cut():
    b, x = fixture()
    root = b.graph.compile()
    watch = [(b.evidence, i) for i in range(len(b.graph.inputs[b.evidence]))]
    all_ticks = deliver(root.branch(), x, start=0, trace=watch)
    now = 19
    prefix = deliver(root, x[:now], start=0, trace=watch)
    fork = root.branch()
    cut = root.cut_branch([(j, i) for j in b.recipient for i in range(4)])
    replay = deliver(fork, x[now:], start=now, trace=watch)
    for attr in ("packed", "trace"):
        np.testing.assert_array_equal(getattr(all_ticks, attr),
                                      np.concatenate([getattr(z, attr) for z in (prefix, replay)]))
    variant = deliver(cut, x[now:], start=now, trace=watch)
    np.testing.assert_array_equal(replay.trace, variant.trace)
    np.testing.assert_array_equal(replay.spikes()[:, :b.recipient.start],
                                  variant.spikes()[:, :b.recipient.start])
    assert replay.spikes()[:, b.recipient].any() and not variant.spikes()[:, b.recipient].any()
    twin = x.copy()
    twin[now:] ^= 1
    other = deliver(b.graph.compile(), twin, start=0, trace=watch)
    np.testing.assert_array_equal(other.trace[:PERIOD*now], prefix.trace)
    np.testing.assert_array_equal(other.packed[:PERIOD*now], prefix.packed)
    assert not np.array_equal(other.packed[PERIOD*now:], replay.packed)


def test_invalid_threshold_or_path():
    for args in [dict(level=0), dict(level=9), dict(width=3), dict(lesion="low"),
                 dict(initial=(3,)*7), dict(initial=(17,)*8), dict(lesion="alternate")]:
        with pytest.raises(ValueError):
            temporal_readout(cyclic(), **args)
