"""P2 tests use synthetic streams only."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json

import numpy as np
import pytest

from frontier_lab.event_prediction.count_baselines import compare, ContextTree
from frontier_lab.event_prediction.count_study import decode, probe_ids, run_order
from frontier_lab.event_prediction.data import Cohort
from neuron.streams.evidence import EvidenceStream, PERIOD, LEVELS, VARIANTS, MAX_SAMPLES, ETA


def tree_mass(bits):
    # Explicit Bayesian mixture over the 5 distinct trees of depth <=2.
    def kt(subset):
        value, seen = Fraction(1), [0, 0]
        for h, bit in history:
            if h % (1 << subset[0]) == subset[1]:
                value *= Fraction(2*seen[bit]+1, 2+2*sum(seen))
                seen[bit] += 1
        return value
    x = [0, 0, *bits]
    history = [(x[i-1]+2*x[i-2], x[i]) for i in range(2, len(x))]
    total = kt((0, 0))/2
    for left, right in product((False, True), repeat=2):
        p0 = kt((2, 0))*kt((2, 2)) if left else kt((1, 0))
        p1 = kt((2, 1))*kt((2, 3)) if right else kt((1, 1))
        total += p0*p1/8
    return total


def test_context_tree_all_small_histories():
    for seq in product((0, 1), repeat=6):
        model = ContextTree(1, depth=2)
        h = 0
        for bit in (0, *seq):
            h = 2*h + bit
            p = model.step(np.array([bit]), np.array([h]))
        assert abs(p[0]-float(tree_mass((*seq, 1))/tree_mass(seq))) < 1e-14


@pytest.mark.parametrize("shape", [(7,), (2, 3, 4)])
def test_exclusive_cues_matched_thresholds_and_late_failure(shape):
    rng = np.random.default_rng(977)
    c = int(np.prod(shape))
    source = rng.random((4, 50, c)) < .33
    source[0, 0] = True
    ref = compare(source, shape, [(0, 4)], set())
    for case in VARIANTS:
        m = EvidenceStream(shape, case)
        a = m.anatomy
        probes = set(probe_ids(a))
        for pop in (a.cues[:32], a.forecast.relay[:32], a.forecast.forecast[:8]):
            assert all((i, p) in probes for i in pop for p in range(len(a.graph.inputs[i])))
        samples = source.reshape(-1, c)
        result = m.run(samples)
        cues = result.spikes(a.cues).reshape(len(samples), PERIOD, c, 32)
        np.testing.assert_array_equal(cues[:, 3].sum(axis=-1), 1)
        assert cues.sum() == samples.size
        for pop, target in ((a.on, samples), (a.off, ~samples)):
            actual = result.spikes(pop)
            np.testing.assert_array_equal(actual[2::PERIOD], np.roll(target, -int(case == "shifted"), axis=1))
            assert actual.sum() == target.sum()
        q, _ = decode(result.packed, a.forecast.forecast, len(source), c, late=case == "late")
        k = case if case in ref.hashes else "local"
        assert (sha256(q).hexdigest() == ref.hashes[k][0]) == (case not in ("frozen", "late"))
        if case == "frozen":
            np.testing.assert_array_equal(q, 4)
        assert m.engine.tick == len(samples)*PERIOD


def test_gaps_and_inclusive_tie():
    stream = np.zeros((50, 6), bool)
    for case in ("local", "late"):
        model = EvidenceStream((6,), case)
        a = model.anatomy
        cell = a.forecast.plastic[0][0]
        s = model.run(stream, trace=[(cell, x) for x in (0, 32, 33)])
        y = s.spikes(a.forecast.forecast)[6::PERIOD, 0]
        off = s.trace[PERIOD+3]
        assert off[0, 6] == 1 and off[0, 7] == 1/16
        assert off[0, 8] == .5+ETA*(7/16+(1 if case == "late" else -1)/16)
        assert (PERIOD+3-off[0, 2] <= off[0, 5]) == (case == "late")
        assert (off[2, 8] != 0) == (case == "late")
        if case == "local":
            assert y[:8].all() and not y[8:].any()
            assert s.trace[7*PERIOD+5, 0, 10] == .5
        else:
            assert y.all()
        with pytest.raises(ValueError, match="outside forecast"):
            decode(np.roll(s.packed, 1, axis=0), a.forecast.forecast, 1, 6, late=False)


def test_causality_branch_and_invalid_horizon():
    x = np.random.default_rng(901).integers(2, size=(31, 6))
    m = EvidenceStream((6,), "irregular")
    start = m.run(x[:7])
    end = m.engine.branch()
    y = m.run(x[7:])
    inp = np.column_stack([x[7:], np.zeros(len(x)-7)])
    np.testing.assert_array_equal(y.packed, end.run(inp, PERIOD).packed)
    x[7:] = 1-x[7:]
    full = EvidenceStream((6,), "irregular").run(x)
    np.testing.assert_array_equal(start.packed, full.packed[:len(start.packed)])
    t = m.engine.tick
    for bad in (np.full((1, 6), np.nan), np.zeros((1, 7)), np.zeros((MAX_SAMPLES, 6), bool)):
        with pytest.raises(ValueError):
            m.run(bad)
    assert m.engine.tick == t


def test_full_small_graph_matches_python_and_legacy_native():
    m = EvidenceStream((6,))
    a = np.array([[1, 0, 1, 0, 1, 0], [1, 1, 1, 0, 0, 1], [0, 0, 0, 1, 0, 0]])
    x = np.zeros((PERIOD*len(a), 7))
    x[::PERIOD, :-1] = a
    x[0, -1] = 1
    expected = m.run(a).spikes()
    for native in (False, True):
        ref = m.anatomy.graph.reference(native=native)
        np.testing.assert_array_equal(expected, np.stack([ref.step(row) for row in x]))


def test_complete_synthetic_order(tmp_path):
    x = np.random.default_rng(931).random((5, 50, 6)) < .4
    data = Cohort(x, np.arange(5), np.arange(5), 2, dict(dataset="smoke", seed=931, split=2))
    dest = tmp_path/"out"
    run_order(dest, data, (6,))
    summary = json.loads((dest/"summary.json").read_text())
    info = summary["info"]
    for k in ("four", "irregular"):
        assert info[k]["forecast_sha256"] == info["local"]["forecast_sha256"]
        assert info[k]["spikes"] > info["local"]["spikes"]
    assert info["late"]["differing_chunks"] > 0
    for key in VARIANTS:
        with np.load(dest/f"{key}-2-ticks.npz") as f:
            assert f["contacts"].shape == (50*PERIOD, LEVELS*34, 3)
            assert f["forecast"].shape == (1, 50, 6)
    with pytest.raises(FileExistsError):
        run_order(dest, data, (6,))
