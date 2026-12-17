"""Excluded synthetic panels. The tests never open a recording archive."""
import numpy as np
import pytest

from frontier_lab.event_prediction.study import digest, write
from frontier_lab.local_learning import design
from frontier_lab.local_learning.design import Material
from frontier_lab.local_learning.run import acquire, sources
from frontier_lab.local_learning.replay import replay
from frontier_lab.local_learning.score import classify, kt, stats, teaching, terminal_check, unpack, load
from neuron.streams.hierarchy import population_code


def test_ssc_membership_and_class_coverage():
    # A class-ordered archive can have valid disjoint IDs and a single held-out class.
    y = np.repeat(np.arange(35), 3000)
    with pytest.raises(ValueError, match="train covers only 2/35"):
        design.class_coverage(y[:5120], 4096, 35)
    with pytest.raises(ValueError, match="scored covers only 1/2"):
        design.class_coverage(np.array([0, 1, 0, 1, 0, 1, 1]), 2, 2)
    a, b = design.ssc_members()
    assert (len(a), len(b), len(np.unique(np.r_[a, b]))) == (4096, 1024, 5120)
    assert np.max(a) > 70000 and np.max(b) > 70000
    np.testing.assert_array_equal(design.ssc_members()[1], b)


def test_ssc_gather_has_no_token_dependency(tmp_path, monkeypatch):
    monkeypatch.setattr(design, "CACHE", tmp_path)
    monkeypatch.setattr(design, "SSC_ROWS", 5183)
    x = np.zeros((5183, 50, 140), np.uint8)
    x[:, 0, :2] = np.arange(len(x), dtype="<u2").view("u1").reshape(-1, 2)
    np.savez_compressed(tmp_path / design.ARCHIVES["ssc"], X_train=x)
    data = design.material("forecast", "ssc", 11)
    assert data.labels is None and data.split == 128 and len(data.rows) == 192
    assert list(data.manifest["members"]) == ["X_train"]
    np.testing.assert_array_equal(data.samples, x[data.rows])


def test_token_geometry_and_integer_tie():
    for seed in (11, 23, 44, 77):
        for n in (10, 11, 20, 35):
            code = population_code(n, 96, [seed, 35])
            assert np.ptp(code.sum(0)) <= 1 and (code.sum(1) == 48).all()
            assert len(np.unique(code, axis=0)) == n
    x = np.ones((17, 2), bool)
    x[:3, 0] = False
    x[4:13, 0] = False
    x[16, 1] = False
    y = np.repeat([0, 1], [4, 12])
    # Proportional centroids must tie even in floating-point corner cases.
    assert classify(x, y, 3)["centroid"][-1] == 0


def test_bit_comparators_have_no_future_input():
    y = np.random.default_rng(631).integers(2, size=(300, 4)).astype(bool)
    alt = y.copy()
    alt[52:] = ~alt[52:]
    for balance in (True, False):
        a, b = (kt(seq, balance=balance) for seq in (y, alt))
        assert not a[0].any()
        np.testing.assert_array_equal(a[:53], b[:53])
    assert stats(y, y)["balanced"] == 1
    assert stats(y, ~y)["balanced"] == 0
    with pytest.raises(ValueError):
        stats(np.zeros_like(y), y)


@pytest.mark.parametrize("task", ["associate", "forecast"])
def test_synthetic_panel_replay_and_false_output(tmp_path, task):
    seed = 1607
    name = "shd"
    paired = task == "associate"
    rng = np.random.default_rng(seed)
    n, k = (12, 7) if paired else (2, 1)
    x = rng.binomial(1, .09, (n, 50, 140)).astype(np.uint8)
    y = rng.integers(20, size=n) if paired else None
    data = Material(x, y, np.arange(n), np.arange(n), k, dict(task=task, name=name, seed=seed, train=k))
    write(tmp_path/"material.json", data.manifest)
    write(tmp_path/"run.json", dict(sources=sources()))
    np.savez(tmp_path/"rows.npz", samples=x, **({"labels": y} if paired else {}))
    shifted = acquire(tmp_path/"3-shift", task, name, seed, 3, "shift", data)
    assert replay(tmp_path, "3-shift")["digest"] == shifted["spikes_sha256"]
    path = tmp_path/"3-last"
    info = acquire(path, task, name, seed, 3, "last", data)
    assert replay(tmp_path, "3-last")["digest"] == info["spikes_sha256"]
    spec = load(path/"spec.json")
    events = unpack(path, spec, 20)
    with np.load(path/"ports.npz") as p:
        teaching(events, p, spec, paired, y)
        terminal_check(path, events, spec, p["afferents3"])
        events["q3"][0, 0] ^= True
        with pytest.raises(AssertionError):
            terminal_check(path, events, spec, p["afferents3"])
    assert digest((path/"events.npz").read_bytes()) == info["files"]["events.npz"]


def test_span_address_latency_and_sign():
    from frontier_lab.local_learning.replay import _check_distal
    graph = {"inputs": [[], [], [[0, 1, 63, 1, [0., 0.], 0]]]}
    edge = [2, -1, 48, 1, [0., 0.], 0]
    _check_distal(graph, 0, edge, -1, 113)
    for source, sign, elapsed in [(1, -1, 113), (0, 1, 113), (0, -1, 112)]:
        with pytest.raises(ValueError):
            _check_distal(graph, source, edge, sign, elapsed)
    graph["inputs"][2][0][1] = -1
    with pytest.raises(ValueError):
        _check_distal(graph, 0, edge, -1, 113)
