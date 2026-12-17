"""Isolated electrical switch and evidence controls. No corpus data."""
from copy import deepcopy
from hashlib import sha256
from itertools import product

import numpy as np
import pytest

from frontier_lab.local_learning.exchange import (choose, desired, instrument, material,
                                                   original, terminal_states, timing)
from neuron.streams.hierarchy import Layout, hierarchy, population_code, presentation


def fixture(fresh):
    rules = [Layout(3, 3, .25, .25, 3), Layout(3, 3, .25, .25, 3),
             Layout(3, 3, .25, .25, 3), Layout(4, 3, .25, 0)]
    c = hierarchy(3, rules, population_code(2, 4, 5), 205,
                  fresh=(False, False, fresh))
    x = np.array(list(product((0, 1), repeat=3)))
    y = np.eye(2, dtype=np.uint8)[[0, 1, 0, 1, 0, 0, 1, 1]]
    u = presentation(c, x, y, birth=True)
    return c, u.reshape(-1, u.shape[-1])


def test_watermark_and_electrical_switch():
    c, u = fixture(False)
    revised = fixture(True)[0].graph.compile().run(u)
    old = c.graph.compile().run(u)
    s = instrument(c)
    sim = c.graph.compile()
    current = sim.branch().run(u)
    assert np.any(old.packed != revised.packed)
    np.testing.assert_array_equal(original(current.packed, s.original), revised.packed)
    for port in (s.positive, s.sham):
        inactive = sim.cut_branch([port])
        z = inactive.branch().run(u)
        np.testing.assert_array_equal(original(z.packed, s.original), old.packed)
        recovery = inactive.cut_branch([s.negative]).run(u)
        np.testing.assert_array_equal(recovery.packed, current.packed)
    # The oscillator fires at 1. At time 2 the pulses have been delivered.
    # Disconnecting then must preserve that period, with effect next period.
    late = sim.branch()
    a = late.run(u[:3])
    b = late.cut_branch([s.positive]).run(u[3:])
    joined = np.concatenate((a.packed, b.packed))
    np.testing.assert_array_equal(joined[:c.period], current.packed[:c.period])
    z = np.unpackbits(joined, axis=1, bitorder="little")[:, s.positive[0]]
    np.testing.assert_array_equal(np.flatnonzero(z), [1+c.areas[-1].write-3])
    # Check a physical reference run on all cells of the expanded graph.
    slow = c.graph.reference()
    answer = np.stack([slow.step(x) for x in u[:2*c.period]])
    np.testing.assert_array_equal(current.spikes()[:len(answer)], answer)


def test_material_and_timing(tmp_path):
    rows = dict(labels=np.arange(8), rows=np.arange(8), subjects=np.ones(8),
                samples=np.ones((8, 1, 784), np.uint8))
    meta = dict(name="fashion", train=4, development=4)
    meta.update({k+"_sha256": sha256(x).hexdigest() for k, x in rows.items()})
    np.savez(tmp_path/"rows.npz", **rows)
    material(tmp_path, meta, True)
    for name in rows:
        corrupted = deepcopy(rows)
        corrupted[name][-1] += 1
        np.savez(tmp_path/"rows.npz", **corrupted)
        with pytest.raises(ValueError):
            material(tmp_path, meta, True)
    left = dict(train=4, n=8, clock=1, period=56, keep=[0, 1, 2, 3, 4, 6, 7], areas=[dict(fresh=False)])
    right = {**left, "areas": [dict(fresh=True)]}
    timing(left, right, meta, True)
    for name in ("clock", "period", "keep", "train", "n"):
        with pytest.raises(ValueError):
            timing(left, {**right, name: -1}, meta, True)


def test_saturation_neutrality_and_erasure():
    ax = np.array([[0, 1], [0, 1]])
    train, horizon, bound = 8, 13, 2
    os = np.ones((horizon, 2), np.int8)
    vs = os.copy()
    delta = np.zeros_like(os)
    # First contact already at the upper wall. On period 6 the changed
    # input has no instruction. Only cell 0 receives a payment on period 7.
    delta[:2, 0] = 1
    delta[5, 1] = -1
    vs[6:8, 0] *= -1
    delta[7, 0] = 1
    delta[8:12, 0] = -1
    k = choose(os, vs, delta, ax, train)
    assert k == 7 and choose(os, os, delta, ax, train) is None
    for base in ("old", "last"):
        a, b = (f"{base}.{v}" for v in ("old", "last"))
        i, j = (desired(role, k, horizon) for role in (a, b))
        assert not i[k] and j[k]
        np.testing.assert_array_equal(np.flatnonzero(i != j), [k])
        (x, y, u), (r, s, v) = (terminal_states(os, vs, delta, ax, role, k, bound, range(horizon))
                                  for role in (a, b))
        np.testing.assert_array_equal(x[:k+1], r[:k+1])
        np.testing.assert_array_equal(u[6], u[5])
        np.testing.assert_array_equal(u[7]-v[7], [[1, 0], [0, 0]])
        assert y[7, 0] < s[7, 0] and x[8, 0] > r[8, 0]
        np.testing.assert_array_equal(u[11], v[11])
        np.testing.assert_array_equal(x[12:], r[12:])


def test_signed_hybrid_and_corrupt_evaluation(tmp_path):
    from frontier_lab.local_learning.design import Material
    from frontier_lab.local_learning.run import acquire, sources, write
    from frontier_lab.local_learning.exchange import experiment
    from frontier_lab.local_learning.score import load

    seed, n, t = 536, 22, 18
    rng = np.random.default_rng(seed)
    raw = rng.binomial(1, .13, size=(n, 50, 140)).astype(np.uint8)
    labels = rng.integers(20, size=n)
    rows = dict(labels=labels, rows=np.arange(n), subjects=np.arange(n), samples=raw)
    meta = dict(name="shd", train=t, development=n-t, seed=seed, task="associate")
    meta.update({k+"_sha256": sha256(x).hexdigest() for k, x in rows.items()})
    data = Material(raw, labels, rows["subjects"], rows["rows"], t, meta)
    write(tmp_path/"material.json", meta)
    write(tmp_path/"run.json", dict(sources=sources()))
    np.savez(tmp_path/"rows.npz", **rows)
    for v in ("old", "last"):
        acquire(tmp_path/f"3-{v}", "associate", "shd", seed, 3, v, data)
    experiment(tmp_path, tmp_path/"interventions")
    result = load(tmp_path/"interventions/result.json")
    assert result["k"] == 13
    assert all(r["queries"]["changed"] > 0 for r in result["effects"].values())
    labels[-1] = (labels[-1]+1) % 20
    np.savez(tmp_path/"rows.npz", **rows)
    with pytest.raises(ValueError, match="changed labels"):
        experiment(tmp_path, tmp_path/"tampered")
