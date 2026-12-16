import itertools

import numpy as np
import pytest

from neuron.streams.graph import Graph, Cell
from neuron.streams.competition import competition, exploratory_drive, oscillator, relay


@pytest.mark.parametrize("port", ["python", "native", "sparse"])
def test_signed_competition(port):
    g = Graph()
    x = g.sensors("drive", 8)
    pulse = g.sensors("pulse", 1)[0]
    votes = [[(x[2*i], 2), (x[2*i+1], -1)] for i in range(4)]
    win = competition(g, "test", votes, pulse)
    z = np.array(list(itertools.product([0, 1], repeat=8)))
    frames = np.column_stack((z, np.ones(len(z))))
    if port == "sparse":
        a = g.compile().run(frames, 3).spikes(win)
    else:
        net = g.reference(native=port == "native")
        a = np.stack([net.step(f if t == 0 else None) for f in frames for t in range(3)])[:, win]
    scores = z[:, ::2]*2 - z[:, 1::2]
    expected = 3 - np.argmax(scores[:, ::-1], axis=1)
    np.testing.assert_array_equal(a[2::3], np.eye(4)[expected])
    assert not a[::3].any() and not a[1::3].any()


@pytest.mark.parametrize("seed", [11, 23, 44, 77])
def test_birth_driven_competition(seed):
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    rhythm = oscillator(g, "sample", birth, 16)
    votes = exploratory_drive(g, "noise", birth, rhythm, 16, 12, np.random.default_rng(seed))
    pulse = relay(g, "pulse", [rhythm], 1)[0]
    win = competition(g, "decision", votes, pulse)
    x = np.zeros((2048, 1))
    x[0] = 1
    s = g.compile()
    run = s.run(x, 16)
    a = run.spikes(win)
    t = np.arange(len(a))
    np.testing.assert_array_equal(a.sum(axis=1), t % 16 == 4)
    assert np.all(a.sum(axis=0) > 65)
    assert not run.spikes(g.regions["noise.drive"])[t % 16 != 2].any()
    assert not g.compile().run(np.zeros((120, 1)), 16).packed.any()
    np.testing.assert_array_equal(g.compile().run(x, 16).packed, run.packed)


def test_cut_branch_removes_only_future_delivery():
    g = Graph()
    a, b = g.sensors("drive", 2)
    i = g.population("post", 1, Cell(.5))[0]
    g.connect(a, i, 1., delay=4)
    g.connect(b, i, 1., delay=0)
    s = g.compile()
    s.run([[1, 0], [0, 0], [1, 1]])
    sham = s.branch()
    replay = s.cut_branch([])
    partial = s.cut_branch([(i, 0)])
    severed = s.cut_branch([(i, 0), (i, 1)])
    x = np.zeros((6, 2))
    z = s.run(x)
    np.testing.assert_array_equal(z.packed, sham.run(x).packed)
    np.testing.assert_array_equal(z.packed, replay.run(x).packed)
    np.testing.assert_array_equal(z.spikes(i), [1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(partial.run(x).spikes(i), [1, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(severed.run(x).spikes(i), [0, 0, 1, 0, 0, 0])
    for bad in [[(a, 0)], [(i, 0)], [(i, 1), (i, 1)], [(i, 2)]]:
        with pytest.raises(ValueError):
            partial.cut_branch(bad)


def test_efferent_recall_and_opponent_signs():
    from neuron.streams.reafference import reafference
    g = Graph()
    stimuli = g.sensors("sense", 2)
    actions = g.sensors("fixture", 3)
    m = reafference(g, "test", actions, stimuli, period=16, motor_tick=7, recall_tick=4, bins=4)
    n = 80
    x = np.zeros((n, 16, 5))
    rng = np.random.default_rng(23)
    commands = rng.integers(0, 3, n)
    x[np.arange(n), 7, 2+commands] = 1
    for t in range(1, n):
        if commands[t-1] != 2:
            x[t, 0, (commands[t-1] + (t >= 40)) % 2] = 1
    r = g.compile().run(x.reshape(-1, 5))
    read = r.spikes(m.memory).reshape(n, 16, 3, 2, 4)
    output = r.spikes(m.predictor.forecast).reshape(read.shape)
    errors = [r.spikes(ids).reshape(n, 16, 2, 4) for ids in (m.positive, m.omission)]
    assert not output[:, np.arange(16) != 10].any()
    assert not read[:, np.arange(16) != 4].any()
    assert not any(e[:, np.arange(16) != 1].any() for e in errors)
    assert read.sum() and output.sum() and all(e.sum() for e in errors)
    old = np.zeros((3, 2, 4))
    p = np.zeros((3, 2))
    prior = np.zeros((2, 4))
    for t, a in enumerate(commands):
        np.testing.assert_array_equal(read[t, 4], old)
        target = x[t, 0, :2, None]
        np.testing.assert_array_equal(errors[0][t, 1], np.maximum(0, target - prior))
        np.testing.assert_array_equal(errors[1][t, 1], np.maximum(0, prior - target))
        if t:
            p[commands[t-1]] += (31/256) * (target[:, 0] - p[commands[t-1]])
        q = np.zeros_like(old)
        q[a] = p[a, :, None] >= ((np.arange(4)+.5)/4)
        np.testing.assert_array_equal(output[t, 10], q)
        old[a] = q[a]
        prior = q[a]
