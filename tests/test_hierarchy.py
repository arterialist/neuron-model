"""Counterexamples, causal timing and exact current audits for a local hierarchy."""
from itertools import product

import numpy as np
import pytest

from neuron.streams.graph import Cell, Graph
from neuron.streams.hierarchy import (
    CONTROLS, PERIOD, OUTCOME, THRESHOLD, Layout, hierarchy, population_code, presentation,
)


def build(seed, case="intact", fresh=(True, False, True), always=False, cut=None):
    cfg = (Layout(9, 5, .125, .25, 3), Layout(7, 6, 1/16, .25, 4),
           Layout(6, 7, .25, .375, 5, 3), Layout(8, 6, .125, .25))
    return hierarchy(5, cfg, population_code(4, 8, 841), seed,
                     fresh=fresh, case=case, cut=cut, observed_always=always)


def signals(seed, n=25):
    rng = np.random.default_rng(seed)
    x = rng.integers(2, size=(n, 5))
    y = np.eye(4, dtype=np.int64)[rng.integers(4, size=n)]
    y[:7] = np.eye(4)[[0, 0, 1, 2, 0, 0, 3]]
    y[[3, 5, n-2, n-1]] = 0
    return x, y


def run(c, x, y, trace=()):
    t = presentation(c, x, y, birth=True)
    return c.graph.compile().run(t.reshape(-1, t.shape[-1]), trace=trace)


def signed(packet, pair, *, required=True):
    a, b = (packet.spikes(p).astype(int) for p in (pair.on, pair.off))
    mask = np.ones(len(a), bool)
    phase = 1+pair.time
    mask[phase::PERIOD] = False
    assert not a[mask].any() and not b[mask].any()
    assert ((a+b) <= 1).all()
    if required:
        assert ((a+b)[~mask] == 1).all()
    return (a-b)[~mask]


def later(z):
    return np.concatenate((np.zeros_like(z[:1]), z[:-1]), axis=0)


def first_weights(c, layer):
    return np.array([[e.weight for e in c.graph.inputs[j][:-8:2]]
                     for j in layer.cells]) - .5


def oracle(c, x, y, p, always, cut):
    # Isolated stimulus-to-contact audit. The executable graph has already
    # completed its entire life before any arithmetic below is evaluated.
    np.testing.assert_array_equal(signed(p, c.source), 2*x-1)
    actual = (y @ c.code > 0).astype(int)
    np.testing.assert_array_equal(p.spikes(c.observed)[18::56], actual)
    ok = np.ones((len(y), 1), int) if always else y.any(1, keepdims=True)
    last = (2*actual-1 if c.case == "raw" else actual-later(actual))*ok*later(ok)
    requests = [signed(p, r.request, required=False) for r in c.areas]
    np.testing.assert_array_equal(requests[-1], last)
    states = [signed(p, r.early) for r in c.areas]
    repeats = [signed(p, r.late) for r in c.areas]
    for i, r in enumerate(c.areas[:-1]):
        drive = requests[-1 if c.case == "direct" else i+1]
        if c.case == "shift":
            drive = later(drive)
        if c.case == "cut" or i == cut:
            drive = np.zeros_like(drive)
        if c.case == "reverse":
            drive = -drive
        net = (drive[:, r.distal] * r.sign).sum(axis=2)
        own = states[i] > 0
        if c.case == "scramble":
            own = np.roll(own, -1, axis=1)
        if c.case == "uncoupled":
            own = np.zeros_like(own)
        threshold = (2, 2, 3)[i]
        want = np.sign(net) * (np.abs(net) + own >= threshold)
        np.testing.assert_array_equal(requests[i], want)
    assert c.decision == 15 < OUTCOME
    score = states[-1] @ (2*c.code.astype(int)-1).T
    choices = len(c.code)-1-score[:, ::-1].argmax(1)
    emitted = p.spikes(c.report)
    assert emitted.sum() == len(x)
    np.testing.assert_array_equal(emitted[16::56], np.eye(len(c.code))[choices])
    # Check every level before, during and after each write.
    cursor = 0
    for i, r in enumerate(c.areas):
        k = r.afferents.shape[1]
        assert r.query == 3+3*i and r.write == 24+8*i and r.revisit == 29+8*i
        n = len(r.cells)
        ports = 2*k+8
        rows = p.trace[:, cursor:cursor+n*ports].reshape(len(x), 56, n, ports, -1)
        cursor += n*ports
        a = first_weights(c, r)
        old = states[i-1] if i else 2*x-1
        new = repeats[i-1] if i else old
        addresses = r.afferents
        selected = new if r.fresh else old
        expected_bus = np.zeros((len(x), 56, old.shape[-1]), int)
        expected_bus[:, [r.query, r.write, r.write+4, r.revisit]] = np.stack(
            [old, selected, -selected, new], axis=1)
        observed = (p.spikes(r.bus.on).astype(int)-p.spikes(r.bus.off)).reshape(expected_bus.shape)
        np.testing.assert_array_equal(observed, expected_bus)
        before = old[:, addresses]
        learn = selected[:, addresses]
        after = new[:, addresses]
        for j, d in enumerate(requests[i]):
            tr = rows[j]
            first, plus, minus, final = tr[1+np.array([r.query, r.write, r.write+4, r.revisit])]
            assert (first[:, 0, 6:8] == [0, -1]).all()
            assert (final[:, 0, 6:8] == [0, -1]).all()
            for w, sign in ((plus, d), (minus, -d)):
                assert (w[:, 0, 5] == 2).all()
                assert (w[:, 0, 6] == 1).all()
                np.testing.assert_array_equal(w[:, 0, 7], sign != 0)
                np.testing.assert_array_equal(w[:, 0, 1], sign == 1)
                assert (w[:, -4::2, 8] == 1).all()
                assert (w[:, -3::2, 8] == 0).all()
            np.testing.assert_array_equal(first[:, :-8:2, 8], .5+a)
            np.testing.assert_array_equal(first[:, 1:-8:2, 8], .5-a)
            np.testing.assert_array_equal(first[:, 0, 11], (a*before[j]).sum(1))
            np.testing.assert_array_equal(plus[:, :-8:2, 9], learn[j] > 0)
            np.testing.assert_array_equal(minus[:, :-8:2, 9], learn[j] < 0)
            a = np.clip(a + r.gain*d[:, None]*learn[j], -.5, .5)
            np.testing.assert_array_equal(final[:, :-8:2, 8], .5+a)
            np.testing.assert_array_equal(final[:, 1:-8:2, 8], .5-a)
            np.testing.assert_array_equal(final[:, 0, 11], (a*after[j]).sum(1))
            np.testing.assert_array_equal(states[i][j] > 0, first[:, 0, 11] >= THRESHOLD)
            np.testing.assert_array_equal(repeats[i][j] > 0, final[:, 0, 11] >= THRESHOLD)
    assert cursor == p.trace.shape[1]


@pytest.mark.parametrize("case", [k for k in CONTROLS if k != "long"] + ["always", "single"])
def test_all_contacts(case):
    assert (PERIOD, OUTCOME, THRESHOLD) == (56, 16, 1/1024)
    x, y = signals(2927, n=12)
    always = case == "always"
    cut = 1 if case == "single" else None
    c = build(2927, case if case in CONTROLS else "intact", always=always, cut=cut)
    ports = [(j, s) for r in c.areas for j in r.cells for s in range(len(c.graph.inputs[j]))]
    p = run(c, x, y, ports)
    assert np.isfinite(p.trace).all()
    oracle(c, x, y, p, always, cut)


def test_two_intact_return_inputs_hide_the_basal_effect_until_one_is_cut():
    # A constructed wiring witness. Drive its single principal cell above
    # threshold. Choose the token order so return from bit 0 alone is -1.
    for seed, fresh in product((11, 23, 44, 77), (False, True)):
        cfg = (Layout(1, 1, .25, .125, 2), Layout(2, 1, .125, 0))
        c = hierarchy(1, cfg, np.eye(2, dtype=bool), seed, fresh=(fresh,))
        low, last = c.areas
        x = np.full((3, 1), first_weights(c, low)[0, 0] > 0)
        initial = int(low.sign[0, 0] < 0)
        y = np.array([[1-initial, initial], [initial, 1-initial], [0, 0]])
        assert last.request.time == 18 and low.request.time == 19
        tape = presentation(c, x, y, birth=True)
        brain = c.graph.compile()
        brain.run(tape[0])
        gate = [(cell, 0) for cell in (*low.request.on, *low.request.off)]
        remove = [(cell, k) for cell in (*low.request.on, *low.request.off) for k in (3, 4)]
        forks = [brain, brain.branch(), brain.cut_branch(gate), brain.cut_branch(remove),
                 brain.cut_branch(remove+gate)]
        data = tape[1:].reshape(2*56, -1)
        port = (low.cells[0], 0)
        full, copy, lost, reduced, double = [e.run(data, trace=[port]) for e in forks]
        np.testing.assert_array_equal(full.packed, copy.packed)
        np.testing.assert_array_equal(full.trace, copy.trace)
        np.testing.assert_array_equal(full.packed, lost.packed)
        np.testing.assert_array_equal(full.trace, lost.trace)
        for p in (full, reduced, double):
            np.testing.assert_array_equal(p.spikes(last.request.on)[19], y[1])
            np.testing.assert_array_equal(p.spikes(last.request.off)[19], y[0])
        np.testing.assert_array_equal(reduced.packed[:20], double.packed[:20])
        assert reduced.spikes(low.request.off)[20, 0] == 1
        assert not double.spikes(low.request.off).any()
        assert reduced.trace[1+low.revisit, 0, 11] == -.125
        assert double.trace[1+low.revisit, 0, 11] == .125
        # Time of payment alone determines whether the induced change
        # propagates as a wrong prediction or as the desired prediction.
        tick = 56+1+c.decision
        np.testing.assert_array_equal(reduced.spikes(c.report)[tick], y[int(fresh)])
        np.testing.assert_array_equal(double.spikes(c.report)[tick], y[1])


def test_sensory_transition_even_when_correct_and_no_payment_on_repetition():
    y = np.eye(2)[[0, 1, 1, 0, 0]]
    x = np.array([[1], [1], [0], [1], [0]])
    cfg = (Layout(2, 1, 1/16, .5),)
    c = hierarchy(1, cfg, np.eye(2, dtype=bool), 83, fresh=())
    top = c.areas[0]
    observed = run(c, x, y)
    opposite = run(c, 1-x, y)
    d = signed(observed, top.request, required=False)
    np.testing.assert_array_equal(d, signed(opposite, top.request, required=False))
    np.testing.assert_array_equal(d[1:], np.diff(y, axis=0))
    truth = signed(observed, top.early) > 0
    reverse = signed(opposite, top.early) > 0
    assert np.all(truth != reverse)
    assert ((truth == y) & (d != 0) | (reverse == y) & (d != 0)).any()
    assert ((truth != y) & (d == 0) | (reverse != y) & (d == 0))[1:].any()


def test_terminal_window_hazard_and_maximal_fan_in():
    # The first positive instruction leaves the second, negative one
    # eligible in the unmodulated cell. Include soma voltage saturation.
    k = 1024
    y = np.array([[0, 1], [1, 0]])
    for case in ("long", "intact"):
        cfg = (Layout(2, k, .125, .375),)
        c = hierarchy(k, cfg, np.eye(2, dtype=bool), 83, fresh=(), case=case)
        top = c.areas[0]
        x = np.tile(first_weights(c, top)[0] > 0, (2, 1))
        p = run(c, x, y, [(top.cells[0], i) for i in range(2)])
        first, second = p.trace[56+1+top.write+np.array([0, 4])]
        assert first[0, 11] > 1000 and first[0, 1] == 1
        assert second[0, 1] == 0 and second[0, 2] == 56+1+top.write
        if case == "long":
            assert second[0, 5] >= 4 and second[:, 8].sum() == 1.25
        else:
            assert second[0, 5] == 2 and second[:, 8].sum() == 1


def test_future_observation_has_no_anticipatory_effect():
    c = build(302)
    x, y = signals(258)
    frames = presentation(c, x, y, birth=True)
    a = c.graph.compile()
    m = [(z.cells[0], k) for z in c.areas for k in range(6)]
    whole = a.run(frames.reshape(-1, frames.shape[-1]), trace=m)
    b = c.graph.compile()
    b.run(frames[:4].reshape(-1, frames.shape[-1]))
    u = b.branch()
    base = b.run(frames[4], trace=m)
    variant = frames[4].copy()
    variant[17, 5:-1] = np.roll(variant[17, 5:-1], 1)
    changed = u.run(variant, trace=m)
    for key in ("packed", "trace"):
        v = getattr(base, key)
        np.testing.assert_array_equal(v, getattr(whole, key)[4*56:5*56])
        np.testing.assert_array_equal(v[:17], getattr(changed, key)[:17])
    assert not np.array_equal(base.packed[17], changed.packed[17])


def test_bad_geometry_and_inputs():
    cfg = (Layout(2, 1, .25, .125, 2), Layout(2, 1, .125, 0))
    code = np.eye(2, dtype=bool)
    for kwargs in (dict(fresh=()), dict(fresh=(True,), cut=1),
                   dict(fresh=(True,), case="nonsense")):
        with pytest.raises(ValueError):
            hierarchy(1, cfg, code, 3, **kwargs)
    for p in (Layout(2, 1, .125, .125, 2, 1), Layout(1, 3, .125, .125, 2),
              Layout(1, 1, 0., .25, 2), Layout(1, 1, .3, .25, 4)):
        with pytest.raises(ValueError):
            hierarchy(1, (p, cfg[1]), code, 3, fresh=(False,))
    c = hierarchy(1, cfg, code, 3, fresh=(True,))
    for x, y, birth in (([.25], [0, 1], True), ([0, 1], [0], True),
                        ([0], [0, 1], .5), ([0], [1, 1], False)):
        with pytest.raises(ValueError):
            presentation(c, [x], [y], birth=birth)
    with pytest.raises(ValueError):
        hierarchy(1, (Layout(2, 1, .25, .125, 2, 2.25), cfg[1]), code, 3, fresh=(True,))
    with pytest.raises(ValueError):
        Graph().population("bad", 2, Cell(1., window_mod=float("inf")))


@pytest.mark.parametrize("width", [140, 512])
def test_continuous_prediction_and_independent_recipient(width):
    from neuron.streams.event_hierarchy import forecasting
    k = 35 if width == 140 else 32
    cfg = (Layout(18, 11, .0625, .125, 5), Layout(k, 13, .125, .25))
    f = forecasting(width, cfg, 6007, fresh=(True,))
    rng = np.random.default_rng(6007)
    x = (rng.random((17, width)) < .058)*3
    if width == 140:
        events = x.reshape(17, 35, 4).any(2)
    else:
        events = x.reshape(17, 2, 4, 4, 4, 4).any((3, 5)).reshape(17, -1)
    a = f.cortex
    p = a.graph.compile().run(f.exposures(x, birth=True))
    np.testing.assert_array_equal(p.spikes(f.present)[17::56], events)
    np.testing.assert_array_equal(p.spikes(a.observed)[18::56], events)
    history = events.copy()
    for cells in f.recent:
        history = later(history)
        np.testing.assert_array_equal(p.spikes(cells)[1::56], history)
    z = signed(p, a.areas[-1].early) > 0
    np.testing.assert_array_equal(p.spikes(f.absent)[18::56], z & ~events)
    np.testing.assert_array_equal(p.spikes(f.unexpected)[18::56], ~z & events)
    np.testing.assert_array_equal(p.spikes(f.mismatch)[19::56], z != events)
    assert p.spikes(f.mismatch).sum() == (z != events).sum()
    assert a.areas[-1].early.time + 1 < 16
    cuts = [(cell, 1) for cell in f.unexpected] + [(cell, 2) for cell in f.absent]
    b = a.graph.compile().cut_branch(cuts).run(f.exposures(x, birth=True))
    np.testing.assert_array_equal(p.spikes(range(f.unexpected.start)),
                                  b.spikes(range(f.unexpected.start)))
    assert p.spikes(f.mismatch).any() and not b.spikes(f.mismatch).any()


@pytest.mark.parametrize("width", [140, 512, 784])
def test_recording_notches_and_no_label_leak(width):
    from neuron.streams.event_hierarchy import conditioning
    cfg = (Layout(8, 7, .125, .25, 3), Layout(8, 8, .25, .125))
    f = conditioning(width, cfg, population_code(4, 8, 814), 6017, fresh=(True,))
    n = 5
    c = f.cortex
    x = (np.random.default_rng(63).random((n, f.frames, width)) < .057)*200
    y = np.array([0, 2, 2, -1, -1])
    seq = f.exposures(x, y, birth=True)
    np.testing.assert_array_equal(f.exposures(x, y.astype(np.int8), birth=True), seq)
    np.testing.assert_array_equal(f.exposures(x[:3], y[:3].astype(np.uint8), birth=True),
                                  seq[:3*c.period])
    p = c.graph.compile().run(seq)
    idx = f.clock_tick + c.period*np.arange(n)
    np.testing.assert_array_equal(np.flatnonzero(p.spikes([c.clock])[:, 0]), idx)
    if width == 784:
        z = x[:, 0] > 127
    elif width == 140:
        z = x.astype(bool).reshape(n, 10, 5, 35, 4).sum((2, 4)).reshape(n, -1) >= 2
    else:
        z = x.astype(bool).reshape(n, 10, 5, 2, 8, 2, 8, 2).sum((2, 5, 7)).reshape(n, -1) >= 2
    np.testing.assert_array_equal(p.spikes(c.source.on)[idx+1], z)
    assert p.spikes(c.source.on).sum() == z.sum()
    np.testing.assert_array_equal(p.spikes(c.observed)[idx+17], c.code[y] & (y[:, None] >= 0))
    assert p.spikes(c.report).sum() == n
    assert (p.spikes(c.report)[idx+c.decision].sum(1) == 1).all()
    assert c.decision < OUTCOME
    altered = f.exposures(x, [0, 3, 2, -1, -1], birth=True)
    q = c.graph.compile().run(altered)
    first_difference = np.flatnonzero((p.packed != q.packed).any(1))[0]
    assert first_difference == idx[1]+16
    with pytest.raises(ValueError):
        f.exposures(x, [4, 0, 0, 0, 0], birth=True)
