"""Excluded electrical fixtures. No benchmark or synthetic challenge seeds."""
import numpy as np
import pytest

from neuron.streams.overlap import (CASES, ETA, HORIZONS, LEVELS, LIMIT, PERIOD, OverlapStream,
                                    overlap)


def history(n):
    return np.random.default_rng(7019).integers(2, size=(n, 4), dtype=np.int8)


def encode(bits, code):
    # Independent equalities on the raw bits. No detector or port IDs.
    a, b, c = map(int, bits[:3])
    ab, ac, bc = a+2*b, a+2*c, b+2*c
    triplet = ab+4*c
    return {"A": (ab, ac), "B": (ab, bc), "C": (ac, bc), "full": (triplet, triplet),
            "four": (ab, ac, bc, a)}[code]


def count(tape, h, code, levels, variant):
    field = [encode(row, code) for row in tape]
    marks = []
    for t, cue in enumerate(field):
        num, den = len(cue), 2*len(cue)
        for i in range(t-h+1):
            address = field[i]
            if variant == "reroute":
                idx = sum(int(tape[i, b]) << b for b in range(3))
                idx = {0: 2, 2: 4, 4: 0}.get(idx, idx)
                address = encode([(idx >> b) & 1 for b in range(3)], code)
            common = sum(a == b for a, b in zip(cue, address, strict=True))
            num += 2*common*int(tape[i+h, 0 if variant == "shifted" else 3])
            den += 2*common
        marks.append((2*num*levels+den)//(2*den))
    return np.array(marks)


@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("code", ("A", "B", "C", "full", "four"))
@pytest.mark.parametrize("levels", LEVELS)
def test_stream_equations(h, code, levels):
    x = history(47)
    brain = OverlapStream(code, h, levels)
    g = brain.anatomy
    act = brain.run(x)
    times = np.arange(len(x))*PERIOD
    reports = act.spikes(g.report)
    n = count(x, h, code, levels, "intact")
    expected = np.zeros_like(reports)
    expected[times+6] = np.arange(levels) < n[:, None]
    np.testing.assert_array_equal(reports, expected)
    for reader, out in ((g.above_half, n > levels//2), (g.high, n >= 3*levels//4)):
        np.testing.assert_array_equal(np.flatnonzero(act.spikes([reader])), times[out]+7)
    np.testing.assert_array_equal(act.spikes(g.triplets).sum(1).nonzero()[0], times+2)
    np.testing.assert_array_equal(act.spikes(g.triplets)[times+2],
                                  np.eye(8)[x[:, :3] @ [1, 2, 4]])
    for cells, offset in ((g.addresses, 1), (g.repeat, 2)):
        spikes = act.spikes(cells)
        num = np.zeros(len(spikes))
        num[times[h:]+offset] = num[times+offset+2] = len(encode(x[0], code))
        np.testing.assert_array_equal(spikes.sum(1), num)
        np.testing.assert_array_equal(spikes[times[h:]+offset], spikes[times[:-h]+offset+2])
    # Credit and read reach identical local contact IDs.
    for dst in g.evidence:
        assert [edge.src for edge in g.graph.inputs[dst][:-2]] == list(g.repeat)


@pytest.mark.parametrize("case", CASES)
def test_controls(case):
    x = history(85)
    brain = OverlapStream("four", 4, 16, case)
    g = brain.anatomy
    act = brain.run(x, trace=[(dst, i) for dst in g.evidence for i in [0, 14, 15]])
    reported = act.spikes(g.report)[6::PERIOD].sum(1)
    ideal = count(x, 4, "four", 16, case)
    if case in ("full_mod", "frozen", "no_echo"):
        assert np.all(reported == 8)
        assert len(np.unique(ideal)) > 1
    elif case == "severed":
        assert not np.any(reported)
        np.testing.assert_array_equal(act.spikes(g.evidence)[5::PERIOD].sum(1), ideal)
        assert not act.spikes([g.above_half, g.high]).any()
    elif case == "late":
        assert np.any(reported != ideal)
        assert np.any(act.trace[:, 2::3, 8] > 0)
    else:
        np.testing.assert_array_equal(reported, ideal)
        if case in ("reroute", "shifted"):
            assert np.any(ideal != count(x, 4, "four", 16, "intact"))
    if case != "late":
        assert (act.trace[:, 1::3, 8] == 1).all()
        assert (act.trace[:, 2::3, 8] == 0).all()
    assert np.isfinite(act.trace).all()


def test_local_credit_at_every_port():
    brain = OverlapStream("A", 20)
    x = history(51)
    g = brain.anatomy
    act = brain.run(x, trace=[(dst, i) for dst in g.evidence for i in range(10)])
    trace = act.trace.reshape(len(x)*PERIOD, 16, 10, 12)
    q = (np.arange(16)+.5)/16
    weight = np.broadcast_to(.5+ETA*(.5-q[:, None]), (16, 8)).copy()
    active = act.spikes(g.repeat)[4::PERIOD]
    for t, y in enumerate(x[:, 3]):
        at = t*PERIOD
        values = trace[at+3]
        assert np.all(values[:, :, 6] == int(t >= 20))
        np.testing.assert_array_equal(values[:, 0, 7], 1-q if y else q)
        if t >= 20:
            np.testing.assert_array_equal(values[0, :8, 9], active[t-20])
            weight += ETA*(y-q[:, None])*active[t-20]
        else:
            assert not values[:, :8, 9].any()
        assert np.all(values[:, 0, 1] == y)
        assert (trace[at+3:at+PERIOD, :, :8, 8] == weight).all()
        assert np.all(trace[at+5, :, 0, 6] == 1)
        assert np.all(trace[at+5, :, 0, 7] == 0)
        np.testing.assert_array_equal(trace[at+5, :, 0, 11], weight @ active[t])


def test_clone_with_pending_echo_and_future_independence():
    x = history(80)
    g = OverlapStream("C", 20, 64)
    selected = [(i, 2) for i in g.anatomy.evidence]
    prefix = g.run(x[:38], trace=selected)
    clone = g.engine.branch()
    y = np.column_stack([x[38:], np.zeros(len(x)-38)])
    first = clone.run(y, PERIOD, trace=selected)
    second = g.run(x[38:], trace=selected)
    np.testing.assert_array_equal(first.packed, second.packed)
    np.testing.assert_array_equal(first.trace, second.trace)
    x[38:] ^= 1
    other = OverlapStream("C", 20, 64).run(x, trace=selected)
    np.testing.assert_array_equal(prefix.packed, other.packed[:38*PERIOD])
    np.testing.assert_array_equal(prefix.trace, other.trace[:38*PERIOD])
    assert not np.array_equal(second.packed, other.packed[38*PERIOD:])


@pytest.mark.parametrize("y", (0, 1))
def test_horizon_and_interior(y):
    stream = OverlapStream("A")
    g = stream.anatomy
    dst = g.evidence[0 if y else -1]
    for _ in range(LIMIT//512):
        packet = stream.run(np.tile([0, 0, 0, y], (512, 1)), trace=[(dst, 0)])
        assert np.isfinite(packet.trace).all()
    q = 1/32 if y else 31/32
    w = packet.trace[-1, 0, 8]
    assert w == .5+ETA*(.5-q+(LIMIT-1)*(y-q))
    assert .2 < w < .8
    with pytest.raises(ValueError):
        stream.run(history(1))


def test_guardrails():
    stream = OverlapStream()
    for x in ([0, 1, 1, 0], [[1, 2, 0, 1]], [[np.nan, 0, 0, 1]], [[1, 0, 1]]):
        with pytest.raises(ValueError):
            stream.run(x)
    for arg in (dict(levels=8), dict(horizon=True), dict(code="unknown"), dict(case="bad")):
        with pytest.raises(ValueError):
            overlap(**arg)
    assert stream.engine.tick == 0
