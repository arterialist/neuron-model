"""Electrical contracts. Analyses use public inputs and observed currents only."""

from itertools import product

import numpy as np
import pytest

from neuron.streams.contrast import (
    CASES, ETA, LIMIT, PAY, PERIOD, READ, ContrastStream, Link, contrast,
)


def delayed(x, age):
    z = np.zeros_like(x)
    z[age:] = x[:len(z)-age] if len(z) >= age else x[:0]
    return z


def expected(bits, link, rule, levels, case):
    """Independent count oracle at denominator 2*levels and gain scale four."""
    h, r = link.horizon, link.separation
    x, y = bits[:, link.source].astype(np.int64), bits[:, link.target].astype(np.int64)
    xp, yp = delayed(x, r), delayed(y, r)
    a = delayed(x, h)
    mature = (np.arange(len(bits)) >= h).astype(np.int64)
    k, n = (mature*y).cumsum(), mature.cumsum()
    z = x - xp
    if case == "reverse":
        z = -z
    if rule == "cue":
        contrast_x = a-delayed(a, r)
        signal, size = (contrast_x*y).cumsum(), contrast_x.cumsum()
    else:
        signal, size = (a*(y-yp)).cumsum(), np.zeros_like(k)
    if case in ("no_contrast", "common_cue"):
        signal[:] = size[:] = 0
    if case == "common_query":
        z[:] = 0
    if case in ("frozen", "no_instructor"):
        signal[:] = size[:] = k[:] = n[:] = 0
    cuts = np.arange(1, 2*levels, 2)
    tonic = levels*(2*k[:, None]+1)-(n[:, None]+1)*cuts
    signed = 2*levels*signal[:, None]-size[:, None]*cuts
    margin = 4*tonic+(1 if case == "half" else 4)*z[:, None]*signed
    return tonic, signed, margin


def check_response(s, data, link=0):
    a = s.anatomy
    b = a.banks[link]
    levels, case = a.levels, a.case
    probes = [(i, j) for i in b.evidence for j in range(8)]
    p = s.run(data, trace=probes)
    w = p.trace.reshape(len(data), PERIOD, levels, 8, -1)
    assert np.isfinite(w).all()
    assert w[..., 5].min() >= 2 and w[..., 5].max() <= 8
    # Start before maturity, then deliver the phase gate even at zero address.
    at = [*PAY, READ]
    gate = np.zeros((len(data), PERIOD))
    gate[:, at] = 1
    if case == "late":
        gate[1:, 2] = 1
    np.testing.assert_array_equal(w[:, :, :, 0, 6], np.repeat(gate[..., None], levels, -1))
    tonic, sign, margin = expected(data, b.link, a.rule, levels, case)
    read = w[:, READ]
    assert (read[:, :, :, 7] == 0).all()
    np.testing.assert_array_equal(w[:, READ-1, :, :, 8], read[..., 8])
    if case == "late":
        assert (w[1:, 2, :, 0, 8] == w[1:, 1, :, 0, 8]).all()
        assert (w[1:, 2, :, 0, 9] == 1).all()
        return p
    assert np.max(np.abs(read[:, :, :3, 8]-.5)) < .14
    np.testing.assert_array_equal(read[:, :, 0, 8], .5+ETA*tonic/(2*levels))
    k = (2 if case == "rename" else 1)
    weight = ETA*sign/(2*levels*(2 if case == "half" else 1))
    np.testing.assert_array_equal(read[:, :, k, 8], .5+weight)
    np.testing.assert_array_equal(read[:, :, 3-k, 8], .5-weight)
    np.testing.assert_array_equal(read[:, :, 0, 11], .5+ETA*margin/(8*levels))
    np.testing.assert_array_equal(read[:, :, 0, 1], margin >= 0)
    want = (margin >= 0) & (case != "no_report")
    out = p.spikes(b.reports).reshape(len(data), PERIOD, levels)
    np.testing.assert_array_equal(out[:, READ+1], want)
    assert out.sum() == want.sum()
    for neuron, minimum in ((b.eighth, levels//8), (b.half, levels//2)):
        raster = p.spikes([neuron]).reshape(len(data), PERIOD)
        np.testing.assert_array_equal(raster[:, READ+2], want.sum(axis=1) >= minimum)
        assert raster.sum() == raster[:, READ+2].sum()
    assert (w[:, :, :, [3, 6], 8] == 1).all()
    assert (w[:, :, :, [4, 5], 8] == 0).all()
    return p

@pytest.mark.parametrize("rule", ["cue", "outcome"])
@pytest.mark.parametrize("case", CASES)
def test_signed_contacts(rule, case):
    for seed, h, r in ((11, 1, 2), (23, 4, 4), (44, 4, 12), (77, 20, 40)):
        tape = np.random.default_rng(seed).integers(0, 2, (h+r+19, 2), dtype=np.uint8)
        tape[:4] = [[1, 1], [1, 0], [1, 0], [0, 1]]
        s = ContrastStream(2, [Link(0, 1, h, r)], rule, 8, case)
        p = check_response(s, tape)
        if case == "late" and h == 1:
            # OFF has an eligible recent tonic discharge, flipping its sign.
            ordinary = ContrastStream(2, [Link(0, 1, h, r)], rule, 8)
            dst = ordinary.anatomy.banks[0].evidence[0]
            normal = ordinary.run(tape, trace=[(dst, 0)])
            i = PERIOD+PAY[0]
            assert p.trace[i, 0, 2] == i-2
            assert p.trace[i, 0, 8] - normal.trace[i, 0, 8] == 2*ETA/16


def collision(h, plus):
    # Four repetitions. Each digit lasts 2h observations.
    def word(digits):
        return np.repeat(np.array(list(map(int, digits*4))), 2*h)
    y = np.r_[np.zeros(h), word("0110")]
    x = np.r_[word("0010" if plus else "1000"), np.zeros(h-1), 1]
    return np.column_stack((x, y)).astype(np.uint8)


@pytest.mark.parametrize("h", [1, 4, 20])
def test_all_prefix_collision(h):
    links = [Link(0, 1, h, 2*h)]
    for rule, case, end in (
        ("cue", "intact", [48, 16]), ("cue", "reverse", [16, 48]),
        ("cue", "half", [36, 28]), ("cue", "no_contrast", [32, 32]),
        ("cue", "common_cue", [32, 32]), ("cue", "common_query", [32, 32]),
        ("cue", "frozen", [32, 32]), ("cue", "no_report", [0, 0]),
        ("outcome", "intact", [32, 32]),
    ):
        histories, margins, weights, decisions = [], [], [], []
        for j in (0, 1):
            tape = collision(h, j == 0)
            s = ContrastStream(2, links, rule, 64, case)
            b = s.anatomy.banks[0]
            # Trace only the read tick of every comparator, holding the full
            # packed trajectory. Use bounded memory across the long stimulus.
            current, w, rasters = [], [], []
            for start in range(0, len(tape), 24):
                p = s.run(tape[start:start+24], trace=[(i, 1) for i in b.evidence])
                current.append(p.trace[READ::PERIOD, :, 11].copy())
                w.append(p.trace[READ::PERIOD, :, 8].copy())
                rasters.append(p.spikes([*b.reports, b.eighth, b.half]))
            spikes = np.concatenate(rasters).reshape(len(tape), PERIOD, -1)
            histories.append(spikes)
            margins.append(np.concatenate(current))
            weights.append(np.concatenate(w))
            decisions.append(int(spikes[-1, READ+2, -1]))
            assert spikes[-1, READ+1, :64].sum() == end[j]
            assert spikes.sum() == (spikes[:, READ+1, :64].sum()+spikes[:, READ+2, 64:].sum())
            assert spikes[-1, READ+2, -2] == (end[j] >= 8)
            _, _, delta = expected(tape, b.link, rule, 64, case)
            np.testing.assert_array_equal(margins[-1], .5+ETA*delta/512)
        assert decisions == [int(k >= 32) for k in end]
        if rule == "outcome":
            for group in (histories, margins, weights):
                np.testing.assert_array_equal(*group)
        if rule == "cue" and case == "intact":
            original = weights
        if case == "no_report":
            np.testing.assert_array_equal(original, weights)

def test_acute_rank_cut():
    h = 4
    s = ContrastStream(2, [Link(0, 1, h, 2*h)], "outcome", 64)
    b = s.anatomy.banks[0]
    tape = collision(h, True)
    s.run(tape[:-1])
    p = np.zeros((PERIOD, 3), np.float32)
    p[0, :2] = tape[-1]
    s.engine.run(p[:READ+2])
    copies = [s.engine.branch()]
    for k in (31, 32):
        assert s.anatomy.graph.inputs[b.half][k].src == b.reports[k]
        copies.append(s.engine.cut_branch([(b.half, k)]))
    a = p[READ+2:]
    packets = [stream.run(a, trace=[(b.half, 31)]) for stream in [s.engine, *copies]]
    np.testing.assert_array_equal(packets[0].packed, packets[1].packed)
    np.testing.assert_array_equal(packets[0].trace, packets[1].trace)
    assert [p.trace[0, 0, 11] for p in packets] == [32, 32, 31, 32]
    assert [p.spikes([b.half])[0, 0] for p in packets] == [1, 1, 0, 1]

def test_small_words_and_saturation():
    for h, n in ((1, 5), (2, 6)):
        for seq in product((0, 1), repeat=n):
            x = np.asarray(seq)[:, None]
            s = ContrastStream(1, [Link(0, 0, h, 2*h)], "outcome", 8)
            b = s.anatomy.banks[0]
            p = s.run(x, trace=[(b.evidence[0], 1)])
            w = p.trace[READ::PERIOD, 0, 8]
            assert (w >= .5).all() and (w <= .5+h*ETA).all()
            for i in range(n):
                latest = sum(seq[j]*seq[j+h] for j in range(max(0, i-2*h+1), i-h+1))
                assert w[i] == .5+latest*ETA
    x = np.asarray([0, 0, 0, 1, 1, 1, 1])[:, None]
    s = ContrastStream(1, [Link(0, 0, 2, 4)], "outcome", 8)
    b = s.anatomy.banks[0]
    p = check_response(s, x)
    assert p.spikes(b.reports)[-PERIOD+READ+1].sum() == 8
    assert p.trace[-PERIOD+READ, -8, 11] > .5

    y = np.asarray([[0, 1], [1, 0], [1, 0]])
    s = ContrastStream(2, [Link(0, 1, 1, 2)], "outcome", 8)
    b = s.anatomy.banks[0]
    p = check_response(s, y)
    assert p.spikes(b.reports)[-PERIOD+READ+1].sum() == 0
    assert p.trace[-PERIOD+READ, 0, 11] == .5-ETA*11/16


@pytest.mark.parametrize("rule", ["cue", "outcome"])
def test_inclusive_tie_and_maximum_ages(rule):
    assert (PERIOD, PAY, READ, ETA, LIMIT) == (48, (4, 14, 24, 34), 38, 2**-18, 36_000)
    s = ContrastStream(1, [Link(0, 0, 1, 2)], rule, 8)
    p = check_response(s, np.zeros((8, 1)))
    assert p.trace[-48+38, 0, 11] == .5
    assert p.trace[-48+38, 0, 1] == 1
    tape = np.zeros((90, 2))
    tape[[0, 20, 44, 64, 84], :] = 1
    check_response(ContrastStream(2, [Link(0, 1, 20, 64)], rule, 8), tape)


def test_eligibility_after_late_read():
    for case in ("intact", "late"):
        s = ContrastStream(2, [Link(0, 1, 1, 2)], "cue", 8, case)
        b = s.anatomy.banks[0]
        # q=13/16, two positive outcomes precede an OFF with both source
        # ages high. The late read has no direct Hebbian gain.
        p = s.run([[1, 0], [1, 1], [1, 1], [1, 0]],
                  trace=[(b.evidence[6], k) for k in range(8)])
        t = p.trace[-PERIOD:]
        assert t[2, 0, 1] == (case == "late")
        assert t[4, 0, 1] == 0
        assert t[4, 4, 8] == (13*ETA/16 if case == "late" else 0)
        assert t[34, 4, 8] == 0
        assert t[38, 1, 8] - t[0, 1, 8] == (26*ETA/16 if case == "late" else 0)
        assert t[38, 2, 8] == t[0, 2, 8]

def test_prefix_and_contract():
    links = [Link(0, 1, h, 2*h) for h in (1, 4, 20)]
    a = ContrastStream(2, links)
    b = ContrastStream(2, links)
    x = np.random.default_rng(1706).integers(2, size=(98, 2))
    monitor = [(k.evidence[3], j) for k in a.anatomy.banks for j in range(8)]
    pre = a.run(x[:67], trace=monitor)
    suffix = a.engine.branch()
    whole = b.run(np.concatenate([x[:67], 1-x[67:]]), trace=monitor)
    for k in ("packed", "trace"):
        np.testing.assert_array_equal(getattr(pre, k), getattr(whole, k)[:67*PERIOD])
    tail = a.run(x[67:])
    z = np.column_stack((x[67:], np.zeros(31)))
    np.testing.assert_array_equal(tail.packed, suffix.run(z, PERIOD).packed)
    for bad in ([[0, 2]], [[1]], [[0, np.nan]], [], np.zeros((LIMIT, 2))):
        with pytest.raises(ValueError):
            a.run(bad)
    assert a.engine.tick == len(x)*PERIOD
    for u in (Link(-1, 1, 1, 2), Link(0, 2, 1, 2), Link(0, 1, 0, 2), Link(0, 1, 1, 0)):
        with pytest.raises(ValueError):
            contrast(2, [u])
