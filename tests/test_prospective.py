"""Causal checks on all-candidate reads in isolated synthetic graphs."""
import numpy as np
import pytest

from formal.verify_streams import reference, sparse, tensor
from neuron.streams.competition import oscillator
from neuron.streams.graph import Graph
from neuron.streams.prospective import prospective

P = 24
K = 3
A = 2
C = 2


def fixture(*, extra=True, extra_time=11, **kwargs):
    g = Graph()
    birth = g.sensors("birth", 1)[0]
    ctx = g.sensors("initial", K)
    imagined = g.sensors("next", K)
    motor = g.sensors("motor", A)
    target = g.sensors("target", C)
    terminal = g.sensors("terminal", 1)[0]
    clock = oscillator(g, "clock", birth, P)
    second = ((extra_time, imagined),) if extra else ()
    view = prospective(g, "ac", ctx, motor, target, clock, context_tick=5, motor_tick=17,
                       outcome_tick=2, period=P, extra_queries=second, boundaries=[(terminal, 0)],
                       **kwargs)
    return g, view


def inputs(n, seed):
    x = np.zeros((n, P, 1+K+K+A+C+1), np.float32)
    rng = np.random.default_rng(seed)
    x[0, 0, 0] = 1.
    index = np.arange(n)
    x[index, 5, 1+rng.integers(K, size=n)] = 1.
    x[index, 11, 1+K+rng.integers(K, size=n)] = 1.
    x[index, 17, 1+2*K+rng.integers(A, size=n)] = 1.
    x[index, 2, -3:-1] = rng.integers(2, size=(n, C))
    x[5::11, 5, :] = 0  # no prior context
    x[4::9, 17, :] = 0  # no executed movement
    x[2::7, 0, -1] = 1  # episode boundary
    return x


def flatten(x):
    return x.reshape(-1, x.shape[-1])


@pytest.mark.parametrize("seed", (11, 23, 44, 77))
@pytest.mark.parametrize("case", ({}, {"shift_credit": 1}, {"frozen": True}, {"drop_credit": True}))
def test_selected_credit_and_repeated_queries(seed, case):
    g, v = fixture(**case)
    n = 130
    x = inputs(n, seed)
    ports = [(i, p) for i in v.comparator for p in range(K+2)]
    act = g.compile().run(flatten(x), trace=ports)
    q = (np.arange(v.bins)+.5)/v.bins
    w = np.zeros((K, A, C, v.bins))+.5-q/4
    traces = act.trace.reshape(n, P, A, C, v.bins, K+2, -1)
    expected = np.zeros((2, n, P, A, C, v.bins))
    for t in range(n):
        if t and not (x[t, 0, -1] or case.get("frozen") or case.get("drop_credit")):
            for prev in np.flatnonzero(x[t-1, 5, 1:1+K]):
                for motor in np.flatnonzero(x[t-1, 17, 1+2*K:1+2*K+A]):
                    a = (motor-case.get("shift_credit", 0)) % A
                    w[prev, a] = np.clip(w[prev, a]+(x[t, 2, -3:-1, None]-q)/4, 0, 1)
        np.testing.assert_array_equal(traces[t, 4, ..., :K, 8], np.moveaxis(w, 0, -1))
        for i, time in enumerate(v.times):
            for ctx in np.flatnonzero(x[t, time-3, 1+i*K:1+(i+1)*K]):
                expected[i, t, time] = (w[ctx] >= .5)
    np.testing.assert_array_equal(traces[..., K, 8], 1.)
    np.testing.assert_array_equal(traces[..., K+1, 8], 0.)
    for i, pop in enumerate(v.readouts):
        np.testing.assert_array_equal(act.spikes(pop).reshape(expected[i].shape), expected[i])
    assert (np.diff(expected, axis=-1) <= 0).all()
    # Later queries must never be echoed or change a subsequent real read.
    bare, first = fixture(extra=False, **case)
    other = bare.compile().run(flatten(x))
    np.testing.assert_array_equal(other.spikes(first.readouts[0]), act.spikes(v.readouts[0]))


def test_saturation_both_polarities_and_last_outcome():
    g, v = fixture()
    x = inputs(59, 931)
    x[:, 0, -1] = 0
    x[:, 5] = x[:, 17] = 0
    x[:, 5, 1] = x[:, 17, 1+2*K] = 1
    x[:, 2, -3:-1] = 1
    x[27:, 2, -3:-1] = 0
    act = g.compile().run(flatten(x), trace=[(i, 0) for i in v.comparator])
    w = act.trace[4::P, :, 8]
    assert w[54, 0] == .125 and w[57, 0] == 1/32
    assert (w[26, :C*v.bins] == 1).all() and (w[-1, :C*v.bins] == 0).all()
    immediate = act.spikes(v.levels(0, 0))[v.times[0]::P]
    assert immediate[0].sum() == 0 and immediate[1].sum() == 2
    assert immediate[26].sum() == 4 and immediate[-1].sum() == 0
    flip = x.copy()
    flip[27:] = 0.
    np.testing.assert_array_equal(act.packed[:27*P], g.compile().run(flatten(flip)).packed[:27*P])


def test_reject_overlap_and_timing():
    for when in (5, 21, 22):
        with pytest.raises(ValueError):
            fixture(extra_time=when)
    for params in (dict(eta=.75), dict(eta=0.), dict(bins=3), dict(eta=2**-60),
                   dict(eta=2**-30), dict(eta=.2)):
        with pytest.raises(ValueError):
            fixture(**params)


def test_contact_state_across_reference_ports():
    g, _ = fixture()
    x = flatten(inputs(16, 831))
    original = reference(g, x, False)
    for y, tol in ((reference(g, x, True), 1e-12), (sparse(g, x), 1e-12), (tensor(g, x), 1e-6)):
        np.testing.assert_allclose(y, original, atol=tol, rtol=0.)
        np.testing.assert_array_equal(y[:, :, 1:3], original[:, :, 1:3])
        np.testing.assert_array_equal(y[:, :, 9:], original[:, :, 9:])


def test_cancel_and_single_exposure():
    g, v = fixture()
    x = np.zeros((5, P, 1+2*K+A+C+1))
    x[0, 0, 0] = 1
    x[:, 5, 1] = x[:, 17, 1+2*K] = 1
    x[1, 2, -3] = 1
    x[2, 0, -1] = 1
    y = g.compile().run(flatten(x), trace=[(v.comparator[3], 0)])
    # The high threshold activates no output after one positive observation,
    # but the weight must still grow, survive a boundary and then depress.
    w = y.trace[4::P, 0, 8]
    np.testing.assert_array_equal(w[:4], np.array([9, 10, 10, 3])/32)
    assert not y.spikes(v.negative)[2*P:3*P].any()
    assert not y.spikes(v.positive)[2*P:3*P].any()


def test_overlap_or_failed_inhibition_invalidate_the_single_cue_law():
    g, v = fixture()
    m = g.compile()
    x = np.zeros((2, P, 1+2*K+A+C+1))
    x[0, 0, 0] = 1
    x[:, 5, 1] = 1
    x[0, 17, 1+2*K] = 1
    actual = m.branch().run(flatten(x))
    assert not actual.spikes(v.readouts[0]).any()
    extra = x.copy()
    extra[0, 5, 2] = 1
    assert m.branch().run(flatten(extra)).spikes(v.readouts[0])[8].all()
    t = P+4
    ports = [(v.comparator[0], 0)]
    y = m.branch().run(flatten(x), trace=ports)
    # A cut that removes the negative teaching signal destroys depression.
    z = m.cut_branch([(v.comparator[0], K+1)]).run(flatten(x), trace=ports)
    assert z.trace[t, 0, 8] - y.trace[t, 0, 8] == 1/32
    x[1, 2, -3] = 1
    positive = m.branch().run(flatten(x), trace=ports)
    # Removing ON inhibition of the OFF cell produces simultaneous teachers.
    broken = m.cut_branch([(v.negative[0], 0)]).run(flatten(x), trace=ports)
    assert positive.trace[t, 0, 8] != broken.trace[t, 0, 8]
