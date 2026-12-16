"""Conformance, failure cases and counterfactual replay for single-clock graphs."""
import numpy as np
import pytest

from neuron.streams.graph import Graph, Cell, TRACE
from neuron.streams.prediction import TemporalStream, compensated_decay, doublets, temporal_graph


def compare(g, x, native, period=1):
    ref = g.reference(native=native)
    net = ref.network
    ports = [(i, s) for i, ins in enumerate(g.inputs) for s in range(max(1, len(ins)))]
    act = g.compile().run(x, period, trace=ports)
    outputs = act.spikes()
    assert np.isfinite(act.trace).all()
    for t, row in enumerate(outputs):
        out = ref.step(x[t//period] if t % period == 0 else None)
        np.testing.assert_array_equal(out, row)
        if native:
            e = net._rust_engine
            state = [[e.get_s(i), e.get_o(i), e.get_t_last_fire(i), e.get_f_avg(i), e.get_r(i),
                      e.get_t_ref(i), *e.get_m_vec(i), e.get_ui_info(i, s)] for i, s in ports]
        else:
            state = []
            for i, s in ports:
                n = net.network.neurons[i]
                state.append([n.S, n.O, n.t_last_fire, n.F_avg, n.r, n.t_ref, *n.M_vector,
                              n.postsynaptic_points[s].u_i.info])
        np.testing.assert_allclose(act.trace[t, :, :9], state, atol=1e-11, rtol=0, equal_nan=False)
    return act


@pytest.mark.parametrize("native", [False, True])
def test_recurrent_graded_and_delayed(native):
    g = Graph()
    a, b = g.sensors("stimulus", 2)
    u, v = g.population("plastic", 2, Cell(.75, eta=.125, rho=.5, refractory=3, tau=2.,
                                            gamma=(.5, .25), teaching_drop=.25, threshold_rise=.125))
    w = g.population("inhibitory", 1, Cell(.5))[0]
    g.connect(a, u, .25, delay=63, mod=(0., .5))
    g.connect(b, u, .75, release=.5, fixed=2.5)
    g.connect(v, u, .5, delay=4, mod=(1., 0.))
    g.connect(a, v, .5, release=0., mod=(0., 1.))
    g.connect(u, v, .5, fixed=.25)
    g.connect(b, v, 1., delay=1, fixed=.875)
    g.connect(u, w, 1.)
    g.connect(v, w, -1., delay=2)
    x = np.random.default_rng(23).integers(0, 5, (210, 2)) / 4
    act = compare(g, x, native)
    assert act.spikes().sum(axis=0).min() > 0
    # Delay carries the value at receipt, even if its synapse learns meanwhile.
    delay = Graph()
    a = delay.sensors("drive", 1)[0]
    i = delay.population("learn", 1, Cell(3., eta=.25))[0]
    delay.connect(a, i, .75, delay=63)
    x = np.zeros((65, 1))
    x[0] = 1.
    t = compare(delay, x, native).trace[:, 1]
    assert t[1, TRACE.index("weight")] == .5
    assert t[1, TRACE.index("potential")] == t[64, TRACE.index("current")] == .75
    assert not t[:64, TRACE.index("current")].any()


@pytest.mark.parametrize("native", [False, True])
def test_rate_saturation_then_silence_changes_plasticity(native):
    g = Graph()
    src = g.sensors("input", 10)
    j = g.population("learn", 1, Cell(.5, eta=.1))[0]
    for i, w in zip(src, [1., .2, .25] + [0.] * 7, strict=True):
        g.connect(i, j, w)
    x = np.zeros((326, 10))
    x[:320, 0] = 1
    x[322:324, 1] = 1
    x[323, 2] = 1
    a = compare(g, x, native)
    assert a.trace[323, 11, 3] == pytest.approx(.765625)
    assert a.trace[323, 11, 8] == pytest.approx(.3)
    assert a.spikes(j)[324] == 1


@pytest.mark.parametrize("r,weights", [(.8, [.1, .7]), (.5, [.5 - 2**-29]),
                                        (.9, [.1, .5, .3]), (.2, [.1, .3, -.2])])
def test_python_potential_order_at_ulp_threshold(r, weights):
    g = Graph()
    src = g.sensors("input", 1)[0]
    post = g.population("post", 1, Cell(r))[0]
    for w in weights:
        g.connect(src, post, w)
    compare(g, np.array([[1], [0]]), False)


def test_active_clone_has_no_observer_effect():
    g, _ = temporal_graph(2, bins=3)
    x = np.random.default_rng(77).integers(0, 2, (80, 3))
    x[1:, -1] = 0
    x[0, -1] = 1
    ports = [(i, s) for i, contacts in enumerate(g.inputs) for s in range(max(1, len(contacts)))]
    full = g.compile().run(x, 8, trace=ports)
    blocks = np.zeros((len(x)*8, 3))
    blocks[::8] = x
    left = g.compile()
    for start, end in zip([0, 3, 4, 5, 8, 9, 63, 182], [3, 4, 5, 8, 9, 63, 182, 640], strict=True):
        shadow = left.branch()
        act = shadow.run(blocks[start:end], trace=ports)
        np.testing.assert_array_equal(act.trace, full.trace[start:end])
        assert left.tick == start
        shadow.run(1 - blocks[start:end])
        np.testing.assert_array_equal(left.run(blocks[start:end]).packed, full.packed[start:end])
        assert left.tick == end


@pytest.mark.parametrize("native", [False, True])
def test_clock_impulse_and_echo(native):
    g, pc = temporal_graph(2, bins=4)
    x = np.random.default_rng(44).integers(0, 2, (24, 3))
    x[:, -1] = 0
    x[0, -1] = 1
    a = compare(g, x, native, period=8)
    np.testing.assert_array_equal(a.spikes(g.regions["sampler"])[:, 0], np.arange(192) % 8 == 1)
    cues = a.spikes(g.regions["temporal"]).reshape(24, 8, 2, -1)
    assert np.all(cues[:, 2].sum(axis=-1) == 1) and cues.sum() == 48
    assert not a.spikes(pc.forecast)[np.arange(192) % 8 != 5].any()


def test_malformed_input_is_atomic():
    g, pc = temporal_graph(2)
    s = g.compile()
    for bad in ([[0., 0., float("nan")]], [[0., -1., 0.]], [[1.]], [1., 1., 1.]):
        with pytest.raises(ValueError):
            s.run(bad)
    with pytest.raises(ValueError):
        s.run([[1., 1., 1.]], trace=[(pc.relay[0], 50)])
    assert s.tick == 0
    with pytest.raises(ValueError):
        temporal_graph(1, eta=.5, rho=3)
    for period in (5, 63):
        with pytest.raises(ValueError):
            temporal_graph(2, period=period)
    with pytest.raises(ValueError):
        g.connect(0, pc.relay[0], 1., delay=64)
    with pytest.raises(ValueError):
        g.connect(0, pc.relay[0], 1., mod=(0., np.inf))
    with pytest.raises(ValueError):
        g.connect(0, pc.plastic[0][0], -1.)


@pytest.mark.parametrize("reads", [1, 2, 4])
@pytest.mark.parametrize("history", [0, 1, 2])
def test_exposure_indexed_predictions(reads, history):
    bins, period, eta = 8, 8, 31/256
    stream = TemporalStream(3, history=history, bins=bins, reads=reads, period=period)
    pc = stream.predictor
    cells = pc.plastic[0]
    ports = [(i, j) for i in cells for j in range(2**history)]
    x = np.random.default_rng(11).integers(0, 2, (190, 3))
    a = stream.run(x, trace=ports)
    q = a.spikes(pc.forecast).reshape(len(x), period, 3, bins)
    np.testing.assert_array_equal(q[:, [0, 1, 2, 3, 4, 6, 7]], 0)
    states = a.trace.reshape(len(x), period, 3, 2**history, -1)
    assert np.all(states[:, 4:4+reads, :, :, 6] == 1)
    assert not states[:, 4:4+reads, :, :, 7].any()
    forecast = q[:, 5].sum(axis=-1)
    weights = np.zeros((3, 2**history))
    levels = (np.arange(bins) + .5) / bins
    for t in range(len(x)):
        code = (x[t] + (2*x[t-1] if t else 0)) % 2**history
        pair = np.arange(3), code
        expected = (weights[pair][:, None] >= levels).sum(axis=-1)
        np.testing.assert_array_equal(forecast[t], expected)
        np.testing.assert_allclose(states[t, 3, :, :, 8], weights, atol=2e-15, rtol=0)
        if t + 1 < len(x):
            weights[pair] = (1-eta)*weights[pair] + eta*x[t+1]
            np.testing.assert_array_equal(states[t+1, 2, :, 0, 7], x[t+1])
    assert abs((1-eta*compensated_decay(eta, reads))**(reads+1) - (1-eta)) < 5e-16


def test_schedule_causality_and_contamination_counterexample():
    # Directly driving a receptor again at +2 contaminates the forecast
    # with the teaching drive, even with eta=0. Reproduce the failure.
    g, pc = temporal_graph(1, frozen=True)
    bad = np.zeros((8, 2))
    bad[0] = 1
    bad[2, 0] = 1
    assert g.compile().run(bad).spikes(pc.forecast)[5].sum() == 8
    assert not g.compile().run(bad[:1], 8).spikes(pc.forecast).any()
    # A TemporalStream takes exactly one binary sample per fixed period.
    s = TemporalStream(1, frozen=True)
    with pytest.raises(ValueError):
        s.run(bad)
    with pytest.raises(ValueError):
        s.run(np.array([[.1]]))
    assert not s.run(np.ones((8, 1))).spikes(pc.forecast).any()
    x = np.random.default_rng(77).integers(0, 2, (96, 2))
    first = TemporalStream(2)
    assert first.run(x[:0]).packed.shape[0] == 0
    a = first.run(x[:39])
    b = first.run(x[39:])
    whole = TemporalStream(2).run(x)
    np.testing.assert_array_equal(np.concatenate((a.packed, b.packed)), whole.packed)
    x[39:] = 1 - x[39:]
    np.testing.assert_array_equal(TemporalStream(2).run(x).packed[:39*8], a.packed)


def test_pathway_lesions_and_displaced_target():
    x = np.ones((64, 1))
    for lesion in ["frozen", "drop_teaching", "drop_echo"]:
        s = TemporalStream(1, **{lesion: True})
        with_lesion = s.run(x)
        assert not with_lesion.spikes(s.predictor.forecast).any()
        assert with_lesion.spikes(s.graph.regions["temporal"]).sum() == len(x)
    # Explicitly wired single cue and target to test negative timing controls.
    g = Graph()
    cue, y = g.sensors("fixture", 2)
    pc = doublets(g, "forecast", [[cue]], [y])
    for d in (-1, 0, 1):
        y = np.zeros((500, 2))
        y[::10, 0] = 1
        y[7+d::10, 1] = 1
        out = g.compile().run(y).spikes(pc.forecast)
        assert out[-7].sum() == (8 if d == 0 else 0)
        assert not out[np.arange(500) % 10 != 3].any()


def test_coincidence_is_not_a_valid_forecast():
    # Two simultaneous cues on the same channel violate the exclusive-input
    # assumption. Both floors sum and generate a false lowest-bin forecast.
    g = Graph()
    a, b, y = g.sensors("fixture", 3)
    pc = doublets(g, "prediction", [[a, b]], [y])
    r = g.compile().run([[1, 1, 0]], 10, trace=[(pc.plastic[0][0], 0)])
    assert r.spikes(pc.forecast)[3].sum() == 1
    assert r.trace[2, 0, TRACE.index("M0")] == 2
    assert r.trace[2, 0, TRACE.index("weight")] == 0


@pytest.mark.parametrize("native", [False, True])
def test_static_mixed_fanin_and_clipping(native):
    """Vary the firing rules and delay order in one recurrent graph."""
    g = Graph()
    a, b, c = g.sensors("drive", 3)
    u, v = g.population("exact", 2, Cell(.5))
    z = g.population("high", 1, Cell(1000.01))[0]
    w = g.population("learn", 1, Cell(.375, eta=.125, rho=.0625, teaching_drop=.25,
                                     refractory=2, gamma=(0., .5), tau=2.))[0]
    g.connect(a, u, .25)
    g.connect(b, u, .25, delay=1)
    g.connect(w, u, 1., release=.5, delay=63)
    g.connect(u, v, -.5, delay=62)
    g.connect(v, v, .5, delay=5)
    g.connect(c, v, 1., delay=63)
    g.connect(a, z, 1., fixed=2**20 - 1)
    g.connect(b, z, -1., fixed=1 - 2**20)
    g.connect(v, z, 2**-16)
    g.connect(v, w, .5, delay=1)
    g.connect(u, w, .25, mod=(0., 1.))
    g.connect(a, w, .5, fixed=.5)
    x = np.random.default_rng(44).integers(2, size=(170, 3))
    r = compare(g, x, native)
    assert not r.spikes([z]).any()
    assert r.spikes([u, v, w]).sum(0).min() > 0
    assert set(np.unique(r.trace[:, 9, 0])) >= {-1000., 1000.}


def test_static_pending_cut_silence_and_duplicate_observers():
    g = Graph()
    a = g.sensors("drive", 1)[0]
    u = g.population("static", 1, Cell(.5))[0]
    g.connect(a, u, .75, delay=63)
    g.connect(a, u, -.25)
    probes = [(a, 0), (u, 1), (u, 0), (a, 0), (u, 0)]
    x = np.zeros((11_300, 1), np.float32)
    x[:8] = x[-100:-75] = 1.
    complete = g.compile().run(x, trace=probes)
    np.testing.assert_array_equal(complete.trace[:, :1], complete.trace[:, 3:4])
    np.testing.assert_array_equal(complete.trace[:, 2], complete.trace[:, 4])
    assert complete.trace[7000, 1, 3] == complete.trace[11000, 1, 3] > 0.
    assert complete.trace[1, 1, 0] == -.25
    net = g.compile()
    starts = [0, 1, 2, 8, 63, 64, 70, 96, 10800, 11211, len(x)]
    for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        if lo == 2:
            # The incoming axon may be cut. The pulse already in the
            # dendrite must survive, alongside the simultaneous inhibition.
            cut = net.cut_branch([(u, 0)])
            buf = cut.run(np.ones((72, 1)), trace=probes)
            np.testing.assert_array_equal(np.flatnonzero(buf.spikes([u])), [62])
            assert buf.trace[62, 1, -1] == .5
            assert not buf.trace[:, 2, 9:11].any()
        left, right = (net, net.branch()) if i % 2 else (net.branch(), net)
        obs = left.run(x[lo:hi], trace=probes)
        assert obs.trace.tobytes() == complete.trace[lo:hi].tobytes()
        assert obs.packed.tobytes() == right.run(x[lo:hi]).packed.tobytes()
        assert obs.packed.tobytes() == complete.packed[lo:hi].tobytes()


def test_static_large_integer_cancellation_and_fallback():
    g = Graph()
    a = g.sensors("input", 1)[0]
    u, v = g.population("targets", 2, Cell(2**-16))
    for i in range(4094):
        g.connect(a, u, 0., fixed=(-1 if i < 2047 else 1) * 2**20)
    g.connect(a, u, 2**-16)
    # Outside the exact domain. Reference order is (-big, small, big).
    # Reassociating the original port order gives a spurious spike.
    for x in (2**44, -(2**44), 2**-16):
        g.connect(a, v, 0., fixed=x)
    out = g.compile().run([[1.], [0.]], trace=[(u, 4094), (v, 2)])
    np.testing.assert_array_equal(out.spikes([u, v])[1], [1, 0])
    np.testing.assert_array_equal(out.trace[1, :, -1], [2**-16, 0.])
