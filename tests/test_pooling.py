"""No stored events. Test fixed circuits against observer arithmetic and interventions."""
import numpy as np
import pytest

from frontier_lab.event_prediction.pool_audit import groups, observe, oracle
from neuron.streams.pooling import CASES, PERIOD, PoolStream, currents, pooling


def artificial(seed, width=8, length=443):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=(length, width), dtype=np.uint8)
    y[0] = 1
    y[7:80] = 0
    y[31:79, ::2] = 1
    y[103:235] = 1
    return y


@pytest.mark.parametrize("case", CASES)
def test_selector_is_direct_loss_minimizer(case):
    sample = artificial(962)
    p = pooling(*groups([0]*8, 967), case=case)
    run = PoolStream(p)
    ports = [(ids, 0) for ids in (p.fast.plastic[0], p.slow.plastic[-1],
                                   p.gates[-1], p.report[0])]
    z = run.run(sample, trace=ports)
    measured = observe(p, z, disconnected=case == "no_return")
    oracle(p, sample, measured, case)
    assert run.tick == PERIOD*len(sample) and np.isfinite(z.trace).all()
    if case == "intact":
        assert set(np.unique(measured.gates)) == set(range(5))
        for i, (eta, a) in enumerate(((31/256, 15/16), (511/65536, 255/256))):
            # The first birth sensor, the two instructed spikes and their neutral reads.
            t = z.trace[:, i]
            np.testing.assert_array_equal(t[2, [0, 1, 2, 6, 7, 8, 9, 10, 11]],
                                          [0, 1, 2, 1, 1, eta, 1, 1/16, 1/16])
            np.testing.assert_array_equal(t[4, [6, 7, 8, 9, 10, 11]],
                                          [1, 0, eta*a, 1, eta+1/16, eta+1/16])
        assert z.spikes(p.report).any()


def test_forecasts_are_causal_and_identical_after_chunking():
    y = artificial(971, length=214)
    p = pooling(*groups([0]*4+[1]*4, 941), bins=8)
    ports = [(cell, 0) for cell in (p.gates[0], p.slow.plastic[2], p.magnitude[1])]
    engine = PoolStream(p)
    unchanged = engine.branch().run(y, trace=ports)
    altered = y.copy()
    altered[107:] ^= 1
    modified = engine.branch().run(altered, trace=ports)
    first = engine.run(y[:107], trace=ports)
    second = engine.branch().run(y[107:], trace=ports)
    for key in ("packed", "trace"):
        same = getattr(unchanged, key)
        np.testing.assert_array_equal(same[:107*PERIOD], getattr(modified, key)[:107*PERIOD])
        np.testing.assert_array_equal(same, np.concatenate([getattr(v, key) for v in (first, second)]))
    assert not np.array_equal(modified.packed, unchanged.packed)


def test_cut_is_specific_to_transmission_and_teaching_is_separate():
    y = artificial(987)
    p = pooling(*groups([0]*8, 959), horizons=(1, 4, 20), bins=8)
    a = PoolStream(p)
    a.run(y[:50])
    b, c = a.branch(), a.branch(p.returns)
    teacher = a.branch(p.teacher)
    left, replay = a.run(y[50:]), b.run(y[50:])
    other = c.run(y[50:])
    lost = teacher.run(y[50:])
    np.testing.assert_array_equal(left.packed, replay.packed)
    for v in (p.fast.plastic, p.slow.plastic, p.fast.output, p.slow.output,
              p.magnitude, p.coincidence, p.gates):
        np.testing.assert_array_equal(left.spikes(v), other.spikes(v))
    live = observe(p, left)
    read = observe(p, other, disconnected=True)
    assert np.any(read.response != live.response)
    assert np.any(observe(p, lost).memory != live.memory)


def test_long_latency_stress_and_controls():
    sample = artificial(928, width=4, length=700)
    p = pooling(*groups([0]*4, 988), horizons=(32,), bins=16, window=16)
    z = PoolStream(p).run(sample)
    oracle(p, sample, observe(p, z))
    assert max(len(v) for v in p.graph.inputs) == 3073
    assert all(c.delay <= 63 for row in p.graph.inputs for c in row)


def test_irregular_anatomy_never_uses_focal_cell():
    probes = np.repeat(np.arange(3), [15, 22, 27])
    a, index = groups(probes, 940)
    assert len(index) == len(probes) and sum(map(len, a)) == len(probes)
    assert all(i not in a[z] and np.all(probes[list(a[z])] == probes[i])
               for i, z in enumerate(index))
    assert index != groups(probes, 942)[1]
    with pytest.raises(ValueError):
        groups([0, 0, 1], 945)
    for k in (dict(window=16, bins=32), dict(horizons=(0,)), dict(case="unknown"),
              dict(slots=5), dict(bins=17), dict(horizons=(1, 1))):
        with pytest.raises(ValueError):
            pooling(*groups([1]*8, 969), **k)
    with pytest.raises(ValueError):
        currents(np.full((2, 2), .25), True)
    with pytest.raises(ValueError):
        pooling([[0], [0]], [0, 1])


def test_python_native_and_sparse_states_with_pending_delays():
    from formal.verify_streams import reference, sparse
    g = pooling(((0,), (1,)), (1, 0), horizons=(1, 20), bins=2, slots=2, window=1).graph
    x = np.zeros((260, 3), np.float32)
    x[::PERIOD] = currents(artificial(915, width=2, length=26), True)
    original = reference(g, x, False)
    for got in (reference(g, x, True), sparse(g, x)):
        np.testing.assert_allclose(got, original, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(got[:, :, 1:3], original[:, :, 1:3])
        np.testing.assert_array_equal(got[:, :, 9:], original[:, :, 9:])


def _boundary_input(q, rate, step, length):
    v = []
    for _ in range(length):
        v.append(int(q > step))
        q = (q-rate*v[-1])/(1-rate)
    y = np.zeros((length, 2), dtype=np.uint8)
    y[:, 0] = v[::-1]
    y[-28:, 1] = 1
    return y


@pytest.mark.parametrize("numerator,mode,level,length,expected", [
    (3, 0, .5, 360, (1, 0)), (5, 1, .5, 5500, (0, 1)),
    (15, 0, .125, 360, (1, 1)), (15, 0, .375, 360, (1, 0)),
])
def test_read_threshold_rounding(numerator, mode, level, length, expected):
    # Inverse-designed histories from an independent numerical audit.
    y = _boundary_input(numerator/32, (31/256, 511/65536)[mode], level, length)
    p = pooling(((0,), (1,)), (1, 0))
    z = PoolStream(p).run(y, trace=[(p.fast.plastic[0], 0), (p.slow.plastic[0], 0)])
    actual = observe(p, z)
    diagnostics = {}
    oracle(p, y, actual, diagnostics=diagnostics)
    np.testing.assert_array_equal(diagnostics['state'][:,:,0], z.trace[2::PERIOD,:,8])
    target = (length-1, mode, 0, numerator//2)
    (row,) = (r for r in diagnostics["boundary"] if tuple(r[:4]) == target)
    assert tuple(row[-2:]) == expected
    if numerator == 15:
        assert not row[4]  # exact rational recurrence falls just short
        np.testing.assert_array_equal(actual.gates[-1, :, 1], 4)
        np.testing.assert_array_equal(actual.response[-1, :, 0], expected[-1])


def test_swap_only_magnitude_ports_preserving_all_pending_routes():
    y = artificial(955, width=16)
    args = groups([0]*8+[1]*8, 963)
    permutation = (2, 3, 0, 1)
    a = pooling(*args)
    b = pooling(*args, spread_order=permutation)
    assert a.graph.regions == b.graph.regions
    assert a.graph.cells == b.graph.cells
    assert a.returns == b.returns and a.teacher == b.teacher
    changes = 0
    for cell, (x, z) in enumerate(zip(a.graph.inputs, b.graph.inputs, strict=True)):
        for port, (left, right) in enumerate(zip(x, z, strict=True)):
            if left != right:
                assert cell in a.gates and port > 0 and port%3 == 0
                assert left.delay == right.delay and left.weight == right.weight
                assert left.src != right.src
                changes += 1
    assert changes == len(a.gates)*4*4*16*2
    x, z = (observe(p, PoolStream(p).run(y)) for p in (a, b))
    oracle(b, y, z, spread_order=permutation)
    np.testing.assert_array_equal(x.memory, z.memory)
    assert np.any(x.gates != z.gates)
    with pytest.raises(ValueError):
        pooling(*args, spread_order=(1, 1, 2, 3))
    with pytest.raises(ValueError):
        pooling(((0, 1), (2,)), (1, 1, 0), spread_order=(1, 0))


def test_tensor_spikes_on_small_delay_fixture():
    pytest.importorskip("torch")
    from formal.verify_streams import sparse, tensor
    g = pooling(((0,), (1,)), (1, 0), horizons=(1, 20), bins=2, slots=2, window=1).graph
    x = np.zeros((380, 3), np.float32)
    x[::PERIOD] = currents(np.random.default_rng(915).integers(0, 2, (38, 2)), True)
    a, b = sparse(g, x), tensor(g, x)
    np.testing.assert_array_equal(a[:, :, 1:3], b[:, :, 1:3])
    np.testing.assert_allclose(a, b, atol=2e-6, rtol=0)
