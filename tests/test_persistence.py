"""Unscored short histories to assess the write mechanism and electrode timing."""
import numpy as np
import pytest

from neuron.streams.persistence import (
    BINS, CASES, COPIES, FIRST, H, L, LAST, PERIOD, READ, REPORT, RESPONSE,
    PersistenceStream, persistence,
)


HIGH, LOW = "ABAAABBAAAA", "BBAAABAAAAA"
PAIR = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], dtype=np.uint8)
G = (range(4), range(4, 8))
CROSS = (1, 1, 1, 1, 0, 0, 0, 0)


def fixture(s, t="BA", start=0, shift=0, trailing=5):
    codes = s+t+"A"*trailing
    y = np.zeros((len(codes), 8), dtype=np.uint8)
    for j, c in enumerate(codes):
        y[j, :4] = (1, 1, 0, 0) if c == "A" else (0, 0, 1, 1)
    y[:len(s), 4:] = start
    y[len(s):len(s)+2, 4:] = np.roll(PAIR, shift, axis=1)
    return y


def clock(p, z, name):
    return z.spikes(p.regions[name]).reshape(-1, PERIOD, len(p.regions[name]))


def read(p, z):
    return clock(p, z, "forecast")[:, REPORT].reshape(-1, BINS, p.width).sum(1)


def address(p):
    return tuple((i, j) for i in p.regions["confidence"] for j in range(3)) + tuple(
        (i, j) for i in p.estimates[:8] for j in range(2))


def test_conditioning_by_history():
    p = persistence(G, CROSS)
    x = fixture(HIGH)
    y = fixture(LOW)
    np.testing.assert_array_equal(x.sum(1), y.sum(1))
    np.testing.assert_array_equal(x.sum(0), y.sum(0))
    i = len(HIGH)
    assert (x[i:] == y[i:]).all()
    for a, prior, decision in ((x, .5, 1), (y, .25, 0)):
        z = PersistenceStream(p).run(a, trace=address(p))
        mismatch = clock(p, z, "coincident")[:, :, 0]
        np.testing.assert_array_equal(np.argwhere(mismatch), [[5, 3], [i, 3]])
        np.testing.assert_array_equal(clock(p, z, "prediction")[i-1, 4, :4], [1, 1, 0, 0])
        assert z.trace[i*PERIOD+3, 0, 8] == prior
        assert not clock(p, z, "permission")[:i, :, 0].any()
        assert clock(p, z, "permission")[i, 4, 0] == decision
        assert read(p, z)[i, 4] == (10 if decision else 1)
        assert clock(p, z, "response")[i, RESPONSE, 4] == decision


@pytest.mark.parametrize("shift", range(4))
@pytest.mark.parametrize("start", (0, 1))
def test_equal_numbers_of_pairs_with_opposite_order(shift, start):
    p = persistence(G, CROSS)
    i = len(HIGH)
    x = fixture(HIGH, start=start, shift=shift)
    brain = PersistenceStream(p)
    brain.run(x[:i])
    outputs, binary, traces = [], [], []
    for suffix, order in (("BA", [1, 0]), ("AB", [0, 1])):
        b = brain.branch()
        y = fixture(HIGH, suffix, start, shift)[i:]
        z = b.run(y[:2], trace=address(p))
        np.testing.assert_array_equal(clock(p, z, "permission")[:, 4, 0], order)
        count = clock(p, z, "release")[:, :, 4:].sum(1)//2
        expected = np.asarray(order)[:, None]*15+1
        assert (count == expected).all()
        activity = clock(p, z, "instruction")[:, :, 4:].sum(1)
        np.testing.assert_array_equal(activity, expected*y[:2, 4:])
        assert activity.sum() == 34
        outputs.append(z.trace[PERIOD+READ-1, 14::2, 8].copy())
        binary.append(clock(p, z, "response")[1, RESPONSE, 4:])
        unchanged = b.branch().run(y[2:], trace=address(p))
        original = b.run(y[2:], trace=address(p))
        np.testing.assert_array_equal(unchanged.packed, original.packed)
        np.testing.assert_array_equal(unchanged.trace, original.trace)
        traces.append(original.trace[READ-1::PERIOD, 14::2, 8])
    targets = np.roll(PAIR, shift, axis=1)
    effect = (H-L)*(targets[0].astype(float)-targets[1])
    np.testing.assert_allclose(outputs[0]-outputs[1], effect, rtol=0, atol=3e-15)
    np.testing.assert_array_equal(np.array(binary)[:, effect != 0], targets[:, effect != 0])
    np.testing.assert_allclose(traces[0]-traces[1], effect*(1-L)**np.arange(1, 6)[:, None],
                               rtol=0, atol=3e-15)


def test_binary_asymmetry_follows_decoding():
    # Warm two opponent targets at opposite extremes. At most 2^-40 away
    # from either extreme by the time the donor test starts.
    values = []
    observed = []
    for case in ("intact", "tie_high"):
        p = persistence(G, CROSS, case=case)
        run = PersistenceStream(p)
        warmup = np.zeros((520, 8), dtype=np.uint8)
        warmup[:, 5] = 1
        run.run(warmup)
        # The donors start the probe with their original all-zero history.
        y = fixture(HIGH)
        y[:, 5] = 1
        y[len(HIGH), 5] = 0
        z = run.run(y, trace=address(p))
        values.append(read(p, z)[len(HIGH):, 4:6])
        observed.append(clock(p, z, "response")[len(HIGH):, RESPONSE, 4:6])
    np.testing.assert_array_equal(values[0], values[1])
    assert (values[0].sum(1) == 16).all()
    np.testing.assert_array_equal(observed[0][:, 0], [1, 1, 1, 0, 0, 0, 0])
    np.testing.assert_array_equal(observed[0][:, 1], [0, 0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(observed[0], 1-observed[1][:, ::-1])


def test_cut_projection_and_suffix():
    p = persistence(G, CROSS)
    y = fixture(HIGH)
    b = PersistenceStream(p)
    b.run(y[:len(HIGH)])
    tail = y[len(HIGH):]
    z = b.branch().run(tail, trace=address(p))
    altered = tail.copy()
    altered[1:] ^= 1
    t = b.branch().run(altered, trace=address(p))
    np.testing.assert_array_equal(t.trace[:PERIOD], z.trace[:PERIOD])
    np.testing.assert_array_equal(t.packed[:PERIOD], z.packed[:PERIOD])
    suppressed = b.branch(p.projections).run(tail, trace=address(p))
    np.testing.assert_array_equal(suppressed.spikes(range(p.regions["received"].start)),
                                  z.spikes(range(p.regions["received"].start)))
    assert read(p, suppressed)[0, 4] == 1 and read(p, z)[0, 4] == 10
    only_teach = b.branch(p.teachers).run(tail, trace=address(p))
    assert read(p, only_teach)[0, 4] == 0
    assert b.tick == PERIOD*len(HIGH)
    # A near-identical stimulation of only the opposite recipient
    # population cannot change the donors' error assessments.
    altered = tail.copy()
    altered[:, 4:] ^= 1
    t = b.run(altered, trace=address(p))
    np.testing.assert_array_equal(t.trace[:, :3], z.trace[:, :3])


@pytest.mark.parametrize("case", CASES)
def test_instruct_and_read(case):
    p = persistence(G, CROSS, case=case)
    x = np.random.default_rng(983).integers(2, size=(77, p.width))
    z = PersistenceStream(p).run(x, trace=address(p))
    permit = clock(p, z, "permission")[:, 4, p.routes]
    if case == "delayed":
        permit = np.vstack([np.zeros_like(permit[:1]), permit[:-1]])
    releases = clock(p, z, "release")
    assert releases[:, LAST:LAST+2].all()
    assert (releases[:, FIRST:LAST] == permit[:, None]).all()
    assert not releases[:, :FIRST].any() and not releases[:, LAST+2:].any()
    ordered = clock(p, z, "instruction")[:, FIRST:LAST+1:2]
    assert (ordered[:, :-1] == (x*permit*(case != "extra_decay"))[:, None]).all()
    assert (ordered[:, -1] == x).all()
    assert np.isfinite(z.trace).all()
    trace = z.trace.reshape(len(x), PERIOD, -1, 12)[:, :, 6::2]
    assert (trace[..., 9] == np.roll(releases, 1, axis=1)).all()
    assert (trace[:, READ, :, 6] == 1).all() and not trace[:, READ, :, 7].any()
    if case in ("no_counter", "mandatory", "frozen"):
        assert not permit.any()
    if case == "always":
        assert permit.all()
    if case in ("frozen", "no_teacher"):
        assert not read(p, z).any()
        return
    memory = np.zeros(p.width)
    for j, row in enumerate(x):
        extra = np.where(permit[j].astype(bool), COPIES-1, 0)
        prior = (1-L)**extra
        memory = prior*memory+(1-prior)*row*(case != "extra_decay")
        memory = (1-L)*memory+L*row
        np.testing.assert_allclose(trace[j, READ-1, :, 8], memory, rtol=0, atol=4e-15)
    thresholds = (np.arange(BINS)+.5)/BINS + 1/16
    actual = trace[:, READ-1, :, 8, None]+1/16
    np.testing.assert_array_equal(read(p, z), (actual >= thresholds).sum(-1))


def test_invalid_data_and_topology():
    for groups, dest in (((), ()), ((range(3),), range(3)),
                         ((range(4), range(4)), CROSS), (G, (0,)*8)):
        with pytest.raises(ValueError):
            persistence(groups, dest)
    with pytest.raises(ValueError, match="disjoint"):
        persistence((range(4),), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="disjoint"):
        persistence(G, (0, 1, 1, 1, 1, 0, 0, 0))
    with pytest.raises(ValueError):
        persistence(G, CROSS, case="new")
    stream = PersistenceStream(persistence(G, CROSS))
    for sample in (np.ones((0, 8)), np.array([2]*8)[None], np.ones((3, 9))):
        with pytest.raises(ValueError):
            stream.run(sample)
    assert stream.tick == 0
