"""Excluded electrical fixtures and detached arithmetic for hidden projection tests."""
from itertools import combinations

import numpy as np
import pytest

from frontier_lab.event_prediction.incidence import (
    check_redundancy, measurements, paths, recover, schedule,
)
from neuron.streams.interference import (
    LESIONS, MODES, PERIOD, afferents, deliver, interference, parity,
)


def ring():
    return tuple((j, (j+1) % 8) for j in range(8))


def truth(n, r, supports):
    return {(i, suffix): sum(i in col and set(suffix).isdisjoint(col) for col in supports)
            for i, suffix in schedule(n, r)}


@pytest.mark.parametrize("h", (1, 4, 20))
@pytest.mark.parametrize("mode", MODES)
def test_contiguous_chunks_and_noninterference(mode, h):
    p = interference(ring(), h, mode)
    x = np.random.default_rng(9521).integers(0, 2, (49, 4))
    x[17:24] = [0, 1, 0, 1]
    x[29:34] = [1, 0, 0, 0]
    trace = tuple((i, j) for i in p.evidence for j in (0, 6, 8, 9))
    whole = deliver(p.graph.compile(), x, start=0, trace=trace)
    engine = p.graph.compile()
    first = deliver(engine, x[:27], start=0, trace=trace)
    branch = engine.branch()
    suffix = deliver(engine, x[27:], start=27, trace=trace)
    alt = deliver(branch, 1-x[27:], start=27, trace=trace)
    assert not np.array_equal(suffix.packed, alt.packed)
    for field in ("packed", "trace"):
        joined = np.concatenate((getattr(first, field), getattr(suffix, field)))
        np.testing.assert_array_equal(joined, getattr(whole, field))
    assert not whole.spikes(p.report).reshape(len(x), PERIOD, -1)[:, np.arange(PERIOD) != 6].any()
    bins = whole.spikes(p.report)[6::PERIOD]
    np.testing.assert_array_equal(whole.spikes([p.any_response])[7::PERIOD, 0], bins.any(1))
    np.testing.assert_array_equal(whole.spikes([p.complete])[7::PERIOD, 0], bins.all(1))
    assert engine.tick == branch.tick == len(x)*PERIOD


def test_damaged_clock_or_values():
    p = interference(ring())
    stream = p.graph.compile()
    x = np.zeros((1, 4))
    deliver(stream, x, start=0)
    for start in (0, True, 1., 2, -1):
        with pytest.raises(ValueError):
            deliver(stream, x, start=start)
    stream.run(afferents(x, start=1))
    with pytest.raises(ValueError):
        deliver(stream, x, start=1)
    for v in (np.array([[1j, 0, 1, 0]]), x[:, :3], x[:0], 1+x+.001, x+np.nan):
        with pytest.raises(ValueError):
            afferents(v, start=0)
    with pytest.raises(ValueError):
        afferents(x, start=65536)


@pytest.mark.parametrize("lesion", LESIONS)
def test_clipping_signed_overwrite_excluded_fixture(lesion):
    h = 4
    p = interference(ring(), h, "quarter", lesion=lesion)
    rng = np.random.default_rng(9862)
    x = rng.integers(0, 2, size=(61, 4))
    x[9:30, :3] = [0, 1, 1]
    x[9+h:20+h, 3] = 1
    x[20+h:30+h, 3] = 0
    count = len(p.evidence)
    sites = [(i, j) for i in p.evidence for j in range(10)]
    z = deliver(p.graph.compile(), x, start=0, trace=sites)
    w = z.trace[3::PERIOD, :, 8].reshape(len(x), count, 10)
    assert (w[:, :, 8] == 1).all() and (w[:, :, 9] == 0).all()
    np.testing.assert_array_equal(w[:, :, :8], np.broadcast_to(w[:, :1, :8], w[:, :, :8].shape))
    r = np.zeros(8, int)+2
    cues = x[:, :3] @ np.array([1, 2, 4])
    active = np.array([[i in a for a in ring()] for i in range(8)])
    if lesion == "rename":
        active = active[:, ::-1]
    result = z.spikes(p.report)[6::PERIOD]
    for t, cue in enumerate(cues):
        if t >= h and lesion not in ("frozen", "no_echo"):
            label = x[t, 0 if lesion == "shifted" else 3]
            paid = cues[t-h]
            if lesion == "reroute" and paid < 2:
                paid = 1-paid
            r = np.clip(r+active[paid]*(2*label-1), 0, 4)
        np.testing.assert_array_equal(w[t, 0, :8]*4, r)
        expected = 0 if lesion == "severed" else r[active[cue]].sum()
        np.testing.assert_array_equal(result[t], np.arange(count) < expected)


def test_key_aliases_and_duplicate_releases():
    t = truth(8, 2, ring())
    assert measurements(8, 2, t.items()) == t
    for k in ((0., (1,)), (0, (True,)), (False, (1,)), (0, (1.,)), (0, (2, 1))):
        alt = t.copy()
        alt[k] = alt.pop((0, (1,)))
        with pytest.raises(ValueError):
            recover(8, 2, alt)
        with pytest.raises(ValueError):
            measurements(8, 2, alt.items())
    with pytest.raises(ValueError):
        measurements(8, 2, list(t.items())+[((0, ()), 2)])
    with pytest.raises(ValueError):
        recover(8, 2, {**t, (0, (1,)): True})


@pytest.mark.parametrize("n,r", ((1, 1), (2, 2), (5, 3), (8, 2), (8, 4), (10, 7)))
def test_edge_paths_and_identification(n, r):
    for i in range(3):
        code = []
        rng = np.random.default_rng(9592+i)
        for _ in range(r):
            order = rng.permutation(n)
            for block in np.array_split(order, int(rng.integers(1, n+1))):
                code.append(tuple(sorted(map(int, block))))
        t = truth(n, r, code)
        assert recover(n, r, t) == tuple(sorted(code))
        d = min(n, r.bit_length()+1)
        for edge, expected in t.items():
            seen = set()
            trial = list(paths(n, r, *edge))
            assert len(trial) == (d if len(edge[1]) == d-1 else n)
            for path in trial:
                assert seen.isdisjoint(path)
                seen.update(path)
                values = [t[k] for k in path]
                if len(values) > 1:
                    assert values[0]+values[1]-values[2] == expected
                else:
                    assert values == [expected]
        k = max(t, key=lambda key: len(key[1]))
        erased = dict(list(t.items())[d-1:])
        fixed, differences = check_redundancy(n, r, erased)
        assert fixed == t and len(differences) == d-1
        if d >= 3:
            broken = {**t, k: (t[k]+1) % (r+1)}
            with pytest.raises(ValueError):
                recover(n, r, broken)
            fixed, differences = check_redundancy(n, r, broken)
            assert fixed == t and differences == [(k, broken[k], t[k])]


def minimal_family(labels, sign):
    return [word for j in range(1, len(labels)+1) if j % 2 == sign
            for word in combinations(labels, j)]


@pytest.mark.parametrize("d", (3, 4, 5))
def test_distance_witnesses(d):
    r = 2**(d-2)
    for same_budget in (False, True):
        n = 2*d+1
        codes = []
        for sign in (0, 1):
            a = minimal_family(range(d), sign)
            b = minimal_family(range(d, d*2), 1-sign if same_budget else 0)
            codes.append(a+b+[(n-1,)]*r)
        assert (len(codes[0]) == len(codes[1])) == same_budget
        x, y = (truth(n, r, c) for c in codes)
        diff = [k for k in x if x[k] != y[k]]
        assert len(diff) == (2*d if same_budget else d)
        assert all(len(k[1]) == d-1 for k in diff)
        for table, code in zip((x, y), codes, strict=True):
            assert recover(n, r, table) == tuple(sorted(code))


@pytest.mark.parametrize("d", (3, 4))
def test_parity_pairs_lower_marginals_without_stimulation(d):
    x, y = (parity(d, sign) for sign in (0, 1))
    for count in range(1, d):
        for axes in combinations(range(8), count):
            def project(code):
                return sorted(tuple(i in col for i in axes) for col in code)
            assert project(x) == project(y)
    assert x != y
