"""Mechanism checks on a synthetic integer grid, outside all corpus panels."""
from itertools import product, permutations

import numpy as np

from frontier_lab.local_learning.survival import (both, partition, score_future,
                                                signed, transitions)


def final(state, path, bound):
    for p in path:
        state = max(-bound, min(bound, state+p))
    return state


def test_all_signed_histories():
    bank = [(0, 0), (-1, -1), (1, 1), (-1, 1), (1, -1)]
    paths = np.array(list(product(bank, repeat=5)), np.int8)
    p, q = paths.T
    for bound in (1, 2, 3):
        a, b, parts = both(p, q, bound)
        for name, (w, immediate, erased) in parts.items():
            backward = name == "latest_first"
            initial = coalesced = 0
            for j, pairs in enumerate(paths.tolist()):
                x, y = [list(seq) for seq in zip(*pairs)]
                assert final(0, x, bound) == a[j] and final(0, y, bound) == b[j]
                left, right = (x, y) if backward else (y, x)
                coalesced += final(bound, right, bound) == final(-bound, right, bound)
                for i in range(len(x)):
                    u = final(0, left[:i]+[x[i]], bound)
                    v = final(0, left[:i]+[y[i]], bound)
                    initial += abs(u-v)
                    expected = abs(final(u, right[i+1:], bound)-final(v, right[i+1:], bound))
                    assert w[i, j] == expected
            assert initial == immediate and erased == coalesced


def test_common_suffix_can_erase_or_preserve_with_equal_sum():
    assert final(-1, [1, 1, 1, -1, -1, -1], 2) == final(1, [1, 1, 1, -1, -1, -1], 2)
    assert final(-1, [1, -1]*3, 2) != final(1, [1, -1]*3, 2)
    # Two substitutions at the upper wall acquire different attributions
    # when their order changes. The whole difference is invariant.
    p, q = (np.array(x, np.int8)[:, None] for x in ([1, 1, -1, -1], [1, 1, 1, 1]))
    a, b, r = both(p, q, 2)
    assert (a.item(), b.item()) == (0, 2)
    assert r["earliest_first"][0][2].item() == 1
    assert r["latest_first"][0][2].item() == 0
    _, _, none = both(p, p, 2)
    assert all(initial == 0 and not w.any() for w, initial, _ in none.values())


def test_centering_against_enumerated_shuffles():
    rng = np.random.default_rng(947)
    axons = np.array([[1, 3], [2, 1], [3, 0]])
    code = np.eye(3, dtype=bool)
    training, held = np.array([0, 1, 0, 2, 1]), np.array([0, 1, 1, 0])
    x, v, test = [signed(rng.integers(2, size=(i, 4))) for i in (5, 5, 4)]
    d = np.diff(code[training].astype(np.int8), axis=0, prepend=code[[training[0]]])
    kw = dict(training=training, held=held, test=test, nclasses=3)
    a, b, info = partition(x, v, d, axons, 2, **kw)
    w = both(x[:, axons]*d[:, :, None], v[:, axons]*d[:, :, None], 2)[2]
    check = score_future(test, signed(code[held]), axons, b-a, .25)
    current = ((b-a)*test[:, axons]).sum(2)*.25
    margins = []
    for name, (width, _, _) in w.items():
        vals = []
        for order in permutations(held.tolist()):
            margins.append(np.mean(signed(code[list(order)])*current))
            vals.append(sum((width[i]*v[i, axons]*test[e, axons]).sum()
                            for i, k in enumerate(training) for e, c in enumerate(order) if c == k))
        assert info[name]["same_sum"] == vals[0]
        np.testing.assert_allclose(info[name]["random_sum"]/len(held), np.mean(vals))
    np.testing.assert_allclose(check["current"], margins[0])
    np.testing.assert_allclose(check["centered"], margins[0]-np.mean(margins))
    p = transitions(np.array([1, 2, 0]), np.array([0, 2, 1]), np.array([1, 0, 2]))
    assert (p["changed"], p["fixes"], p["harms"], p["both_wrong"]) == (3, 1, 1, 1)
