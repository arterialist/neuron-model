"""Held-out synthetic seeds for the local proof and the scoring observer."""
import numpy as np
import pytest

from frontier_lab.event_prediction.peak_study import (
    Counts, CHANNELS, PERIOD, sample, fixture, neural, analyze, surrounding, short_reference,
)
from frontier_lab.event_prediction.count_baselines import neighbors


def test_independent_counts_and_splits():
    for shape in ((6,), (2, 5, 4)):
        a = np.random.default_rng(931).random((128, int(np.prod(shape)))) < .5
        np.testing.assert_array_equal(surrounding(a, shape), neighbors(a, shape) >= 2)
        q = Counts(shape)
        early, late = q.extend(a[:23]), q.extend(a[23:])
        cue, current, high = Counts(shape).extend(a)
        for x, left, right in zip((cue, current, high), early, late, strict=True):
            np.testing.assert_array_equal(x, np.vstack([left, right]))
        for ch in range(a.shape[1]):
            for code in range(32):
                idx = np.flatnonzero(cue[:, ch] == code)
                if not len(idx):
                    continue
                k = np.r_[0, np.cumsum(a[idx[:-1]+1, ch])]
                p = (k+.5)/(1+np.arange(len(k)))
                bits = p[:, None] >= (np.arange(8)+.5)/8
                np.testing.assert_array_equal(bits.sum(1), current[idx, ch])
                np.testing.assert_array_equal(np.maximum.accumulate(bits.sum(1)), high[idx, ch])


def test_all_delays_and_broken_controls():
    x = sample(931)[:33]
    cue, current, high = Counts((CHANNELS,)).extend(x)
    assert np.any(current != high)
    for h in range(2, 42):
        a = fixture(h)
        out, _, _ = neural(a, x)
        analyze(out.packed, a, x, cue, high if h < 34 else current, h)
    with pytest.raises(AssertionError):
        analyze(out.packed, a, x, cue, high, h)
    broken = out.packed.copy()
    i = a.forecast.forecast[0]
    broken[PERIOD+7, i//8] ^= 1 << (i % 8)
    with pytest.raises(AssertionError):
        analyze(broken, a, x, cue, current, h)


def test_boundary_reference():
    assert set(short_reference()) == {33, 34}
