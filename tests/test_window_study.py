import numpy as np
import pytest

from frontier_lab.event_prediction.window_study import (
    TICK, changed_rate, crossing_reference, fixture, observe, references, metrics,
)


def test_matched_gap_and_nonplastic_controls():
    y = np.zeros((3, 6), np.uint8)
    for intervention in ({}, {"read": False}, {"frozen": True}):
        early, late = [observe(fixture(h, **intervention), y) for h in (34, 33)]
        np.testing.assert_array_equal(early["completed_counts"], late["completed_counts"])
        w = [r["states"][47, :3] for r in (early, late)]
        if intervention.get("read", True):
            assert w[0][0, 5] < 34 and w[1][0, 5] > 33
        else:
            assert w[0][0, 5] == w[1][0, 5] == 34
        if intervention:
            np.testing.assert_array_equal(w[0][:, 8], w[1][:, 8])
            np.testing.assert_array_equal(early["readout"], late["readout"])
        else:
            np.testing.assert_array_equal((w[1][:, 8]-w[0][:, 8])/TICK, [2., 0., 1.])
            assert early["readout"][1, 0].sum() == 2
            assert late["readout"][1, 0].sum() == 4


def test_fixed_context_and_matched_thresholds():
    x = changed_rate(891)[0][:80].copy()
    for offset in (0, 1, -1, 64, -64):
        q = observe(fixture(41, constant=True, offset=offset), x)["readout"]
        np.testing.assert_array_equal(q, crossing_reference(x, offset))
    with pytest.raises(ValueError):
        fixture(42)
    with pytest.raises(ValueError):
        fixture(1)


def test_external_observers_respect_prefix_and_censoring():
    x, rate = changed_rate(891)
    y = x.copy()
    y[100:] = 1-y[100:]
    for key in ("ema", "raw"):
        a, b = [references(z, rate)[key] for z in (x, y)]
        np.testing.assert_array_equal(a[:100], b[:100])
        assert (a[100] != b[100]).all()
    assert metrics(rate, x[1:])["first"] == [0]*6
    assert metrics(np.full_like(rate, .5), x[1:])["first"] == [None]*6
