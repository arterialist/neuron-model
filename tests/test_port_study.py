import numpy as np
import pytest

from frontier_lab.event_prediction.port_study import (
    CHANNELS, circuit, data, observe, crossing_reference, SCALE,
)


def test_dormant_inputs_move_window_with_equal_drive():
    x = data(931)[:24]
    instant = crossing_reference(x, 0)
    peak = np.maximum.accumulate(instant, axis=0)
    for h in (3, 12, 33, 41):
        prior = None
        for b in (h, h+1):
            for variant in (False, True):
                a = circuit(b, h, release_zero=variant)
                y, q, ports = observe(a, x, h, b, expected=instant if b == h else peak)
                assert ports[1][1] == b-2 and ports[2][1] == b-1
                delivered = y.trace[:48, :, 9:12]
                if prior is not None:
                    np.testing.assert_array_equal(prior, delivered)
                prior = delivered.copy()
                assert q[1, 0].sum() == (2 if b == h else 4)
                assert (y.trace[47, 0, 5] >= h) == (b > h)
                assert y.trace[47, 0, 8]-y.trace[46, 0, 8] == (-1 if b == h else 1)/SCALE


def test_long_window_change_by_one_silent_input():
    x = np.zeros((5, CHANNELS), bool)
    x[[0, 3], 0] = True
    results = []
    for width in (44, 45):
        a = circuit(width, 2, natural=True)
        y, q, _ = observe(a, x, 2, width, natural=True)
        assert y.trace[47, 0, 2] == 3
        results.append(int(q[3, 0].sum()))
    assert results == [4, 8]
    with pytest.raises(ValueError):
        circuit(33, 2, natural=True)
