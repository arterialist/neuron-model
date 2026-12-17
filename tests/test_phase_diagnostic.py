"""A bad observation phase can hide a count. Deletion is distinguishable."""
import numpy as np
import pytest

from frontier_lab.event_prediction.phase_diagnostic import paired


@pytest.mark.parametrize("width", (2, 4))
def test_low_cell_cycle_count(width):
    initial = np.zeros((width+1, 24, width), dtype=np.uint8)
    shift = np.zeros_like(initial)
    for i in range(width+1):
        initial[i, 7, :i] = 1
        shift[i, 7:7+i, 0] = 1
    ends = np.arange(len(initial))
    d = paired(initial, shift, ends)
    assert d["single_tick_errors"] == d["multiple_wrong"] == width-1
    assert d["off_phase"] == width*(width-1)//2
    assert d["low_cycle_errors"] == d["higher"] == 0
    shift[:, 8:] = 0
    assert paired(initial, shift, ends)["low_cycle_errors"] == width-1
    with pytest.raises(ValueError, match="terminal"):
        paired(initial, shift, ends[:-1])
    initial[0, 1, 1] = 1
    with pytest.raises(ValueError, match="off-phase"):
        paired(initial, shift, ends)
    shift[1, 7, 1] = 2
    with pytest.raises(ValueError, match="malformed"):
        paired(initial, shift, ends)
