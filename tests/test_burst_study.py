from fractions import Fraction

import numpy as np
import pytest

from frontier_lab.event_prediction.burst_study import (
    CONTROLS, SCALE, T, exact, observe, rectangle, record, reference, reverse, setup,
)

# Construction controls are disjoint from the primary exhaustive experiment.
CASES = ((28, 25, 24, 9), (27, 13, 12, 11, 10, 9))


def test_exact_recurrence():
    weak, _, _ = observe(14, (40, 33, 21, 14), "weak")
    assert weak["step"] == -9 and weak["prior_age"] == T+1000000
    for h in CASES:
        assert reverse(reverse(h)) == h
        assert sorted(np.diff(h)) == sorted(np.diff(reverse(h)))
        r = Fraction()
        for t in range(T):
            r = (7*r+int(T-t in h))/8
        f, w, recent = exact(10, h)
        assert f == r and w == 10-8*r and recent == (w >= 9)
        for length, result in enumerate(rectangle(10, h), 1):
            assert result == (10 - 8*Fraction(sum(i <= length for i in h), length) >= 9)
    assert exact(10, CASES[0])[2] and not exact(10, CASES[1])[2]


def test_reference_grade_parity():
    r = reference()
    assert len(r) == 56 and max(m["max_abs"] for m in r) <= 1.e-12


@pytest.mark.parametrize("case", CONTROLS)
def test_interventions_and_reset(case):
    for train in CASES:
        row, currents, y = observe(10, train, case)
        g, ports, base = setup(10, case)
        assert base.tick == 0
        copy = g.compile()
        z = [copy.run(c, trace=ports) for c in (currents[:19], currents[19:])]
        np.testing.assert_array_equal(y.trace, np.vstack([sample.trace for sample in z]))
        np.testing.assert_array_equal(y.packed, np.vstack([sample.packed for sample in z]))
        if case == "on":
            assert row["observed"] == 6
        if case in ("omit_target", "omit_teacher", "frozen"):
            assert row["observed"] == -1


def test_storage_and_invalid_inputs(tmp_path):
    for b, h in ((5, (13, 8)), (9, (14, 14)), (10, (42, 4)), (9, (9, 13))):
        with pytest.raises(ValueError):
            observe(b, h)
    experiments = [(10, h, "test") for h in CASES]
    # Supply 512 alternate construction pairs to exercise the exact block boundary.
    record(tmp_path, "artificial", iter(experiments*512))
    with np.load(tmp_path/"artificial"/"block-10.npz") as z:
        assert z["traces"].shape[2] == 64
        g, ports, _ = setup(10, "test")
        p = ports.index((g.regions["plastic"][0], 0))
        assert (z["traces"][p, 8, 0, T]-.5)*SCALE == 8
        assert (z["traces"][p, 8, 1, T]-.5)*SCALE == -10
