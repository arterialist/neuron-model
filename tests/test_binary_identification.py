"""Check the analytic construction and the deliberately insufficient comparisons."""
from fractions import Fraction as F
from itertools import product

import pytest

from frontier_lab.event_prediction.binary_identification import (
    OBSERVE, STIMULUS, Polynomial, affine, certify, difficult_cases, envelope,
    example, hard, lower, quadrants, samples, upper,
)


def test_single_contact_endpoints_and_timing():
    assert STIMULUS == "D"*4+"UD"*2+"D"*6+"U"*3+"D"*3+"UD"*2
    assert len(STIMULUS) == 24 and OBSERVE == (8, 19, 24)
    for i in range(37):
        x = F(i, 36)
        assert samples(x, hard) == (0, F(1, 4), 0)
        assert samples(x, hard, at=(7, 18, 23)) == (F(1, 4), F(1, 2), F(1, 4))
    with pytest.raises(ArithmeticError):
        samples(F(0), hard, at=(8, 19, 25))


def test_heterogeneous_closed_forms_and_counterexample():
    for a, b, x in product([F(i, 6) for i in range(7)], repeat=3):
        X, W, T = samples(x, lambda w, s: affine(w, s, a, b))
        L = (1-a)*b*(1+a*b)
        assert X == a**2*b**6*x+L and W == a**3*b**8*X+b**2*(1-a**3)
        assert T == a**2*b**3*W+L
        if X < F(1, 3):
            assert 3*X+8*T-11*W >= (1-b)**2*X+(1-a)*b/16
    assert tuple(int(z >= F(1, 8)) for z in example()) == (0, 1, 0)


def test_both_certified_remainders():
    assert upper(F(1, 4), F(1, 4)) == [(28, 6), (16, 5)]
    assert upper() == [(115, 10), (22, 7)]
    with pytest.raises(ArithmeticError):
        upper(F(1, 2), F(1, 4))


def test_nontrivial_rectangles():
    a = Polynomial({(1, 0): 1})
    b = Polynomial({(0, 1): 1})
    p = (a-2*b)**2+b
    assert p.coefficients()[2][2] == 2
    q = list(quadrants(p.coefficients()))
    assert len(q) == 4
    # Corners are exact point values. The intersection is at a=b=1/2.
    assert q[0][-1][-1] == q[3][0][0] == F(3, 4)
    with pytest.raises(ArithmeticError):
        certify(((p-1).coefficients(),), limit=1)


def test_short_envelopes_against_exact_words():
    for b in [F(1, 2), F(3, 4)]:
        for level in (1, 4):
            for n in range(9):
                best = {}
                for path in product("UD", repeat=n):
                    s, y = level, F(0)
                    for ch in path:
                        s = max(0, min(4, s+(1 if ch == "U" else -1)))
                        y = y+1 if ch == "U" else b*y
                    if s == 0:
                        u = path.count("U")
                        best[u] = max(y, best.get(u, -1))
                for k in range(n+1):
                    assert envelope(level, k, n-k, b) == best.get(k)


def test_lower_and_one_more_event():
    assert lower() == (F(20085, 16777216), F(2095047, 8388608))
    # The lower-bound construction must fail on the distinguishing schedule.
    hit = [(K, J) for row, K, J in difficult_cases(24) if row == (8, 3, 8, 2, 3, F(3, 4))]
    assert len(hit) == 1 and hit[0][0] < 0
