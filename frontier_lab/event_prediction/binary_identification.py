"""Finite, exact certificates for discriminating two synaptic update laws.

Pure mathematics. No import of a learner, optimizer, data or scoring harness.
Use Python integers and fractions throughout. See BINARY_IDENTIFICATION.md
for the proof connecting the inequalities with experimental costs.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb

STIMULUS = "DDDDUDUD" + "DDDDDDUUUDD" + "DUDUD"
OBSERVE = (8, 19, 24)


def demand(condition, label):
    if not condition:
        raise ArithmeticError(label)


def hard(w, sign):
    if sign not in ("U", "D") or not 0 <= w <= 1:
        raise ValueError((w, sign))
    return max(F(0), min(F(1), w + (1 if sign == "U" else -1)*F(1, 4)))


def affine(w, sign, a, b):
    if sign not in ("U", "D") or not all(0 <= v <= 1 for v in (w, a, b)):
        raise ValueError((w, sign, a, b))
    return a*w+1-a if sign == "U" else b*w


def samples(start, step, word=STIMULUS, at=OBSERVE):
    """Mathematical endpoint values only. No observations affect the word."""
    s = start
    result = []
    for i, sign in enumerate(word, 1):
        s = step(s, sign)
        if i in at:
            result.append(s)
    demand(len(result) == len(at), "invalid sampling")
    return tuple(result)


class Polynomial:
    """Bivariate coefficients in powers of a and b, including the two boundaries."""

    def __init__(self, terms):
        if isinstance(terms, dict):
            self.c = {k: F(v) for k, v in terms.items() if v}
        elif isinstance(terms, Polynomial):
            self.c = terms.c
        else:
            self.c = {(0, 0): F(terms)} if terms else {}

    def __add__(self, other):
        d = self.c.copy()
        for k, x in Polynomial(other).c.items():
            d[k] = d.get(k, 0)+x
        return Polynomial(d)

    __radd__ = __add__

    def __mul__(self, other):
        d = {}
        for (i, j), x in self.c.items():
            for (k, l), y in Polynomial(other).c.items():
                key = (i+k, j+l)
                d[key] = d.get(key, 0)+x*y
        return Polynomial(d)

    __rmul__ = __mul__

    def __sub__(self, other):
        return self+(-1)*other

    def __rsub__(self, other):
        return (-1)*self+other

    def __pow__(self, n):
        if type(n) is not int or n < 0:
            raise ValueError(n)
        out = Polynomial(1)
        for _ in range(n):
            out = out*self
        return out

    def coefficients(self):
        """Tensor Bernstein coefficients on [0,1]² at the actual bidegree."""
        m = max((k[0] for k in self.c), default=0)
        n = max((k[1] for k in self.c), default=0)
        def at(i, j):
            return sum((v*F(comb(i, k)*comb(j, l), comb(m, k)*comb(n, l))
                        for (k, l), v in self.c.items() if k <= i and l <= j), F(0))
        return tuple(tuple(at(i, j) for j in range(n+1)) for i in range(m+1))


def split(row):
    """de Casteljau at one half. Return the two control polygons."""
    left, right = [], []
    while row:
        left.append(row[0])
        right.append(row[-1])
        row = [(x+y)/2 for x, y in zip(row, row[1:])]
    return tuple(left), tuple(reversed(right))


def quadrants(matrix):
    for half in zip(*(split(row) for row in matrix)):
        for q in zip(*(split(r) for r in zip(*half))):
            yield tuple(zip(*q))


def certify(polys, depth=0, limit=10):
    """Check that at least one of the polynomials is nonnegative at every point."""
    if any(all(x >= 0 for row in p for x in row) for p in polys):
        return 1, depth
    demand(depth < limit, "inconclusive box")
    parts = [certify(q, depth+1, limit) for q in zip(*(quadrants(p) for p in polys))]
    demand(len(parts) == 4, "incomplete partition")
    return sum(v for v, _ in parts), max(k for _, k in parts)


def upper(t=F(1, 3), c=F(1, 16)):
    """E=3X+8T−11W ≥ (1−b)²X+c(1−a)b over L≤X<t. No division at endpoints."""
    demand(isinstance(t, F) and isinstance(c, F) and 0 < t < 1 and c > 0, "exact constants")
    a = Polynomial({(1, 0): 1})
    b = Polynomial({(0, 1): 1})
    L = (1-a)*b*(1+a*b)
    A = 11-8*a**2*b**3
    slope = 3-A*a**3*b**8-(1-b)**2
    intercept = 8*L-A*b**2*(1-a**3)-c*(1-a)*b
    lower = slope*L+intercept
    upper_end = slope*t+intercept
    P = (slope+8)*(1+a*b)-A*b*(1+a+a**2)-c
    demand(not (lower-(1-a)*b*P).c, "endpoint identity")
    # L >= t excludes X<t. Otherwise, first prove the lower endpoint,
    # then prove positive slope or the upper endpoint.
    domains = ((P, L-t), (slope, upper_end, L-t))
    return [certify(tuple(p.coefficients() for p in tests)) for tests in domains]


@lru_cache(None)
def envelope(start, u, d, b):
    """Largest discounted exposure ending with the hard counter at zero.

    Select the next sign. A U placed here contributes b**d. None marks an
    unreachable zero. This recurrence never optimizes a learner's parameters.
    """
    if not u and not d:
        return F(0) if start == 0 else None
    hits = []
    if u:
        tail = envelope(min(4, start+1), u-1, d, b)
        if tail is not None:
            hits.append(b**d+tail)
    if d:
        tail = envelope(max(0, start-1), u, d-1, b)
        if tail is not None:
            hits.append(tail)
    return max(hits) if hits else None


@lru_cache(None)
def ceiling(length, b):
    # A shorter prefix can be left-padded by D only if it retains the
    # intended hard endpoint. Take all lengths explicitly.
    return max(value for m in range(4, length+1) for i in range(m-3)
               if (value := envelope(4, i, m-i, b)) is not None)


def difficult_cases(n):
    """Two bounds per class when it admits both types of final positive segment."""
    for p, d, q, e in product(range(1, n-3), repeat=4):
        size = n-p-d-q-e
        if size < 4 or p*e > d*q or e < min(q+1, 4):
            continue
        for b in (F(1, 2), F(3, 4)):
            if b == F(3, 4) and p < 3:
                continue
            middle = 1 if b == F(1, 2) else p*b**(p-1)
            # Prefix and final gap need separate upper bounds. The final
            # gap starts at a positive level, hence starting at 1 relaxes it.
            X = ceiling(size, b)
            Y = X*b**d+middle
            Z = Y*b**e+envelope(1, q, e, b)
            K = e*(Y-X)+d*(Y-Z)
            J = q*(Y-X)+p*(Y-Z)
            yield (size, p, d, q, e, b), K, J


def lower():
    rows = tuple(difficult_cases(23))
    demand(len(rows) == 800 and sum(v[0][-1] == F(1, 2) for v in rows) == 665,
           "incomplete cost check")
    demand(all(min(K, J) > 0 for _, K, J in rows), "first-order rival not proved")
    return min(K for _, K, _ in rows), min(J for _, _, J in rows)


def example():
    """Unequal gains generate a false positive at the ordinary threshold."""
    x = samples(F(0), lambda w, s: affine(w, s, F(1, 5), 1))
    y = samples(F(7, 375), lambda w, s: affine(w, s, 1, F(49, 50)))
    return tuple(u/9+v for u, v in zip(x, y, strict=True))


if __name__ == "__main__":
    print("Unit-gain hard endpoints", samples(F(0), hard), samples(F(1), hard))
    print("Quarter and third certificates", upper(F(1, 4), F(1, 4)), upper())
    print("Minimum positive slacks", lower())
    print("Miscalibrated drives", [float(v) for v in example()])
