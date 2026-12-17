"""Open-loop, one-bit counting of saturated contacts. Integer arithmetic only.

This file is for designing stimuli and proving bounds. It never imports the
brain, accesses a sample or controls a running preparation.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    threshold: int
    signs: str
    after: tuple[int, ...]
    cutoffs: tuple[int, ...]


def thresholds(r, Q, t, word):
    """At high and low levels H,L the sum is r*L+(H-L)*F for F high."""
    H, L = Q, 0
    for sign in " "+word:
        if sign == "U":
            H, L = min(Q, H+1), min(Q, L+1)
        elif sign == "D":
            H, L = max(0, H-1), max(0, L-1)
        elif sign != " ":
            raise ValueError(sign)
        d = H-L
        if d:
            yield (t-r*L+d-1)//d
        else:
            yield 0 if t <= r*L else r+1


def count_word(r, Q):
    """Use each nontrivial count cutoff once on a single trajectory.

    The witness minimizes observations over fixed schedules. In general
    it need not minimize the number of updates. The two PAULA schedules
    (r=2 or 4, Q=4) attain both bounds.
    """
    if type(r) is not int or type(Q) is not int or not 1 <= r <= Q:
        raise ValueError("require 1 <= contacts <= steps")
    if r == 1:
        return Experiment(Q, "", (0,), (1,))
    if r == 2:
        return Experiment(Q, "D", (0, 1), (1, 2))
    s = r//2
    m = (r-1)//2
    t = r*(m+1)-m
    # Visit (high,low)=(r,m) at spread s+1. Clip at the actual
    # boundary Q if Q=r. For Q>r, shrink the spread at zero instead.
    if Q == r:
        word = "U"*m+"D"*(m+1)+"U"*s
        if r % 2 == 0:
            word += "U"+"D"*(s+1)
    else:
        word = "D"*(Q-s-1)+"U"*m+"D"*(m+1)+"U"*m
        if r % 2 == 0:
            word += "D"*(m+1)+"U"*(m-1)
    first = {}
    for i, k in enumerate(thresholds(r, Q, t, word)):
        if 1 <= k <= r:
            first.setdefault(k, i)
    if len(first) != r:
        raise ArithmeticError("uncovered count")
    last = max(first.values())
    return Experiment(t, word[:last], tuple(first.values()), tuple(first))


def attainable(r, Q, t):
    """Relax the word constraints to all 0 ≤ low < high ≤ Q.

    Failure even here proves impossibility at the supplied threshold.
    """
    return {(t-r*low+d-1)//d for d in range(1, Q+1)
            for low in range(Q-d+1)} & set(range(1, r+1))

def options(r, Q, k):
    """Possible drive pairs for F=k−1 and k on the same prefix."""
    for d in range(1, Q+1):
        for low in range(Q-d+1):
            a = r*low+d*(k-1)
            yield a, a+d


def profile(r, Q, t):
    """Max spread by cutoff, indexed by k−1. Zero means unattainable."""
    return tuple(max((b-a for a, b in options(r, Q, k) if a < t <= b), default=0)
                 for k in range(1, r+1))


def margin_width(r, Q):
    """Twice the supremal additive error for a single common threshold.

    A candidate last rejected integer A constrains all comparisons.
    Maximize the first accepted integer separately at each cut. Choose
    the midpoint of the worst pair. The radius endpoint is excluded.
    """
    width = 0
    for A in range(r*Q):
        B = min(max((b for a, b in options(r, Q, k) if a <= A), default=0)
                for k in range(1, r+1))
        width = max(width, B-A)
    return width


def decision_depth(r, Q, t):
    """Exact decision tree depth at fixed threshold, free updates.

    Pure mathematical comparator. A new test can use any spread up to
    the current one. Of the attainable positions for a fixed cutoff the
    one retaining most spread dominates. No policy runs in an agent.
    """
    capacities = profile(r, Q, t)
    if 0 in capacities:
        return None
    # Compute the largest attainable spread per cut given each limit.
    # Not every smaller spread implements a given split.
    actual = {(k, d): max((b-a for a, b in options(r, Q, k)
                            if a < t <= b and b-a <= d), default=0)
              for k in range(1, r+1) for d in range(1, Q+1)}
    rows = {}
    for n in range(r+1):
        for i in range(r+1-n):
            j = i+n
            for d in range(1, Q+1):
                if not n:
                    rows[i, j, d] = 0
                    continue
                choices = []
                for k in range(i+1, j+1):
                    cap = actual[k, d]
                    if cap:
                        choices.append(1+max(rows[i, k-1, cap], rows[k, j, cap]))
                rows[i, j, d] = min(choices, default=r+1)
    return rows[0, r, Q]
