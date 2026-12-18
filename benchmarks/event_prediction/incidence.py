"""Observer-only inversion of the discrete count-bank experiments.

Inputs are aggregate spike counts on the specified independent histories.
The decoder receives no wiring, address IDs, pending state or neural trace.
"""
from collections import Counter
from itertools import combinations


def subsets(items, limit):
    for order in range(min(len(items), limit)+1):
        yield from combinations(items, order)


def schedule(n, r):
    """Each test positively overwrites one cue and depresses the others."""
    if type(n) is not int or type(r) is not int or min(n, r) < 1:
        raise ValueError("expected positive integral cue and contact counts")
    for pivot in range(n):
        coords = tuple(i for i in range(n) if i != pivot)
        for suffix in subsets(coords, r.bit_length()):
            yield pivot, suffix


def _recover(coords, moments):
    """Positive-bit sets for every word, with multiplicity, from moments.

    Split off at most half the mass using the moments one order lower.
    After reconstructing that part we can subtract it on every measured
    projection. No optimization or unmeasured occurrence data are used.
    """
    r = moments[()]
    if r < 1 or any(v < 0 or v > r for v in moments.values()):
        raise ValueError("inconsistent occurrence counts")
    pivot = next((j for j in coords if 0 < moments[j,] < r), None)
    if pivot is None:
        return [frozenset(i for i in coords if moments[i,] == r)]*r
    rest = tuple(j for j in coords if j != pivot)
    ones = moments[pivot,]
    take_one = ones <= r-ones
    small = min(ones, r-ones)
    minor = {}
    for s in subsets(rest, small.bit_length()):
        pos = moments[tuple(sorted((*s, pivot)))]
        minor[s] = pos if take_one else moments[s]-pos
    left = _recover(rest, minor)
    residual = {s: moments[s]-sum(w.issuperset(s) for w in left)
                for s in subsets(rest, (r-small).bit_length())}
    right = _recover(rest, residual)
    zero, one = (right, left) if take_one else (left, right)
    return zero + [w | {pivot} for w in one]


def recover(n, r, counts):
    """Return nonempty column supports sorted lexicographically.

    F(i,J) counts the incident words with an absence bit at every cue
    of J. A physically silent column cannot be inferred. Inconsistent
    counts are rejected, though corruption can yield another valid code.
    """
    if (not isinstance(counts, dict) or any(not valid_key(k) for k in counts)
            or set(schedule(n, r)) != set(counts)
            or any(type(v) is not int for v in counts.values())):
        raise ValueError("wrong experiment index or nonintegral reports")
    at = []
    universe = frozenset(range(n))
    for i in range(n):
        coords = tuple(j for j in range(n) if j != i)
        moments = {s: counts[i, s] for s in subsets(coords, r.bit_length())}
        if moments[()] != r:
            raise ValueError("failed positive overwrite")
        words = _recover(coords, moments)
        if any(sum(w.issuperset(s) for w in words) != v for s, v in moments.items()):
            raise ValueError("inconsistent marginal")
        at.append(Counter(tuple(sorted(universe-w)) for w in words))
    for i, row in enumerate(at):
        for support, multiplicity in row.items():
            if any(at[k][support] != multiplicity for k in support):
                raise ValueError("inconsistent multiplicity across pivots")
            if i not in support:
                raise ValueError("missing anchor")
    return tuple(sorted(block for i, row in enumerate(at) for block in row.elements()
                        if block[0] == i))


def valid_key(key):
    return (type(key) is tuple and len(key) == 2 and type(key[0]) is int
            and type(key[1]) is tuple and all(type(i) is int for i in key[1])
            and key[1] == tuple(sorted(set(key[1]))) and key[0] not in key[1])


def measurements(n, r, rows):
    """Read a complete sequence before dict construction can discard duplicates."""
    counts = {}
    for key, value in rows:
        if (not valid_key(key) or key in counts or type(value) is not int
                or not 0 <= value <= r):
            raise ValueError("invalid or repeated experiment")
        counts[key] = value
    if set(schedule(n, r)) != set(counts):
        raise ValueError("unexpected set of experiments")
    return counts


def paths(n, r, anchor, blocked):
    """Edge-disjoint ways to estimate F via a square in the coverage lattice."""
    yield ((anchor, blocked),)
    for j in blocked:
        base = tuple(i for i in blocked if i != j)
        joined = tuple(sorted((*base, anchor)))
        yield ((anchor, base), (j, joined), (j, base))
    if len(blocked) < r.bit_length():
        for k in range(n):
            if k != anchor and k not in blocked:
                yield ((k, blocked), (anchor, tuple(sorted((*blocked, k)))),
                       (k, tuple(sorted((*blocked, anchor)))))


def check_redundancy(n, r, table):
    """Diagnostic only. Never silently repair an acquired result.

    Up to e wrong counts and u known erasures, 2e+u < d, leave a strict
    majority of correct surviving paths for every key. Return the proposed
    full table *and* an explicit list of differences from the supplied table.
    A valid alternative beyond the error bound cannot be diagnosed in general.
    """
    full = set(schedule(n, r))
    d = min(n, r.bit_length()+1)
    if (not isinstance(table, dict) or any(not valid_key(k) for k in table)
            or not set(table) <= full or any(type(v) is not int for v in table.values())):
        raise ValueError("invalid observations")
    erased = len(full)-len(table)
    if erased >= d:
        raise ValueError("outside erasure bound")
    proposal = {}
    for edge in sorted(full):
        votes = []
        for path in paths(n, r, *edge):
            if all(key in table for key in path):
                votes.append(table[path[0]] if len(path) == 1
                             else table[path[0]]+table[path[1]]-table[path[2]])
        top, frequency = Counter(votes).most_common(1)[0]
        if 2*frequency <= len(votes):
            raise ValueError("no strict majority")
        proposal[edge] = top
    differences = [(k, table.get(k), v) for k, v in proposal.items() if table.get(k) != v]
    if 2*len(differences)-erased >= d:
        raise ValueError("outside error budget")
    recover(n, r, proposal)
    return proposal, differences
