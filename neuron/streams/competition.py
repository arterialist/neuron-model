"""Clocked competition by signed projections on a single PAULA graph.

These functions wire neurons at construction. They never inspect a trajectory.
The optional exploratory drive is deterministic after birth. No random number
source is queried during inference. All latencies below include the axonal tick.
"""
from collections.abc import Sequence
from math import gcd

import numpy as np

from .graph import Cell, Graph

Vote = tuple[int, int]
PERIODS = (7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61)


def oscillator(graph: Graph, name: str, birth: int, period: int) -> int:
    """Spike one tick after birth, then once per period."""
    cell = graph.population(name, 1, Cell(.5))[0]
    graph.connect(birth, cell, 1.)
    graph.connect(cell, cell, 1., delay=period - 1)
    return cell


def exploratory_drive(graph: Graph, name: str, birth: int, rhythm: int, period: int,
                      count: int, rng: np.random.Generator, *, width=6):
    """Independent pacemakers with heterogeneous conduction delays.

    Each train has at most one arrival at a given tick. Receptive fields of
    different phases convert that train to an irregular subthreshold drive.
    A sample coincidence at rhythm+1 enables a weighted spike population.
    The result is a deterministic, generally correlated source of variability.
    """
    periods = [p for p in PERIODS if gcd(p, period) == 1]
    if not periods or not 1 <= width <= 7:
        raise ValueError("unsupported drive")
    phases = graph.population(name + ".pace", count * width, Cell(.5))
    active = graph.population(name + ".drive", count * width, Cell(1.5))
    for src, dst in zip(phases, active, strict=True):
        p = int(rng.choice(periods))
        graph.connect(birth, src, 1., delay=int(rng.integers(p)))
        graph.connect(src, src, 1., delay=p-1)
        # Distinct delays less than p guarantee at most one simultaneous
        # arrival per pacemaker, including startup.
        for d in rng.choice(p, size=p//2, replace=False):
            graph.connect(src, dst, 1., delay=int(d))
        graph.connect(rhythm, dst, 1.)
    return [[(active[i*width+b], 1 << b) for b in range(width)] for i in range(count)]


def competition(graph: Graph, name: str, votes: Sequence[Sequence[Vote]], pulse: int) -> range:
    """One spike two ticks after synchronous integer votes and sampling pulse.

    Pair (i,j) with i < j fires only for strictly more net current on i.
    At the next tick target i receives one excitation per recorded win over
    a larger index, and i units of bias minus every loss to a smaller index.
    A cell reaching N-1 has won all comparisons. Exact ties favor the larger
    index. All voting neurons must be quiet between pulses.
    """
    n = len(votes)
    if n < 2 or n > 100 or any(not row for row in votes):
        raise ValueError("need 2..100 competing populations with input")
    for row in votes:
        if any(not isinstance(w, int) for _, w in row):
            raise ValueError("votes must be integral")
    high = max(sum(max(0, w) for _, w in row) for row in votes)
    low = min(sum(min(0, w) for _, w in row) for row in votes)
    if high - low > 1000:
        raise ValueError("differential current may saturate")
    pairs = iter(graph.population(name + ".compare", n*(n-1)//2, Cell(.5)))
    out = graph.population(name + ".choice", n, Cell(n-1.5))
    for i in range(n):
        graph.connect(pulse, out[i], float(i), delay=1)
        for j in range(i+1, n):
            pair = next(pairs)
            for src, weight in votes[i]:
                graph.connect(src, pair, weight)
            for src, weight in votes[j]:
                graph.connect(src, pair, -weight)
            graph.connect(pair, out[i], 1.)
            graph.connect(pair, out[j], -1.)
    return out


def relay(graph: Graph, name: str, source, latency: int) -> range:
    """One-to-one unit relay after a fixed latency."""
    ids = graph.population(name, len(source), Cell(.5))
    for src, dst in zip(source, ids, strict=True):
        graph.connect(src, dst, 1., delay=latency-1)
    return ids
