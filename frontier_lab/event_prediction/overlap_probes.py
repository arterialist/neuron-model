"""Fixed input generation for P5a. Only the four current bits enter the graph."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from neuron.streams.overlap import CASES, HORIZONS, LEVELS

SEEDS = (11, 23, 44, 77, 101, 131, 157, 193)
CYCLES = {"A": (0, 2, 6, 4), "four": (0, 2, 4)}
BACKGROUNDS = ((), ((2, 1), (2, 1), (2, 0), (0, 0)))
CYCLE_CONTROLS = ("intact", "rename", "reroute", "early")
DOSES = (1, 2, 4, 8)
MASKS = (1, 2, 3, 6, 7, 0)
LIVES = (("A", "intact"), ("B", "intact"), ("C", "intact"), ("full", "intact"),
         *(("A", case) for case in CASES if case != "intact"), ("A", "wrong_time"))


@dataclass(frozen=True)
class Probe:
    key: tuple
    code: str
    h: int
    levels: int
    case: str
    paid: tuple
    query: tuple

    @property
    def params(self):
        return self.code, self.h, self.levels, "intact" if self.case == "wrong_time" else self.case

    @property
    def end(self):
        return len(self.paid)+self.h-1

    def tape(self):
        """Common prefix, then separate last rows, one per queried stimulus."""
        def valid(x, n):
            return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and 0 <= x < n

        if (not self.query or any(not valid(i, 8) for i in self.query)
                or any(not valid(i, 8) or not valid(y, 2) for i, y in self.paid)):
            raise ValueError("invalid preconversion stimulus")
        indices = [i for i, _ in self.paid] + [7]*(self.h-1) + list(self.query)
        x = np.zeros((len(indices), 4), dtype=np.uint8)
        x[:, :3] = (np.array(indices)[:, None] >> np.arange(3)) & 1
        if self.paid:
            x[self.h:self.end, 3] = [y for _, y in self.paid[:-1]]
            x[self.end:, 3] = self.paid[-1][1]
        return x


def dose(h, levels):
    for code, query in CYCLES.items():
        for case, back, m, i, y in product(CYCLE_CONTROLS, range(2), DOSES, query, (0, 1)):
            yield Probe(("dose", code, h, levels, case, back, m, i, y), code, h, levels, case,
                        BACKGROUNDS[back]+((i, y),)*m, query)


def control(h, levels):
    unbalanced = ((2, 0),)*100 + ((4, 1),)
    for case in CASES:
        for i, y in product((0, 2, 6), (0, 1)):
            yield Probe(("one", h, levels, case, i, y), "A", h, levels, case, ((i, y),), (0,))
        for rev in (0, 1):
            yield Probe(("bias", h, levels, case, rev), "A", h, levels, case,
                        unbalanced[::-1] if rev else unbalanced, (0,))


def timing(h, levels):
    if h > 1:
        for case, last in product(("late", "early", "intact"), (0, 6)):
            pairs = ((0, 1), (6, 0))+((7, 0),)*(h-2)+((last, 0),)
            yield Probe(("timing", h, levels, case, last), "A", h, levels, case, pairs, (6,))


def tower(h, levels):
    for first, rev in product((0, 1), repeat=2):
        pairs = ((2, first), (4, 1-first))[::1-2*rev]
        key = ("tower", h, levels, first, rev)
        yield Probe(key, "A", h, levels, "intact", pairs, (0, 2, 4, 6))
        for i, y in product((2, 4, 6), (0, 1)):
            yield Probe((*key, i, y), "A", h, levels, "intact", (*pairs, (i, y)), (0,))


def risk(h, levels, size):
    for counts in product(range(size+1), repeat=3):
        pos = dict(zip((0, 2, 4), counts, strict=True))
        pairs = tuple((i, int(t < pos.get(i, 0))) for i in range(8) for t in range(size))
        for code, rev in product(("A", "full"), (0, 1)):
            yield Probe(("risk", h, levels, size, *counts, code, rev), code, h, levels, "intact",
                        pairs[::-1] if rev else pairs, (0,))


def lives(h, seed, *, n=64):
    rng = np.random.Generator(np.random.PCG64([seed, 510]))
    states = rng.permutation(np.repeat(np.arange(8), n))
    u = rng.random(len(states))
    codes = tuple(map(int, states))
    for mask in MASKS:
        sign = np.array([(-1)**((i & mask).bit_count()) if mask else 0 for i in codes])
        y = (u < .5+.375*sign).astype(int)
        for code, case in LIVES:
            target = np.roll(y, -1) if case == "wrong_time" else y
            pairs = tuple(zip(codes, map(int, target), strict=True))
            yield Probe(("life", h, seed, mask, code, case), code, h, 16, case, pairs, tuple(range(8)))


def jobs():
    """One streamable evidence file per chunk, always in this order."""
    for h, b in product(HORIZONS, LEVELS):
        for make in (dose, control, tower):
            yield make.__name__+f"-{h}-{b}", make(h, b)
        if h > 1:
            yield f"timing-{h}-{b}", timing(h, b)
        for n in range(1, 5):
            yield f"risk-{h}-{b}-{n}", risk(h, b, n)
    for h, seed in product(HORIZONS, SEEDS):
        yield f"lives-{h}-{seed}", lives(h, seed)
