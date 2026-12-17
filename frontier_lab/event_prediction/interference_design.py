"""Fixed P5b schedules. Listing jobs and counting costs draws no trial or support."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from neuron.streams.interference import parity
from .incidence import schedule

SEEDS = (11, 23, 44, 77, 101, 131, 157, 193)
LAGS = (1, 4, 20)
CASES = ("intact", "frozen", "no_echo", "severed", "reroute", "shifted", "rename")


def partitions(r, seed):
    g = np.random.Generator(np.random.PCG64([seed, 520, r]))
    columns = []
    for _ in range(r):
        k = g.integers(2, 5)
        order = g.permutation(8)
        cuts = np.sort(g.choice(np.arange(1, 8), size=k-1, replace=False))
        columns.extend(tuple(sorted(piece.tolist())) for piece in np.split(order, cuts))
    return tuple(columns[j] for j in g.permutation(len(columns)))


@dataclass(frozen=True)
class Panel:
    """All histories in one panel use separate copies of identical anatomy."""
    family: str
    d: int
    ident: int
    h: int
    mode: str
    levels: int = 16
    perturb: int = 0
    lesion: str = "intact"

    @property
    def tag(self):
        return (f"{self.family}-{self.d}-{self.ident}-{self.h}-{self.mode}-"
                f"{self.levels}-{self.perturb:+d}-{self.lesion}")

    @property
    def r(self):
        return 1 << (self.d-2)

    @property
    def offset(self):
        return self.perturb / (16*self.levels)

    def supports(self):
        if self.ident in (0, 1):
            return parity(self.d, self.ident)
        return partitions(self.r, self.ident)

    def keys(self):
        if self.family == "invert":
            for pivot, blocked in schedule(8, self.r):
                yield (pivot, *blocked)
            return
        n = 3 if self.family == "dose" else self.d
        dims = tuple(range(n))
        if self.family == "lower":
            for missing in dims:
                yield from choices(tuple(j for j in dims if j != missing))
            return
        for group in choices(dims):
            if self.family == "reverse":
                for order in (0, 1):
                    yield (*group, order)
            elif self.family == "survivor":
                yield group
            elif self.family == "dose":
                for entries in product(range(1, 5), range(3), range(4)):
                    yield (*group, *entries)
            else:
                raise ValueError(self)

    def payments(self, key):
        if self.family == "dose":
            return 4+2*key[-3]
        return {"invert": 4*len(key), "reverse": 16*self.levels+1,
                "survivor": 8*self.d*self.levels+1,
                "lower": 137}[self.family]

    def script(self, key):
        """Return a tuple of (cue, observation, repetition count)."""
        k = key[0]
        if self.family == "invert":
            return ((k, 1, 4), *((j, 0, 4) for j in key[1:]))
        length = 8*self.levels
        if self.family == "reverse":
            _, i, j, order = key
            blocks = ((i, 1, length), (j, 0, length))
            return (blocks[::-1] if order else blocks)+((j, 1, 1),)
        if self.family == "survivor":
            _, i, *mid, last = key
            return ((k, 0, length), (i, 1, length), *((j, 0, length) for j in mid),
                    (last, 1, length), (last, 0, 1))
        if self.family == "lower":
            cycle = (0, 1, 1, 0, 1)
            tail = tuple((key[j % len(key)], cycle[j % 5], 1) for j in range(73))
            return ((k, 1, 32), (key[-1], 0, 32))+tail
        if self.family == "dose":
            _, i, j, n, start, order = key
            first = (((k, 0, 4),), ((k, 1, 1), (k, 0, 1))*2, ((k, 1, 4),))[start]
            blocks = ((j, int(order >= 2), n), (i, 1, n))
            return first+(blocks[::-1] if order % 2 else blocks)
        raise ValueError(self)

    def tape(self, key):
        return stimulus(self.script(key), key[0], self.h)


def stimulus(script, query, h):
    cues, values, reps = np.array(script, dtype=np.int64).T
    labels = np.append(np.repeat(cues, reps), np.full(h, query))
    x = np.zeros((len(labels), 4), dtype=np.uint8)
    x[:, :3] = (labels[:, None] >> np.arange(3)) & 1
    x[h:, 3] = np.repeat(values, reps)
    return x


def choices(axes):
    return product(*((2*j, 2*j+1) for j in axes))


def panels():
    for d in (3, 4):
        for i, seed in enumerate(SEEDS):
            yield Panel("invert", d, seed, LAGS[i % 3], "count")
        for bit, h in product(range(2), LAGS):
            for case in CASES if h == 4 else ("intact",):
                yield Panel("invert", d, bit, h, "count", lesion=case)
    for d, bit, h in product((3, 4), range(2), LAGS):
        for b in (16, 64):
            for mode in ("linear", "fast", "fast_prior"):
                for perturb in (0,) if mode == "linear" else (0, -1, 1):
                    if d == 3:
                        yield Panel("reverse", d, bit, h, mode, b, perturb)
                    yield Panel("survivor", d, bit, h, mode, b, perturb)
        for mode in ("count", "quarter", "fast"):
            yield Panel("lower", d, bit, h, mode)
        yield Panel("dose", d, bit, h, "quarter")
