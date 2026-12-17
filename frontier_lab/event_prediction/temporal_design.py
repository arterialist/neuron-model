"""P5c stimuli and locked budgets. Inputs are fixed before the first neural tick."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from neuron.streams.interference import parity
from .binary_identification import STIMULUS
from .incidence import schedule
from .interference_design import Panel, stimulus
from .saturated import count_word

SEEDS = (11, 23, 44, 77)
LAGS = (1, 4, 20)
NEGATIVE = ("frozen", "no_echo", "shifted", "reroute", "severed")
READ = ("disperse", "immediate")
POSITIVE = ("intact", "rename", "reverse_ports")
PAIR = "DDDD"+"UD"*3+"DDDU"+"UUDD"+"DUDUD"


@dataclass(frozen=True)
class Life:
    family: str
    d: int
    seed: int
    h: int
    lesion: str = "intact"
    label: int = -1

    @property
    def tag(self):
        return f"{self.family}-{self.d}-{self.seed}-{self.h}-{self.lesion}-{self.label+1}"

    @property
    def r(self):
        return 1 << (self.d-2)

    @property
    def width(self):
        return self.r if self.family == "counts" else 4

    @property
    def level(self):
        return count_word(self.r, 4).threshold if self.family == "counts" else 1

    def geometry(self):
        if self.family in ("erase", "sham"):
            supports = parity(self.d, self.seed)
        else:
            rng = np.random.Generator(np.random.PCG64([self.seed, 530, self.r]))
            columns = []
            for _ in range(self.r):
                k = rng.integers(2, 5)
                order = rng.permutation(8)
                cuts = np.sort(rng.choice(np.arange(1, 8), size=k-1, replace=False))
                columns.extend(tuple(sorted(piece.tolist())) for piece in np.split(order, cuts))
            supports = tuple(columns[j] for j in rng.permutation(len(columns)))
        init = np.random.Generator(np.random.PCG64([self.seed, 531, self.r]))
        priors = tuple(init.integers(0, 17, size=len(supports)).tolist())
        return supports, priors

    def keys(self):
        if self.family == "counts":
            tests = [(i, *blocked) for i, blocked in schedule(8, self.r)]
        elif self.family in ("erase", "sham"):
            tests = list(Panel("dose", self.d, self.seed, self.h, "quarter").keys())
        elif self.family in ("law", "pair"):
            return ((self.label,),)
        else:
            raise ValueError(self)
        rng = np.random.Generator(np.random.PCG64([self.seed, 532, self.r]))
        return tuple(tests[i] for i in rng.permutation(len(tests)))

    def script(self, key):
        """Label, sign, length in events. Each tile also has h pipeline rows."""
        k = key[0]
        if self.family == "counts":
            before = ((k, 1, 4), *((j, 0, 4) for j in key[1:]))
            word = count_word(self.r, 4).signs
        elif self.family in ("erase", "sham"):
            _, i, j, n, start, order = key
            # Return the queried contacts to 0, half or full independently
            # of previous history. Half therefore costs six payments.
            prep = (((k, 0, 4),), ((k, 0, 4), (k, 1, 2)), ((k, 1, 4),))[start]
            blocks = ((j, int(order >= 2), n), (i, 1, n))
            mask = int(self.family == "erase")
            before = prep+(blocks[::-1] if order % 2 else blocks)+(
                (i ^ mask, 0, 4), (j ^ mask, 0, 4))
            word = "DDD"
        elif self.family in ("law", "pair"):
            before = ()
            word = STIMULUS if self.family == "law" else PAIR
        else:
            raise ValueError(self)
        return before+tuple((k, int(sign == "U"), 1) for sign in word)

    def tape(self, key):
        return stimulus(self.script(key), key[0], self.h)

    def samples(self, key):
        return self.h+sum(n for _, _, n in self.script(key))


def cases():
    for d, seed, h in product((3, 4), SEEDS, LAGS):
        for lesion in POSITIVE+NEGATIVE+READ+("low",) if h == 4 else ("intact",):
            yield Life("counts", d, seed, h, lesion)
        for family in (("law", "pair") if d == 3 else ("law",)):
            for lesion in ("intact", "rename", "frozen", "no_echo", "shifted", "severed"
                           ) if h == 4 else ("intact",):
                for label in range(8):
                    yield Life(family, d, seed, h, lesion, label)

    for d, parity_bit, h in product((3, 4), range(2), LAGS):
        for lesion in POSITIVE+NEGATIVE+READ if h == 4 else ("intact",):
            yield Life("erase", d, parity_bit, h, lesion)
        yield Life("sham", d, parity_bit, h)


def budget(jobs):
    result = {}
    for p in jobs:
        keys = p.keys()
        n = sum(map(p.samples, keys))
        row = result.setdefault(p.family, [0, 0, 0, 0])
        for i, value in enumerate((1, len(keys), n, n-p.h)):
            row[i] += value
    return result
