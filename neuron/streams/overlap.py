"""Multiple coactive, locally paid evidence ports per spiking comparator.

The only runtime inputs are the currently observed bits and one birth
pulse. The fixed graph supplies the rhythm, delays, sensory code, opponent
instruction, partial reuse of evidence and two downstream decisions.
"""
from dataclasses import dataclass

import numpy as np

from .competition import oscillator
from .graph import Cell, Graph

PERIOD = 24
ETA = 2.0**-18
LIMIT = 2**16
HORIZONS = (1, 4, 20)
LEVELS = (16, 64)
# A is the least significant input bit. Each tuple masks the features
# carried on one excitatory address pathway. Identical masks specify
# different anatomical pathways even for a replicated full code.
PARTITIONS = {"A": (3, 5), "B": (3, 6), "C": (5, 6),
              "full": (7, 7), "four": (3, 5, 6, 1)}
CASES = ("intact", "rename", "reroute", "shifted", "frozen", "no_echo",
         "severed", "full_mod", "early", "late")


@dataclass(frozen=True)
class Overlap:
    graph: Graph
    triplets: range
    addresses: range
    repeat: range
    evidence: range
    report: range
    above_half: int
    high: int


def _detectors(g, afferents, sampler, case):
    direct = g.population("copy", 4, Cell(.5))
    for src, dst in zip(afferents, direct, strict=True):
        g.connect(src, dst, 1.)
    triplets = g.population("triplet", 8, Cell(2.5))
    for state, dst in enumerate(triplets):
        g.connect(sampler, dst, 3 - state.bit_count())
        for j in range(3):
            g.connect(direct[j], dst, 1. if (state >> j) & 1 else -1.)
    on = g.population("on", 1, Cell(.5))[0]
    off = g.population("off", 1, Cell(.5))[0]
    driver = direct[0 if case == "shifted" else 3]
    g.connect(driver, on, 1.)
    g.connect(driver, off, -1.)
    g.connect(sampler, off, 1.)
    return triplets, on, off


def _collaterals(g, triplets, masks, horizon, case):
    pending = triplets
    for step in range(1, horizon):
        next_stage = g.population(f"pending{step}", 8, Cell(.5))
        for src, dst in zip(pending, next_stage, strict=True):
            g.connect(src, dst, 1., delay=PERIOD-1)
        pending = next_stage
    fields = [(mask, sorted({i & mask for i in range(8)})) for mask in masks]
    count = sum(len(ids) for _, ids in fields)
    addresses = g.population("address", count, Cell(.5))
    repeat = g.population("repeat", count, Cell(.5))
    for src, dst in zip(addresses, repeat, strict=True):
        g.connect(src, dst, 1.)

    def targets(pattern):
        start = 0
        for mask, ids in fields:
            port = start + ids.index(pattern & mask)
            yield addresses[count-1-port if case == "rename" else port]
            start += len(ids)

    # The delayed branch can carry the wrong identity without changing
    # anatomical or event degree. No cell besides the address sees the split.
    cycle = {0: 2, 2: 4, 4: 0}
    for i, src in enumerate(triplets):
        for dst in targets(i):
            g.connect(src, dst, 1.)
            if case in ("early", "late"):
                g.connect(src, dst, 1., delay=2 if case == "early" else PERIOD-4)
        identity = cycle.get(i, i) if case == "reroute" else i
        for dst in targets(identity):
            g.connect(pending[i], dst, 0. if case == "no_echo" else 1., delay=PERIOD-2)
    return addresses, repeat


def overlap(code="A", horizon=1, levels=16, case="intact"):
    """Wire one direct-horizon predictor. All intervention choices are static."""
    if (code not in PARTITIONS or case not in CASES or type(horizon) is not int
            or horizon not in HORIZONS or type(levels) is not int or levels not in LEVELS):
        raise ValueError((code, horizon, levels, case))
    masks = PARTITIONS[code]
    r = len(masks)
    g = Graph()
    aff = g.sensors("afferents", 4)
    birth = g.sensors("birth", 1)[0]
    sampler = oscillator(g, "sampler", birth, PERIOD)
    triplets, on, off = _detectors(g, aff, sampler, case)
    addresses, repeat = _collaterals(g, triplets, masks, horizon, case)
    evidence = g.population("evidence", levels, Cell(r/2, eta=0. if case == "frozen" else ETA))
    report = g.population("report", levels, Cell(1.5))
    above = g.population("above_half", 1, Cell(levels//2+.5))[0]
    high = g.population("high", 1, Cell(3*levels//4-.5))[0]
    for j, dst in enumerate(evidence):
        q = (j+.5)/levels
        for src in repeat:
            g.connect(src, dst, .5+ETA*(.5-q), mod=(1. if case == "full_mod" else 1/r, 0.))
        g.connect(on, dst, 1., mod=(0., 1.-q), fixed=r-1)
        g.connect(off, dst, 0., mod=(0., q), fixed=-r)
        g.connect(dst, report[j], 0. if case == "severed" else 1.)
        g.connect(sampler, report[j], 1., delay=4)
        g.connect(report[j], above, 1.)
        g.connect(report[j], high, 1.)
    g.validate()
    return Overlap(g, triplets, addresses, repeat, evidence, report, above, high)


class OverlapStream:
    """Advance the single clock across arbitrary sample chunks without reset."""

    def __init__(self, code="A", horizon=1, levels=16, case="intact"):
        self.anatomy = overlap(code, horizon, levels, case)
        self.engine = self.anatomy.graph.compile()

    def run(self, samples, *, trace=()):
        s = np.asarray(samples)
        if s.ndim != 2 or s.shape[1] != 4 or not np.all((s == 0) | (s == 1)):
            raise ValueError("expected four current binary observations per sample")
        if self.engine.tick//PERIOD + len(s) > LIMIT:
            raise ValueError("outside the bounded evidence horizon")
        x = np.zeros((len(s), 5), dtype=np.float32)
        x[:, :4] = s
        if self.engine.tick == 0 and len(s):
            x[0, 4] = 1.
        return self.engine.run(x, PERIOD, trace=trace)
