"""One PAULA graph that compares two locations for temporal subtraction.

All timing, pairing, learning and downstream decisions live in the graph.
The two projections of each signed memory can carry spikes simultaneously.
"""
from dataclasses import dataclass

import numpy as np

from .competition import oscillator
from .graph import Cell, Graph

PERIOD = 48
ETA = 2.0**-18
LIMIT = 36_000
PAY = (4, 14, 24, 34)
READ = 38
LEVELS = (8, 16, 64)
RULES = ("cue", "outcome")
CASES = ("intact", "rename", "reverse", "half", "frozen", "no_contrast",
         "no_instructor", "common_cue", "common_query", "no_report", "late")


@dataclass(frozen=True, slots=True)
class Link:
    source: int
    target: int
    horizon: int
    separation: int

    def check(self, width):
        if (any(type(i) is not int for i in (self.source, self.target, self.horizon, self.separation))
                or not 0 <= self.source < width or not 0 <= self.target < width
                or not 0 < self.horizon <= 20 or not 0 < self.separation <= 64):
            raise ValueError("invalid comparison")


@dataclass(frozen=True)
class Bank:
    link: Link
    # H, positive and negative, followed by ON+, OFF+, ON−, OFF−.
    address: range
    instructors: range
    evidence: range
    reports: range
    eighth: int
    half: int


@dataclass(frozen=True)
class Contrast:
    graph: Graph
    history: tuple
    clock: tuple
    gate: int
    banks: tuple[Bank, ...]
    levels: int
    rule: str
    case: str


def _lag_chain(g, key, first, age):
    history = [first]
    for i in range(1, age+1):
        latest = g.population(f"{key}{i}", len(first), Cell(.5))
        for src, dst in zip(history[-1], latest, strict=True):
            g.connect(src, dst, 1., delay=PERIOD-1)
        history.append(latest)
    return tuple(history)


def _clock(g, first, age):
    pulse = oscillator(g, "sample", first, PERIOD)
    clock = tuple(ids[0] for ids in _lag_chain(g, "start", (pulse,), age))
    gate = g.population("neutral", 1, Cell(.5))[0]
    for phase in (*PAY, READ):
        g.connect(pulse, gate, 1., delay=phase-3)
    return clock, gate


def _one(g, name, history, clock, gate, link, rule, case, levels):
    h, r = link.horizon, link.separation
    pulse = clock[0]
    # The age of a release is specified by an anatomical relay index.
    x, y = link.source, link.target
    older_x, older_y = ((h+r, 0) if rule == "cue" else (h, r))
    if case == "common_cue":
        older_x, older_y = h, 0

    encode = g.population(name+".events", 4, Cell(.5))
    for pair, age in enumerate((0, older_y)):
        signal = history[age][y]
        g.connect(signal, encode[2*pair], 1., delay=1)
        g.connect(signal, encode[2*pair+1], -1., delay=1)
        g.connect(pulse, encode[2*pair+1], 1.)
    inst = g.population(name+".instructors", 4, Cell(.5))
    for t, phase in enumerate(PAY):
        group = 2*(t//2)
        index = 2*int(t in (1, 2))
        for j in (0, 1):
            g.connect(encode[group+j], inst[index+j], 1., delay=phase-4)

    address = g.population(name+".address", 3, Cell(.5))
    tonic, pos, neg = address
    g.connect(clock[h], tonic, 1., delay=PAY[0]-3)
    g.connect(pulse, tonic, 1., delay=READ-3)
    for t, phase in enumerate(PAY):
        g.connect(history[h if t < 2 else older_x][x], (pos, neg)[t % 2],
                  float(case != "no_contrast"), delay=phase-2)
    now, then = (r, 0) if case == "reverse" else (0, r)
    if case == "common_query":
        then = now
    g.connect(history[now][x], pos, 1., delay=READ-2)
    g.connect(history[then][x], neg, 1., delay=READ-2)
    if case == "late":
        # Duplicate the tonic read two ticks before the following payment.
        # Align the extra neutral gate to avoid direct modulation of learning.
        g.connect(pulse, tonic, 1., delay=PERIOD-1)

    evidence = g.population(name+".evidence", levels, Cell(.5, eta=0. if case == "frozen" else ETA))
    reports = g.population(name+".reports", levels, Cell(1.5))
    eighth = g.population(name+".eighth", 1, Cell(levels//8-.5))[0]
    half = g.population(name+".half", 1, Cell(levels//2-.5))[0]
    u = .5 if case == "half" else 1.
    for j, dst in enumerate(evidence):
        q = (j+.5)/levels
        g.connect(tonic, dst, .5+ETA*(.5-q))
        for src in ((neg, pos) if case == "rename" else (pos, neg)):
            g.connect(src, dst, .5, release=u, fixed=-.5)
        for k, src in enumerate(inst):
            positive = k in (0, 3)
            off = case == "no_instructor"
            gain = 0. if off else q if k % 2 else 1.-q
            g.connect(src, dst, float(positive), release=float(not off),
                      fixed=1. if positive else -2., mod=(0., gain))
        g.connect(gate, dst, 0., release=0., mod=(1., 0.))
        g.connect(dst, reports[j], float(case != "no_report"))
        g.connect(pulse, reports[j], 1., delay=READ-1)
        g.connect(reports[j], eighth, 1.)
        g.connect(reports[j], half, 1.)
    return Bank(link, address, inst, evidence, reports, eighth, half)


def contrast(width, links, rule="cue", levels=16, case="intact"):
    """Source and target indices refer only to fixed afferent addresses."""
    links = tuple(links)
    if (type(width) is not int or not 1 <= width <= 64 or not links or
            type(levels) is not int or levels not in LEVELS or rule not in RULES or case not in CASES):
        raise ValueError("invalid contrast circuit")
    for link in links:
        if type(link) is not Link:
            raise TypeError("expected Link")
        link.check(width)
    g = Graph()
    aff = g.sensors("input", width)
    birth = g.sensors("birth", 1)[0]
    history = _lag_chain(g, "lag", aff, max(v.horizon+v.separation for v in links))
    clock, gate = _clock(g, birth, max(v.horizon for v in links))
    if case == "late":
        g.connect(clock[0], gate, 1., delay=PERIOD-1)
    banks = tuple(_one(g, str(i), history, clock, gate, link, rule, case, levels)
                  for i, link in enumerate(links))
    g.validate()
    return Contrast(g, history, clock, gate, banks, levels, rule, case)


class ContrastStream:
    def __init__(self, width, links, rule="cue", levels=16, case="intact"):
        self.anatomy = contrast(width, links, rule, levels, case)
        self.engine = self.anatomy.graph.compile()

    def run(self, samples, *, trace=()):
        x = np.asarray(samples)
        width = len(self.anatomy.history[0])
        if (x.ndim != 2 or x.shape[1] != width or len(x) == 0 or x.dtype.kind not in "biuf"
                or not np.all((x == 0) | (x == 1))):
            raise ValueError("expected a nonempty binary observation matrix")
        if self.engine.tick % PERIOD or self.engine.tick//PERIOD + len(x) > LIMIT:
            raise ValueError("unaligned observation or exposure limit")
        frame = np.zeros((len(x), width+1), dtype=np.float32)
        frame[:, :width] = x
        if self.engine.tick == 0:
            frame[0, -1] = 1.
        return self.engine.run(frame, PERIOD, trace=trace)
