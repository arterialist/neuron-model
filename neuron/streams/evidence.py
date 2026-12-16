"""Opponent teaching on original reward_hebb contacts.

The contact records signed evidence relative to one probability threshold.
For the proof assumptions and failure cases see COUNT_PROTOCOL.md. All state
including the short history, sampler and teaching gates lives in the graph.
"""
from dataclasses import dataclass

import numpy as np

from .competition import oscillator
from .graph import Cell, Graph
from .prediction import Predictor

PERIOD = 44
LEVELS = 8
ETA = 2.0**-20
MAX_SAMPLES = 2**19 - 1
VARIANTS = ("local", "four", "irregular", "temporal", "displaced", "silenced",
            "frozen", "shifted", "late")


@dataclass(frozen=True)
class Evidence:
    graph: Graph
    forecast: Predictor
    cues: range
    on: range
    off: range


def _surround_ids(shape, displaced):
    """Fixed local axons. Leading dimensions of a 3D shape index polarity."""
    if len(shape) == 1:
        h, w = 1, shape[0]
        offsets = ((0, -2), (0, -1), (0, 1), (0, 2))
    elif len(shape) == 3:
        _, h, w = shape
        offsets = ((0, -1), (0, 1), (-1, 0), (1, 0))
    else:
        raise ValueError("expected cochlear line or polarity, rows, columns")
    plane = h*w
    if min(shape) < 1 or (h == 1 and w < 6) or (h > 1 and min(w, h) < 2):
        raise ValueError("empty or undersized sensory sheet")
    shift = plane//2 if displaced else 0
    for i in range(int(np.prod(shape))):
        p, index = divmod(i, plane)
        y, x = divmod(index, w)
        yield [p*plane+((y+dy)*w+x+dx+shift) % plane for dy, dx in offsets
               if 0 <= y+dy < h and 0 <= x+dx < w]


def _code(g, pulse, fields, targets):
    """Parallel signed coincidence, one active cell per binary pattern."""
    for k, dst in enumerate(targets):
        g.connect(pulse, dst, len(fields) - k.bit_count())
        for j, src in enumerate(fields):
            g.connect(src, dst, 1. if (k >> j) & 1 else -1.)


def _analyzers(g, aff, clock, fibers, variant):
    n = len(aff)
    # Copies at tick one of the current and preceding sampling cycles.
    delays = [g.population("direct", n, Cell(.5))]
    for src, dst in zip(aff, delays[0], strict=True):
        g.connect(src, dst, 1.)
    for lag in range(1, 5 if variant == "temporal" else 3):
        taps = g.population(f"past{lag}", n, Cell(.5))
        for src, dst in zip(delays[-1], taps, strict=True):
            g.connect(src, dst, 1., delay=PERIOD-1)
        delays.append(taps)
    if variant != "temporal":
        nearby = g.population("surround", n, Cell(1.5))
        previous = g.population("past_surround", n, Cell(.5))
        for j, sources in enumerate(fibers):
            for k in sources:
                g.connect(aff[k], nearby[j], 0. if variant == "silenced" else 1.)
            g.connect(nearby[j], previous[j], 1., delay=PERIOD-1)
        delays += [nearby, previous]
    a = g.population("pair", 4*n, Cell(1.5))
    b = g.population("triple", 8*n, Cell(2.5))
    cues = g.population("conjunction", 32*n, Cell(1.5))
    on = g.population("on", n, Cell(.5))
    off = g.population("off", n, Cell(.5))
    for j in range(n):
        fields = [ids[j] for ids in delays]
        _code(g, clock, fields[:2], a[4*j:4*j+4])
        _code(g, clock, fields[2:], b[8*j:8*j+8])
        for pattern, dst in enumerate(cues[32*j:32*j+32]):
            g.connect(a[4*j + pattern%4], dst, 1.)
            g.connect(b[8*j + pattern//4], dst, 1.)
        src = delays[0][(j + int(variant == "shifted")) % n]
        g.connect(src, on[j], 1.)
        g.connect(src, off[j], -1.)
        g.connect(clock, off[j], 1.)
    return cues, on, off


def _repeat(g, cues, birth, clock, variant):
    # First release reaches the plastic port at +5. A second release
    # reaches it at +3 of the next frame, simultaneous with the teacher.
    repeated = g.population("repeat", len(cues), Cell(.5))
    if variant == "irregular":
        pulse = oscillator(g, "collateral_rhythm", birth, 7)
        # Sample the faster oscillator once. Avoid broadcasting all of its
        # unused off-phase pulses to every presynaptic collateral.
        selected = g.population("sampled_collateral", 1, Cell(1.5))[0]
        g.connect(clock, selected, 1.)
        g.connect(pulse, selected, 1.)
        coincidence = g.population("optional_read", len(cues), Cell(1.5))
    for i, src in enumerate(cues):
        g.connect(src, repeated[i], 1.)
        g.connect(src, repeated[i], 1., delay=PERIOD-2)
        if variant == "four":
            for wait in (1, 2, 3):
                g.connect(src, repeated[i], 1., delay=wait)
        elif variant == "irregular":
            g.connect(selected, coincidence[i], 1., delay=1)
            g.connect(src, coincidence[i], 1.)
            g.connect(coincidence[i], repeated[i], 1., delay=1)
        elif variant == "late":
            g.connect(src, repeated[i], 1., delay=PERIOD-4)
    return repeated


def evidence_graph(shape, variant="local"):
    if variant not in VARIANTS:
        raise ValueError(variant)
    fibers = list(_surround_ids(shape, variant == "displaced"))
    n = len(fibers)
    g = Graph()
    aff = g.sensors("afferent", n)
    birth = g.sensors("birth", 1)[0]
    clock = oscillator(g, "sampler", birth, PERIOD)
    cues, on, off = _analyzers(g, aff, clock, fibers, variant)
    repeated = _repeat(g, cues, birth, clock, variant)
    plastic = []
    output = g.population("forecast", n*LEVELS, Cell(.5))
    # The first teaching response has no antecedent cue. Inhibit every
    # teaching time by the endogenous sampler, including that first one.
    suppress = {"four": (7, 8, 9), "irregular": (8,), "late": (2,)}.get(variant, ())
    for j in range(LEVELS):
        q = (j + .5)/LEVELS
        bank = g.population(f"evidence{j}", n, Cell(.5, eta=0. if variant == "frozen" else ETA))
        plastic.append(bank)
        for i, dst in enumerate(bank):
            for src in repeated[32*i:32*i+32]:
                g.connect(src, dst, .5+ETA*(.5-q), mod=(1., 0.))
            g.connect(on[i], dst, 1., mod=(0., 1.-q))
            g.connect(off[i], dst, 0., mod=(0., q), fixed=-1.)
            post = output[i*LEVELS+j]
            g.connect(dst, post, 1.)
            for tick in (4, *suppress):
                g.connect(clock, post, -2., delay=tick-2)
    return Evidence(g, Predictor(repeated, tuple(plastic), output), cues, on, off)


class EvidenceStream:
    """One fixed-frequency afferent stream. No access to trial boundaries."""

    def __init__(self, shape, variant="local"):
        self.anatomy = evidence_graph(shape, variant)
        self.engine = self.anatomy.graph.compile()
        self.channels = len(self.anatomy.on)

    def run(self, samples, *, trace=()):
        if (samples.ndim != 2 or samples.shape[1] != self.channels or
                not np.all((samples == 0) | (samples == 1))):
            raise ValueError("expected a matrix of binary sensory events")
        if self.engine.tick//PERIOD + len(samples) > MAX_SAMPLES:
            raise ValueError("outside the bounded evidence horizon")
        x = np.zeros((len(samples), self.channels + 1), dtype=np.float32)
        x[:, :-1] = samples
        if self.engine.tick == 0 and len(x):
            x[0, -1] = 1.
        return self.engine.run(x, PERIOD, trace=trace)
