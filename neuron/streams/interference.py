"""Hidden-incidence interference experiments in one static PAULA graph.

Only current binary afferents plus a single birth pulse enter this learner.
The caller specifies a wiring diagram once. No probe analysis enters here.
"""
from dataclasses import dataclass

import numpy as np

from .competition import oscillator
from .graph import Cell, Graph
from .overlap import ETA, HORIZONS, LEVELS, LIMIT, PERIOD, _detectors

MODES = ("linear", "fast", "fast_prior", "count", "quarter")
LESIONS = ("intact", "frozen", "rename", "reroute", "severed", "no_echo", "shifted")


@dataclass(frozen=True)
class Interference:
    graph: Graph
    triplets: range
    addresses: range
    repeat: range
    evidence: range
    report: range
    any_response: int
    complete: int


def parity(axes, bit):
    """Column supports for one parity class. Two cues per axis."""
    if type(axes) is not int or axes not in (3, 4) or type(bit) is not int or bit not in (0, 1):
        raise ValueError("expected three or four axes and a parity bit")
    return tuple(tuple(i for i in range(8) if (word >> ((i//2) % axes)) & 1 == i % 2)
                 for word in range(1 << axes) if word.bit_count() % 2 == bit)


def _fibers(supports):
    if not 1 <= len(supports) <= 18:
        raise ValueError("contact budget")
    contacts = [[] for _ in range(8)]
    for slot, labels in enumerate(supports):
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("empty or repeated cue within a contact")
        for i in labels:
            if type(i) is not int or not 0 <= i < 8:
                raise ValueError("invalid cue")
            contacts[i].append(slot)
    r = len(contacts[0])
    if r not in (2, 4) or any(len(row) != r for row in contacts):
        raise ValueError("every cue must have exactly two or exactly four active ports")
    return r, contacts


def _axons(g, triplets, contacts, size, horizon, lesion):
    stages = triplets
    for delay in range(1, horizon):
        past = g.population(f"pending{delay}", len(triplets), Cell(.5))
        for src, dst in zip(stages, past, strict=True):
            g.connect(src, dst, 1., delay=PERIOD-1)
        stages = past
    ids = g.population("address", size, Cell(.5))
    repeat = g.population("repeat", size, Cell(.5))
    for src, dst in zip(ids, repeat, strict=True):
        g.connect(src, dst, 1.)
    if lesion == "rename":
        contacts = [[size-1-j for j in row] for row in contacts]
    for i, source in enumerate(triplets):
        for slot in contacts[i]:
            g.connect(source, ids[slot], 1.)
        # Swap the two cue identities on the first rail for credit only.
        echo = 1-i if lesion == "reroute" and i < 2 else i
        for slot in contacts[echo]:
            g.connect(stages[i], ids[slot], 0. if lesion == "no_echo" else 1., delay=PERIOD-2)
    return ids, repeat


def interference(supports, horizon=1, mode="count", *, levels=16, lesion="intact", offset=0.):
    """Build the complete connectome. Offset is an excluded threshold perturbation."""
    r, contacts = _fibers(supports)
    if (type(horizon) is not int or horizon not in HORIZONS or mode not in MODES
            or type(levels) is not int or levels not in LEVELS or lesion not in LESIONS):
        raise ValueError((horizon, mode, levels, lesion))
    count = mode in ("count", "quarter")
    if (count and (offset != 0. or levels != 16)) or offset not in (0., -1/(16*levels), 1/(16*levels)):
        raise ValueError("unsupported readout parameters")
    g = Graph()
    aff = g.sensors("afferents", 4)
    birth = g.sensors("birth", 1)[0]
    sampler = oscillator(g, "sampler", birth, PERIOD)
    triplets, on, off = _detectors(g, aff, sampler, lesion)
    ids, repeat = _axons(g, triplets, contacts, len(supports), horizon, lesion)
    eta = .5 if count else ETA if mode == "linear" else .25
    gain = 0. if lesion == "frozen" else eta
    prior = eta if mode == "fast_prior" else ETA
    scale = 4 if mode == "quarter" else 1
    n = r*scale if count else levels
    start = len(g.cells)
    for j in range(n):
        q = .5 if count else (j+.5)/n
        threshold = (j+.5)/scale if count else r/2+offset
        dst = g.population(f"evidence{j}", 1, Cell(threshold, eta=gain))[0]
        for src in repeat:
            g.connect(src, dst, .5+prior*(.5-q), mod=(1/r, 0.))
        g.connect(on, dst, 1., mod=(0., 1.-q), fixed=r-1)
        g.connect(off, dst, 0., mod=(0., q), fixed=-r)
    evidence = range(start, start+n)
    report = g.population("report", n, Cell(1.5))
    any_response = g.population("any_response", 1, Cell(.5))[0]
    complete = g.population("complete", 1, Cell(n-.5))[0]
    for src, dst in zip(evidence, report, strict=True):
        g.connect(src, dst, 0. if lesion == "severed" else 1.)
        g.connect(sampler, dst, 1., delay=4)
        g.connect(dst, any_response, 1.)
        g.connect(dst, complete, 1.)
    g.validate()
    return Interference(g, triplets, ids, repeat, evidence, report, any_response, complete)


def afferents(samples, *, start):
    x = np.asarray(samples)
    if (type(start) is not int or start < 0 or x.ndim != 2 or x.shape[1] != 4
            or x.dtype.kind not in 'biuf' or len(x) == 0
            or not np.all((x == 0) | (x == 1)) or len(x)+start > LIMIT):
        raise ValueError("outside the four-bit input or bounded history domain")
    values = np.zeros((len(x), 5), dtype=np.float32)
    values[:, :4] = x
    if start == 0 and len(values):
        values[0, 4] = 1.
    return values


def deliver(stream, samples, *, start, trace=()):
    """Issue the fixed 24-tick sample clock, never an operation selected by activity."""
    x = afferents(samples, start=start)
    if stream.tick != PERIOD*start:
        raise ValueError("noncontiguous exposure or incomplete pulse period")
    result = stream.run(x, period=PERIOD, trace=trace)
    if stream.tick != PERIOD*(start+len(x)):
        raise ValueError("unexpected pulse count")
    return result
