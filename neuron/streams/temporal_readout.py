"""One plastic PAULA comparator with a feed-forward delay line.

The sampler and delayed instruction are those of overlap/interference.
Every cycle the recipient cells measure the recent spike count. No stage
signal, external counter, observed weight or change of operating mode.
"""
from dataclasses import dataclass

from .competition import oscillator
from .graph import Cell, Graph
from .interference import _axons, _fibers, LESIONS
from .overlap import HORIZONS, PERIOD, _detectors

CASES = LESIONS + ("disperse", "immediate", "reverse_ports", "low")


@dataclass(frozen=True)
class TemporalReadout:
    graph: Graph
    triplets: range
    addresses: range
    repeat: range
    evidence: int
    report: int
    past: range
    recipient: range


def temporal_readout(supports, horizon=1, *, level=1, width=4, initial=None, lesion="intact"):
    """Read an integer cut in quarter units, with half a quarter of margin.

    Initial strengths, when given, are integers in sixteenths. Pass a single
    tuple indexed by physical contact, fixed at birth before renaming.
    """
    r, contacts = _fibers(supports)
    if (type(horizon) is not int or horizon not in HORIZONS or
            type(level) is not int or not 1 <= level <= 4*r or
            type(width) is not int or width not in (2, 4) or lesion not in CASES):
        raise ValueError("unsupported anatomy")
    if initial is None:
        initial = (8,)*len(supports)
    if (type(initial) is not tuple or len(initial) != len(supports) or
            any(type(x) is not int or not 0 <= x <= 16 for x in initial)):
        raise ValueError("one initial sixteenth per address")
    if lesion == "rename":
        initial = initial[::-1]
    if lesion == "low":
        if level == 1:
            raise ValueError("low-threshold intervention would be inert")
        level = 1
    g = Graph()
    sensors = g.sensors("afferents", 4)
    birth = g.sensors("birth", 1)[0]
    sampler = oscillator(g, "sampler", birth, PERIOD)
    ids, on, off = _detectors(g, sensors, sampler, lesion)
    addresses, repeat = _axons(g, ids, contacts, len(supports), horizon, lesion)
    gain = 0. if lesion == "frozen" else .5
    evidence = g.population("evidence", 1, Cell((level-.5)/4, eta=gain))[0]
    for src, k in zip(repeat, initial, strict=True):
        g.connect(src, evidence, k/16, mod=(1/r, 0.))
    g.connect(on, evidence, 1., mod=(0., .5), fixed=r-1)
    g.connect(off, evidence, 0., mod=(0., .5), fixed=-r)
    report = g.population("report", 1, Cell(1.5))[0]
    g.connect(evidence, report, 0. if lesion == "severed" else 1.)
    g.connect(sampler, report, 1., delay=4)

    past = g.population("past", width-1, Cell(.5))
    source = report
    for dst in past:
        # A one-tick change per relay disperses coincidences. Inter-pulse
        # transmission remains intact, including spikes outside the read phase.
        delay = PERIOD-1+int(lesion == "disperse")
        g.connect(source, dst, 1., delay=delay)
        source = dst
    first = len(g.cells)
    for j in range(width):
        dst = g.population(f"recipient{j}", 1, Cell(j+.5))[0]
        inputs = [report, *past]
        if lesion == "reverse_ports":
            inputs.reverse()
        for src in inputs:
            g.connect(src, dst, 0. if lesion == "immediate" and src != report else 1.)
    recipient = range(first, first+width)
    g.validate()
    return TemporalReadout(g, ids, addresses, repeat, evidence, report, past, recipient)
