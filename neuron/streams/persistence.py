"""Transfer of error persistence through repeated local activation, PERSISTENCE.md."""
from dataclasses import dataclass
from operator import index

from .graph import Cell, Graph
from .pooling import currents

PERIOD = 48
BINS = 16
COPIES = 16
FIRST = 6
LAST = FIRST+2*(COPIES-1)
READ = LAST+2
REPORT = READ+1
RESPONSE = REPORT+1
L = 63/1024
H = 1-(1-L)**COPIES
CASES = ("intact", "mandatory", "always", "raw", "frozen", "no_counter",
         "no_teacher", "extra_decay", "tie_high", "inverted",
         "rotated", "count", "consecutive", "delayed")


@dataclass(frozen=True)
class Persistence:
    graph: Graph
    donors: tuple[tuple[int, ...], ...]
    routes: tuple[int, ...]
    case: str
    estimates: range
    projections: tuple[tuple[int, int], ...]
    admissions: tuple[tuple[int, int], ...]
    teachers: tuple[tuple[int, int], ...]

    @property
    def width(self):
        return len(self.routes)

    @property
    def regions(self):
        return self.graph.regions


def _reference(g, sensor, birth, clock, frozen):
    # Recurrence resides in the single common sampler. Two successive
    # discharges of the same axon arrive at phases 2 and 3.
    width = len(sensor)
    pulse = g.population("read_clock", 1, Cell(.5))[0]
    g.connect(birth, pulse, 1.)
    g.connect(clock, pulse, 1., delay=PERIOD-1)
    g.connect(clock, pulse, 1.)
    target = g.population("target", width, Cell(.5))
    learn = g.population("reference", width, Cell(9/16, eta=0. if frozen else 15/64,
                                                   rho=8/15, teaching_drop=17/32))
    out = g.population("prediction", width, Cell(1.5))
    for y, t, cell, r in zip(sensor, target, learn, out, strict=True):
        g.connect(y, t, 1.)
        g.connect(pulse, cell, 0., mod=(1., 0.), fixed=1/16)
        g.connect(t, cell, 0., release=0., mod=(0., 1.))
        g.connect(cell, r, 1.)
        g.connect(clock, r, 1., delay=2)
    return out


def _contrast(g, sensor, prediction, groups, case):
    width = len(sensor)
    up = g.population("unexpected_on", width, Cell(.5))
    down = g.population("unexpected_off", width, Cell(.5))
    again = g.population("repeat_on", width, Cell(1.5))
    absent = g.population("repeat_off", width, Cell(.5))
    addressed = list(prediction)
    if case == "rotated":
        for group in groups:
            for j, ch in enumerate(group):
                addressed[ch] = prediction[group[(j+1) % len(group)]]
    for i, y in enumerate(sensor):
        for dst, sign in ((up, 1.), (down, -1.)):
            g.connect(y, dst[i], sign, delay=1)
            g.connect(addressed[i], dst[i], 0. if case == "count" else -sign, delay=PERIOD-3)
        # Compare the previous mismatch with the new sensor, independently
        # of whether the reference prediction itself has since changed.
        for src, dst, sign in ((up, again, 1.), (down, absent, -1.)):
            g.connect(src[i], dst[i], 1., delay=PERIOD)
            g.connect(y, dst[i], sign, delay=2)
    return (up, down), (again, absent)


def _group(g, clock, groups, mismatch, repeated, case):
    n = len(groups)
    event = g.population("coincident", n, Cell(2.5))
    majority = g.population("majority", n, Cell(.5))
    ask = g.population("query", n, Cell(.5))
    on = g.population("confirmed", n, Cell(.5))
    off = g.population("unconfirmed", n, Cell(.5))
    trust = g.population("confidence", n, Cell(.5, eta=0. if case == "frozen" else .25))
    permit = g.population("permission", n, Cell(1.5))
    admissions = []
    for i, group in enumerate(groups):
        for ch in group:
            for src in mismatch:
                g.connect(src[ch], event[i], 1.)
                g.connect(src[ch], majority[i], -1., delay=PERIOD+1)
            for src in repeated:
                g.connect(src[ch], majority[i], 2.)
        g.connect(clock, ask[i], 1.)
        port = g.connect(event[i], ask[i], float(case != "no_counter"), delay=PERIOD+3)
        admissions.append((ask[i], port))
        g.connect(majority[i], on[i], 1., delay=2)
        g.connect(majority[i], off[i], -1., delay=2)
        g.connect(clock, off[i], 1., delay=5)
        g.connect(ask[i], trust[i], 3/8, mod=(1., 0.))
        g.connect(on[i], trust[i], 1., mod=(0., .5))
        g.connect(off[i], trust[i], 0., mod=(0., .5), fixed=-1.)
        # Every branch is anatomical. Inputs from trust at the unrelated
        # teacher phase can never reach the 1.5 threshold alone.
        base, present, prior = {
            "raw": (0., 2., 0.), "always": (2., 0., 0.),
            "inverted": (0., 2., -1.), "mandatory": (0., 0., 0.),
        }.get(case, (0., 1., 1.))
        if case == "consecutive":
            g.connect(event[i], permit[i], 1., delay=PERIOD)
            prior = 0.
        else:
            g.connect(clock, permit[i], base, delay=2)
        g.connect(event[i], permit[i], present)
        g.connect(trust[i], permit[i], prior)
    return permit, tuple(admissions)


def _transmit(g, sensor, clock, permit, routes, case):
    """Delay on upstream projections only. Keep plastic receipt at delay zero."""
    n = len(sensor)
    arrive = g.population("received", n, Cell(.5))
    activate = g.population("release", n, Cell(.5))
    teach = g.population("instruction", n, Cell(1.5))
    projections = []
    for i, group in enumerate(routes):
        port = g.connect(permit[group], arrive[i], 1., delay=PERIOD if case == "delayed" else 0)
        projections.append((arrive[i], port))
        for t in range(FIRST, LAST, 2):
            g.connect(arrive[i], activate[i], 1., delay=t-6)
            g.connect(arrive[i], activate[i], 1., delay=t-5)
            g.connect(arrive[i], teach[i], float(case != "extra_decay"), delay=t-6)
            g.connect(sensor[i], teach[i], 1., delay=t-1)
        for t in (LAST, LAST+1):
            g.connect(clock, activate[i], 1., delay=t-2)
        g.connect(clock, teach[i], 1., delay=LAST-2)
        g.connect(sensor[i], teach[i], 1., delay=LAST-1)
    return activate, teach, tuple(projections)


def _turnover(g, clock, activate, teach, case):
    n = len(activate)
    start = len(g.cells)
    instructors = []
    for j in range(BINS):
        q = (j+.5)/BINS
        cells = g.population(f"rate.{j}", n, Cell(q+1/16, eta=0. if case == "frozen" else L,
                                                   rho=32/63, teaching_drop=q+1/32))
        for i, cell in enumerate(cells):
            g.connect(activate[i], cell, 0., mod=(1., 0.), fixed=1/16)
            port = g.connect(teach[i], cell, 0., release=0., mod=(0., float(case != "no_teacher")))
            instructors.append((cell, port))
    estimates = range(start, len(g.cells))
    outputs = g.population("forecast", n*BINS, Cell(1.5))
    report = g.population("response", n, Cell(BINS/2 + (-.5 if case == "tie_high" else .5)))
    for k, dst in enumerate(outputs):
        g.connect(estimates[k], dst, 1.)
        g.connect(clock, dst, 1., delay=REPORT-2)
        g.connect(dst, report[k % n], 1.)
    return estimates, tuple(instructors)


def persistence(donors, routes, *, case="intact"):
    """Fixed groups of four. Routes specify a source group for each destination."""
    groups = tuple(tuple(index(v) for v in group) for group in donors)
    dest = tuple(index(v) for v in routes)
    n = len(dest)
    if case not in CASES:
        raise ValueError("unknown anatomy")
    if not groups or any(len(x) != 4 for x in groups):
        raise ValueError("four donors required")
    if sorted(i for group in groups for i in group) != list(range(n)):
        raise ValueError("groups must partition the electrodes")
    if sorted(dest) != [i for i in range(len(groups)) for _ in range(4)]:
        raise ValueError("each group must have four recipients")
    if any(i in groups[src] for i, src in enumerate(dest)):
        raise ValueError("recipients must be disjoint from their donors")
    g = Graph()
    sensor = g.sensors("sensor", n)
    birth = g.sensors("birth", 1)[0]
    clock = g.population("clock", 1, Cell(.5))[0]
    g.connect(birth, clock, 1.)
    g.connect(clock, clock, 1., delay=PERIOD-1)
    ref = _reference(g, sensor, birth, clock, case == "frozen")
    unexpected, repeated = _contrast(g, sensor, ref, groups, case)
    permit, admissions = _group(g, clock, groups, unexpected, repeated, case)
    activate, teach, cuts = _transmit(g, sensor, clock, permit, dest, case)
    estimates, teachers = _turnover(g, clock, activate, teach, case)
    g.validate()
    return Persistence(g, groups, dest, case, estimates, cuts, admissions, teachers)


class PersistenceStream:
    def __init__(self, p):
        self.spec = p
        self.engine = p.graph.compile()

    @property
    def tick(self):
        return self.engine.tick

    def branch(self, cut=()):
        clone = object.__new__(type(self))
        clone.spec = self.spec
        ports = tuple(cut)
        clone.engine = self.engine.cut_branch(ports) if ports else self.engine.branch()
        return clone

    def run(self, samples, *, trace=()):
        if samples.ndim != 2 or samples.shape[1] != self.spec.width:
            raise ValueError("unexpected sensory width")
        return self.engine.run(currents(samples, self.tick == 0), PERIOD, trace=trace)
