"""Endogenous contrast, paired local writes and reactivation in one connectome.

All functions except presentation() assemble immutable anatomy before birth.
See HIERARCHY.md for the time convention, supervision boundary and controls.
"""
from dataclasses import dataclass

import numpy as np

from .competition import competition, oscillator, relay
from .graph import Cell, Graph

PERIOD = 56
OUTCOME = 16
THRESHOLD = 1 / 1024
CONTROLS = ("intact", "cut", "shift", "frozen", "static", "long", "reverse",
            "uncoupled", "scramble", "shuffle", "raw", "direct")


@dataclass(frozen=True, slots=True)
class Pair:
    on: range
    off: range
    time: int


@dataclass(frozen=True)
class Area:
    cells: range
    early: Pair
    late: Pair
    request: Pair
    bus: Pair
    write: int
    afferents: np.ndarray
    distal: np.ndarray
    sign: np.ndarray
    gain: float
    fresh: bool

    @property
    def query(self):
        return self.early.time - 1

    @property
    def revisit(self):
        return self.late.time - 1


@dataclass(frozen=True)
class Circuit:
    graph: Graph
    clock: int
    source: Pair
    areas: tuple[Area, ...]
    observed: range
    code: np.ndarray
    report: range
    case: str
    period: int

    @property
    def decision(self):
        return self.areas[-1].early.time + 2


def population_code(n_tokens, width, seed):
    """Innate, constant-size, untrained assemblies for arbitrary paired tokens."""
    if (type(n_tokens) is not int or type(width) is not int or not 2 <= n_tokens <= 100
            or not 2*n_tokens <= width <= 512 or width % 2):
        raise ValueError("need 2..100 tokens and an even, sufficiently wide population")
    rng = np.random.default_rng(seed)
    code = np.zeros((n_tokens, width), dtype=bool)
    for i in range(n_tokens):
        code[i, rng.choice(width, width//2, replace=False)] = True
    # Balance the number of token afferents of each neuron as well.
    # Otherwise some neurons would be permanently silent or tonic.
    counts = code.sum(0)
    while np.ptp(counts) > 1:
        high = rng.choice(np.flatnonzero(counts == counts.max()))
        low = rng.choice(np.flatnonzero(counts == counts.min()))
        row = rng.choice(np.flatnonzero(code[:, high] & ~code[:, low]))
        code[row, high], code[row, low] = False, True
        counts[high] -= 1
        counts[low] += 1
    if len(np.unique(code, axis=0)) != n_tokens:
        raise ValueError("identical token assemblies")
    return code


def _gated_pair(g, name, cells, clock, phase):
    """Only a discharge at 'phase' can pass. Absence is an actual OFF spike."""
    a = g.population(name + ".on", len(cells), Cell(1.5))
    b = g.population(name + ".off", len(cells), Cell(.5))
    for i, first, second in zip(cells, a, b, strict=True):
        g.connect(clock, first, 1., delay=phase)
        g.connect(clock, second, 1., delay=phase)
        g.connect(i, first, 1.)
        g.connect(i, second, -1.)
    return Pair(a, b, phase+1)


def _bus(g, name, early, late, q, w, fresh):
    """One axon per polarity. Selected input and opponent share plastic ports."""
    a = g.population(name+".on", len(early.on), Cell(.5))
    b = g.population(name+".off", len(early.on), Cell(.5))
    chosen = late if fresh else early
    for data, tick, flip in ((early, q, False), (chosen, w, False),
                             (chosen, w+4, True), (late, w+5, False)):
        delay = tick - data.time - 2
        for on, off, i, j in zip(data.on, data.off, a, b, strict=True):
            g.connect(on, j if flip else i, 1., delay=delay)
            g.connect(off, i if flip else j, 1., delay=delay)
    return Pair(a, b, q-1)


def _contacts(rng, n, width, degree):
    if degree == width:
        a = np.broadcast_to(np.arange(width), (n, width))
    else:
        a = np.stack([rng.choice(width, degree, replace=False) for _ in range(n)])
    a.flags.writeable = False
    return a


def _opponents(g, dst, bus, addresses, init):
    for col, value in zip(addresses, init, strict=True):
        g.connect(bus.on[col], dst, .5+float(value), fixed=-.5)
        g.connect(bus.off[col], dst, .5-float(value), fixed=-.5)


def _write(g, name, cells, request, clock, q, w, k):
    # Modulation acts at receipt. Delayed currents alone would not suffice.
    for tick in (q, w+5, w, w+4):
        gate = relay(g, name+f".phase{tick}", (clock,), tick-1)[0]
        neutral = tick in (q, w+5)
        for cell in cells:
            g.connect(gate, cell, 0., release=0., mod=(0., -1.) if neutral else (1., 0.))
    for tick in (w, w+4):
        lag = tick - 1 - request.time
        a = relay(g, name+f".up{tick}", request.on, lag)
        b = relay(g, name+f".down{tick}", request.off, lag)
        up, down = (a, b) if tick == w else (b, a)
        for dst, exc, mod in zip(cells, up, down, strict=True):
            # Excitation arrives at an upper-bound synapse. The other
            # terminal releases only modulator and cannot charge the cell.
            g.connect(exc, dst, 1., mod=(0., 1.), fixed=k+1.)
            g.connect(mod, dst, 0., release=0., mod=(0., 1.))


def _hold(g, key, ids, lag):
    """A physical delay longer than a dendrite uses intervening spike relays."""
    for j in range(lag//64):
        ids = relay(g, key+f".span{j}", ids, 64)
    return ids, lag % 64


def _return(g, key, lower, upper, c, cutoff, period):
    # Independent distal wiring. A prior discharge makes BOTH signs more
    # effective. It does not determine which sign may arrive.
    lag = lower.request.time - upper.request.time - 1 + (period if c == "shift" else 0)
    pos, delay = _hold(g, key+".high", upper.request.on, lag)
    neg, _ = _hold(g, key+".low", upper.request.off, lag)
    for i, (plus, minus) in enumerate(zip(lower.request.on, lower.request.off, strict=True)):
        dt = lower.request.time - lower.early.time - 1
        partner = (i+1) % len(lower.cells) if c == "scramble" else i
        for cell in (plus, minus):
            g.connect(lower.early.on[partner], cell, 0. if c == "uncoupled" else 1., delay=dt)
        if c == "cut" or cutoff:
            continue
        for col, sign in zip(lower.distal[i], lower.sign[i], strict=True):
            v = -float(sign) if c == "reverse" else float(sign)
            a, b = pos[col], neg[col]
            g.connect(a, plus, v, delay=delay)
            g.connect(b, plus, -v, delay=delay)
            g.connect(a, minus, -v, delay=delay)
            g.connect(b, minus, v, delay=delay)


def _outcome(g, source, clock, top, code, observed_always, period, raw):
    observed = g.population("consequence", len(top.cells), Cell(.5))
    arrival = g.population("arrival", 1, Cell(.5))
    if observed_always:
        g.connect(clock, arrival[0], 1., delay=OUTCOME)
    else:
        for i in source:
            g.connect(i, arrival[0], 1.)
    for i, symbol in enumerate(source):
        for j in np.flatnonzero(code[i]):
            g.connect(symbol, observed[j], 1.)
    lagged, delay = _hold(g, "recent", observed, period)
    previous, _ = _hold(g, "availability", arrival, period)
    for i, z in enumerate(observed):
        plus, minus = top.request.on[i], top.request.off[i]
        # ON and OFF refer only to what is sensed. No prediction is
        # connected to these cells. Invalid pairs cause neither discharge.
        g.connect(previous[0], plus, 1., delay=delay)
        g.connect(z, plus, 1.)
        g.connect(lagged[i], plus, 0. if raw else -1., delay=delay)
        g.connect(arrival[0], minus, 1.)
        g.connect(z, minus, -1.)
        g.connect(previous[0] if raw else lagged[i], minus, 1., delay=delay)
    return observed


def _recognition(g, clock, early, code):
    # Only prediction spikes can reach this assembly. No learned weights
    # are copied to the reciprocal projection.
    pulse = relay(g, "choice.phase", (clock,), early.time)[0]
    votes = [[(early.on[i] if b else early.off[i], 1) for i, b in enumerate(row)]
             for row in code]
    return competition(g, "recall", votes, pulse)


@dataclass(frozen=True)
class Layout:
    """A type of cell repeated throughout an area. Width includes the terminal area."""
    width: int
    inputs: int
    gain: float
    initial: float
    returning: int = 0
    quorum: int = 2


def _validate(width, layouts, code, fresh, case, cut):
    if not 0 < width <= 8192 or not 1 <= len(layouts) <= 4 or case not in CONTROLS:
        raise ValueError("invalid input, depth or control")
    if len(fresh) != len(layouts)-1 or any(type(v) is not bool for v in fresh):
        raise ValueError("one choice per projection between learned areas")
    if cut is not None and (type(cut) is not int or cut not in range(len(layouts)-1)):
        raise ValueError("cut specifies the lower end of a feedback projection")
    if (code.ndim != 2 or code.dtype != bool or code.shape[1] != layouts[-1].width or
            not 2 <= len(code) <= 100 or len(np.unique(code, axis=0)) != len(code)
            or not code.any(axis=0).all() or code.all(axis=0).any()):
        raise ValueError("need distinct binary outcome populations")
    for i, p in enumerate(layouts):
        if (any(type(v) is not int for v in (p.width, p.inputs, p.quorum, p.returning))
                or not 1 <= p.width <= 2048 or not 1 <= p.inputs <= min(width, 1024)
                or not 0 <= p.initial <= .5 or not 0 < p.gain <= .5
                or any((v * 2**20) % 1 != 0 for v in (p.initial, p.gain))):
            raise ValueError("invalid width, fan-in, gain or initial value")
        if i == len(layouts)-1:
            if p.returning:
                raise ValueError("the outcome area receives its own observation")
        elif not 2 <= p.quorum <= p.returning+1 <= min(101, layouts[i+1].width+1):
            raise ValueError("invalid feedback sampling")
        width = p.width


def wire(g, clock, x, y, layouts, code, seed, *, fresh, case="intact", cut=None,
         observed_always=False, recognize=True, period=PERIOD):
    """Wire a sensory population x at the clock and y at the outcome offset.

    For continuous prediction every offset contains an observation even if
    silent. With paired symbols an empty port bank means no paired token.
    """
    code = np.array(code, copy=True)
    _validate(len(x), layouts, code, fresh, case, cut)
    if (type(period) is not int or period < PERIOD or type(observed_always) is not bool
            or type(recognize) is not bool or len(y) != len(code)
            or (recognize and code.shape[1] > 512)):
        raise ValueError("unsupported schedule or code")
    code.flags.writeable = False
    src = _gated_pair(g, "source", x, clock, 0)
    areas = []
    generators = np.random.SeedSequence(seed).spawn(2*len(layouts))
    for i, p in enumerate(layouts):
        rng = np.random.default_rng(generators[2*i])
        rng_b = np.random.default_rng(generators[2*i+1])
        top = i == len(layouts)-1
        name = f"area{i}"
        q, w, d = 3+3*i, 24+8*i, OUTCOME+2+len(layouts)-1-i
        k, n = p.inputs, p.width
        use_new = i > 0 and fresh[i-1]
        early = areas[-1].early if i else src
        late = areas[-1].late if i else src
        bus = _bus(g, name+".relay", early, late, q, w, use_new)
        gain = 0. if case == "static" or (case == "frozen" and not top) else p.gain
        sensitivity = 0. if case == "long" else -float(2*k+8)
        spec = Cell(THRESHOLD, eta=gain, threshold_rise=k/2+1, window_mod=sensitivity)
        cells = g.population(name+".principal", n, spec)
        ax = _contacts(rng, n, len(early.on), k)
        init = (2*rng.integers(2, size=(n, k))-1)*p.initial
        for dst, rows, values in zip(cells, ax, init, strict=True):
            _opponents(g, dst, bus, rows, values)
        pred = _gated_pair(g, name+".predict", cells, clock, q)
        again = _gated_pair(g, name+".revisit", cells, clock, w+5)
        threshold = 1.5 if top else p.quorum-.5
        req = Pair(g.population(name+".increase", n, Cell(threshold)),
                   g.population(name+".decrease", n, Cell(threshold)), d)
        _write(g, name, cells, req, clock, q, w, k)
        other = -1 if case == "direct" else i+1
        if not top and p.returning > layouts[other].width:
            raise ValueError("too few feedback sources")
        dist = _contacts(rng_b, n, 0 if top else layouts[other].width, p.returning)
        if case == "shuffle" and not top:
            # A fixed derangement of upper neurons, preserving every row's
            # degree and the multiset of source out-degrees and signs.
            n_source = layouts[other].width
            if n_source < 2:
                raise ValueError("cannot shuffle a single feedback source")
            dist = (dist+1) % n_source
            dist.flags.writeable = False
        sign = 2*rng_b.integers(2, size=dist.shape)-1
        sign.flags.writeable = False
        areas.append(Area(cells, pred, again, req, bus, w, ax, dist, sign, gain, use_new))
    for i in range(len(areas)-1):
        higher = areas[-1] if case == "direct" else areas[i+1]
        _return(g, f"back{i}", areas[i], higher, case, i == cut, period)
    observed = _outcome(g, y, clock, areas[-1], code, observed_always, period, case == "raw")
    read = _recognition(g, clock, areas[-1].early, code) if recognize else range(0)
    g.validate()
    return Circuit(g, clock, src, tuple(areas), observed, code, read, case, period)


def hierarchy(width, layouts, code, seed, *, fresh, case="intact", cut=None,
              observed_always=False, recognize=True):
    """Build one fixed-clock graph for punctual pairs."""
    if type(width) is not int or not 1 <= width <= 8192:
        raise ValueError("invalid prompt width")
    g = Graph()
    x = g.sensors("prompt", width)
    y = g.sensors("outcome", len(code))
    birth = g.sensors("birth", 1)[0]
    clock = oscillator(g, "sample", birth, PERIOD)
    return wire(g, clock, x, y, layouts, code, seed, fresh=fresh, case=case, cut=cut,
                observed_always=observed_always, recognize=recognize)


def presentation(c, x, y, *, birth):
    """Physical input schedule for hierarchy(). Empty paired banks are allowed."""
    x, y = np.asarray(x), np.asarray(y)
    if (x.ndim != 2 or y.ndim != 2 or not len(x) or len(x) != len(y) or
            not all(np.logical_or(z == 0, z == 1).all() for z in (x, y))):
        raise ValueError("need equally many binary observations")
    if (type(birth) is not bool or "prompt" not in c.graph.regions
            or x.shape[1] != len(c.graph.regions["prompt"]) or y.shape[1] != len(c.code)
            or (len(c.report) and (y.sum(1) > 1).any())):
        raise ValueError("input does not match the punctual circuit")
    tape = np.zeros((len(x), PERIOD, x.shape[1]+y.shape[1]+1), np.float32)
    tape[:, 1, :x.shape[1]] = x
    tape[:, 1+OUTCOME, x.shape[1]:-1] = y
    tape[0, 0, -1] = float(birth)
    return tape
