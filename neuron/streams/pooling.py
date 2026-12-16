"""Causal use of two synaptic timescales. Equations, bounds and phases in POOLING.md."""
from dataclasses import dataclass

import numpy as np

from .graph import Cell, Graph


PERIOD = 10
SCALE = 1 / 128
RATES = ((31/256, 16/31), (511/65536, 256/511))
READ, GATE, TRANSMIT, REPORT = 5, 2, 6, 7
CASES = ("intact", "competition", "fast", "slow", "half", "frozen",
         "no_teacher", "no_return")


@dataclass(frozen=True)
class Rates:
    plastic: range
    output: range


@dataclass(frozen=True)
class Pool:
    graph: Graph
    populations: tuple[tuple[int, ...], ...]
    recipients: tuple[int, ...]
    horizons: tuple[int, ...]
    bins: int
    slots: int
    window: int
    fast: Rates
    slow: Rates
    magnitude: range
    coincidence: range
    gates: range
    transmission: range
    report: range
    returns: tuple[tuple[int, int], ...]
    teacher: tuple[tuple[int, int], ...]

    relayed: tuple[range, ...] = ()
    advice_delay: int = 0

    @property
    def delivered(self):
        return self.relayed[self.advice_delay-1] if self.advice_delay else self.gates

    @property
    def width(self):
        return len(self.recipients)


def _memory(g, channels, bins, clock, relay, teach, case):
    output, sources = [], []
    for name, (eta, rho) in zip(("fast", "slow"), RATES, strict=True):
        start = len(g.cells)
        for j in range(bins):
            q = (j + .5) / bins
            threshold = q + 1/16
            cells = g.population(f"{name}.{j}", channels,
                Cell(threshold, eta=0. if case == "frozen" else eta, rho=rho,
                     teaching_drop=q + 1/32))
            for ch, cell in enumerate(cells):
                g.connect(relay, cell, 0., mod=(1., 0.), fixed=1/16)
                port = g.connect(teach[ch], cell, 0., release=0.,
                                 mod=(0., float(case != "no_teacher")))
                sources.append((cell, port))
        learned = range(start, len(g.cells))  # j, channel
        forecast = g.population(name + ".estimate", channels*bins, Cell(.5))
        for i, out in enumerate(forecast):
            ch, j = divmod(i, bins)
            g.connect(learned[j*channels + ch], out, 1.)
            g.connect(clock, out, -2., delay=1)
        output.append(Rates(learned, forecast))
    return (*output, tuple(sources))


def _magnitude(g, fast, slow, channels, bins):
    """Paired half-wave rectification and a binary thermometer, no multiplication."""
    start = len(g.cells)
    for j in range(bins):
        group = g.population(f"spread.{j}", 2*channels, Cell(j + .5))
        for k, dst in enumerate(group):
            ch, side = divmod(k, 2)
            sign = 1. if side == 0 else -1.
            for b in range(ch*bins, (ch+1)*bins):
                g.connect(fast.output[b], dst, sign)
                g.connect(slow.output[b], dst, -sign)
    return range(start, len(g.cells))


class _Conduction:
    """Share fixed delay relays. Every relay is a neuron in this same Graph."""
    def __init__(self, graph):
        self.graph = graph
        self.relays = {}

    def route(self, src, travel):
        if travel < 1:
            raise ValueError("noncausal projection")
        while travel > 64:
            if src not in self.relays:
                dst = self.graph.population(f"axon.{src}", 1, Cell(.5))[0]
                self.graph.connect(src, dst, 1., delay=59)
                self.relays[src] = dst
            src = self.relays[src]
            travel -= 60
        return src, travel - 1


def _mature(g, axon, y, memories, horizons, bins):
    # The delayed bit from t-h and Y[t] must meet at +1.
    count = len(y) * bins
    both = g.population("conjunction", len(horizons)*2*count, Cell(1.5))
    for i, dst in enumerate(both):
        block, which = divmod(i, count)
        h, mode = divmod(block, 2)
        src, d = axon.route(memories[mode].output[which], horizons[h]*PERIOD + 1 - READ)
        g.connect(src, dst, 1., delay=d)
        g.connect(y[which//bins], dst, 1.)
    return both


def _selection(g, axon, donors, horizons, window, slots, bins, memories,
               spread, coincidence, width, clock, case):
    """An array of distinct postsynaptic cells computes consecutive comparisons."""
    gates = g.population("selector", len(horizons)*len(donors)*slots, Cell(SCALE*.5/slots))
    for a, dst in enumerate(gates):
        index, m = divmod(a, slots)
        h, p = divmod(index, len(donors))
        step = 1 - (2*m+1)/slots
        if case == "competition":
            step = 0.
        enabled = case not in ("fast", "slow", "half")
        bias = case == "fast" or (case == "half" and 2*m < slots)
        g.connect(clock, dst, float(bias))
        for ch in donors[p]:
            for j in range(bins):
                odd = 2*j+1
                ix = ch*bins+j
                for k in range(window):
                    age = (horizons[h]+k)*PERIOD
                    for mode, orientation in enumerate((1, -1)):
                        # Mistakes on a positive target and the squared count term.
                        src = coincidence[(2*h + mode)*bins*width + ix]
                        raw = memories[mode].output[ix]
                        mag = spread[2*(j*width+ch) + mode]
                        for source, lag, gain in (
                            (raw, age + GATE - READ, -orientation*odd),
                            (src, k*PERIOD + GATE - 1, orientation*2*bins),
                            (mag, age + GATE - TRANSMIT, step*odd),
                        ):
                            source, d = axon.route(source, lag)
                            g.connect(source, dst, gain*SCALE if enabled else 0., delay=d)
    return gates


def _transmit(g, width, bins, slots, horizons, memories, gates, recipients, pools, case):
    # Two physically separate slot populations per rate. F AND G, S AND (NOT G).
    per = width*slots*bins
    arms = []
    for i, threshold in enumerate((1.5, .5)):
        arms.append(g.population(f"transmit.{i}", per*len(horizons), Cell(threshold)))
    report = g.population("recipient", width*len(horizons), Cell(bins*slots/2))
    returns = []
    for i, out in enumerate(report):
        h, ch = divmod(i, width)
        base = (h*pools + recipients[ch])*slots
        for j in range(slots):
            for k in range(bins):
                for mode, sign in enumerate((1, -1)):
                    cell = arms[mode][(i*slots+j)*bins+k]
                    g.connect(memories[mode].output[ch*bins+k], cell, 1.)
                    gain = 0. if case == "no_return" else sign
                    port = g.connect(gates[base+j], cell, gain, delay=TRANSMIT-GATE-1)
                    returns.append((cell, port))
                    g.connect(cell, out, 1.)
    return range(arms[0].start, arms[-1].stop), report, tuple(returns)


def _route_spread(g, gates, groups, order, slots):
    """Structure-matched control, before compile. Permute only magnitude terminals."""
    # Each gate has a clock input and then consecutive (raw, coincidence, magnitude)
    # triplets. Copy the third contacts first to preserve the original axon IDs,
    # including the long conduction chains. Do not change the relay populations.
    contacts = [g.inputs[gate][3::3] for gate in gates]
    for index, gate in enumerate(gates):
        h, p = divmod(index//slots, len(groups))
        source = (h*len(groups)+order[p])*slots + index%slots
        g.inputs[gate][3::3] = contacts[source]


def pooling(populations, recipients, *, horizons=(1, 4, 20), bins=16, slots=4, window=4,
            case="intact", spread_order=None, relay_depth=0, advice_delay=0):
    """One disjoint partition of all channels, one donor index per recipient.

    A control may deliberately use a channel's own group. Membership is fixed
    before exposure. No Python state changes a projection at runtime.
    """
    groups = tuple(tuple(group) for group in populations)
    address = tuple(recipients)
    horizons = tuple(horizons)
    n = len(address)
    entries = (*horizons, *address, *(ch for group in groups for ch in group))
    if (not groups or not all(groups) or not n or not horizons or
            not all(isinstance(i, int) and not isinstance(i, bool) for i in (*entries, bins, slots, window))
            or sorted(ch for group in groups for ch in group) != list(range(n))
            or min(address) < 0 or max(address) >= len(groups)
            or bins not in (2, 4, 8, 16, 32) or slots not in (1, 2, 4, 8)
            or not 1 <= window <= 16 or max(map(len, groups))*window*6*bins+1 >= 4096
            or not 1 <= min(horizons) <= max(horizons) <= 32 or len(set(horizons)) != len(horizons)
            or type(relay_depth) is not int or type(advice_delay) is not int
            or not 0 <= advice_delay <= relay_depth <= 32
            or case not in CASES or (case == "half" and slots == 1)):
        raise ValueError("unsupported pooling geometry or condition")
    g = Graph()
    aff = g.sensors("events", n)
    birth = g.sensors("birth", 1)[0]
    clock = g.population("sampler", 1, Cell(.5))[0]
    g.connect(birth, clock, 1.)
    g.connect(clock, clock, 1., delay=PERIOD-1)
    relay = g.population("doublet", 1, Cell(.5))[0]
    g.connect(birth, relay, 1.)
    g.connect(clock, relay, 1., delay=PERIOD-1)
    g.connect(clock, relay, 1., delay=1)
    teach = g.population("outcome", n, Cell(.5))
    for src, dst in zip(aff, teach, strict=True):
        g.connect(src, dst, 1.)
    fast, slow, teacher = _memory(g, n, bins, clock, relay, teach, case)
    mag = _magnitude(g, fast, slow, n, bins)
    axon = _Conduction(g)
    both = _mature(g, axon, aff, (fast, slow), horizons, bins)
    gates = _selection(g, axon, groups, horizons, window, slots, bins,
                       (fast, slow), mag, both, n, clock, case)
    if spread_order is not None:
        order = tuple(spread_order)
        if (not all(type(i) is int for i in order) or sorted(order) != list(range(len(groups)))
                or any(len(groups[i]) != len(groups[j]) for i, j in enumerate(order))):
            raise ValueError("spread permutation must preserve donor counts")
        _route_spread(g, gates, groups, order, slots)
    # Match the full relay chain across conditions. Each terminal still uses
    # the same fixed four-tick return, only the presynaptic source changes.
    relayed = [gates]
    for age in range(1, relay_depth+1):
        copy = g.population(f"comparison.{age}", len(gates), Cell(.5))
        for x, y in zip(relayed[-1], copy, strict=True):
            g.connect(x, y, 1., delay=PERIOD-1)
        relayed.append(copy)
    source = relayed[advice_delay]
    send, report, returns = _transmit(g, n, bins, slots, horizons, (fast, slow), source,
                                      address, len(groups), case)
    return Pool(g, groups, address, horizons, bins, slots, window, fast, slow, mag, both,
                gates, send, report, returns, teacher, tuple(relayed[1:]), advice_delay)


def currents(samples, birth):
    """Only unscaled binary events and a single initial pulse."""
    if samples.ndim != 2 or not len(samples) or not np.isin(samples, (0, 1)).all():
        raise ValueError("expected a nonempty binary matrix")
    x = np.zeros((len(samples), samples.shape[1]+1), np.float32)
    x[:, :-1] = samples
    x[0, -1] = int(birth)
    return x


class PoolStream:
    """Causal boundary for a fixed graph. The only extra receptor pulse is birth."""

    def __init__(self, pool: Pool):
        self.pool = pool
        self.engine = pool.graph.compile()

    def _copy(self, engine):
        new = object.__new__(type(self))
        new.pool = self.pool
        new.engine = engine
        return new

    def branch(self, cut=()):
        ports = tuple(cut)
        return self._copy(self.engine.cut_branch(ports) if ports else self.engine.branch())

    @property
    def tick(self):
        return self.engine.tick

    def run(self, samples, *, trace=()):
        if samples.ndim != 2 or samples.shape[1] != self.pool.width:
            raise ValueError("unexpected sensory width")
        return self.engine.run(currents(samples, self.tick == 0), PERIOD, trace=trace)
