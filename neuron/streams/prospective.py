"""Compare possible effects with the same contacts later used for credit.

See PROSPECTIVE.md for timing, bounds, controls and proof obligations.
This module declares anatomy only. All query and credit events are spikes.
"""
from dataclasses import dataclass
from collections.abc import Sequence

from .graph import Graph, Cell


@dataclass(frozen=True)
class Prospective:
    actions: int
    targets: int
    bins: int
    readouts: tuple[range, ...]
    comparator: range
    relay: range
    selected: range
    positive: range
    negative: range
    times: tuple[int, ...]

    def levels(self, command: int, target: int, *, read=0):
        if not (0 <= command < self.actions and 0 <= target < self.targets):
            raise IndexError("unknown action or sensory component")
        start = (command*self.targets + target)*self.bins
        return self.readouts[read][start:start+self.bins]


def prospective(g: Graph, name: str, contexts: Sequence[int], motor: Sequence[int],
                outcomes: Sequence[int], pulse: int, *, period: int, context_tick: int,
                motor_tick: int, outcome_tick: int, extra_queries=(), boundaries=(),
                bins=4, eta=.25, frozen=False, drop_credit=False, shift_credit=0):
    """One initial context, optional later queries and at most one overt action.

    'pulse' fires at tick 1. Context spikes are mutually exclusive at each
    query time. A boundary is (source, tick) with tick no later than the
    outcome. Neither queries nor boundaries are values supplied by the host.
    """
    n, a, c = len(contexts), len(motor), len(outcomes)
    boundaries = tuple(boundaries)
    if (min(a, c, n) < 1 or type(bins) is not int or bins < 1 or bins & (bins-1)
            or type(eta) is not float or not 0 < eta <= .5 or type(shift_credit) is not int):
        raise ValueError("invalid prospective projection")
    # Midpoints have denominator 2*bins. All attainable efficacy values
    # must be exact on the shared binary32 grid, even close to a tie.
    if eta.as_integer_ratio()[1]*(2*bins) > 2**24:
        raise ValueError("rate divided by twice the bin count must be a multiple of 2^-24")
    queries = ((context_tick, contexts), *extra_queries)
    times = tuple(t for t, _ in queries)
    if (any(type(x) is not int for x in (*times, period, motor_tick, outcome_tick)) or
            not 1 <= outcome_tick < context_tick or not context_tick+3 < motor_tick < period <= 63 or
            any(x >= y for x, y in zip(times, times[1:])) or
            times[-1]+3 >= period or period+outcome_tick-times[-1] <= n+2 or
            any(len(context) != n for _, context in queries) or
            len({i for _, ctx in queries for i in ctx}) != len(queries)*n or
            len(set(motor)) != a or any(type(t) is not int or not 0 <= t <= outcome_tick
                                        for _, t in boundaries)):
        raise ValueError("overlapping, ambiguous or unsafe query and credit timing")
    on = g.population(name+".on", c, Cell(.5))
    off = g.population(name+".off", c, Cell(.5))
    for j, y in enumerate(outcomes):
        g.connect(y, on[j], 1.)
        g.connect(y, off[j], -1.)
        g.connect(pulse, off[j], 1., delay=outcome_tick-1)
        for src, tick in boundaries:
            for target in (on[j], off[j]):
                g.connect(src, target, -2., delay=outcome_tick-tick)
    commit = g.population(name+".selected", a*n, Cell(1.5))
    relay = g.population(name+".relay", a*n, Cell(.5))
    for i in range(a):
        for j, ctx in enumerate(contexts):
            k = i*n+j
            g.connect(ctx, commit[k], 1., delay=motor_tick-context_tick)
            g.connect(motor[(i+shift_credit) % a], commit[k], 1.)
            for _, srcs in queries:
                g.connect(srcs[j], relay[k], 1.)
            g.connect(commit[k], relay[k], 0. if drop_credit else 1.,
                      delay=period+outcome_tick-motor_tick-1)
    bank = g.population(name+".evidence", a*c*bins, Cell(.5, eta=0. if frozen else eta))
    views = tuple(g.population(f"{name}.read{i}", len(bank), Cell(1.5)) for i in range(len(times)))
    for k, post in enumerate(bank):
        pair, b = divmod(k, bins)
        i, j = divmod(pair, c)
        q = (b+.5)/bins
        for src in relay[n*i:n*(i+1)]:
            g.connect(src, post, .5-eta*q, mod=(1., 0.))
        g.connect(on[j], post, 1., mod=(0., 1.-q))
        g.connect(off[j], post, 0., mod=(0., q), fixed=-1.)
        for t, cells in zip(times, views, strict=True):
            g.connect(post, cells[k], 1.)
            g.connect(pulse, cells[k], 1., delay=t+1)
    return Prospective(a, c, bins, views, bank, relay, commit, on, off, tuple(t+3 for t in times))
