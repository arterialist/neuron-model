"""An anatomical fault and independent observers for the P2e order test."""


import numpy as np

from neuron.streams.evidence import LEVELS, MAX_SAMPLES, PERIOD, evidence_graph
from neuron.streams.graph import Cell, TRACE
from .peak_study import Counts

CHANNELS = 12
A, B = 16, 8
FOCI = (2, 9)
GAPS = (2, 33, 34, 41)
SIZE = 260
CASES = ("swap", "identity", "masked", "swap_frozen", "identity_frozen")
RANDOM = ("permuted", "identity", "removed")
Q = np.arange(1, 16, 2, dtype=np.int32)
SCALE = 2**24
equal = np.testing.assert_array_equal


def pair(reverse=False, size=SIZE):
    x = np.zeros((size, CHANNELS), bool)
    for j, i in enumerate(FOCI[::-1] if reverse else FOCI):
        x[1, i] = True
        x[0, [i-1, i+1]] = True
        x[3+j::2, [i-1, i+1]] = True
    return x


def random_stream(seed):
    rng = np.random.default_rng(seed)
    p = rng.integers(1, 16, (8, CHANNELS))
    x = rng.integers(0, 16, (1024, CHANNELS)) < p.repeat(128, axis=0)
    return x, np.array([rng.permutation(32) for _ in range(CHANNELS)])


def routing(case, permutation=None):
    if case not in (*CASES, *RANDOM):
        raise ValueError("unknown perturbation")
    pi = np.tile(np.arange(32), (CHANNELS, 1))
    if case == "permuted":
        if (not isinstance(permutation, np.ndarray) or permutation.dtype.kind not in "iu" or
                not np.array_equal(np.sort(permutation, axis=-1), pi)):
            raise ValueError("expected a bijection on each channel")
        pi = permutation.copy()
    elif case in ("swap", "masked", "swap_frozen"):
        pi[:, [A, B]] = (B, A)
    enabled = np.full(pi.shape, case != "removed")
    if case == "masked":
        enabled[:, [A, B]] = False
    return pi, enabled


def anatomy(gap, case, permutation=None):
    """Wire this graph once at birth. Leave the comparator ports unchanged."""
    if type(gap) is not int or gap not in GAPS:
        raise ValueError("outside the declared gap set")
    pi, active = routing(case, permutation)
    a = evidence_graph((CHANNELS,), "frozen" if case.endswith("_frozen") else "local")
    g = a.graph
    for i in range(CHANNELS):
        for k, dest in enumerate(pi[i]):
            src = a.cues[32*i+k]
            dst = a.forecast.relay[32*i+int(dest)]
            g.connect(src, dst, float(active[i, k]), delay=42-gap)
    clock = g.regions["sampler"][0]
    for dst in a.forecast.forecast:
        # At gap 2 the next clock suppresses the donor one tick later.
        g.connect(clock, dst, -2., delay=0 if gap == 2 else 46-gap)
    for name, cut in (("read", ()), ("cut", (4, 5)), ("sham", (6, 7))):
        for i, dst in enumerate(g.population(name, CHANNELS, Cell(1.5))):
            for bit in range(4, 8):
                strength = 1. if bit < 6 else .125
                g.connect(a.forecast.forecast[i*LEVELS+bit], dst, 0. if bit in cut else strength)
    return a


def stimulus(x):
    if x.dtype != bool or x.ndim != 2 or x.shape[1] != CHANNELS or not 1 <= len(x) <= MAX_SAMPLES:
        raise ValueError("invalid stimulus")
    inp = np.zeros((len(x), CHANNELS+1), np.float32)
    inp[:, :-1] = x
    inp[0, -1] = 1
    return inp


def probes(a, paired):
    return [(a.forecast.plastic[j][i], k) for i in (FOCI if paired else FOCI[:1])
            for j in (4, 5) for k in ((A, B, 4, 12, 32, 33) if paired else (A, B, 33))]


def observer(x, gap, case, permutation=None):
    """Predict from the stimulus only. The arrays below never enter a graph."""
    stimulus(x)
    pi, active = routing(case, permutation)
    cue, kt, peak = Counts((CHANNELS,)).extend(x)
    address = np.arange(CHANNELS)
    n = np.zeros((CHANNELS, 32), np.int32)
    k = np.zeros_like(n)
    c = np.zeros((*n.shape, LEVELS), np.int32)
    offsets = np.empty((*x.shape, LEVELS), np.int32)
    donors = np.empty_like(offsets)
    recent = np.zeros_like(offsets, bool)
    watches = np.empty((len(x), 2, 2, 4), np.int32)
    frozen = case.endswith("_frozen")

    def load(idx, key):
        return 16*k[idx, key, None]+8-Q*(1+n[idx, key, None]-2*c[idx, key])

    for t, key in enumerate(cue):
        if t and not frozen:
            old = cue[t-1]
            hit = x[t]
            n[address, old] += 1
            k[address, old] += hit
            c[address, old] += recent[t-1] & ~hit[:, None]
        offsets[t] = load(address, key)
        donors[t] = load(address, pi[address, key])
        recent[t] = (donors[t] >= 0) & active[address, key, None] & (gap <= 33)
        watches[t] = load(np.array(FOCI)[:, None], np.array([A, B, 4, 12]))[:, :, 4:6].transpose(0, 2, 1)
    if np.any(c > n[:, :, None]-k[:, :, None]) or np.any(c[:, :, 1:] > c[:, :, :-1]):
        raise ValueError("unordered contamination")
    for row in (offsets, donors):
        if (abs(row) > SCALE//2).any() or np.any((row[:, :, 1:] >= 0) & (row[:, :, :-1] < 0)):
            raise ValueError("inconsistent predicted threshold levels")
    bits = offsets >= 0
    if case == "identity":
        equal(bits.sum(-1), peak if gap < 34 else kt)
    if (gap >= 34 and not frozen) or case == "removed":
        equal(bits.sum(-1), kt)
    extra = active[address, cue]
    return dict(cue=cue, donor=pi[address, cue], active=extra, offsets=offsets, watches=watches,
                bits=bits, read=(donors >= 0) & extra[:, :, None], kt=kt, peak=peak, faults=c)


def inspect_pulses(a, out, x, expected, gap, case):
    """Check complete rasters, then reconstruct C from measured spikes."""
    n = len(x)
    t = PERIOD*np.arange(n)
    r = a.graph.regions
    zero = np.zeros((n*PERIOD, CHANNELS), bool)
    source = np.arange(CHANNELS)
    limit = n-int(gap == 2)
    extra = t[:limit]+47-gap
    ordinary = t+5
    echo = t[1:]+3
    for group, truth, phase in ((a.on, x, 2), (a.off, ~x, 2), (r["afferent"], x, 0)):
        full = zero.copy()
        full[phase::PERIOD] = truth
        equal(out.spikes(group), full)
    birth = out.spikes(r["birth"])
    equal(np.flatnonzero(birth), [0])
    equal(np.flatnonzero(out.spikes(r["sampler"])), t+1)
    # A zero-weight collateral can still deliver an event. Its relay must be silent.
    for ids, relay in ((a.cues, False), (a.forecast.relay, True)):
        pulse = out.spikes(ids).reshape(-1, CHANNELS, 32)
        target = np.zeros_like(pulse)
        target[(t+3+int(relay))[:, None], source, expected["cue"]] = 1
        if relay:
            target[(echo-1)[:, None], source, expected["cue"][:-1]] = 1
            target[(extra-1)[:, None], source, expected["donor"][:limit]] = expected["active"][:limit]
        equal(pulse, target)
    compare = np.stack([out.spikes(bank) for bank in a.forecast.plastic], -1)
    truth = np.zeros_like(compare)
    truth[ordinary] = expected["bits"]
    truth[extra] = expected["read"][:limit]
    truth[t+3] = x[:, :, None]
    equal(compare, truth)
    truth.fill(0)
    truth[t+6] = expected["bits"]
    emitted = out.spikes(a.forecast.forecast).reshape(truth.shape)
    equal(emitted, truth)
    vote = emitted[:, :, 4] & emitted[:, :, 5]
    correct = np.zeros_like(vote)
    correct[1:] = vote[:-1]
    for name in ("read", "sham", "cut"):
        equal(out.spikes(r[name]), zero if name == "cut" else correct)
    # Independently accumulate from measured event timing, including silent donors.
    hit = (compare[echo-gap] > 0) & (out.spikes(a.off)[echo-1, :, None] > 0) & (gap < 34)
    if case.endswith("_frozen"):
        hit.fill(False)
    context = out.spikes(a.forecast.relay)[echo-1].reshape(-1, CHANNELS, 32).argmax(2)
    counts = np.zeros_like(expected["faults"])
    np.add.at(counts, (source, context), hit)
    equal(counts, expected["faults"])


def inspect_grades(a, out, x, expected, gap, ports):
    """Compare assigned port weights and actual local information on every tick."""
    z = out.trace
    if not np.isfinite(z).all():
        raise ValueError("invalid grade")
    times = np.arange(len(z))
    t = np.arange(len(x))*PERIOD
    inst = t+3
    echoes = inst[1:]
    echo_of = np.maximum(0, (times-3)//PERIOD)
    relay = out.spikes(a.forecast.relay).reshape(-1, CHANNELS, 32)
    for col, (cell, port) in enumerate(ports):
        j = next(j for j, bank in enumerate(a.forecast.plastic) if cell in bank)
        i = cell-a.forecast.plastic[j].start
        q = Q[j]/16
        v = z[:, col]
        hit = x[:, i]
        source = a.graph.inputs[cell][port].src
        info = np.zeros(len(z))
        info[1:] = out.spikes([source])[:-1, 0]
        equal(v[:, TRACE.index("info")], info)
        if port < 32:
            k = (A, B, 4, 12).index(port)
            code = expected["watches"][echo_of, FOCI.index(i), j-4, k]
            equal((v[:, TRACE.index("weight")]-.5)*SCALE, code)
        m = np.zeros((len(z), 2))
        m[1:, 0] = relay[:-1, i].sum(1)
        m[inst, 1] = np.where(hit, 1-q, q)
        equal(v[:, 6:8], m)
        equal(v[:, 1], out.spikes([cell])[:, 0])
        equal(v[:, 4], .5)
        equal(v[:, 5], 34.-32*v[:, 3])
        off = echoes[~hit[1:]]
        if np.any(v[off, -1] >= .5):
            raise ValueError("OFF drove the comparator")
        equal(off-v[off, 2] <= v[off, 5], (v[off-gap, 1] > 0) & (gap < 34))
        equal(v[inst[hit], 2], inst[hit])
        equal((v[t+5, -1]-.5)*SCALE, expected["offsets"][:, i, j])


def upstream(a, out, x, ports):
    """Co-located control and independent deletion. No continuation from the control."""
    g = a.graph
    consumer = g.regions["read"].start
    edges = [(i, k) for i in range(consumer, len(g.cells)) for k in range(len(g.inputs[i]))]
    muted = g.compile().cut_branch(edges).run(stimulus(x), PERIOD, trace=ports)
    equal(muted.trace, out.trace)
    equal(muted.spikes(range(consumer, muted.count)), 0)
    stop = consumer//8
    equal(muted.packed[:, :stop], out.packed[:, :stop])
    mask = (1 << (consumer % 8))-1
    equal(muted.packed[:, stop] & mask, out.packed[:, stop] & mask)
