"""Lossless spike recording and independent checks for the PAULA pooling experiment.

The recorder can observe completed blocks and branch copies. It has no setter
for neural state. No measurement is sent to a live population.
"""
from dataclasses import astuple
import hashlib
import json
import struct
import zlib

import numpy as np

from neuron.streams.graph import TRACE
from neuron.streams.pooling import GATE, PERIOD, READ, REPORT, TRANSMIT, PoolStream
from .pool_audit import Signals, check, equal, observe, oracle

STEP = 128


def digest(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.data)
    return h.hexdigest()


def anatomy(p):
    """Canonical ordered regions, cell parameters, and each assigned port in order."""
    g = p.graph
    record = struct.Struct("<IdBdddd")
    header = dict(
        regions=[(key, r.start, r.stop, astuple(g.cells[r.start])) for key, r in g.regions.items()],
        receptors=g.receptors, taps=[len(r) for r in g.inputs],
        fields=list(g.cells[0].__dataclass_fields__),
        contacts=["src", "weight", "delay", "release", "mod0", "mod1", "fixed"],
        layout=record.format, groups=p.populations, address=p.recipients,
        horizons=p.horizons, bins=p.bins, slots=p.slots, window=p.window,
    )
    data = bytearray(json.dumps(header, separators=(",", ":"), allow_nan=False).encode()+b"\n")
    for row in g.inputs:
        for e in row:
            data.extend(record.pack(e.src, e.weight, e.delay, e.release, *e.mod, e.fixed))
    return data


def keep_anatomy(path, p, create):
    blob = anatomy(p)
    if create:
        with path.open("xb") as f:
            f.write(zlib.compress(blob, 1))
    check(zlib.decompress(path.read_bytes()) == blob, "changed contact or cell")
    return hashlib.sha256(blob).hexdigest()


def witnesses(p):
    return ((p.fast.plastic[0], 0), (p.slow.plastic[0], 0), (p.fast.plastic[0], 1),
            (p.gates[0], 0), (p.gates[-1], 0), (p.transmission[0], 1),
            (p.transmission[len(p.transmission)//2], 1), (p.report[0], 0))


def instructed(p, z):
    # The credit spike need not be zero on a negative input. Preserve it too.
    q = np.stack([z.spikes(r.plastic)[2::PERIOD].reshape(-1, p.bins, p.width)
                  for r in (p.fast, p.slow)], axis=1)
    check(np.all(q[:, :, :-1] >= q[:, :, 1:]), "non-prefix instruction")
    return q.sum(2, dtype=np.uint8)


def delayed(p):
    """Identify the root, phase and row delay of each long conduction axon."""
    delays = {}
    for name, ids in p.graph.regions.items():
        if not name.startswith("axon."):
            continue
        dst, = ids
        contact, = p.graph.inputs[dst]
        src = contact.src
        check(contact.delay == 59 and contact.weight == 1., "changed chain")
        if src in delays:
            root, phase, lag = delays[src]
        else:
            root, phase, lag = src, TRANSMIT if src in p.magnitude else READ, 0
            check(root in p.magnitude or root in p.fast.output or root in p.slow.output,
                  "unknown chain origin")
        delays[dst] = root, phase, lag+6
    groups = {}
    for dst, (src, phase, lag) in delays.items():
        groups.setdefault((phase, lag), []).append((src, dst))
    return [(phase, lag, *np.array(pairs).T) for (phase, lag), pairs in groups.items()]


def restore(p, data, disconnected=False, step=STEP):
    """Decode every cell spike using measured prefix counts, never fitted weights.

    Reconstruction is required to equal the digest of the *whole* original
    spike matrix at every chunk. All non-thermometer outputs have explicit rules.
    """
    y = data["input"]
    n, b, k = p.width, p.bins, p.slots
    regions = p.graph.regions
    chains = delayed(p)
    history = max(max(p.horizons), max((d for _, d, *_ in chains), default=0))
    j = np.arange(b)
    for start in range(0, len(y), step):
        stop, lo = min(start+step, len(y)), max(0, start-history)
        s, m = slice(start, stop), stop-start
        full = np.zeros((m, PERIOD, len(p.graph.cells)), np.uint8)
        def put(ids, phase, x):
            full[:, phase, ids.start:ids.stop] = np.asarray(x).reshape(m, len(ids))
        put(regions["events"], 0, y[s])
        if start == 0:
            full[0, 0, regions["birth"].start] = 1
        for name, phase in (("sampler", 1), ("doublet", 1), ("doublet", 3)):
            full[:, phase, regions[name].start] = 1
        put(regions["outcome"], 1, y[s])
        q = data["memory"][lo:stop].astype(np.int16)
        digits = j < q[..., None]
        delta = q[:, 0] - q[:, 1]
        spread = j[None, :, None, None] < np.stack((delta, -delta), axis=-1)[:, None]
        for i, rates in enumerate((p.fast, p.slow)):
            put(rates.plastic, 2, j[None, :, None] < data["instructed"][s, i, None, :])
            put(rates.plastic, 4, digits[-m:, i].transpose(0, 2, 1))
            put(rates.output, READ, digits[-m:, i])
        put(p.magnitude, TRANSMIT, spread[-m:])
        meet = np.zeros((m, len(p.horizons), 2, n, b), np.uint8)
        for hi, lag in enumerate(p.horizons):
            a = max(0, lag-start)
            if a < m:
                past = digits[start+a-lo-lag:stop-lo-lag]
                meet[a:, hi] = past & y[start+a:stop, None, :, None]
        put(p.coincidence, 1, meet)
        # Restore the long relays also across block boundaries.
        for phase, lag, src, dst in chains:
            a = max(0, lag-start)
            if a >= m:
                continue
            part = slice(start+a-lo-lag, stop-lo-lag)
            if phase == TRANSMIT:
                x = spread[part].reshape(m-a, -1)[:, src-p.magnitude.start]
            else:
                offsets = np.where(src < p.slow.output.start, src-p.fast.output.start,
                                   src-p.slow.output.start+n*b)
                x = digits[part].reshape(m-a, -1)[:, offsets]
            full[a:, phase, dst] = x
        selectors = np.arange(k) < data["gates"][s, ..., None]
        put(p.gates, GATE, selectors)
        for lag, region in enumerate(p.relayed, start=1):
            a = max(0, lag-start)
            bits = np.zeros_like(selectors)
            if a < m:
                bits[a:] = np.arange(k) < data["gates"][start+a-lag:stop-lag, ..., None]
            put(region, GATE, bits)
            if lag == p.advice_delay:
                selectors = bits
        fast = selectors[:, :, p.recipients, :, None]
        if disconnected:
            fast = np.zeros_like(fast)
        slots = np.stack((fast, ~fast), axis=1)
        put(p.transmission, TRANSMIT, slots & digits[-m:, :, None, :, None, :])
        put(p.report, REPORT, data["response"][s])
        yield np.packbits(full.reshape(m*PERIOD, -1), axis=1, bitorder="little")


def intervention(p, x, prior, stream, probes, original):
    """Branch with events in flight. No host action can affect the factual rollout."""
    plain = prior.branch()
    replay = plain.run(x, trace=probes)
    for field in ("packed", "trace"):
        equal(getattr(original, field), getattr(replay, field), "unaltered state copy")
    check(plain.tick == stream.tick, "copy clock")
    cut = prior.branch(p.returns).run(x, trace=probes)
    check(np.isfinite(cut.trace).all(), "nonfinite branch")
    # All cells preceding the first transmission cell include delay relays and gates.
    n = p.transmission.start
    equal(original.packed[:, :n//8], cut.packed[:, :n//8], "upstream of the return")
    if n%8:
        equal(original.spikes(range(n-n%8, n)), cut.spikes(range(n-n%8, n)), "last upstream bits")
    equal(original.trace[:, :5], cut.trace[:, :5], "learned and selector state")
    measured = observe(p, cut, disconnected=True)
    changes = np.flatnonzero((original.packed != cut.packed).any(1))
    if len(changes):
        check(changes[0]%PERIOD == TRANSMIT, "effect before arrival or without transmission")
    return dict(cut_forecast=measured.forecast.astype(np.uint8), cut_response=measured.response,
                cut_change_ticks=changes, cut_packed=digest(cut.packed), cut_trace=digest(cut.trace),
                branch_tick=prior.tick)


def capture(p, y, case, *, at=None, spread_order=None):
    """One trajectory. Measurements are independent of the network.

    at designates a predetermined identical-history experiment in addition
    to a full suffix-change test. The arithmetic oracle sees the complete past.
    """
    check(len(y)%STEP == 0, "partial block")
    probes = witnesses(p)
    stream = PoolStream(p)
    dis = case == "no_return"
    pieces = {key: [] for key in ("memory", "gates", "forecast", "response", "instructed",
                                  "pre_read", "post_read", "gate_current", "report_current",
                                  "packed_sha", "trace_sha", "excerpt", "wave", "indices")}
    extra = {}
    if at is not None:
        check(0 < at < len(y) and at%STEP == 0, "intervention time")
        changed = y.copy()
        changed[at:] ^= 1
        # Make the boundary internal to a single call in the counterfactual.
        twin = stream.branch().run(changed[:at+STEP], trace=probes)
    for start in range(0, len(y), STEP):
        x = y[start:start+STEP]
        check(stream.tick == start*PERIOD, "clock drift")
        if start == at:
            prior = stream.branch()
        z = stream.run(x, trace=probes)
        check(np.isfinite(z.trace).all(), "nonfinite witness")
        if at is not None and start <= at:
            sl = slice(start*PERIOD, (start+STEP)*PERIOD)
            if start < at:
                for field in ("packed", "trace"):
                    equal(getattr(z, field), getattr(twin, field)[sl], "changed prefix")
            else:
                check(not np.array_equal(z.packed[0], twin.packed[sl][0]), "inert suffix change")
                extra = intervention(p, x, prior, stream, probes, z)
                extra.update(twin_sha=digest(twin.packed), twin_trace=digest(twin.trace))
                del twin, prior
        observed = observe(p, z, disconnected=dis)
        for key, value in vars(observed).items():
            pieces[key].append(value.astype(np.uint8))
        pieces["instructed"].append(instructed(p, z))
        for label, phase in (("pre_read", 2), ("post_read", 4)):
            rr = z.trace[phase::PERIOD, :2]
            equal(rr[:, :, 9], np.ones((STEP, 2)), "unit receipt")
            expected = (x[:, 0] if phase == 2 and case != "no_teacher"
                        else np.zeros(STEP))
            equal(rr[:, :, 7], np.repeat(expected[:, None], 2, axis=1), "local teacher")
            equal(rr[:, :, 6], np.ones((STEP, 2)), "local clock")
            pieces[label].append(rr[:, :, 8].copy())
        pieces["gate_current"].append(z.trace[GATE::PERIOD, 3:5, 11].copy())
        pieces["report_current"].append(z.trace[REPORT::PERIOD, -1, 11].copy())
        pieces["packed_sha"].append(digest(z.packed))
        pieces["trace_sha"].append(digest(z.trace))
        if start in (0, at, len(y)-STEP):
            select = np.array([0, 1, STEP-2, STEP-1])
            rows = (select[:, None]*PERIOD + np.arange(PERIOD)).flatten()
            pieces["indices"].append(rows + start*PERIOD)
            pieces["excerpt"].append(z.packed[rows])
            pieces["wave"].append(z.trace[rows])
    data = {k: np.array(v) if k.endswith("_sha") else np.concatenate(v)
            for k, v in pieces.items()}
    data.update(input=y, probes=probes, trace_fields=TRACE, **extra)
    check(stream.tick == PERIOD*len(y), "incorrect total exposure")
    result = Signals(*(data[k] for k in ("memory", "gates", "forecast", "response")))
    diagnostic = {}
    oracle(p, y, result, case, spread_order=spread_order, diagnostics=diagnostic)
    equal(data["pre_read"], diagnostic["state"][:, :, 0], "efficacy before retrieval")
    equal(data["report_current"], result.forecast[:, 0, 0], "summed recipient current")
    data["boundary"] = diagnostic["boundary"]
    for i, restored in enumerate(restore(p, data, dis)):
        check(digest(restored) == data["packed_sha"][i], f"spike reconstruction block {i}")
    return data
