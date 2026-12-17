"""Lossless packed spikes, active ports and independently replayable witnesses for P5a."""
from collections import Counter
from dataclasses import astuple
from functools import lru_cache
from hashlib import sha256
import io
import json

import numpy as np

from neuron.streams.graph import Activity, TRACE
from neuron.streams.overlap import PERIOD, overlap
from .overlap_certificate import audit, require, same, selected


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(array):
    return sha256(array.tobytes()).hexdigest()


@lru_cache(maxsize=12)
def initial(params):
    p = overlap(*params)
    g = p.graph
    g.validate()
    proto = dict(params=params, receptor_ids=g.receptors,
                 populations={k: list(v) for k, v in g.regions.items()},
                 cells=list(map(astuple, g.cells)),
                 ports=[[astuple(edge) for edge in row] for row in g.inputs],
                 measured_ports=selected(p), trace=TRACE)
    encoded = canonical(proto)
    src = Counter(e.src for row in g.inputs for e in row)
    fanout = np.array([src[i] for i in range(len(g.cells))], dtype=np.int64)
    return p, g.compile(), encoded, fanout


def compare(a, b):
    for field in ("packed", "trace"):
        same(getattr(a, field), getattr(b, field), "clone "+field)


def suffix(seed, frames, ports, normal):
    """The independent changed tail remains strictly outside the recorded agent."""
    pivot = len(frames)//2
    require(0 < pivot < len(frames), "empty suffix prefix")
    changed = frames.copy()
    changed[pivot:, :4] = 1-changed[pivot:, :4]
    of = seed.branch().run(frames, PERIOD, trace=ports)
    compare(normal, of)
    other = seed.branch().run(changed, PERIOD, trace=ports)
    for field in ("packed", "trace"):
        same(getattr(other, field)[:pivot*PERIOD], getattr(of, field)[:pivot*PERIOD], "prefix")
    require(not np.array_equal(of.packed[pivot*PERIOD], other.packed[pivot*PERIOD]),
            "unchanged tail")
    return [pivot, digest(other.packed), digest(other.trace)]


def interventions(brain, start, row, normal, evidence=None):
    """Cut before receipt at +6 or +7. The afferent tape and clock are unchanged."""
    ports = selected(brain)
    x = np.zeros((PERIOD, len(row)))
    x[0] = row
    compare(normal, start.branch().run(x, trace=ports))
    a = [(i, 0) for i in brain.report]
    b = [(i, s) for i in (brain.above_half, brain.high) for s in range(len(brain.report))]
    if evidence is None:
        evidence = {}
    for tag, offset, cuts in (("before", 6, a), ("after", 7, a), ("receiver", 7, b)):
        ctrl = start.branch()
        head = ctrl.run(x[:offset], trace=ports)
        intact = ctrl.branch().run(x[offset:], trace=ports)
        for k in ("packed", "trace"):
            same(np.concatenate((getattr(head, k), getattr(intact, k))),
                 getattr(normal, k), "receipt replay")
        part = ctrl.cut_branch(cuts).run(x[offset:], trace=ports)
        evidence[tag] = np.concatenate([head.packed, part.packed])
        trace = evidence[tag+"_trace"] = np.concatenate([head.trace, part.trace])
        evidence[tag+"_ports"] = np.asarray(cuts)
        require(np.isfinite(trace).all(), "nonfinite acute trace")
        same(trace[:, :6], normal.trace[:, :6], "upstream graded state")
        actual = np.concatenate([head.spikes(), part.spikes()])
        expected = normal.spikes()
        if tag == "before":
            expected[:, brain.report] = 0
        if tag != "after":
            expected[:, [brain.above_half, brain.high]] = 0
        same(actual, expected, "intervention isolation")
        require(normal.spikes()[7, [brain.above_half, brain.high]].all(), "null intervention")
        for slot, phase, blocked in ((6, 6, tag == "before"), (7, 7, tag != "after")):
            observed = trace[phase, slot]
            require(observed[8] == 1 and observed[9] == observed[10] == int(not blocked),
                    "acute receipt")
            expected_drive = (1+int(not blocked) if slot == 6 else
                              int(not blocked)*int(expected[6, brain.report].sum()))
            require(observed[11] == expected_drive, "acute current")
        if tag == "after":
            same(trace, normal.trace, "late cut changed state")
    return evidence


def observe(probe, *, alternative=False, journal=None):
    # Retain references to all acquired arrays through the archive write.
    if journal is None:
        journal = {}
    journal["stage"] = "input"
    x = probe.tape()
    require(x.ndim == 2 and x.shape[1] == 4 and np.isfinite(x).all() and
            np.all((x == 0) | (x == 1)), "nonbinary sensor")
    p, seed, _, fanout = initial(probe.params)
    require(seed.tick == 0, "nonvirgin root")
    engine = seed.branch()
    ports = selected(p)
    end = probe.end
    require(end > 0, "need a common prefix")
    frames = np.zeros((len(x), 5), dtype=np.float32)
    frames[:, :4] = x
    frames[0, 4] = 1
    journal.update(stage="prefix", frames=frames, ports=np.array(ports), end=end)
    base = engine.run(frames[:end], PERIOD, trace=ports)
    journal.update(stage="continuations", base=base.packed, base_trace=base.trace)
    require(engine.tick == end*PERIOD, "prefix time")
    tail = frames[end:end+1]
    control = engine.branch().run(tail, PERIOD, trace=ports)
    journal.update(first=control.packed, first_trace=control.trace)
    compare(control, engine.branch().run(tail, PERIOD, trace=ports))
    records = [base, control]
    for j in range(end+1, len(x)):
        records.append(engine.branch().run(frames[j:j+1], PERIOD, trace=ports))
        journal[f"at{j}"] = records[-1].packed
        journal[f"trace{j}"] = records[-1].trace
    require(engine.tick == end*PERIOD, "branch alias")
    compare(control, engine.run(tail, PERIOD, trace=ports))
    packed = np.concatenate([obs.packed for obs in records]).reshape(len(x), PERIOD, -1)
    trace = np.concatenate([obs.trace for obs in records]).reshape(len(x), PERIOD, len(ports), -1)
    journal.update(stage="audit", raster=packed, trace=trace)
    diagnosis, spikes, counts, exposure = audit(probe, p, x, packed, trace)
    diagnosis["initial"] = int(counts[0])
    extras = {}
    if alternative:
        journal["stage"] = "suffix"
        observed = Activity(packed[:end+1].reshape(-1, packed.shape[-1]),
                            trace[:end+1].reshape(-1, len(ports), len(TRACE)), len(p.graph.cells))
        diagnosis["suffix"] = suffix(seed, frames[:end+1], ports, observed)
    if probe.key[0] == "one" and probe.case == "intact" and probe.paid == ((0, 1),):
        journal.update(stage="cut", acute=extras)
        pre = seed.branch()
        compare(base, pre.run(frames[:end], PERIOD, trace=ports))
        interventions(p, pre, tail[0], control, extras)
        diagnosis["cuts"] = 3
    # Exposure includes one common prefix and one terminal period per fork.
    # Terminal-tick releases are pending. Late-variant terminal events at
    # the common boundary arrive once per continuation.
    journal["stage"] = "serialize"
    n = len(p.graph.cells)
    last = np.unpackbits(packed[:, -1], axis=-1, count=n, bitorder="little")
    delivered = spikes-last[end:].sum(0, dtype=np.int64)+(len(probe.query)-1)*last[end-1].astype(int)
    diagnosis.update(key=probe.key, params=probe.params, ticks=len(x)*PERIOD,
                     spikes=int(spikes.sum()), deliveries=int(delivered @ fanout),
                     cells=n, contacts=int(fanout.sum()), trace_sha=digest(trace),
                     input_sha=digest(frames), raster_sha=digest(packed))
    # Preserve one complete final period and the birth and maturity boundaries.
    markers = {0, end, min(end, probe.h), max(0, end-1)}
    if probe.key[0] == "timing":
        i = probe.h+1
        markers.add(i)
        diagnosis.update(at_h=int(counts[i-1]), direction_change=float(
            trace[i, 3, 1, 8]-trace[i, 2, 1, 8]),
            age=float(PERIOD*i+3-trace[i, 3, 1, 2]), info=float(trace[i, 3, 1, 9]))
    markers.update(range(end, len(x)))
    keep = np.array(sorted(markers))
    buffer = io.BytesIO()
    np.savez(buffer, frames=frames, raster=packed, counts=counts, exposure=exposure,
             spike_totals=spikes, query=probe.query, keep=keep, wave=trace[keep],
             lo=trace.min((0, 1)), hi=trace.max((0, 1)), **extras)
    return diagnosis, buffer.getvalue()
