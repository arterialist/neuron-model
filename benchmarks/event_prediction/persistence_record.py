"""P4a append-only recording. A completed trial cannot influence a simulation."""
import numpy as np

from neuron.streams.graph import TRACE
from neuron.streams.persistence import (
    BINS, FIRST, LAST, PERIOD, READ, REPORT, RESPONSE, PersistenceStream,
)
from .persistence_audit import restore
from .pool_audit import check, equal
from .pool_record import digest

STEP = 128
ELECTRODES = (("reference", 0), ("confidence", 0), ("query", 1), ("permission", 1),
              ("received", 0), ("rate.0", 0), ("rate.15", 0), ("response", 0))


def probes(p):
    return tuple((p.regions[name][0], port) for name, port in ELECTRODES)


def _phases(a, phase, value, label):
    """One or a few nonzero phases. Require silence at all remaining ticks."""
    expected = np.zeros_like(a)
    for i, v in zip(phase, value, strict=True):
        expected[:, i] = v
    equal(a, expected, label)


def check_witness(p, x, h, trace):
    """Compare the graded samples with the independent computation after exposure."""
    # Stored in memory during a life. trace shape (n, period, ports, 5).
    ref, trust, query, permit, arrival, low, high, response = trace.transpose(2, 0, 1, 3)
    m0, m1, w, info, drive = range(5)
    event = h.mismatch[:, 0] >= 3
    _phases(query[..., info], [4], [event], "query port delivery including muted contacts")
    _phases(query[..., drive], [2, 7], [1., h.paid[:, 0]], "eligibility")
    _phases(permit[..., info], [4], [event], "coincidence receipt")
    _phases(trust[..., m0], [3, 8], [1., h.paid[:, 0]], "counter M0")
    equal(trust[..., info], trust[..., m0], "counter credit")
    _phases(trust[..., m1], [8], [.5], "signed instructor")
    before, after = h.confidence[:, 0]/8, h.after[:, 0]/8
    bipolar = 2.*h.majority[:, 0]-1
    _phases(trust[..., drive], [3, 8], [before, bipolar + before*h.paid[:, 0]], "signed drive")
    equal(trust[..., w], np.where(np.arange(PERIOD) < 8, before[:, None], after[:, None]),
          "counter time")
    _phases(arrival[..., info], [5], [h.permit[:, p.routes[0]]], "broadcast receipt")
    _phases(arrival[..., drive], [5], [h.received[:, 0]], "transmitted permission")
    _phases(ref[..., m0], [2, 3], [1., 1.], "reference clock")
    _phases(ref[..., m1], [2], [x[:, 0]], "positive instruction")
    equal(ref[..., info], ref[..., m0], "reference deliveries")
    equal(ref[:, 2, w], h.reference.at("weight")[:, 0], "reference read")
    equal(ref[:, 3, w], h.reference.at("post")[:, 0], "reference stored")
    equal(low, high, "opposite threshold weights and inputs")
    active = np.zeros_like(low[..., m0])
    active[:, FIRST+1:LAST+1] = h.received[:, :1]
    active[:, LAST+1:READ+1] = 1.
    teach = np.zeros_like(active)
    if p.case != "no_teacher":
        if p.case != "extra_decay":
            teach[:, FIRST+1:LAST+1:2] = h.received[:, :1]*x[:, :1]
        teach[:, LAST+1] = x[:, 0]
    equal(low[..., m0], active, "local M0")
    equal(low[..., m1], teach, "local M1")
    equal(low[..., info], active, "release train")
    # At both ends of the comparator bank check ALL local writes, including
    # off-phase stability and the distinction between receipt and later query.
    b = h.recipient
    pos = np.cumsum(active, axis=None, dtype=np.int64).reshape(active.shape)
    end = b.index[-1, 0]+1
    seq = np.empty(end*2+1)
    seq[0] = 0
    seq[1::2], seq[2::2] = b.weight[:end], b.post[:end]
    equal(low[..., w], seq[pos], "plastic weight")
    equal(low[..., drive], np.where(active, seq[np.maximum(0, pos-1)]+1/16, 0.), "input charge")
    _phases(response[..., drive], [RESPONSE], [b.at("read")[:, 0]], "reader sum")


def validate(p, x, packed, witness):
    rebuilt, h = restore(p, x)
    equal(packed, rebuilt, "complete packed raster")
    check_witness(p, x, h, witness)
    return h


def branch(brain, x, i, normal, ports):
    """Unchanged replay and suffix change inside a call, without editing a live state."""
    twin = brain.branch()
    ctrl = twin.run(x, trace=ports)
    for name in ("packed", "trace"):
        equal(getattr(ctrl, name), getattr(normal, name), "branch fidelity " + name)
    y = x.copy()
    y[i:] ^= 1
    changed = brain.run(y, trace=ports)
    for name in ("packed", "trace"):
        prefix = slice(None, i*PERIOD)
        equal(getattr(changed, name)[prefix], getattr(ctrl, name)[prefix], "prefix " + name)
    check(not np.array_equal(changed.packed[i*PERIOD], ctrl.packed[i*PERIOD]), "inert suffix")
    return dict(twin=digest(changed.packed), twin_trace=digest(changed.trace))


def phase(packed, region, at):
    ids = np.asarray(region)
    return (packed[at::PERIOD, ids//8] >> (ids%8).astype(np.uint8)) & 1


def counts(p, packed):
    count = np.zeros(len(p.graph.cells), np.int64)
    for i in range(0, len(packed), PERIOD*STEP):
        a = np.unpackbits(packed[i:i+PERIOD*STEP], axis=1, bitorder="little", count=len(count))
        count += a.sum(0, dtype=np.int64)
    return count


def capture(p, x, *, twin=False):
    """The only input to a brain.run is the next block of binary samples."""
    brain = PersistenceStream(p)
    ports = probes(p)
    n = len(x)
    at = (n//2)//STEP*STEP
    keep = np.array(sorted({t for t in (0, 1, 511, 512, at-1, at, n-1) if 0 <= t < n}))
    packed = np.empty((n*PERIOD, (len(p.graph.cells)+7)//8), dtype=np.uint8)
    selected = np.empty((n, PERIOD, len(ports), 5), dtype="<f8")
    extra, wave, traces, rasters = {}, [], [], []
    lo = np.full((len(ports), len(TRACE)), np.inf)
    hi = -lo
    for i in range(0, n, STEP):
        check(brain.tick == i*PERIOD, "lost sample")
        block = x[i:i+STEP]
        copied = brain.branch() if twin and i == at else None
        z = brain.run(block, trace=ports)
        check(np.isfinite(z.trace).all(), "nonfinite witness")
        if copied is not None:
            extra.update(branch(copied, block, len(block)//2, z, ports))
            extra["twin_origin"] = i+len(block)//2
        packed[i*PERIOD:(i+STEP)*PERIOD] = z.packed
        # Keep only columns necessary to audit release timing until this life ends.
        s = z.trace.reshape(len(block), PERIOD, len(ports), -1)
        selected[i:i+STEP] = s[..., [6, 7, 8, 9, 11]]
        lo = np.minimum(lo, z.trace.min(0))
        hi = np.maximum(hi, z.trace.max(0))
        ids = keep[(keep >= i) & (keep < i+len(block))]
        if len(ids):
            wave.append(s[ids-i])
        traces.append(digest(z.trace))
        rasters.append(digest(z.packed))
    check(brain.tick == n*PERIOD, "incorrect exposure")
    h = validate(p, x, packed, selected)
    del selected
    r = p.regions
    q = phase(packed, r["forecast"], REPORT).reshape(n, BINS, p.width)
    forecast = q.sum(1, dtype=np.uint8)
    equal(forecast, h.recipient.at("read"), "transmitted count")
    return dict(input_hash=digest(x), probes=ports, trace_fields=TRACE, indices=keep,
                wave=np.concatenate(wave), excerpt=packed.reshape(n, PERIOD, -1)[keep],
                trace_sha=np.asarray(traces, dtype="S64"), packed_sha=np.asarray(rasters, dtype="S64"),
                raster_hash=digest(packed), low=lo, high=hi, spikes=counts(p, packed),
                forecast=forecast, response=phase(packed, r["response"], RESPONSE),
                permit=phase(packed, r["permission"], 4), received=phase(packed, r["received"], 5),
                confidence=h.confidence, mismatch=h.mismatch, boundary=h.recipient.near,
                reference_boundary=h.reference.near, gaps=[h.reference.gap, h.recipient.gap],
                **extra)
