"""P5b single-pass acquisition and lossless all-cell raster receipts."""
from collections import Counter
from dataclasses import astuple
import io

import numpy as np

from neuron.streams.graph import TRACE
from neuron.streams.interference import interference, deliver
from .interference_certificate import PERIOD, SCALE, selected, audit
from .overlap_certificate import require, same
from .overlap_record import canonical, digest


def initial(p, supports):
    b = interference(supports, p.h, p.mode, levels=p.levels, offset=p.offset, lesion=p.lesion)
    g = b.graph
    g.validate()
    proto = dict(panel=vars(p), supports=supports, receptors=g.receptors,
                 populations={k: list(v) for k, v in g.regions.items()},
                 cells=list(map(astuple, g.cells)), trace=TRACE, sampled=selected(b),
                 ports=[[astuple(edge) for edge in row] for row in g.inputs])
    src = Counter(edge.src for row in g.inputs for edge in row)
    fanout = np.array([src[i] for i in range(len(g.cells))], dtype=np.int64)
    return b, g.compile(), canonical(proto), fanout


def markers(x, h, low, high):
    """Store birth, payment boundaries, first clipping in each direction and reads.

    Keep early and late changes of paid cue or outcome on cycling schedules.
    The complete sensory tape and both clipping counts are archived separately.
    """
    n = len(x)
    points = {0, h-1, h, n-1, max(0, n-2)}
    for clipped in (low, high):
        loc = np.flatnonzero(clipped)
        if len(loc):
            points.update((loc[0], loc[-1]))
    change = np.any(x[1:n-h, :3] != x[:n-h-1, :3], axis=1) | (x[h+1:, 3] != x[h:-1, 3])
    loc = np.flatnonzero(change)+h+1
    points.update(loc[:4])
    points.update(loc[-2:])
    return np.array(sorted(points))


def signals(b, packed):
    # Extract the observer input from actual packed rows, never from a prediction.
    y = np.unpackbits(packed[:, 6:8], axis=-1, bitorder="little")
    out = y[:, 0, b.report]
    decisions = y[:, 1, [b.any_response, b.complete]]
    return out, decisions


def observe(panel, supports, proto, x, journal):
    brain, root, _, fanout = proto
    n = len(x)
    require(root.tick == 0 and n > panel.h, "fresh preparation")
    journal.update(stage="stimulation", inputs=x)
    result = deliver(root.branch(), x, start=0, trace=selected(brain))
    packed = result.packed.reshape(n, PERIOD, -1)
    trace = result.trace.reshape(n, PERIOD, len(selected(brain)), len(TRACE))
    journal.update(stage="audit", raster=packed, trace=trace)
    require(root.tick == 0, "changed birth")
    z, emitted = audit(panel, supports, brain, x, packed, trace)
    journal["stage"] = "measure"
    actual, decisions = signals(brain, packed)
    # Includes all upstream spikes, excluding the reports and both readers.
    upstream = np.packbits(emitted[..., :brain.report.start], axis=-1, bitorder="little")
    responses = np.packbits(np.column_stack((actual, decisions)), axis=-1, bitorder="little")
    count = actual.sum(1)
    hits = emitted.sum((0, 1), dtype=np.int64)
    delivered = hits-emitted[-1, -1]
    low, high = z["low"], z["high"]
    keep = markers(x, panel.h, low, high)
    exposure = np.bincount(z["label"][:-panel.h], minlength=8)
    active = np.bincount(z["label"], minlength=8)
    wave = trace[keep]
    # Echo rows are physically active ports. A no-echo condition still
    # contains nominally paired observations, but no matured contacts.
    matured = emitted[:, 2, brain.repeat]
    summary = dict(measured=int(count[-1]), decisions=decisions[-1].tolist(),
                   report=actual[-1].tolist(),
                   exposure=exposure.tolist(), active=active.tolist(),
                   receipts=matured.sum(0).tolist(), wave_sha=digest(wave),
                   margin=float(np.abs(z["drive"][-1]-z["threshold"]).min()),
                   equalities=int((z["drive"] == z["threshold"]).sum()),
                   minimum=int(z["values"].min()), maximum=int(z["values"].max()),
                   low=int(low.sum()), high=int(high.sum()), lost=z["dropped"],
                   spikes=int(hits.sum()), deliveries=int(delivered @ fanout),
                   ticks=n*PERIOD, contacts=int(fanout.sum()), cells=len(fanout),
                   raster_sha=digest(packed), input_sha=digest(x), trace_sha=digest(trace),
                   upstream_sha=digest(upstream), evidence_sha=digest(trace[:, :, :5]),
                   responses_sha=digest(responses))
    buf = io.BytesIO()
    np.savez(buf, x=x, raster=packed, counts=count, decisions=decisions, totals=hits,
             low=low, high=high, drive=(z["drive"][-1]*SCALE).astype(np.int32),
             keep=keep, wave=wave, lo=trace.min((0, 1)), hi=trace.max((0, 1)))
    return summary, buf.getvalue()


def confirm(b, x, row, blob, p):
    with np.load(io.BytesIO(blob), allow_pickle=False) as a:
        same(a["x"], x, "stimuli")
        require(digest(x) == row["input_sha"], "input digest")
        packed = a["raster"]
        require(packed.shape == (len(x), PERIOD, (len(b.graph.cells)+7)//8) and
                digest(packed) == row["raster_sha"], "packed receipt")
        out, decisions = signals(b, packed)
        same(out[-1], row["report"], "terminal comparator pattern")
        same(out.sum(1), a["counts"], "complete readout")
        same(decisions, a["decisions"], "complete decisions")
        require(row["measured"] == int(out[-1].sum()) and
                row["decisions"] == decisions[-1].tolist(), "terminal responses")
        expected = np.packbits(np.column_stack((out, decisions)), axis=-1, bitorder="little")
        require(row["responses_sha"] == digest(expected), "decision history")
        low, high = a["low"], a["high"]
        keep = markers(x, p.h, low, high)
        same(a["keep"], keep, "excerpt selection")
        wave = a["wave"]
        require(wave.shape == (len(keep), PERIOD, len(selected(b)), len(TRACE)) and
                digest(wave) == row["wave_sha"], "excerpt receipt")
        paid = np.unpackbits(packed[:, 2], axis=-1, bitorder="little")[:, b.repeat]
        same(paid.sum(0), row["receipts"], "physical address exposure")
        require(int(low.sum()) == row["low"] and int(high.sum()) == row["high"],
                "clipping ledger")
        _verify_summary(b, x, row, p, packed, a, low, high, wave)


def _verify_summary(b, x, row, p, packed, a, low, high, wave):
    """Read back physical releases and ports. No use of the input-driven walk.

    Re-derive current margins, signed losses and numerical summaries during
    analysis, so even a reproducible error building a summary cannot pass.
    """
    g = b.graph
    n = len(g.cells)
    spikes = np.unpackbits(packed, axis=-1, count=n, bitorder="little")
    total = spikes.sum((0, 1), dtype=np.int64)
    same(total, a["totals"], "cell totals")
    edges = np.fromiter((e.src for ports in g.inputs for e in ports), dtype=int)
    receipts = (total-spikes[-1, -1])[edges].sum()
    require(row["cells"] == n and row["contacts"] == len(edges) and
            row["ticks"] == len(x)*PERIOD and row["spikes"] == int(total.sum()) and
            row["deliveries"] == int(receipts), "cost summary")
    up = np.packbits(spikes[..., :b.report.start], axis=-1, bitorder="little")
    require(row["upstream_sha"] == digest(up), "upstream receipt")
    coded = spikes[:, 2, b.triplets]
    require(np.all(coded.sum(1) == 1), "triplet code")
    same(coded.argmax(1), x[:, 0]+2*x[:, 1]+4*x[:, 2], "cue encoding")
    same(row["exposure"], coded[:-p.h].sum(0), "nominal exposure")
    same(row["active"], coded.sum(0), "input occurrence")
    lo, hi = a["lo"], a["hi"]
    require(lo.shape == hi.shape == wave.shape[-2:] and np.isfinite(lo).all() and
            np.isfinite(hi).all() and np.all(lo <= wave) and np.all(wave <= hi),
            "invalid extrema")

    d = len(b.addresses)
    w = np.array([[round(e.weight*SCALE) for e in g.inputs[i][:d]] for i in b.evidence],
                 dtype=np.int64)
    thresh = np.array([round(g.cells[i].threshold*SCALE) for i in b.evidence])
    steps = np.array([[round(sgn*g.cells[i].eta*g.inputs[i][slot].mod[1]*SCALE)
                       for i in b.evidence] for sgn, slot in ((-1, d+1), (1, d))])
    paid = spikes[:, 2, b.repeat]
    read = spikes[:, 4, b.repeat]
    teacher = spikes[:, 2, g.regions["on"][0]]
    require((paid[:p.h] == 0).all() and (read.sum(1) == p.r).all(),
            "read and payment population")
    same(teacher, x[:, 0 if p.lesion == "shifted" else 3], "teacher identity")
    same(spikes[:, 3, b.evidence], np.repeat(teacher[:, None], len(thresh), axis=1),
         "teacher sign")
    lost = 0
    mn, mx = w.min(), w.max()
    count_lo, count_hi = np.zeros((2, len(x)), dtype=np.int64)
    charge = np.empty((len(x), len(thresh)), dtype=np.int64)
    # Each constant signed run is monotone at each address. Aggregate the
    # exact truncated increments by advancing a short run in parallel.
    changed = (teacher[1:] != teacher[:-1]) | np.any(paid[1:] != paid[:-1], axis=1)
    start = 0
    for end in [*list(np.flatnonzero(changed)+1), len(x)]:
        step = steps[teacher[start], :, None]*paid[start]
        length = end-start
        trial = w+np.arange(1, length+1)[:, None, None]*step
        count_lo[start:end] = (trial < 0).sum((1, 2))
        count_hi[start:end] = (trial > SCALE).sum((1, 2))
        # Excess past a bound accumulates without cancellation until the run ends.
        clipped = np.clip(trial, 0, SCALE)
        w = clipped[-1].copy()
        lost += int(np.abs(trial[-1]-w).sum())
        mn, mx = min(mn, w.min()), max(mx, w.max())
        charge[start:end] = np.einsum("ijd,id->ij", clipped, read[start:end])
        start = end
    same(low, count_lo, "clipped negative increments")
    same(high, count_hi, "clipped positive increments")
    require((row["lost"], row["minimum"], row["maximum"]) == (lost, mn, mx),
            "address bounds and lost increments")
    same(charge[-1], a["drive"], "terminal drive")
    same(charge >= thresh, spikes[:, 5, b.evidence], "anatomical read")
    same((charge >= thresh) & (p.lesion != "severed"), spikes[:, 6, b.report],
         "anatomical report")
    same(spikes[:, 7, b.any_response], spikes[:, 6, b.report].any(1), "any report")
    same(spikes[:, 7, b.complete], spikes[:, 6, b.report].all(1), "complete report")
    require(row["margin"] == int(np.abs(charge[-1]-thresh).min())/SCALE and
            row["equalities"] == int(np.count_nonzero(charge == thresh)), "threshold margins")
