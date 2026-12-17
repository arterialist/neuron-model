"""Record one continuous life. No observations enter a future input or the graph."""
from dataclasses import astuple
import io

import numpy as np

from neuron.streams.graph import TRACE
from neuron.streams.interference import deliver
from neuron.streams.temporal_readout import temporal_readout
from .overlap_certificate import require, same
from .overlap_record import canonical, digest, compare
from .temporal_certificate import TICKS, inspect_segment, predicted, predict_raster, taps

CHUNK = 128


def anatomy(p):
    supports, initial = p.geometry()
    b = temporal_readout(supports, p.h, width=p.width, level=p.level,
                         initial=initial, lesion=p.lesion)
    g = b.graph
    spec = canonical(dict(life=vars(p), supports=supports, priors=initial, taps=taps(b),
                          cells=[astuple(k) for k in g.cells], receptors=g.receptors, trace=TRACE,
                          regions={name: list(ids) for name, ids in g.regions.items()},
                          ports=[[astuple(t) for t in row] for row in g.inputs]))
    return b, spec, supports, initial


def stimulation(p, journal=None):
    keys = p.keys()
    lengths = tuple(map(p.samples, keys))
    ends = np.cumsum(lengths)-1
    x = np.concatenate([p.tape(k) for k in keys])
    if journal is not None:
        journal.update(inputs=x, ends=ends)
    require(len(keys) == len(set(keys)) and len(x) == ends[-1]+1 <= 65536, "stimulus plan")
    require(min(lengths) > p.h and not x[:p.h, 3].any(), "pipeline")
    for k, end in zip(keys, ends):
        same(x[end-p.h+1:end+1, :3] @ [1, 2, 4], np.full(p.h, k[0]), "pending labels")
    return keys, x, ends


def diagnostic_delivery(journal, kind, branch, pulse, tick, ports):
    """Keep just the current alternate packet until its assertions have completed."""
    journal.update(stage=f"{kind} row {tick}", acute={"alternate_inputs": pulse})
    result = deliver(branch, pulse, start=tick, trace=ports)
    journal["acute"].update(alternate_raster=result.packed, alternate_trace=result.trace)
    return result


def changed_future(stream, x, a, b, ports, active, journal):
    compare(active, diagnostic_delivery(journal, "repeat", stream.branch(), x, a, ports))
    suffix = x.copy()
    split = len(x)//2
    require(a < a+split < b, "empty future")
    suffix[split:] ^= 1
    alt = diagnostic_delivery(journal, f"replace suffix at {a+split}", stream.branch(), suffix, a, ports)
    f = split*TICKS
    same(alt.packed[:f], active.packed[:f], "causal raster")
    same(alt.trace[:f], active.trace[:f], "causal trace")
    require(not np.array_equal(alt.packed[f], active.packed[f]), "unchanged afferents")
    journal.pop("acute")
    return [a+split, digest(alt.packed), digest(alt.trace)]


def cuts(stream, brain, x, a, t, packet, ports, journal):
    """Block undelivered inputs to the readers only on a copy at the last query."""
    probe = stream.branch()
    start = (t-a)*TICKS
    if t > a:
        deliver(probe, x[a:t], start=a)
    pulse = x[t:t+1]
    replay = diagnostic_delivery(journal, "uncut", probe.branch(), pulse, t, ports)
    same(replay.trace, packet.trace[start:start+TICKS], "uncut graded branch")
    same(replay.packed, packet.packed[start:start+TICKS], "uncut spikes")
    intact = replay.spikes()
    g = brain.graph
    subset = [(dst, j) for dst in brain.recipient for j, edge in enumerate(g.inputs[dst])
              if edge.src != brain.report]
    all_ports = [(dst, j) for dst in brain.recipient for j in range(len(g.inputs[dst]))]
    result = []
    for links in (subset, all_ports):
        name = "delayed cut" if links == subset else "complete cut"
        changed = diagnostic_delivery(journal, name, probe.cut_branch(links), pulse, t, ports)
        same(changed.trace[:, :-len(brain.recipient)], replay.trace[:, :-len(brain.recipient)],
             "upstream currents on cut")
        cells = changed.spikes()
        same(cells[:, :brain.recipient.start], intact[:, :brain.recipient.start], "upstream spikes")
        target = np.zeros((TICKS, len(brain.recipient)), dtype=np.uint8)
        if links == subset:
            target[7, 0] = intact[6, brain.report]
        same(cells[:, brain.recipient], target, "acute readout")
        result.append((digest(changed.packed), digest(changed.trace), int(target.sum())))
    journal.pop("acute")
    return [int(t), int(intact[7, brain.recipient].sum()), result]


def measure(p, journal):
    b, spec, supports, priors = anatomy(p)
    journal.update(stage="tape")
    keys, x, ends = stimulation(p, journal)
    # A fixed tape and anatomy suffice. The observer verifies each emitted
    # pulse independently. All future afferents stay out of the learner.
    stream = b.graph.compile()
    z = predicted(p, supports, priors, x)
    expected, outgoing = predict_raster(p, b, x, z)
    n = len(x)
    ports = taps(b)
    previous = np.full(len(ports), -1000000), np.zeros(len(ports))
    rasters, chunks, interventions, excerpts = [], [], [], []
    watch = set(ends[::16].tolist()+[int(ends[-1])])
    examples = {0, p.h-1, p.h, int(ends[0]), n-1}
    for sign in (-1, 1):
        truncated = np.flatnonzero((z["clipped"]*sign > 0).any(1))
        if len(truncated):
            examples.update((int(truncated[0]), int(truncated[-1])))
    for a in range(0, n, CHUNK):
        e = min(a+CHUNK, n)
        journal.update(stage=f"deliver {a}")
        journal.pop("raster", None)
        journal.pop("trace", None)
        start = stream.branch()
        pkt = deliver(stream, x[a:e], start=a, trace=ports)
        journal.update(stage=f"certificate {a}", raster=pkt.packed, trace=pkt.trace)
        previous = inspect_segment(b, p, x, z, expected, outgoing, pkt, a, e, previous)
        if a == 0:
            prefix = changed_future(start, x[a:e], a, e, ports, pkt, journal)
        for t in sorted(watch.intersection(range(a, e))):
            journal["stage"] = f"causal {t}"
            interventions.append(cuts(start, b, x, a, t, pkt, ports, journal))
        chunks.append((a, e, digest(pkt.packed), digest(pkt.trace)))
        for i in sorted(examples.intersection(range(a, e))):
            excerpts.append(pkt.trace[(i-a)*TICKS:(i-a+1)*TICKS].copy())
        rasters.append(pkt.packed)
    require(stream.tick == n*TICKS and len(interventions) == len(watch), "life length")
    journal["stage"] = "save"
    raw = np.concatenate(rasters).reshape(n, TICKS, -1)
    bits = np.unpackbits(raw[:, 6], axis=-1, bitorder="little")[:, b.report]
    recipients = np.unpackbits(raw[:, 7], axis=-1, bitorder="little")[:, b.recipient]
    table = dict(records=keys, prefix=prefix, chunks=chunks, cuts=interventions,
                 samples=n, payments=n-p.h, cells=len(b.graph.cells),
                 ports=sum(map(len, b.graph.inputs)), spikes=int(expected.sum()),
                 exposure=np.bincount(z["code"][:-p.h], minlength=8).tolist(),
                 contact_payments=z["credit"].sum(0).tolist(),
                 clipped=[int((z["clipped"]*sign > 0).sum()) for sign in (-1, 1)],
                 sustained=expected[:, :, b.recipient].sum(axis=0).tolist(),
                 min_margin=float(np.abs(z["drive"]-z["threshold"]).min()))
    buf = io.BytesIO()
    np.savez(buf, tape=x, ends=ends, report=bits, recipients=recipients,
             packed=raw, wave=np.array(excerpts), at=np.array(sorted(examples)),
             weights=z["values"].astype(np.uint8), read=z["drive"], teach=z["taught"],
             active=z["read"].astype(np.uint8), paid=z["credit"].astype(np.uint8))
    return spec, canonical(table), buf.getvalue()
