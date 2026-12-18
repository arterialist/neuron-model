"""Matched histories and interventions on actual axon contacts at the write boundary.

Assay outcomes are retained separately from verifier failures. No activity
recorded here ever becomes a sensory or learning input.
"""
from dataclasses import replace
from itertools import product

import numpy as np

from neuron.streams.persistence import (
    BINS, FIRST, H, L, LAST, PERIOD, REPORT, RESPONSE, PersistenceStream, persistence,
)
from neuron.streams.pooling import currents
from .persistence_audit import history, raster, writes
from .persistence_record import phase
from .pool_audit import check, equal
from .pool_record import digest

HISTORIES = ("ABAAABBAAAA", "BBAAABAAAAA")
ORDERS = ("BA", "AB")
PREFIXES = ("0"*11, "1"*11, "01010101010")
CHALLENGES = ("intact", "raw", "count", "rotated", "no_counter")
PAIR = np.array([[1, 0, 1, 0], [0, 1, 1, 0]], np.uint8)


def probe(case):
    return persistence((range(4), range(4, 8)), (1, 1, 1, 1, 0, 0, 0, 0), case=case)


def make_input(history, order, shift, prefix):
    s = HISTORIES[history] + ORDERS[order] + "BBBAAA"*4
    x = np.zeros((len(s), 8), np.uint8)
    x[:, :4] = [(1, 1, 0, 0) if symbol == "A" else (0, 0, 1, 1) for symbol in s]
    x[:11, 4:] = np.array(list(PREFIXES[prefix]), np.uint8)[:, None]
    x[11:13, 4:] = np.roll(PAIR, shift, axis=1)
    x[13:, 4:] = np.tile([[0, 1, 0, 1], [1, 0, 1, 0]], (12, 1))
    return x


def electrodes(p):
    r = p.regions
    return (tuple((i, 0) for i in p.estimates) +
            tuple((i, 0) for name in ("reference", "confidence", "permission", "received")
                  for i in r[name]))


def forecast(p, packed):
    q = phase(packed, p.regions["forecast"], REPORT).reshape(-1, BINS, 8)
    return q.sum(1, dtype=np.uint8)


def effects(p, z):
    r = p.regions
    s = z.trace[LAST+1::PERIOD, :BINS*8]
    w = s[..., 8].reshape(-1, BINS, 8)
    equal(w, np.broadcast_to(w[:, :1], w.shape), "unequal comparator weights")
    return dict(weight=w[:, 0].copy(), firing=s[:, :8, 3].copy(),
                response=phase(z.packed, r["response"], RESPONSE),
                forecast=forecast(p, z.packed), packed=z.packed, trace_sha=digest(z.trace))


def unchanged(actual, target, start=0, end=None):
    for field in ("packed", "trace"):
        equal(getattr(actual, field), getattr(target, field)[start:end], "unchanged " + field)


def upstream(p, actual, target):
    r = p.regions
    same = [i for i in range(len(p.graph.cells)) if i < r["received"].start]
    for name in ("received", "release", "instruction", "response"):
        same.extend(r[name][:4])
    for bank in (p.estimates, r["forecast"]):
        same.extend(i for j, i in enumerate(bank) if j%8 < 4)
    equal(actual.spikes(same), target.spikes(same), "nontarget spikes")
    # All comparator electrodes of the opposite group plus upstream probes.
    untouched = [k for k, (cell, _) in enumerate(electrodes(p))
                 if cell in same]
    equal(actual.trace[:, untouched], target.trace[:, untouched], "nontarget grades")


def predicted(p, x, start=None):
    """Interventions affect receipt in the second group, never donor computation."""
    model = history(p, x)
    if start is not None:
        received = model.received.copy()
        received[start:, 4:] = False
        model = replace(model, received=received, recipient=writes(x, received, p.case))
    return raster(p, x, model), model


def other_grades(p, x, h):
    """Independently reconstruct six port fields for the remaining 20 electrodes."""
    v = np.zeros((len(x), PERIOD, 20, 6))
    ref, trust, permission, arrive = (v[:, :, a:b] for a, b in ((0, 8), (8, 10),
                                                                 (10, 12), (12, 20)))
    pre_read = h.reference.at("weight")
    post = h.reference.at("post")
    old = np.vstack([np.zeros_like(post[:1]), post[:-1]])
    ref[:, 2:4, :, 0] = ref[:, 2:4, :, 3] = 1.
    ref[:, 2, :, 1] = x
    ref[:, :2, :, 2] = old[:, None, :]
    ref[:, 2, :, 2] = pre_read
    ref[:, 3:, :, 2] = post[:, None]
    ref[:, 2, :, 4] = ref[:, 2, :, 5] = old+1/16
    ref[:, 3, :, 4] = ref[:, 3, :, 5] = pre_read+1/16

    trust[:, :8, :, 2] = h.confidence[:, None]/8
    trust[:, 8:, :, 2] = h.after[:, None]/8
    trust[:, 3, :, 0] = trust[:, 3, :, 3] = 1.
    trust[:, 8, :, 0] = trust[:, 8, :, 3] = h.paid
    trust[:, 8, :, 1] = .5
    trust[..., 4] = trust[..., 3]*trust[..., 2]
    trust[:, 8, :, 4] = h.paid*h.confidence/8
    trust[..., 5] = trust[..., 4]
    trust[:, 8, :, 5] += 2.*h.majority-1

    permission[:, 2, :, 3] = 1.  # allocated clock receipt with zero efficacy
    quorum = h.mismatch >= 3
    if p.case == "raw":
        permission[:, 4, :, 5] = 2.*quorum
    else:
        permission[:, 4, :, 5] = quorum.astype(float)+(h.confidence >= 4)
        permission[:, 9, :, 5] = h.majority
    arrive[..., 2] = 1.
    arrive[:, 5, :, 3:] = h.received[..., None]
    return v


def check_somas(p, x, model, analog, begin, end):
    """Include the state at the cut. Derive firing history from the raster, never a sensor."""
    ids = [i for i, _ in electrodes(p)]
    cells = [p.graph.cells[i] for i in ids]
    packed = raster(p, x, model)
    o = np.unpackbits(packed, axis=1, bitorder="little")[:, ids]
    a, b = begin*PERIOD, end*PERIOD
    equal(analog[..., 1], o[a:b], "assay soma spikes")
    last = np.maximum.accumulate(np.where(o, np.arange(len(o))[:, None], -1_000_000), axis=0)
    equal(analog[..., 2], last[a:b], "assay last firing")
    f = np.zeros(len(ids))
    for previous in o[:a]:
        f = .875*f+.125*previous
    equal(analog[0, :, 3], f, "initial assay firing trace")
    equal(analog[1:, :, 3], .875*analog[:-1, :, 3]+.125*o[a:b-1], "assay firing trace")
    high = np.array([max(2, len(p.graph.inputs[i])) for i in ids])
    equal(analog[..., 5], high-(high-2)*analog[..., 3], "assay window")
    threshold = np.array([s.threshold for s in cells])
    drop = np.array([s.teaching_drop for s in cells])
    equal(analog[..., 4], threshold-drop*analog[..., 7], "assay threshold")
    # For tau=1 and small finite drives, reconstruct the exact update including
    # ordered subtraction. Each segment starts after a quiescent interval.
    voltage = analog[..., 0]
    previous = np.vstack([np.zeros_like(voltage[:1]), voltage[:-1]])
    integrated = previous+(-previous+analog[..., 11])
    equal(voltage, np.where(o[a:b], 0., integrated), "assay membrane reset")


def check_grades(p, x, model, analog, begin, end):
    """Every candidate cue port at every phase. No mutation of graph state."""
    check(np.isfinite(analog).all(), "nonfinite assay analog")
    record = analog.reshape(end-begin, PERIOD, -1, 12)
    equal(record[:, :, BINS*8:, 6:], other_grades(p, x, model)[begin:end],
          "assay analog receipt, potential, current, modulation or weight")
    b = model.recipient
    for j in range(8):
        active = np.zeros((len(x), PERIOD), dtype=np.uint8)
        active[:, FIRST+1:LAST+1] = model.received[:, j:j+1]
        active[:, LAST+1:LAST+3] = 1
        teaching = np.zeros_like(active)
        teaching[:, FIRST+1:LAST+2:2] = active[:, FIRST+1:LAST+2:2]*x[:, j:j+1]
        index = np.cumsum(active, dtype=np.int64).reshape(active.shape)
        left = int(b.index[-1, j-1]+1) if j else 0
        rows = slice(left, b.index[-1, j]+1)
        weight = np.empty(int(index[-1, -1])+1)
        weight[0] = 0
        weight[1::2] = b.weight[rows]
        weight[2::2] = b.post[rows]
        current = np.where(active, weight[np.maximum(0, index-1)]+1/16, 0.)
        cells = record[:, :, j:BINS*8:8]
        for k, values in [(6, active), (7, teaching), (8, weight[index]), (9, active),
                          (10, current), (11, current)]:
            expected = np.broadcast_to(values[begin:end, :, None], cells[..., k].shape)
            equal(cells[..., k], expected, f"assay analog {j} field {k}")
    check_somas(p, x, model, analog, begin, end)


def timed(p, before, x, ports, cuts, reference):
    """Two identical copies cross the axonal boundary without a sensory update."""
    frames = np.zeros((PERIOD, p.width+1), dtype=np.float32)
    frames[0] = currents(x[11:12], False)[0]
    offsets = [5, 6]
    original = reference.trace[5, -4:, 9]
    data = {"timing_active": bool((original == 1).all())}
    for at in offsets:
        b = before.branch()
        prefix = b.engine.run(frames[:at], trace=ports)
        unchanged(prefix, reference, end=at)
        uncut = b.branch().engine.run(frames[at:], trace=ports)
        z = b.branch(cuts).engine.run(frames[at:], trace=ports)
        unchanged(uncut, reference, start=at)
        upstream(p, z, uncut)
        if at == 6:
            unchanged(z, uncut)
        # Probe the actual axonal delivery (info) on the four receiving ports.
        packed = np.vstack([prefix.packed, z.packed])
        t = np.vstack([prefix.trace, z.trace])
        target, model = predicted(p, x[:12], 11 if at == 5 else None)
        equal(packed, target[11*PERIOD:], "cut sample raster")
        check_grades(p, x[:12], model, t, 11, 12)
        receipt = original if at == 6 else np.zeros(4)
        equal(t[5, -4:, 9], receipt, "delivery boundary")
        got = phase(packed, p.regions["received"], 5)
        equal(got[:, 4:], receipt[None, :], "relay activation")
        count = np.unpackbits(packed[:, :], axis=1, bitorder="little")[:, p.regions["release"]]
        equal(count[:, 4:].sum(0), 2+30*receipt, "initiated train")
        data.update({f"cut{at}_"+k: v for k, v in dict(
            forecast=forecast(p, packed)[0], packed=packed, trace_sha=digest(t),
            received=t[5, -8:, 9], charge=t[5, -8:, 11],
            weight=t[LAST+1, :8, 8]).items()})
    return data


def assay(p, x, do_timing):
    r = p.regions
    cuts = p.projections[4:]
    ports = electrodes(p)
    a = PersistenceStream(p)
    start = a.run(x[:11], trace=ports)
    branch = a.branch()
    probe = a.run(x[11:13], trace=ports)
    altered = x[11:13].copy()
    altered[1] ^= 1
    twin = branch.branch().run(altered, trace=ports)
    equal(twin.packed[:PERIOD], probe.packed[:PERIOD], "future in spikes")
    equal(twin.trace[:PERIOD], probe.trace[:PERIOD], "future in analog")
    check(not np.array_equal(twin.packed[PERIOD], probe.packed[PERIOD]), "unmodified suffix")
    full = np.concatenate([start.packed, probe.packed])
    alternative = np.vstack([x[:11], altered])
    other, other_model = predicted(p, alternative)
    equal(twin.packed, other[11*PERIOD:], "suffix raster")
    check_grades(p, alternative, other_model, twin.trace, 11, 13)
    first = dict(input=x, electrodes=ports, first=full, start_sha=digest(start.trace),
                 twin_sha=digest(twin.trace), probe_sha=digest(probe.trace),
                 probe_weight=probe.trace[LAST+1::PERIOD, :BINS*8, 8].copy(),
                 probe_firing=probe.trace[LAST+1::PERIOD, :8, 3].copy(),
                 counter=probe.trace[3::PERIOD, BINS*8+8:BINS*8+10, 8].copy(),
                 receipt=probe.trace[5::PERIOD, -8:, 9].copy(),
                 receiving_ids= np.array(list(r['received'])))
    if do_timing:
        t = branch.branch().run(x[11:12], trace=ports)
        unchanged(t, probe, end=PERIOD)
        first.update(timed(p, branch, x, ports, cuts, t))
    # No pending signal is deleted. The cut is exactly before sample 13.
    b = a.branch()
    c = a.branch(cuts)
    z = a.run(x[13:], trace=ports)
    unchanged(b.run(x[13:], trace=ports), z)
    cut = c.run(x[13:], trace=ports)
    upstream(p, cut, z)
    restored, h = predicted(p, x)
    bounded, model = predicted(p, x, 13)
    equal(cut.packed, bounded[13*PERIOD:], "cut tail raster")
    check_grades(p, x, model, cut.trace, 13, len(x))
    check_grades(p, x, h, start.trace, 0, 11)
    check_grades(p, x, h, probe.trace, 11, 13)
    check_grades(p, x, h, z.trace, 13, len(x))
    equal(np.vstack([full, z.packed]), restored, "complete assay trajectory")
    equal(probe.trace[5::PERIOD, -8:, 9], h.received[11:13], "permission receipt")
    equal(cut.trace[5::PERIOD, -4:, 9], np.zeros((len(x)-13, 4)), "cut permits")
    release = cut.spikes(r["release"][4:]).reshape(-1, PERIOD, 4)
    duty = np.zeros_like(release)
    duty[:, LAST:LAST+2] = 1
    equal(release, duty, "low-rate tail")
    instructor = cut.spikes(r["instruction"][4:]).reshape(-1, PERIOD, 4)
    teach = np.zeros_like(instructor)
    teach[:, LAST] = x[13:, 4:]
    equal(instructor, teach, "tail instructor")
    for label, trial in (("tail", z), ("cut", cut)):
        first.update({label+"_"+k: v for k, v in effects(p, trial).items()})
    for packet in (start, probe, twin, z, cut):
        check(np.isfinite(packet.trace).all(), "nonfinite challenge")
    first["probe_pairs"] = probe.spikes(r["release"]).reshape(2, PERIOD, 8).sum(1)//2
    first["probe_instruction"] = probe.spikes(r["instruction"]).reshape(2, PERIOD, 8).sum(1)
    first["quorum"] = phase(restored, r["coincident"], 3)
    first["permission"] = phase(restored, r["permission"], 4)
    first["prediction"] = phase(restored, r["prediction"], 4)
    first["mismatch"] = h.mismatch
    first["forecast"] = forecast(p, full)
    first["response"] = phase(full, r["response"], RESPONSE)
    return first

def design():
    return product(CHALLENGES, range(2), range(4), range(3))


def key(case, history, shift, prefix, order):
    return f"{case}-{history}-{shift}-{prefix}-{order}"


def comparison(case, history, shift, prefix, a, b):
    """The named predictions, retaining failures and binary crossing witnesses."""
    for d in (a, b):
        check(d["input"].shape == (37, 8), "incomplete tail")
    equal(a["input"][:11], b["input"][:11], "prefix mismatch")
    equal(a["first"][:11*PERIOD], b["first"][:11*PERIOD], "state mismatch")
    equal(a["input"][:, 4:], b["input"][:, 4:], "changed recipients")
    pair = a["input"][11:13, 4:].astype(int)
    diff = pair[0]-pair[1]
    mixed = diff != 0
    active = case == "raw" or (case == "intact" and history == 0)
    report = dict(case=case, history=history, shift=shift, prefix=prefix,
                  predicted_burst=active)
    rules, coverage = [], []
    for order, d in enumerate((a, b)):
        wanted = np.ones((2, 4), int)
        if active:
            wanted[order] = 16
        rules.extend([np.array_equal(d["probe_pairs"][:, 4:], wanted),
                      np.array_equal(d["probe_instruction"][:, 4:], wanted*pair),
                      int(d["probe_instruction"][:, 4:].sum()) == (34 if active else 4)])
        if case == "intact":
            rules.extend([np.array_equal(np.flatnonzero(d["quorum"][:11, 0]), [5]),
                          d["mismatch"][5, 0] == 4,
                          np.array_equal(d["prediction"][10, :4], [1, 1, 0, 0]),
                          not d["permission"][:11, 0].any(),
                          d["counter"][0, 0] == (.5 if not history else .25),
                          d["mismatch"][11+order, 0] == 4])
        if case == "intact" and history == 0 and order == 0:
            rules.append(bool(d["timing_active"]))
        coverage.append(phase(d["tail_packed"], d["receiving_ids"], 5)[:, 4:].sum(0))
        report[ORDERS[order]] = dict(
            instructions=d["probe_instruction"][:, 4:].tolist(),
            pairs=d["probe_pairs"][:, 4:].tolist(), eligibility=d["counter"][:, 0].tolist(),
            permission=d["permission"].sum(0).tolist(), coverage=coverage[-1].tolist(),
            focal_silence=not d["permission"][:, 0].any(),
            issued=d["forecast"][12, 4:].tolist(), spike=d["response"][12, 4:].tolist())
    gain = (H-L)*diff if active else np.zeros_like(diff, float)
    delta = (a["probe_weight"][1]-b["probe_weight"][1]).reshape(BINS, 8)[:, 4:]
    peak = float(np.abs(delta-gain).max())
    rules += [peak <= 1e-12, np.array_equal(a["forecast"][12, 4:][~mixed],
                                            b["forecast"][12, 4:][~mixed])]
    response = np.stack([d["response"][12, 4:] for d in (a, b)])
    if active:
        rules.append(np.array_equal(response[:, mixed], pair[:, mixed]))
    else:
        rules.append(np.array_equal(a["forecast"][12, 4:], b["forecast"][12, 4:]))
    observed = a["cut_weight"][:, 4:]-b["cut_weight"][:, 4:]
    expected = gain*(1-L)**np.arange(1, len(observed)+1)[:, None]
    tail = float(np.abs(observed-expected).max())
    rules.append(tail <= 1e-12)
    agree = a["cut_response"][:, 4:] == b["cut_response"][:, 4:]
    mixed_readings = []
    for ch in np.flatnonzero(mixed):
        hits = np.flatnonzero(agree[:, ch])
        first = int(hits[0])+1 if len(hits) else None
        again = bool(first and np.any(~agree[first:, ch]))
        if case == "intact" and history == 0:
            if prefix == 0 and diff[ch] == 1 and a["input"][13, 4+ch] == 0:
                rules.append(again)
            if prefix == 1:
                rules.append(not len(hits))
        mixed_readings.append(dict(channel=int(ch+4), pair=pair[:, ch].tolist(),
                                   first=first, again=again, final=bool(agree[-1, ch])))
    f = (a["probe_firing"][1, 4:]-b["probe_firing"][1, 4:])
    report.update(valid=bool(all(rules)), max_order_error=peak, max_tail_error=tail,
                  grade=delta[0].tolist(), same_pair_first_bin_firing_delta=f[~mixed].tolist(),
                  agreement=mixed_readings)
    return report


def sample_utility(seed):
    return np.random.Generator(np.random.PCG64([seed, 411])).random((4096, 2))


def utility(seed, uniform, shift, prefix, d):
    """Same continuation uniforms in all pairs for one seed."""
    high, low = d["forecast"][11, 4:]/16, d["cut5_forecast"][4:]/16
    bit = d["input"][11, 4:].astype(bool)
    equal(d["cut6_forecast"], d["forecast"][11], "late cut response")
    midpoint = (high+low)/2
    crossing = (np.where(bit, midpoint, 1-midpoint)-.1)/.8
    for theta in np.arange(5)/4:
        repeats = uniform[:, 1] < np.where(uniform[:, 0] < theta, .9, .1)
        y = (repeats[:, None] == bit).astype(float)
        mu = np.where(bit, .1+.8*theta, .9-.8*theta)
        gain = (high-low)*(2*mu-high-low)
        measured = ((low-y)**2-(high-y)**2).mean(0)
        check(np.allclose(gain, (low-mu)**2-(high-mu)**2, rtol=0, atol=1e-14),
              "risk arithmetic")
        for j in range(4):
            required = prefix == 2 and theta in (0., 1.)
            sign = 1 if theta == 1. else -1
            yield dict(seed=seed, shift=shift, prefix=prefix, theta=float(theta),
                       channel=j+4, bit=int(bit[j]), high=float(high[j]), low=float(low[j]),
                       crossing=float(crossing[j]) if high[j] != low[j] else None,
                       repeats=int(repeats.sum()), conditional=float(gain[j]),
                       observed=float(measured[j]), required=required,
                       passed=bool(min(sign*gain[j], sign*measured[j]) > 1e-12)
                       if required else None)
