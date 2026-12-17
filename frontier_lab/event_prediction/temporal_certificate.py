"""Observer-only causal and electrical checks on the one-comparator graph."""
import numpy as np

from .overlap_certificate import require, same

TICKS = 24


def taps(b):
    # Every plastic port, the coincidence cell, all relays and a port at
    # each threshold. Sum currents are recorded at each sampled cell.
    return ([(b.evidence, i) for i in range(len(b.graph.inputs[b.evidence]))] +
            [(b.report, 0), (b.report, 1)] + [(k, 0) for k in (*b.past, *b.recipient)])


def predicted(p, supports, priors, x):
    """Independent exact integer recurrence. It does not determine the sensory tape."""
    n, r, h = len(x), p.r, p.h
    require(n > h and x.shape == (n, 4) and np.isin(x, [0, 1]).all(), "sensory shape")
    code = x[:, :3] @ np.array([1, 2, 4])
    y = x[:, 0 if p.lesion == "shifted" else 3].astype(np.int16)
    bands = np.array([[i in group for group in supports] for i in range(8)], np.int16)
    require(bands.any(0).all() and (bands.sum(1) == r).all(), "uneven degree")
    if p.lesion == "rename":
        bands, priors = bands[:, ::-1], priors[::-1]
    read = bands[code]
    earlier = code[:-h]
    if p.lesion == "reroute":
        earlier = np.where(earlier < 2, 1-earlier, earlier)
    credit = np.zeros_like(read)
    if p.lesion != "no_echo":
        credit[h:] = bands[earlier]
    step = 0 if p.lesion == "frozen" else 4
    delta = credit*((2*y-1)*step)[:, None]
    states = np.zeros((n+1, len(priors)), np.int16)
    states[0] = priors
    for i in range(n):
        np.clip(states[i]+delta[i], 0, 16, out=states[i+1])
    clipped = delta-np.diff(states, axis=0)
    taught = (credit*states[:-1]).sum(1)/16+r*(2*y-1)
    value = (read*states[1:]).sum(1)/16
    threshold = ((1 if p.lesion == "low" else p.level)-.5)/4
    same(taught >= threshold, y, "teacher dominance")
    return dict(code=code, y=y, read=read, credit=credit, values=states,
                clipped=clipped, taught=taught, drive=value, threshold=threshold)


def predict_raster(p, b, x, z):
    n = len(x)
    regs = b.graph.regions
    y = np.zeros((n, TICKS, len(b.graph.cells)), np.uint8)
    y[:, 0, :4] = x
    y[0, 0, 4] = 1
    y[:, 1, regs["sampler"]] = 1
    y[:, 1, regs["copy"]] = x
    cue = np.eye(8, dtype=np.uint8)[z["code"]]
    y[:, 2, b.triplets] = cue
    for k in range(1, p.h):
        y[k:, 2, regs[f"pending{k}"]] = cue[:-k]
    y[:, 2, regs["on"]] = z["y"][:, None]
    y[:, 2, regs["off"]] = 1-z["y"][:, None]
    for j, indices in enumerate((b.addresses, b.repeat)):
        y[:, 1+j, indices] = z["credit"]
        y[:, 3+j, indices] = z["read"]
    y[:, 3, b.evidence] = z["y"]
    y[:, 5, b.evidence] = z["drive"] >= z["threshold"]
    if p.lesion != "severed":
        y[:, 6, b.report] = y[:, 5, b.evidence]
    for lag, cell in enumerate(b.past, 1):
        phase = 6+int(p.lesion == "disperse")*lag
        y[lag:, phase, cell] = y[:-lag, 6, b.report]
    outgoing = y[:, :, b.report].copy()
    if p.lesion != "immediate":
        outgoing += y[:, :, b.past].sum(2, dtype=np.uint8)
    y[:, 1:, b.recipient] = outgoing[:, :-1, None] > np.arange(p.width)
    return y, outgoing


def inspect_segment(b, p, x, z, expected, outgoing, packet, a, e, previous):
    """Check each tick of [a,e) including onsets before the first delayed pairing."""
    n = e-a
    ports = taps(b)
    g = b.graph
    spikes = expected[a:e]
    cells = [i for i, _ in ports]
    same(packet.packed, np.packbits(spikes, axis=-1, bitorder="little").reshape(n*TICKS, -1),
         "raster mismatch")
    trace = packet.trace
    require(trace.shape == (n*TICKS, len(ports), 12) and np.isfinite(trace).all(),
            "graded size or nonfinite")
    fired = spikes[:, :, cells].reshape(n*TICKS, -1)
    same(trace[:, :, 1], fired, "recorded outputs")
    last, rate = previous
    times = np.arange(a*TICKS, e*TICKS)[:, None]
    elapsed = np.where(fired, times, last)
    same(trace[:, :, 2], np.maximum.accumulate(elapsed, axis=0), "last spike")
    freq = trace[:, :, 3]
    same(freq[0], rate, "rate across chunks")
    same(freq[1:], .875*freq[:-1]+.125*fired[:-1], "firing mean")
    limits = np.array([max(2, len(g.inputs[j])) for j in cells])
    same(trace[:, :, 5], limits-(limits-2)*freq, "learning window")
    voltage = np.zeros_like(fired, dtype=float).reshape(n, TICKS, -1)
    d = len(b.addresses)
    idx = d+2
    threshold = np.r_[[z["threshold"]]*idx, 1.5, 1.5, [.5]*(p.width-1),
                      np.arange(p.width)+.5]
    require((trace[:, :, 4] == threshold).all(), "changed threshold")
    age = np.arange(a, e)*TICKS+3-trace[3::TICKS, 0, 2]
    same(age <= trace[3::TICKS, 0, 5], z["y"][a:e], "incorrect credit sign")
    voltage[:, 3, :idx] = z["taught"][a:e, None]
    voltage[:, 5, :idx] = z["drive"][a:e, None]
    enabled = int(p.lesion != "severed")
    voltage[:, 4, idx:idx+2] = enabled*z["y"][a:e, None]
    voltage[:, 6, idx:idx+2] = 1+enabled*spikes[:, 5, b.evidence, None]
    voltage[:, :, idx+2:idx+1+p.width] = spikes[:, :, b.past]
    voltage[:, 1:, -p.width:] = outgoing[a:e, :-1, None]
    voltage = voltage.reshape(fired.shape)
    same(trace[:, :, 11], voltage, "accumulated current")
    same(trace[:, :, 0], voltage*(1-fired), "soma after reset")
    mod = np.zeros_like(trace[:, :, 6:8])
    mod[3::TICKS, :idx, 0] = z["credit"][a:e].any(1)[:, None]
    mod[3::TICKS, :idx, 1] = .5
    mod[5::TICKS, :idx, 0] = 1.
    same(trace[:, :, 6:8], mod, "local teaching")
    for j, (dst, slot) in enumerate(ports):
        edge = g.inputs[dst][slot]
        row = trace[:, j]
        require(edge.release == 1., "unexpected release")
        info = row[:, 9]
        require(info[0] == 0, "boundary release")
        same(info[1:], spikes[:, :, edge.src].ravel()[:-1], "delivered release")
        if j < d:
            weights = z["values"][a:e+1, slot]/16
            require((row[:, 8].reshape(n, TICKS)[:, :3] == weights[:-1, None]).all() and
                    (row[:, 8].reshape(n, TICKS)[:, 3:] == weights[1:, None]).all(),
                    "address drift")
            w = np.where(np.arange(TICKS)[None, :] <= 3, weights[:-1, None], weights[1:, None]).ravel()
        else:
            w = edge.weight
            require((row[:, 8] == w).all(), "unexpected change")
        same(row[:, 10], info*(w+edge.fixed), "pre-update local potential")
    return trace[-1, :, 2].copy(), .875*freq[-1]+.125*fired[-1]
