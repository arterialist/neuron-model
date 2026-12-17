"""P5a observer. The measured prior read sets the sign in the late arm.

Every read, including the one used in that induction, must independently
satisfy the local recurrence. Nothing here enters any graph.
"""
from functools import lru_cache

import numpy as np

from neuron.streams.overlap import ETA, PERIOD


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def same(actual, expected, tag):
    if not np.array_equal(actual, expected):
        raise ValueError((tag, np.shape(actual), np.shape(expected),
                          np.argwhere(np.asarray(actual) != expected)[:4].tolist()))


@lru_cache(maxsize=None)
def addresses(code):
    axes = {"A": ((0, 1), (0, 2)), "B": ((0, 1), (1, 2)), "C": ((0, 2), (1, 2)),
            "four": ((0, 1), (0, 2), (1, 2), (0,)), "full": ((0, 1, 2),)*2}
    bits = np.array([[i >> j & 1 for j in range(3)] for i in range(8)])
    fields = []
    for taps in axes[code]:
        positions = bits[:, taps] @ (1 << np.arange(len(taps)))
        fields.append(np.eye(1 << len(taps), dtype=np.int64)[positions])
    a = np.column_stack(fields)
    a.flags.writeable = False
    return a


def overlap_matrix(code, reroute=False):
    a = addresses(code)
    return (a[[2, 1, 4, 3, 0, 5, 6, 7]] if reroute else a) @ a.T


def selected(brain):
    a, b = brain.evidence, brain.report
    d = len(brain.addresses)
    return ((a[0], 0), (a[len(a)//2], 2), (a[-1], d-1),
            (a[0], d), (a[0], d+1), (a[-1], d+1), (b[0], 0), (brain.high, 0))


def past_sum(data, end):
    """Inclusive sum with mutually exclusive final rows, each paid once."""
    result = data.cumsum(0)
    result[end:] = data[end:] + (result[end-1] if end else 0)
    return result


def currents(probe, x, actual_read):
    code, h, b, case = probe.params
    index = x[:, :3] @ np.array([1, 2, 4])
    t = np.minimum(np.arange(len(index)), probe.end)
    lookup = addresses(code)
    if case == "rename":
        lookup = lookup[:, ::-1]
    r = int(lookup[0].sum())
    matured = t >= h
    issued = index[np.maximum(0, t-h)]
    if case == "reroute":
        issued = np.array([2, 1, 4, 3, 0, 5, 6, 7])[issued]
    credit = lookup[issued]*matured[:, None]
    if case == "no_echo":
        credit.fill(0)
    read = lookup[index]
    y = x[:, 0 if case == "shifted" else 3].astype(np.int64)
    q = np.arange(1, 2*b, 2)
    prior = b-q
    inc = 2*b*y[:, None]-q[None, :]
    previous = np.where((t > 0)[:, None], actual_read[np.maximum(0, t-1)], 0)
    wrong = previous.astype(bool) & (y == 0)[:, None] & (case == "late")
    inc = np.where(wrong, q, inc)
    if case in ("full_mod", "frozen"):
        inc.fill(0)
    visits = past_sum(credit, probe.end)
    hits = past_sum(credit*y[:, None], probe.end)
    exposure = (visits*read).sum(1)
    positive = (hits*read).sum(1)
    num, den = r+2*positive, 2*(r+exposure)
    if case in ("full_mod", "frozen"):
        num = np.full_like(num, r)
        den = 2*num
    if case == "late":
        shifted = past_sum(inc[:, :, None]*credit[:, None, :], probe.end)
        charge = r*prior + np.einsum("nbd,nd->nb", shifted, read)
    else:
        charge = b*num[:, None]-den[:, None]*q//2
    drive = r/2 + charge*(ETA/(2*b))
    threshold = charge >= 0
    if case != "late":
        count = (2*num*b+den)//(2*den)
        same(threshold, np.arange(b) < count[:, None], "integer thermometer")
    off = np.zeros_like(inc)
    if case == "late":
        amount = q + 2*b*(~matured[:, None])
        change = (1-y[:, None])*np.where(wrong, amount, -amount)
        for i in range(len(x)):
            start = off[t[i]-1] if t[i] else 0
            off[i] = np.clip(start+change[i], 0, round(2*b/ETA))
    return dict(index=index, t=t, credit=credit, read=read, teacher=y, prior=prior,
                q=q, num=num, den=den, inc=inc, off=off, charge=drive, threshold=threshold,
                r=r, wrong=wrong, previous=previous, exposure=exposure)


def raster(probe, brain, x, model, actual):
    """Independently synthesize binary pulses by role for every cell and tick."""
    g = brain.graph
    expected = np.zeros((len(x), PERIOD, len(g.cells)), dtype=np.uint8)
    reg = g.regions
    t, idx = model["t"], model["index"]
    on = model["teacher"][:, None]
    expected[:, 0, :4] = x
    expected[:, 0, 4] = (t == 0)
    expected[:, 1, reg["sampler"]] = 1
    expected[:, 1, reg["copy"]] = x
    triplet = np.eye(8, dtype=np.uint8)[idx]
    expected[:, 2, brain.triplets] = triplet
    expected[:, 2, reg["on"]] = on
    expected[:, 2, reg["off"]] = 1-on
    for k in range(1, probe.h):
        expected[:, 2, reg[f"pending{k}"]] = triplet[np.maximum(0, t-k)]*(t >= k)[:, None]
    for delay, ids in ((0, brain.addresses), (1, brain.repeat)):
        expected[:, 1+delay, ids] = model["credit"]
        expected[:, 3+delay, ids] = model["read"]
        if probe.case == "early":
            expected[:, 5+delay, ids] = model["read"]
    expected[:, 3, brain.evidence] = on
    expected[:, 5, brain.evidence] = model["threshold"]
    if probe.case == "early":
        expected[:, 7, brain.evidence] = model["threshold"]
    if probe.case == "late":
        expected[:, 23, brain.addresses] = model["read"]
        expected[:, 0, brain.repeat] = model["read"][np.maximum(0, t-1)]*(t > 0)[:, None]
        expected[:, 1, brain.evidence] = model["previous"]
    if probe.case != "severed":
        expected[:, 6, brain.report] = model["threshold"]
        n = model["threshold"].sum(1)
        expected[:, 7, brain.above_half] = n > probe.levels//2
        expected[:, 7, brain.high] = 4*n >= 3*probe.levels
    same(np.packbits(expected, axis=-1, bitorder="little"), actual, "entire spike raster")
    return expected


def graded(probe, brain, model, trace, expected):
    """Require exact dyadic PAULA traces on sampled physical contacts."""
    ports = selected(brain)
    require(np.isfinite(trace).all(), "nonfinite graded state")
    same(trace[:, :, :, 1], expected[:, :, [a for a, _ in ports]], "trace spikes")
    r, t, b = model["r"], model["t"], probe.levels
    credit, read = model["credit"], model["read"]
    have = credit.any(1)
    y = model["teacher"]
    unit = ETA/(2*b)
    wrong = model["wrong"]
    d = len(brain.addresses)
    # Axons reaching selected ports carry information before any update.
    for pos, (a, port) in enumerate(ports):
        src = brain.graph.inputs[a][port].src
        f = trace[:, :, pos, :]
        same(f[:, 1:, 9], expected[:, :-1, src], "local release")
        starts = np.where(t > 0, expected[np.maximum(0, t-1), -1, src], 0)
        same(f[:, 0, 9], starts, "axonal carry")
    # Opponent instructors and echoed input are coincident on every payment.
    p = trace[:, :, :6]
    amp = r if probe.case == "full_mod" else 1
    m = np.zeros((len(t), PERIOD))
    m[:, 3] = have*amp
    m[:, 5] = amp
    if probe.case == "early":
        m[:, 7] = amp
    if probe.case == "late":
        m[:, 1] = amp*(t > 0)
    same(p[:, :, :, 6], np.broadcast_to(m[:, :, None], p.shape[:-1]), "M0")
    ids = np.array([a-brain.evidence.start for a, _ in ports[:6]])
    q = model["q"][ids]/(2*b)
    z = np.zeros_like(p[:, :, :, 7])
    z[:, 3] = np.where(y[:, None], 1-q, q)
    same(p[:, :, :, 7], z, "M1")
    same(p[:, 5, :, 11], model["charge"][:, ids], "neutral current")
    require(np.all(p[:, :, :, 4] == r/2), "adaptive threshold")
    win = p[:, 3, :, 5]
    require(np.all((2 <= win) & (win <= d+2)), "learning window")
    age = PERIOD*t[:, None]+3-p[:, 3, :, 2]
    same(age <= win, (y[:, None] == 1) | wrong[:, ids], "direction")
    require(np.all(age[wrong[:, ids]] == 2), "late age")
    for pos, (a, contact) in enumerate(ports[:6]):
        j = a-brain.evidence.start
        if contact == d:
            hist = np.ones(len(t))
            base = 1.
        elif contact == d+1:
            hist = model["off"][:, j]*unit
            base = 0.
        else:
            delta = model["inc"][:, j]*credit[:, contact]
            base = .5+unit*model["prior"][j]
            hist = base+unit*past_sum(delta, probe.end)
            require(np.all((hist > .2) & (hist < .8)), "address clamp")
        before = np.where(t == 0, base, hist[np.maximum(0, t-1)])
        observed = p[:, :, pos]
        require((observed[:, :3, 8] == before[:, None]).all(), "prepayment")
        require((observed[:, 3:, 8] == hist[:, None]).all(), "unexpected or missed write")
        initial = np.where(np.arange(PERIOD) <= 3, before[:, None], hist[:, None])
        fixed = brain.graph.inputs[a][contact].fixed
        same(observed[:, :, 10], observed[:, :, 9]*(initial+fixed), "potential")
    # At no time should instructional firing alone reach report cells.
    gain = float(probe.case != "severed")
    report_charge = np.zeros((len(t), PERIOD))
    report_charge[:, 1:] = expected[:, :-1, brain.evidence[0]]*gain
    report_charge[:, 6] += 1
    same(trace[:, :, 6, 11], report_charge, "physical report")
    same(trace[:, 7, 7, 11], expected[:, 6, brain.report].sum(1), "decision input")
    details(probe, brain, model, trace, ids, expected, report_charge)
    return dict(early_off=int(np.any(model["off"][t < probe.h] > 0)),
                errors=int((wrong & have[:, None]).sum()),
                wrong_logged=int((wrong[:, ids[:3]] & credit[:, [0, 2, d-1]].astype(bool)).sum()))


def audit(probe, brain, x, packed, trace):
    end = probe.end
    require(x.ndim == 2 and x.shape[1] == 4 and np.isfinite(x).all() and
            np.all((x == 0) | (x == 1)), "nonbinary electrode")
    require(len(x) == end+len(probe.query), "incomplete queries")
    same(x[:, :3] @ np.array([1, 2, 4]),
         np.array([i for i, _ in probe.paid]+[7]*(probe.h-1)+list(probe.query)), "cue history")
    y = np.array([v for _, v in probe.paid])
    require(not x[:probe.h, 3].any(), "unpaired instruction")
    if len(y):
        same(x[probe.h:end+1, 3], y, "payment pairing")
        require((x[end:, 3] == y[-1]).all(), "last payment")
    read = np.unpackbits(packed[:, 5], axis=1, bitorder="little")[:, brain.evidence]
    model = currents(probe, x, read)
    expected = raster(probe, brain, x, model, packed)
    diagnosis = graded(probe, brain, model, trace, expected)
    # Obtain terminal observations from the measured ordered raster.
    obs = np.unpackbits(packed[:, 6:8], axis=-1, bitorder="little")
    report = obs[:, 0, brain.report].sum(1, dtype=int)
    out = obs[:, 1, [brain.above_half, brain.high]]
    diagnosis.update(measured=report[end:].tolist(), decisions=out[end:].tolist(),
                     reference=model["threshold"][end:].sum(1).tolist(),
                     signed_change=(trace[end, 3, 1, 8]-trace[end, 2, 1, 8]).item(),
                     mid_age=(end*PERIOD+3-trace[end, 3, 1, 2]).item())
    measured = np.unpackbits(packed, axis=-1, count=len(brain.graph.cells), bitorder="little")
    same(expected, measured, "reported binary spike identity")
    return diagnosis, measured.sum((0, 1)), report, model["exposure"]


def details(p, brain, m, z, ids, expected, report_charge):
    """Check all selected fields at every tick by local recurrence.

    Last-fire time and rate start from known constants. Each following tick
    references the *checked* preceding value, with siblings at branch ends.
    """
    t, r = m["t"], m["r"]
    k = np.maximum(0, t-1)
    unit = ETA/(2*p.levels)
    inc = m["inc"][:, ids, None]*m["credit"][:, None, :]
    before = past_sum(inc, p.end)-inc
    weight = .5+(m["prior"][ids, None]+before)*unit
    credit = np.einsum("pmd,pd->pm", weight, m["credit"])
    old_off = np.where(t[:, None] > 0, m["off"][k][:, ids]*unit, 0)
    teach = np.where(m["teacher"][:, None] == 1, r, old_off-r)
    drives = np.zeros(z.shape[:-1])
    drives[:, 3, :6] = credit+teach
    drives[:, 5, :6] = m["charge"][:, ids]
    if p.case == "early":
        drives[:, 7, :6] = m["charge"][:, ids]
    if p.case == "late":
        drives[:, 1, :6] = np.where(t[:, None] > 0, m["charge"][k][:, ids], 0)
    drives[:, :, 6] = report_charge
    drives[:, 7, 7] = expected[:, 6, brain.report].sum(1)
    same(z[..., 11], drives, "all delivered soma currents")
    fired = z[..., 1]
    same(z[..., 0], drives*(1-fired), "post-reset membrane")
    positions = PERIOD*t[:, None, None]+np.arange(PERIOD)[None, :, None]
    last = z[..., 2]
    rate = z[..., 3]
    prev_last = np.empty_like(last)
    prev_rate = np.empty_like(rate)
    prev_last[:, 0] = np.where(t[:, None] > 0, last[k, -1], -1_000_000.)
    prev_last[:, 1:] = last[:, :-1]
    prev_rate[:, 0] = np.where(t[:, None] > 0, .875*rate[k, -1]+.125*fired[k, -1], 0.)
    prev_rate[:, 1:] = .875*rate[:, :-1]+.125*fired[:, :-1]
    same(last, np.where(fired, positions, prev_last), "last-fire recurrence")
    same(rate, prev_rate, "firing average")
    upper = np.array([len(brain.graph.inputs[a]) for a, _ in selected(brain)])
    same(z[..., 5], upper-(upper-2)*rate, "learning window")
    for j in (6, 7):
        a, slot = selected(brain)[j]
        fixed = brain.graph.inputs[a][slot].weight
        require(np.all(z[:, :, j, 4] == brain.graph.cells[a].threshold), "consumer threshold")
        require(np.all(z[:, :, j, 6:8] == 0), "consumer modulation")
        require(np.all(z[:, :, j, 8] == fixed), "fixed consumer weight")
        same(z[:, :, j, 10], fixed*z[:, :, j, 9], "consumer potential")
