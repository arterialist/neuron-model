"""P5b observer. Independent bounded integer walks, cell and port receipts."""
import numpy as np

from .overlap_certificate import require, same

SCALE = 1 << 25       # q has at most 7 fractional bits, prior has 18.
PERIOD = 24


def selected(brain):
    a, b = brain.evidence, brain.report
    d = len(brain.addresses)
    return ((a[0], 0), (a[len(a)//2], d-1), (a[-1], 0), (a[0], d), (a[0], d+1),
            (b[0], 0), (brain.any_response, 0), (brain.complete, 0))


def integer(panel, supports, x):
    """Compute written and read currents as exact integer multiples of 2^-25.

    The walk has one coordinate per comparator and contact. Time is the
    first dimension. No derived current or weight goes back to PAULA.
    """
    p = panel
    n, h, r, width = len(x), p.h, p.r, len(supports)
    label = x[:, :3] @ np.array([1, 2, 4])
    y = x[:, 0 if p.lesion == "shifted" else 3].astype(int)
    bands = np.array([[i in s for s in supports] for i in range(8)], np.int32)
    require(np.all(bands.sum(1) == r) and np.all(bands.any(0)), "inactive or uneven contact")
    if p.lesion == "rename":
        bands = bands[:, ::-1]
    read = bands[label]
    echo = label[:-h]
    if p.lesion == "reroute":
        echo = np.where(echo < 2, 1-echo, echo)
    credit = np.zeros_like(read)
    if p.lesion != "no_echo":
        credit[h:] = bands[echo]

    s = {"count": 1, "quarter": 4}.get(p.mode)
    count = r*s if s else p.levels
    axis = np.arange(count)
    denom = 2*count
    numer = np.full(count, count) if s else 2*axis+1
    levels = (2*axis+1)/(2*s) if s else np.full(count, r/2+p.perturb/(16*count))
    eta = {"linear": 1 << 7, "fast": SCALE//4, "fast_prior": SCALE//4,
           "count": SCALE//2, "quarter": SCALE//2}[p.mode]
    prior = (SCALE//4 if p.mode == "fast_prior" else 1 << 7)
    if p.lesion == "frozen":
        eta = 0
    require(eta % denom == prior % denom == 0, "off-grid rate")
    up = ((denom-numer)*(eta//denom)).astype(np.int32)
    down = (-numer*(eta//denom)).astype(np.int32)
    delta = np.array([down, up])[y, :, None]*credit[:, None, :]
    values = np.empty((n+1, count, width), np.int32)
    values[0] = (SCALE//2+(count-numer)*(prior//denom))[:, None]
    for t in range(n):
        np.add(values[t], delta[t], out=values[t+1])
        np.clip(values[t+1], 0, SCALE, out=values[t+1])
    lost = delta-np.diff(values, axis=0)
    # A bound hit is distinct from a partially or wholly truncated step.
    low = np.count_nonzero(lost < 0, (1, 2))
    high = np.count_nonzero(lost > 0, (1, 2))
    taught = np.einsum("tcd,td->tc", values[:-1], credit)/SCALE + r*(2*y[:, None]-1)
    neutral = np.einsum("tcd,td->tc", values[1:], read)/SCALE
    # At most four active columns. The largest pre-normalization sum is 2^27.
    require(np.all((taught >= levels) == y[:, None]), "instruction did not dominate")
    return dict(label=label, y=y, read=read, credit=credit, values=values,
                q=numer/denom, threshold=levels, teach=taught, drive=neutral,
                low=low, high=high, dropped=int(np.abs(lost).sum(dtype=np.int64)))


def raster(p, brain, x, z, packed):
    """Synthesize a full tick raster, including inter-pulse silences."""
    n, g = len(x), brain.graph
    expected = np.zeros((n, PERIOD, len(g.cells)), np.uint8)
    reg = g.regions
    expected[:, 0, :4] = x
    expected[0, 0, 4] = 1
    expected[:, 1, reg["sampler"]] = 1
    expected[:, 1, reg["copy"]] = x
    word = np.eye(8, dtype=np.uint8)[z["label"]]
    expected[:, 2, brain.triplets] = word
    for lag in range(1, p.h):
        expected[lag:, 2, reg[f"pending{lag}"]] = word[:-lag]
    on = z["y"][:, None]
    expected[:, 2, reg["on"]] = on
    expected[:, 2, reg["off"]] = 1-on
    for k, ids in enumerate((brain.addresses, brain.repeat)):
        expected[:, 1+k, ids] = z["credit"]
        expected[:, 3+k, ids] = z["read"]
    expected[:, 3, brain.evidence] = on
    issued = z["drive"] >= z["threshold"]
    expected[:, 5, brain.evidence] = issued
    if p.lesion != "severed":
        expected[:, 6, brain.report] = issued
        expected[:, 7, brain.any_response] = issued.any(1)
        expected[:, 7, brain.complete] = issued.all(1)
    same(np.packbits(expected, axis=-1, bitorder="little"), packed, "every cell at every tick")
    return expected


def graded(panel, brain, actual, expected, z):
    """Check all twelve fields at every recorded port without fitting a tolerance."""
    ports = selected(brain)
    n = len(actual)
    require(actual.shape == (n, PERIOD, len(ports), 12) and np.isfinite(actual).all(),
            "incomplete or nonfinite graded trace")
    g = brain.graph
    cells = [a for a, _ in ports]
    fired = expected[:, :, cells]
    same(actual[..., 1], fired, "local output")
    ids = np.array(cells[:5])-brain.evidence.start
    q = z["q"][ids]
    teach = z["teach"][:, ids]
    rate = actual[..., 3].reshape(-1, len(ports))
    spikes = fired.reshape(rate.shape)
    elapsed = actual[..., 2].reshape(rate.shape)
    t = np.arange(len(elapsed))[:, None]
    same(elapsed, np.maximum.accumulate(np.where(spikes, t, -1000000), axis=0), "last spike")
    require((rate[0] == 0).all(), "initial firing rate")
    same(rate[1:], .875*rate[:-1]+.125*spikes[:-1], "rate at tick onset")
    upper = np.array([max(2, len(g.inputs[a])) for a in cells])
    same(actual[..., 5].reshape(rate.shape), upper-(upper-2)*rate, "learning window")
    thresholds = np.r_[z["threshold"][ids], 1.5, .5, len(brain.report)-.5]
    require((actual[..., 4] == thresholds).all(), "threshold adaptation")
    age = np.arange(n)[:, None]*PERIOD+3-actual[:, 3, :5, 2]
    same(age <= actual[:, 3, :5, 5], np.broadcast_to(z["y"][:, None], age.shape),
         "wrong direction of local write")
    # Pre-spike voltage is entirely determined by the coincident arrivals.
    drive = np.zeros_like(fired, dtype=float)
    drive[:, 3, :5] = teach
    drive[:, 5, :5] = z["drive"][:, ids]
    drive[:, 4, 5] = z["y"]*int(panel.lesion != "severed")
    drive[:, 6, 5] = 1 + expected[:, 5, brain.evidence[0]]*int(panel.lesion != "severed")
    drive[:, 7, 6:] = expected[:, 6, brain.report].sum(axis=1)[:, None]
    same(actual[..., 11], drive, "input current at all ticks")
    same(actual[..., 0], drive*(1-fired), "voltage after firing")
    mod = np.zeros_like(actual[..., 6:8])
    mod[:, 3, :5, 0] = z["credit"].any(1)[:, None]
    mod[:, 5, :5, 0] = 1
    mod[:, 3, :5, 1] = np.where(z["y"][:, None], 1-q, q)
    same(actual[..., 6:8], mod, "local teaching signals")
    d = len(brain.addresses)
    for j, (a, slot) in enumerate(ports):
        edge = g.inputs[a][slot]
        trace = actual[:, :, j]
        release = trace[..., 9]
        require(edge.delay == 0 and edge.release == 1, "unexpected sampled axon")
        require((release[:, 0] == 0).all(), "phase-zero pulse")
        same(release[:, 1:], expected[:, :-1, edge.src], "release receipt")
        if j < 3:
            w = z["values"][:, ids[j], slot]/SCALE
            require(edge.weight == w[0], "initial contact value")
            require(np.all(trace[:, :3, 8] == w[:-1, None]) and
                    np.all(trace[:, 3:, 8] == w[1:, None]), "write phase or amount")
            current = np.where(np.arange(PERIOD) <= 3, w[:-1, None], w[1:, None])
        else:
            current = (1., 0., float(panel.lesion != "severed"), 1., 1.)[j-3]
            require((trace[..., 8] == current).all(), "non-address weight drift")
        fixed = panel.r-1 if slot == d and j == 3 else -panel.r if j == 4 else 0
        require(edge.fixed == fixed, "unexpected fixed term")
        same(trace[..., 10], release*(current+fixed), "local input voltage")


def audit(p, supports, brain, x, packed, trace):
    require(len(x) > p.h and len(x) <= 65536 and x.shape == (len(x), 4) and
            np.all((x == 0) | (x == 1)) and not x[:p.h, 3].any() and
            np.all(x[-p.h:, :3] == x[-1, :3]), "tape timing or coding")
    z = integer(p, supports, x)
    expected = raster(p, brain, x, z, packed)
    graded(p, brain, trace, expected, z)
    return z, expected
