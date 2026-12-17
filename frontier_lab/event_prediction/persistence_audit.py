"""Independent equations for P4a. No conductance, state or communication with a brain.

Calling restore(p, x) needs only the public input and a declarative anatomy.
It returns the complete packed raster, weights and the relevant intermediate
currents. Test all ticks and phases against the actual simulation.
"""
from dataclasses import dataclass

import numpy as np

from neuron.streams.persistence import BINS, COPIES, FIRST, LAST, PERIOD, REPORT, RESPONSE
from .pool_audit import check, prior


def ordered(bits, eta, rho):
    """Before each neutral receipt. Use scalar binary64 and preserve both clamps."""
    w = 0.
    for bit in bits:
        w = min(1., max(0., w + eta*(bit - rho*w)))
        yield w
        w = min(1., max(0., w + eta*(0. - rho*w)))


def rational(bits, base, edge, denominator, before):
    """Exact side, normally decidable from a short suffix of the receipt train.

    The test at credit (before=True) uses the preceding post-read weight.
    The read itself sees the newly written one. The old value is in [0,1].
    Integer bounds make early termination exact even on a rational tie.
    """
    a, b, c = 1, 0, 1
    if before:
        edge *= base
        denominator *= base-1
    k, d = (base-1)**2, base**2
    for bit in reversed(bits):
        a, b, c = a*k, b*d + a*(d-k)*int(bit), c*d
        if b*denominator >= edge*c:
            return True
        if (b+a)*denominator < edge*c:
            return False
    return b*denominator >= edge*c


@dataclass
class Writes:
    index: np.ndarray     # last pair ordinal (inclusive) for each observation and channel
    weight: np.ndarray    # pre-read efficacy by pair ordinal, in channel-major order
    post: np.ndarray      # after the neutral read
    credit: np.ndarray    # instruction phase spike counts
    read: np.ndarray      # neutral phase spike counts
    near: np.ndarray      # boundary details
    gap: float

    def at(self, key):
        return getattr(self, key)[self.index]


def writes(x, admitted, case, reference=False):
    check(x.ndim == 2 and x.shape == admitted.shape and np.isin(x, [0, 1]).all()
          and np.isin(admitted, [0, 1]).all(), "need aligned binary inputs")
    x = np.asarray(x, dtype=np.uint8)
    n, width = x.shape
    base, bins = (8, 1) if reference else (32, BINS)
    eta = 0. if case == "frozen" else (2*base-1)/base**2
    rho = base/(2*base-1)
    count = 1 + (COPIES-1)*admitted.astype(np.int64)
    check(not reference or np.all(count == 1), "unexpected reference burst")
    index = np.cumsum(count.T).reshape(width, n).T - 1
    bits = np.repeat(x.T.ravel(), count.T.ravel())
    if not reference and case == "no_teacher":
        bits.fill(0)
    if not reference and case == "extra_decay":
        bits.fill(0)
        bits[index] = x
    u = np.empty(len(bits))
    starts = np.r_[0, index[-1, :-1]+1]
    for left, right in zip(starts, index[-1]+1, strict=True):
        b = bits[left:right].tobytes()
        u[left:right] = np.fromiter(ordered(b, eta, rho), np.float64, len(b))
    post = np.clip(u + eta*(0. - rho*u), 0., 1.)
    before = np.roll(post, 1)
    before[starts] = 0.
    check(np.isfinite(u).all() and np.array_equal(np.clip(before+eta*(bits-rho*before), 0., 1.), u),
          "receipt recurrence")
    grid = (np.arange(bins)+.5)/bins
    near = []
    gap = 1.

    def report(value, credit):
        nonlocal gap
        level = np.searchsorted(grid+1/16, value+1/16, side="right").astype(np.uint8)
        j = np.minimum(bins-1, (bins*value).astype(np.int64))
        margin = np.abs(value-grid[j])
        # A positive instructor directly lowers the threshold.
        if credit:
            margin[bits != 0] = 1.
            level[bits != 0] = bins
        gap = min(gap, float(margin.min()))
        for k in np.flatnonzero(margin <= 1e-11):
            ch = int(np.searchsorted(index[-1], k))
            t = int(np.searchsorted(index[:, ch], k))
            exact = rational(bits[starts[ch]:k+int(not credit)], base, 2*int(j[k])+1,
                             2*bins, credit) if eta else False
            near.append([t, ch, int(k-index[t, ch]+(0 if reference else COPIES-1)),
                         int(credit), int(j[k]), int(exact), int(level[k] > j[k])])
        return level

    c = report(before, True)
    r = report(u, False)
    return Writes(index, u, post, c, r, np.array(near, np.int64).reshape(-1, 7), gap)


@dataclass
class History:
    reference: Writes
    up: np.ndarray
    down: np.ndarray
    again: np.ndarray
    absent: np.ndarray
    mismatch: np.ndarray
    majority: np.ndarray
    paid: np.ndarray
    confidence: np.ndarray    # eighths, immediately before today's payment
    after: np.ndarray
    permit: np.ndarray
    received: np.ndarray
    recipient: Writes


def history(p, samples):
    x = np.asarray(samples)
    check(x.ndim == 2 and x.shape[1] == p.width and len(x) > 0 and
          np.all((x == 0) | (x == 1)), "invalid events")
    x = x.astype(np.uint8)
    case = p.case
    ref = writes(x, np.zeros_like(x), case, True)
    prediction = prior(ref.at("read"), 1).astype(bool)
    donors = np.array(p.donors)
    if case == "rotated":
        prediction[:, donors] = prediction[:, np.roll(donors, -1, axis=1)]
    if case == "count":
        prediction.fill(False)
    y = x.astype(bool)
    up, down = y & ~prediction, ~y & prediction
    again, absent = prior(up, 1) & y, prior(down, 1) & ~y
    mismatch = (up | down)[:, donors].sum(2, dtype=np.int8)
    repeats = (again | absent)[:, donors].sum(2, dtype=np.int8)
    majority = 2*repeats > prior(mismatch, 1)
    event = mismatch >= 3
    previous = prior(event, 1)
    paid = previous & (case != "no_counter")
    delta = (2*majority.astype(np.int8)-1) * paid * (case != "frozen")
    # Saturating signed counter. Constant between actual updates.
    after = np.full_like(delta, 3)
    for col in range(delta.shape[1]):
        old = 3
        changes = np.flatnonzero(delta[:, col])
        for j, t in enumerate(changes):
            old = min(8, max(0, old+int(delta[t, col])))
            end = changes[j+1] if j+1 < len(changes) else len(y)
            after[t:end, col] = old
    confidence = prior(after, 1)
    confidence[0] = 3
    high = confidence >= 4
    permit = dict(always=np.ones_like(event), mandatory=np.zeros_like(event), raw=event,
                  consecutive=event & previous, inverted=event & ~high).get(case, event & high)
    received = prior(permit, int(case == "delayed"))[:, p.routes]
    local = writes(x, received, case)
    return History(ref, up, down, again, absent, mismatch, majority, paid, confidence,
                   after, permit, received, local)

def raster(p, samples, h):
    """Pack every cell at every tick, including empty phases and padding."""
    n, width = samples.shape
    out = np.zeros((n, PERIOD, (len(p.graph.cells)+7)//8), dtype=np.uint8)
    r = p.regions
    assigned = set()

    def put(name, phase, values):
        cells = r[name] if isinstance(name, str) else name
        assigned.update(cells)
        offset = cells.start % 8
        x = np.broadcast_to(values, (n, len(cells)))
        if offset:
            x = np.pad(x, ((0, 0), (offset, 0)))
        out[:, phase, cells.start//8:(cells.stop+7)//8] |= np.packbits(x, axis=1, bitorder="little")

    def bank(cells, phase, level):
        thermometer = np.arange(BINS)[None, :, None] < level[:, None, :]
        put(cells, phase, thermometer.reshape(n, -1))

    put("sensor", 0, samples)
    put("birth", 0, (np.arange(n) == 0)[:, None])
    put("clock", 1, True)
    put("read_clock", 1, True)
    put("read_clock", 2, True)
    put("target", 1, samples)
    put("reference", 2, h.reference.at("credit"))
    put("reference", 3, h.reference.at("read"))
    put("prediction", 4, h.reference.at("read"))
    put("unexpected_on", 2, h.up)
    put("unexpected_off", 2, h.down)
    put("repeat_on", 3, h.again)
    put("repeat_off", 3, h.absent)
    put("coincident", 3, h.mismatch >= 3)
    put("majority", 4, h.majority)
    put("query", 2, True)
    put("query", 7, h.paid)
    put("confirmed", 7, h.majority)
    put("unconfirmed", 7, ~h.majority)
    put("confidence", 3, h.confidence >= 4)
    put("confidence", 8, h.majority)
    put("permission", 4, h.permit)
    put("received", 5, h.received)
    b = h.recipient
    for phase in range(FIRST, LAST+1, 2):
        k = (LAST-phase)//2
        active = h.received if k else np.ones((n, width), bool)
        if not active.any():
            continue
        put("release", phase, active)
        put("release", phase+1, active)
        put("instruction", phase, samples*active*(k == 0 or p.case != "extra_decay"))
        idx = np.where(active, b.index-k, 0)
        bank(p.estimates, phase+1, active*b.credit[idx])
        bank(p.estimates, phase+2, active*b.read[idx])
    q = b.at("read")
    bank(r["forecast"], REPORT, q)
    put("response", RESPONSE, q >= (8 if p.case == "tie_high" else 9))
    check(assigned == set(range(len(p.graph.cells))), "unaccounted population")
    return out.reshape(n*PERIOD, -1)


def restore(p, x):
    """Lossless spike reconstruction from immutable sensory events and anatomy."""
    h = history(p, x)
    return raster(p, x, h), h
