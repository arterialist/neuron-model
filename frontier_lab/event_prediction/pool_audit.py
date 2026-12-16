"""One-way observation of PAULA rate selection. Nothing here is an agent input."""
from dataclasses import dataclass

import numpy as np

from neuron.streams.pooling import GATE, PERIOD, READ, REPORT, TRANSMIT, Pool


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def equal(x, y, label):
    if not np.array_equal(x, y):
        where = np.argwhere(np.asarray(x) != np.asarray(y))
        raise ValueError(f"disagreement in {label}, first divergence {where[:1].tolist()}")


def groups(probes, seed):
    """Split adjacent blocks into reciprocal pools. Never cycle across probe boundaries."""
    rng = np.random.default_rng(seed)
    p = np.asarray(probes)
    check(p.ndim == 1 and len(p) > 0 and np.all(p[1:] >= p[:-1]), "invalid anatomy")
    pools, assignment = [], [-1]*len(p)
    for shank in np.unique(p):
        ids = np.flatnonzero(p == shank)
        check(len(ids) >= 2, "no independent companions on one probe")
        for local in np.array_split(ids, max(1, (len(ids) + 4)//8)):
            a, b = np.array_split(rng.permutation(local), 2)
            base = len(pools)
            for side, part in enumerate((a, b)):
                pools.append(tuple(sorted(map(int, part))))
                for ch in part:
                    assignment[ch] = base + (1-side)
    for j, i in enumerate(assignment):
        check(i >= 0 and j not in pools[i] and all(p[k] == p[j] for k in pools[i]),
              "self or cross-probe donor connection")
    return tuple(pools), tuple(assignment)


def read_phase(z, cells, tick, label):
    """Extract spikes and test that every other tick is silent in the same group."""
    bits = z.spikes(cells).reshape(-1, PERIOD, len(cells))
    got = bits[:, tick]
    check(int(got.sum()) == int(bits.sum()), "unexpected " + label + " phase")
    return got


@dataclass(frozen=True)
class Signals:
    memory: np.ndarray       # time, fast/slow, channel
    gates: np.ndarray        # time, horizon, donor pool
    forecast: np.ndarray     # time, horizon, recipient, values in [0, bins * slots]
    response: np.ndarray     # time, horizon, recipient


def observe(p: Pool, z, *, disconnected=False):
    n, b, k = p.width, p.bins, p.slots
    h = len(p.horizons)
    # The simulation has already completed these samples.
    q = np.stack([read_phase(z, v.output, READ, "forecast").reshape(-1, n, b)
                  for v in (p.fast, p.slow)], axis=1)
    check(np.all(q[..., 1:] <= q[..., :-1]), "unordered memory")
    memory = q.sum(3, dtype=np.int32)
    mag = read_phase(z, p.magnitude, TRANSMIT, "spread").reshape(-1, b, n, 2)
    diff = memory[:, 0] - memory[:, 1]
    for side, signed in enumerate((diff, -diff)):
        equal(mag[..., side], np.arange(b)[None, :, None] < signed[:, None], "spread")
    gates = read_phase(z, p.gates, GATE, "selector").reshape(-1, h, len(p.populations), k)
    check(np.all(gates[..., 1:] <= gates[..., :-1]), "unordered gate")
    routed = (gates if p.delivered == p.gates else
              read_phase(z, p.delivered, GATE, "delayed gate").reshape(gates.shape))
    selector = routed[:, :, p.recipients, :, None]
    if disconnected:
        selector = np.zeros_like(selector)
    cells = read_phase(z, p.transmission, TRANSMIT, "transmission")
    sent = cells.reshape(-1, 2, h, n, k, b)
    for i, allow in enumerate((selector, 1-selector)):
        equal(sent[:, i], q[:, i, None, :, None] * allow, "complementary transmission")
    total = sent.sum((1, 4, 5), dtype=np.int32)
    response = read_phase(z, p.report, REPORT, "recipient").reshape(-1, h, n)
    equal(response, total*2 >= b*k, "downstream threshold")
    return Signals(memory, gates.sum(3, dtype=np.int32), total, response)


def continuous(y):
    """Independent unrounded estimate. Includes the observation at the forecast origin."""
    obs = np.asarray(y, np.float64)
    state = np.zeros((2, obs.shape[1]))
    out = np.empty((len(y), *state.shape))
    rate = np.array([1-(15/16)**2, 1-(255/256)**2])[:, None]
    for i, row in enumerate(obs):
        state += rate*(row-state)
        out[i] = state
    return out


def doublet(y):
    """Independently replay both receipts with binary64 arithmetic in reference order."""
    w = np.zeros((2, y.shape[1]))
    states = np.empty((len(y), *w.shape))
    eta = np.array([31/256, 511/65536])[:, None]
    rho = np.array([16/31, 256/511])[:, None]
    for t, event in enumerate(y):
        w = np.clip(w + eta * (event - rho*w), 0., 1.)
        states[t] = w  # after instruction, before the neutral read
        w = np.clip(w + eta * (0. - rho*w), 0., 1.)
    return states


def rational_side(history, rate, edge, denominator):
    """Exact side of edge/denominator. Early out if all older histories agree."""
    base = (16, 256)[rate]
    keep, scale = (base-1)**2, base**2
    # A suffix with state w at its start yields (a*w+b)/c at its end.
    a, b, c = 1, 0, 1
    for bit in reversed(history):
        a, b, c = a*keep, b*scale + a*(scale-keep)*int(bit), c*scale
        if b*denominator >= edge*c:
            return True
        if (a+b)*denominator < edge*c:
            return False
    return b*denominator >= edge*c  # zero initial weight


def precision(y, bins, ideal, state):
    """Separate exact real counts, two binary64 implementations and transmission.

    Columns of boundary diagnostics are origin, rate, channel, threshold index,
    exact predicate, single-update predicate and two-receipt predicate.
    """
    grid = (np.arange(bins)+.5)/bins
    mask = state[..., None]+1/16 >= grid+1/16
    direct = ideal[..., None] >= grid
    check(np.max(np.abs(state-ideal)) < 1e-12, "unexpected rate drift")
    near = np.abs(ideal[..., None]-grid) <= 2e-12
    check(not np.any((mask != direct) & ~near), "unexplained rounding divergence")
    rows = []
    for t, r, ch, j in np.argwhere(near).tolist():
        exact = rational_side(y[:t+1, ch], r, 2*j+1, 2*bins)
        rows.append([t, r, ch, j, exact, direct[t,r,ch,j], mask[t,r,ch,j]])
    return mask.sum(3, dtype=np.int64), np.asarray(rows, dtype=np.int64).reshape(-1, 7)


def prior(x, lag):
    if lag == 0:
        return x.copy()
    check(lag > 0, "future access")
    out = np.zeros_like(x)
    if lag < len(x):
        out[lag:] = x[:-lag]
    return out


def rolling(x, width):
    total = np.cumsum(x, axis=0, dtype=np.int64)
    return total - prior(total, width)


def oracle(p: Pool, y, actual: Signals, case="intact", *, diagnostics=None, spread_order=None):
    """Check against direct squared loss at every grid point, all thresholds, all horizons."""
    b, k = p.bins, p.slots
    c, state = continuous(y), doublet(y)
    if case in ("frozen", "no_teacher"):
        c[:] = 0
        state[:] = 0
    q, boundary = precision(y, b, c, state)
    if diagnostics is not None:
        diagnostics.update(boundary=boundary, state=state)
    equal(q, actual.memory, "two-receipt binary64 forecasts")
    # No candidate disagreement or target evidence before a forecast exists.
    fits = []
    truth = y.astype(np.int64) * b*k
    for h in p.horizons:
        fast, slow = prior(q[:, 0], h), prior(q[:, 1], h)
        lost = []
        for r in range(k+1):
            residual = fast*r + slow*(k-r) - truth
            square = rolling(residual**2, p.window)
            lost.append(np.stack([square[:, ids].sum(1) for ids in p.populations], axis=-1))
        costs = np.stack(lost, axis=-1)
        if spread_order is not None:
            # Holding endpoints fixed, L(r) bends below their chord by r(k-r)V.
            gap = rolling((fast-slow)**2, p.window)
            v = np.stack([gap[:, ids].sum(1) for ids in p.populations], axis=-1)
            r = np.arange(k+1)
            costs += (v-v[:, spread_order])[..., None]*(r*(k-r))
        best = costs.argmin(2)
        if case == "competition":
            best = k*(costs[..., -1] < costs[..., 0])
        elif case in ("fast", "slow", "half"):
            best.fill({"fast": k, "slow": 0, "half": k//2}[case])
        fits.append(best)
    choice = np.stack(fits, axis=1)
    equal(choice, actual.gates, "minimum squared loss")
    if p.advice_delay:
        choice = prior(choice, p.advice_delay)
    if case == "no_return":
        choice = np.zeros_like(choice)
    a = choice[:, :, p.recipients]
    equal(a*q[:, None, 0] + (k-a)*q[:, None, 1], actual.forecast, "mixed rate")
    return c
