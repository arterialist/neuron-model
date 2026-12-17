"""Post-acquisition observers of P4a sensory records and received permissions.

None are callable by a PAULA connectome. A row issued now can use only
outcomes already paid by the current observation.
"""
import numpy as np

from neuron.streams.persistence import H, L
from .persistence_world import HORIZONS, RARE
from .pool_audit import check, doublet, prior
from .pool_observers import fraction, past_estimators, posterior

RATES = {"r256": 1/256, "slow": 511/65536, "r64": 1/64, "r32": 1/32, "low": L,
         "fast": 31/256, "reference": 15/64, "half": .5, "high": H, "three_fourths": .75,
         "unit": 1.}
P3 = {"shared": "shared", "pulse": "pulse", "individual": "independent", "fixed": "stationary"}
INFORMED = ("filter_self", "filter_group", "base_truth")
EXCLUDE = (*INFORMED, "hindsight", "same_grid", "same_continuous", "tie_high")


def bank(x):
    alpha = np.array(list(RATES.values()))
    a = np.zeros((x.shape[1], len(alpha)))
    out = np.empty((len(x), *a.shape))
    for t, row in enumerate(x):
        a += alpha*(row[:, None]-a)
        out[t] = a
    return out


def variable(x, active):
    w = np.zeros(x.shape[1])
    out = np.empty_like(x, float)
    step = np.where(active, H, L)
    for t, row in enumerate(x):
        w += step[t]*(row-w)
        out[t] = w
    return out


def rate_ensemble(x, levels, h):
    # No share uses log weights to avoid loss of recoverable experts.
    loss = np.zeros_like(levels)
    loss[h:] = -.5*(levels[:-h]-x[h:, :, None])**2
    log = np.cumsum(loss, 0)
    prob = np.exp(log-log.max(2, keepdims=True))
    plain = (levels*prob).sum(2)/prob.sum(2)
    # Fixed share after each matured payment, including during warmup.
    n = levels.shape[-1]
    w = np.full(levels.shape[1:], 1/n)
    shared = np.empty_like(plain)
    likelihood = np.exp(loss)
    for t in range(len(x)):
        if t >= h:
            w *= likelihood[t]
            w *= (1-1/128)/w.sum(1, keepdims=True)
            w += 1/(128*n)
        shared[t] = (levels[t]*w).sum(1)
    return plain, shared


def expert_fit(x, low, high, labels, classes, h):
    delta = high-low
    v = prior(delta, h)
    u = (x-prior(low, h))*v
    issued = prior(labels, h)
    fit = np.zeros_like(delta)
    for category in range(classes):
        keep = issued == category
        weight = fraction(np.cumsum(keep*u, 0), np.cumsum(keep*v**2, 0))
        fit[labels == category] = weight[labels == category]
    check(np.all(labels < classes) and np.all(labels >= 0), "unknown condition")
    return low+delta*fit


def ridge(x, features, h):
    """Recursive least squares with 4I regularization, never a training signal.

    The proposed covariance update uses symmetry and an outer product. It
    sees the issued regressor at t-h, the current bit and the current row.
    """
    n, m, k = features.shape
    inv = np.tile(np.eye(k)/4, (m, 1, 1))
    beta = np.zeros((m, k))
    out = np.zeros((n, m))
    for t in range(h, n):
        f = features[t-h]
        v = np.einsum("ijk,ik->ij", inv, f)
        d = 1+np.einsum("ij,ij->i", v, f)
        innovation = x[t]-np.einsum("ij,ij->i", beta, f)
        beta += v*(innovation/d)[:, None]
        inv -= (v[:, :, None]*v[:, None, :])/d[:, None, None]
        out[t] = np.einsum("ij,ij->i", beta, features[t])
    check(np.isfinite(out).all() and np.isfinite(inv).all(), "singular ridge fit")
    return np.clip(out, 0., 1.)


def features(x, low, high, neighborhood, preceding, count, permission):
    ids = np.asarray(neighborhood)
    own = [np.ones_like(x), x, prior(x, 1), prior(x, 2), prior(x, 3)]
    remote = [x[:, ids], prior(x, 1)[:, ids], preceding[:, ids]]
    local = [low, high, permission, count/4]
    return np.concatenate([np.stack(own, -1), *remote, np.stack(local, -1)], axis=2)


def informed(x, name, neighborhood, initial):
    if name in P3:
        a = posterior(x, P3[name], horizons=HORIZONS)
        b = posterior(x, P3[name], neighborhood, HORIZONS)
        return {h: dict(filter_self=a[:, j], filter_group=b[:, j]) for j, h in enumerate(HORIZONS)}
    if name in RARE:
        return {h: dict(base_truth=np.broadcast_to(np.where(initial, .875, .125), x.shape))
                for h in HORIZONS}
    return {h: {} for h in HORIZONS}


def p3(x, memory, neighborhood, h):
    estimators, d, v = past_estimators(x, memory, neighborhood, h)
    # Nearest of five points to the least squares solution, breaking ties low.
    choice = (4*d[..., None]+v[..., None]*np.array([3, 1, -1, -3]) > 0).sum(2)
    f, s = memory.transpose(1, 0, 2)
    estimators["selector"] = (choice*f+(4-choice)*s)/64
    return {"p3_"+k: q for k, q in estimators.items()}


def causal(x, donors, routes, hstate):
    """One independent iterator over forecasts. No future target passed separately."""
    neighborhood = np.asarray(donors)[list(routes)]
    estimates = bank(x)
    levels = {name: estimates[:, :, j] for j, name in enumerate(RATES)}
    low, high = levels["low"], levels["high"]
    ref = prior(hstate.reference.at("read"), 1)
    mismatch = (x != ref)
    count = mismatch[:, neighborhood].sum(2)
    permit = hstate.received
    state = hstate.recipient.at("weight")
    memory = np.searchsorted((np.arange(16)+.5)/16+1/16,
                             doublet(x)+1/16, side="right")
    common = dict(silence=np.zeros_like(low), last=x.astype(float),
                  jeffreys=(np.cumsum(x, 0)+.5)/np.arange(2., len(x)+2)[:, None],
                  p3_mean=(levels["fast"]+levels["slow"])/2,
                  p3_mean_grid=memory.sum(1)/32, same_continuous=state,
                  same_grid=hstate.recipient.at("read")/16,
                  own_error=variable(x, mismatch), select_only=np.where(permit, high, low), **levels)
    check(np.max(np.abs(state-variable(x, permit))) <= 1e-12, "continuous comparator drift")
    phi = features(x, low, high, neighborhood, ref, count, permit)
    for h in HORIZONS:
        simple, shared = rate_ensemble(x, estimates, h)
        yield h, dict(**common, ewa=simple, share=shared, ridge=ridge(x, phi, h),
                      fit_gate=expert_fit(x, low, high, permit, 2, h),
                      fit_mismatch=expert_fit(x, low, high, count, 5, h),
                      **p3(x, memory, neighborhood, h))


def hindsight(x, methods, origins, h):
    candidates = np.stack([methods[r][origins] for r in RATES], -1)
    actual = x[origins+h]
    k = ((candidates-actual[..., None])**2).sum(0).argmin(1)
    return candidates[:, np.arange(x.shape[1]), k], k
