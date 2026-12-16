"""Observers of immutable P3a histories. No control path into PAULA."""
import numpy as np

from .pool_audit import check, continuous, prior, rolling
from .pool_study import HAZARD, WORLDS

OFFSETS = (1, 4, 20)


def posterior(y, name, neighborhood=None, horizons=OFFSETS):
    """Filter initial sign patterns with the stated binary observation model.

    Axis 1 of ids lists the focal channel first, then its remote donors. A
    shared flip complements *all* signs. For independent and stationary worlds
    the extra channels factor out exactly. A pulse changes the likelihood,
    never the transition. The first sample has no pulse.
    """
    check(name in WORLDS, "unknown world")
    if name == "stationary":
        # Exact integer sufficient statistic, including a return to equal odds
        # after a run long enough to underflow a probability-space filter.
        margin = np.cumsum(2*y.astype(np.int64)-1, axis=0)
        prob = .5+.4*np.tanh(.5*np.log(9)*margin)
        return np.repeat(prob[:, None, :], len(horizons), axis=1)
    focal = np.arange(y.shape[1])[:, None]
    ids = (focal if neighborhood is None or name == "independent"
           else np.column_stack([focal, neighborhood]))
    n = ids.shape[1]
    patterns = np.arange(2**n, dtype=np.int64)
    powers = 1 << np.arange(n)
    bits = patterns[:, None] & powers != 0
    distance = (bits[:, None] != bits[None]).sum(2)
    table = (n-distance)*np.log(.9) + distance*np.log(.1)
    retain, switch = np.log1p(-HAZARD), np.log(HAZARD)
    if name == "pulse":
        mixture = np.logaddexp(retain+table, switch+table[:, ::-1])
    flip = name in ("independent", "shared")
    decay = ((1-2*HAZARD)**np.asarray(horizons) if flip else
             np.full(len(horizons), 1-2*HAZARD))
    code = y[:, ids] @ powers
    state = np.zeros((len(focal), len(patterns)))
    estimate = np.zeros_like(y, dtype=float)
    for t, row in enumerate(code):
        if t and flip:
            state = np.logaddexp(state+retain, state[:, ::-1]+switch)
        state += (mixture if name == "pulse" and t else table)[row]
        state -= state.max(1, keepdims=True)
        # Only the readout uses exp. A currently improbable pattern can recover.
        weight = np.exp(state)
        estimate[t] = (weight[:, 1::2]-weight[:, ::2]).sum(1)/weight.sum(1)
    return .5 + .4*estimate[:, None, :]*decay[None, :, None]


def fraction(x, v):
    return np.clip(np.divide(x, v, out=np.zeros_like(x, dtype=float), where=v > 0), 0., 1.)


def access(y, memory, neighborhood, h, bins=16, taps=4):
    """Direct least-squares fit on the same four rows as the donor gates."""
    f, s = memory.astype(np.int64).transpose(1, 0, 2)
    delta = prior(f-s, h)
    target = bins*y.astype(np.int64)-prior(s, h)
    product, power = target*delta, delta**2
    # One value per recipient and origin, using exactly the indicated sources.
    x = rolling(product, taps)[:, neighborhood].sum(-1)
    v = rolling(power, taps)[:, neighborhood].sum(-1)
    d = 2*x-v
    return d, v, fraction(x, v), product, power


def past_estimators(y, memory, neighborhood, h, bins=16):
    f, s = memory.astype(np.float64).transpose(1, 0, 2)/bins
    difference = f-s
    d, v, remote, product, power = access(y, memory, neighborhood, h, bins)
    def fitting(mask):
        return fraction(np.cumsum(product*mask, 0), np.cumsum(power*mask, 0))
    cumulative = fitting(1)
    positive = d > 0
    # The class belongs to the issued prediction, never to its time of payment.
    issued = prior(positive, h)
    sign = np.where(positive, fitting(issued), fitting(~issued))
    grid = np.arange(5)/4
    predictions = s[..., None]+difference[..., None]*grid
    residual = prior(predictions, h)-y[..., None]
    residual[:h] = 0.
    logw = -.5*np.cumsum(residual**2, 0)
    w = np.exp(logw-logw.max(-1, keepdims=True))
    ewa = (w*predictions).sum(-1)/w.sum(-1)
    return dict(remote_ls=s+difference*remote, past_ls=s+difference*cumulative,
                sign_ls=s+difference*sign, exponential=ewa), d, v


def best_fixed(f, s, target):
    """Hindsight only. Fit a separate scalar for each channel on this scoring set."""
    delta = f-s
    a = fraction(((target-s)*delta).sum(0), (delta**2).sum(0))
    return s+a*delta, a


def decomposition(fast, slow, a, issued, target):
    """Test the identity using measured transmissions on the recipient side."""
    d = (slow-target)**2-(fast-target)**2
    v = (fast-slow)**2
    alpha = a.mean()
    covariance = ((a-alpha)*(d-d.mean())).mean()
    cost = alpha*(1-alpha)*v.mean()
    graded = (a*(1-a)*v).mean()
    mixed = slow+alpha*(fast-slow)
    direct = ((mixed-target)**2-(issued-target)**2).mean()
    check(abs(direct-(covariance-cost+graded)) <= 1e-12, "timing identity")
    return dict(alpha=float(alpha), cov=float(covariance), cost=float(cost),
                grading=float(graded), gain=float(direct))


def baselines(y, memory, neighborhood, name):
    continuous_rates = continuous(y).transpose(1, 0, 2)
    f, s = continuous_rates
    naive = dict(zero=np.zeros_like(y), persistence=y, jeffreys=(np.cumsum(y, 0)+.5)
                 /np.arange(2., len(y)+2)[:, None], exact_fast=f,
                 exact_slow=s, exact_half=(f+s)/2)
    return (naive, posterior(y, name), posterior(y, name, neighborhood))


def orthogonal_errors(error, donors, initial):
    """Residual components. The second axis is each group of four recipients."""
    group = error[:, donors]
    centered = group-group.mean(2, keepdims=True)
    signs = np.asarray(initial, float)[donors]
    direction = signs-signs.mean(1, keepdims=True)
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = direction/np.where(norm > 0, norm, 1.)
    aligned = (centered*direction).sum(2, keepdims=True)*direction
    return float(np.mean(centered**2)), float(np.mean((centered-aligned)**2))
