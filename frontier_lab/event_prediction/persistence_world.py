"""Analyst-only generator and risk for P4a. Only x is a sensory stream."""
from dataclasses import dataclass

import numpy as np

from .pool_audit import check, prior

SEEDS = (11, 23, 44, 77, 101, 131, 157, 193)
WORLDS = ("shared", "pulse", "quarter", "half", "three_quarters", "alternating",
          "individual", "fixed", "synchronous", "iid")
HORIZONS = (1, 4, 20)
LENGTH = 8212
START = 512
END = 8192
HAZARD = 1/144
RARE = ("synchronous", "iid")


@dataclass(frozen=True)
class Realization:
    x: np.ndarray
    initial: np.ndarray
    perturbation: np.ndarray
    persisting: np.ndarray
    high: np.ndarray
    carried: np.ndarray
    theta: np.ndarray


def schedule(name, n):
    check(name in WORLDS, "unknown world")
    if name == "alternating":
        t = np.arange(n)
        return ((t < 2048) | ((4096 <= t) & (t < 6144))).astype(float)
    value = {"pulse": 0., "quarter": .25, "half": .5, "three_quarters": .75,
             "shared": 1., "individual": 1.}.get(name, 0.)
    return np.full(n, value)


def generate(seed, name, n=LENGTH):
    check(n > 0, "need observations")
    theta = schedule(name, n)
    rng = np.random.Generator(np.random.PCG64([seed, 410]))
    initial = rng.random(16) < .5
    common = rng.random((n, 2)) < HAZARD
    independent = rng.random((n, 16)) < HAZARD
    fate = rng.random((n, 2)) < theta[:, None]
    noise = rng.random((n, 16))
    synchronous = np.repeat(rng.random((n, 2)) < 1/8, 8, axis=1)
    iid = rng.random((n, 16)) < 1/8
    common[0] = independent[0] = False
    if name in (*RARE, "fixed"):
        perturb = keep = np.zeros_like(iid)
    elif name == "individual":
        perturb = keep = independent
    else:
        perturb = np.repeat(common, 8, axis=1)
        keep = np.repeat(common & fate, 8, axis=1)
    # Integer parity. A transient can be adjacent to another transient.
    flip = (np.cumsum(keep, axis=0, dtype=np.uint32) & 1).astype(bool)
    carried = initial ^ flip
    high = initial ^ prior(flip, 1) ^ perturb
    if name in RARE:
        x = initial ^ (synchronous if name == "synchronous" else iid)
    else:
        x = noise < np.where(high, .9, .1)
    return Realization(x.astype(np.uint8), initial, perturb, keep, high, carried, theta)


def conditional(name, data, h):
    """E[X(t+h) | generator history through t]. Length n-h, starting at t=0."""
    check(name in WORLDS and 0 < h < len(data.x), "invalid horizon or world")
    n = len(data.x)-h
    amp = np.full(n, .375 if name in RARE else .4)
    if name not in (*RARE, "fixed"):
        amp *= 1-2*HAZARD
        for k in range(1, h):
            amp *= 1-2*HAZARD*data.theta[k:k+n]
    return .5 + (2.*data.carried[:n]-1)*amp[:, None]
