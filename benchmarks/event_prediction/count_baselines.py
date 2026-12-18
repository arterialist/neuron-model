"""Observers for P2, independent of all graph constructors and kernels."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .metrics import Scores

MATCHED = ("local", "temporal", "displaced", "silenced", "shifted")
ANALYTIC = ("local_raw", "kt3", "kt5", "ctw5", "quiet", "persistence")


def neighbors(x, shape):
    """Sum over the afferent line or sheet by padding, preserving time."""
    if len(shape) == 1:
        p = np.pad(x.astype(np.uint8), ((0, 0), (2, 2)))
        return p[:, :-4]+p[:, 1:-3]+p[:, 3:-1]+p[:, 4:]
    p = np.pad(x.astype(np.uint8).reshape(-1, *shape), ((0, 0), (0, 0), (1, 1), (1, 1)))
    return (p[..., 1:-1, :-2]+p[..., 1:-1, 2:]+p[..., :-2, 1:-1]+p[..., 2:, 1:-1]).reshape(x.shape)


class ContextTree:
    """Binary depth-D context tree with KT leaves, independent across channels.

    Each internal node initially assigns equal mass to its own KT likelihood
    and the product of the children's mixture likelihoods. The log ratio is
    incremented by the difference of the corresponding predictive log scores.
    Unvisited siblings have unit likelihood. Use the most recent bit first.
    """

    def __init__(self, channels, depth=5):
        self.offsets = (2**np.arange(depth+1)-1)[:, None]
        self.columns = np.arange(channels)[None]
        self.counts = np.zeros((2**(depth+1)-1, channels, 2), dtype=np.int32)
        self.odds = np.zeros(self.counts.shape[:-1])
        self.nodes = None

    def step(self, x, history):
        if self.nodes is not None:
            old = self.nodes
            self.counts[old, self.columns, 0] += 1
            self.counts[old, self.columns, 1] += x
            own = np.where(x, self.own[:-1], 1-self.own[:-1])
            child = np.where(x, self.mix[1:], 1-self.mix[1:])
            self.odds[old[:-1], self.columns] += np.log(own/child)
        self.nodes = self.offsets + (history & self.offsets)
        pairs = self.counts[self.nodes, self.columns]
        self.own = (pairs[..., 1]+.5)/(pairs[..., 0]+1.)
        self.mix = self.own.copy()
        logit = self.odds[self.nodes[:-1], self.columns]
        share = 1/(1+np.exp(-np.clip(logit, -700, 700)))
        for i in reversed(range(len(share))):
            self.mix[i] = share[i]*self.own[i]+(1.-share[i])*self.mix[i+1]
        return self.mix[0]


@dataclass
class Comparison:
    scores: dict
    hashes: dict
    states: dict
    inputs: list


def compare(data, shape, blocks, retain):
    n, length, c = data.shape
    scores = {key: Scores(n) for key in ANALYTIC}
    ct = ContextTree(c)
    selectors = np.arange(len(MATCHED))[:, None]
    ids = np.arange(c)
    totals = np.zeros((len(MATCHED), 32, c), np.int32)
    ones = np.zeros_like(totals)
    history = np.zeros(c, np.uint8)
    last = np.zeros((2, c), np.uint8)
    cues = None
    hashes = {key: [] for key in MATCHED}
    traces, inputs = {}, []
    width = int(np.prod(shape[1:])) if len(shape) > 1 else shape[0]
    for start, end in blocks:
        samples = data[start:end].reshape(-1, c)
        displaced = np.roll(samples.reshape(len(samples), -1, width), -(width//2), axis=2)
        near = np.stack([neighbors(p, shape) >= 2 for p in (samples, displaced.reshape(samples.shape))], axis=1)
        raw = np.empty((4, len(samples), c))
        rounded = np.empty((len(MATCHED), len(samples), c), np.uint8)
        inputs.append(sha256(samples).hexdigest())
        for t, x in enumerate(samples):
            if cues is not None:
                totals[selectors, cues, ids] += 1
                ones[selectors, cues, ids] += x
                ones[-1, cues[-1], ids] += np.roll(x.astype(np.int32), -1) - x
            history = ((history << 1) | x) & 31
            h = history & 7
            surround = (near[t].astype(np.uint8) << 3) | (last << 4)
            last = near[t].astype(np.uint8)
            cues = np.stack([h | surround[0], history, h | surround[1], h, h | surround[0]])
            k = ones[selectors, cues, ids]
            m = totals[selectors, cues, ids]
            # Integer ties round up, even at the first and last thresholds.
            rounded[:, t] = (8*(2*k+1) + m+1)//(2*(m+1))
            raw[:3, t] = ((k+.5)/(m+1))[[0, 3, 1]]
            raw[3, t] = ct.step(x, history)
            if start in retain:
                traces.setdefault(start, []).append((ones[:, :, 0].copy(), totals[:, :, 0].copy(),
                                                       cues[:, 0].copy()))
        for name, q in zip(ANALYTIC[:4], raw, strict=True):
            scores[name].add(q.reshape(end-start, length, c), data[start:end])
        scores["quiet"].add(np.zeros_like(data[start:end], float), data[start:end])
        scores["persistence"].add(data[start:end].astype(float), data[start:end])
        for key, q in zip(MATCHED, rounded, strict=True):
            hashes[key].append(sha256(q).hexdigest())
    return Comparison(scores, hashes, traces, inputs)
