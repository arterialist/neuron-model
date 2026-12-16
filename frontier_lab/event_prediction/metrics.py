"""Observers only. No dependency from the connectome or stimulus source back to here."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

ETA = 31 / 256
LEVELS = (np.arange(8) + .5) / 8
FIELDS = ("denominator", "ones", "squared_error", "positive_error", "predicted_sum",
          "hits", "middle_count", "middle_error")
BASELINES = ("quiet", "persistence", "ema", "slow", "kt2", "kt5")


class Scores:
    """Sufficient statistics by recording and eleven reliability bins."""

    def __init__(self, rows):
        self.rows = np.empty((rows, len(FIELDS)))
        self.calibration = np.zeros((rows, 11, 3))
        self.done = 0

    def add(self, forecasts, samples):
        p, y = forecasts[:, :-1], samples[:, 1:]
        if (p.shape != y.shape or p.ndim != 3 or p.shape[1] != 49 or
                not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
            raise ValueError("invalid probability, horizon or target")
        n, length, channels = p.shape
        start, end = self.done, self.done + n
        err = np.square(p - y)
        sums = lambda a: a.sum(axis=(1, 2), dtype=np.float64)
        self.rows[start:end] = np.column_stack((
            np.full(n, length*channels), sums(y), sums(err), sums(err*y), sums(p),
            sums((p >= .5) == y), np.full(n, 30*channels), sums(err[:, 10:40])))
        # [0,.1), ... [.9,1), and exactly 1 in a separate bin.
        k = ((10*p).astype(np.int64) + 11*np.arange(n)[:, None, None]).ravel()
        for i, values in enumerate((None, p.ravel(), y.ravel())):
            self.calibration[start:end, :, i] = np.bincount(k, values, minlength=11*n).reshape(n, 11)
        self.done = end

    def summarize(self, selection):
        if self.done != len(self.rows):
            raise ValueError("incomplete recording ledger")
        den, positives, se, pos, predicted, hits, mid, mse = self.rows[selection].sum(axis=0)
        curves = self.calibration[selection].sum(axis=0)
        if not (den == curves[:, 0].sum() and positives == curves[:, 2].sum() and den > 0):
            raise ValueError("invalid reliability totals")
        brier = self.rows[selection, 2] / self.rows[selection, 0]
        return dict(n=int(den), ones=int(positives), events=float(positives/den),
                    brier=float(se/den), middle=float(mse/mid), rate=float(predicted/den),
                    bias=float((predicted-positives)/den), accuracy=float(hits/den),
                    brier_pos=float(pos/positives) if positives else None,
                    brier_neg=float((se-pos)/(den-positives)) if den > positives else None,
                    calibration=float(np.abs(curves[:, 1]-curves[:, 2]).sum()/den),
                    record_quartiles=np.quantile(brier, [.25, .5, .75]).tolist())


@dataclass
class Reference:
    scores: dict
    quantized: str
    states: dict


def comparator(samples, retain):
    """Prequential scalar estimates. Across all boundaries, update *after* prediction.

    The history at frame t encodes the latest five observations, including x[t].
    At the next frame, credit that context before forming a new estimate.
    """
    n, length, c = samples.shape
    histories = np.zeros(c, np.intp)
    idx = np.arange(c)
    w = np.zeros((4, c))
    slow = np.zeros_like(w)
    counts = [np.zeros((k, c, 2)) for k in (4, 32)]
    records = {k: Scores(n) for k in BASELINES}
    monitor = {}
    h = sha256()
    t = 0
    for off in range(0, n, 16):
        block = samples[off:off+16]
        frames = block.reshape(-1, c)
        ps = np.zeros((4, len(frames), c))
        for j, sample in enumerate(frames):
            short = histories & 3
            if t:
                w[short, idx] += ETA * (sample - w[short, idx])
                slow[short, idx] += (sample - slow[short, idx])/64
                for ct, memory in zip(counts, (short, histories), strict=True):
                    ct[memory, idx, 0] += 1.
                    ct[memory, idx, 1] += sample
            histories = (2*histories + sample) & 31
            short = histories & 3
            ps[0, j], ps[1, j] = w[short, idx], slow[short, idx]
            for ci, (ct, memory) in enumerate(zip(counts, (short, histories), strict=True), 2):
                a = ct[memory, idx]
                ps[ci, j] = (a[:, 1]+.5)/(a[:, 0]+1)
            if t // length in retain:
                monitor.setdefault(t // length, []).append(w[:, 0].copy())
            t += 1
        h.update(np.searchsorted(LEVELS, ps[0], side="right").astype(np.uint8))
        records["quiet"].add(np.zeros_like(block, dtype=float), block)
        records["persistence"].add(block.astype(float), block)
        for name, q in zip(BASELINES[2:], ps, strict=True):
            records[name].add(q.reshape(block.shape), block)
    return Reference(records, h.hexdigest(), monitor)
