"""Development data only. The original class-ordered SSC prefix is invalid, see README."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from frontier_lab.event_prediction.data import ARCHIVES, CACHE, SEEDS, _read
from frontier_lab.event_prediction.study import digest
from neuron.streams.event_hierarchy import conditioning, forecasting, fields
from neuron.streams.hierarchy import Layout, population_code

ROOT = Path(__file__).resolve().parents[2]
CLASSES = dict(shd=20, dvs=11, ssc=35, fashion=10)
WIDTHS = dict(shd=140, dvs=512, ssc=140, fashion=784)
TASKS = ("forecast", "associate")
SSC_ROWS = 75_466
WARMUP = 3
CONDITIONS = {
    0: ("base", "raw"),
    1: ("old", "fresh", "cut", "frozen", "shift", "shuffle", "scramble"),
    2: ("old", "last", "fresh", "cut", "frozen", "shift", "shuffle", "scramble", "direct"),
    3: ("old", "last", "fresh", "cut", "frozen", "shift", "shuffle", "scramble", "direct",
        "early_cut", "uncoupled", "raw", "long", "static"),
}


@dataclass(frozen=True)
class Material:
    samples: np.ndarray
    labels: np.ndarray | None
    subjects: np.ndarray
    rows: np.ndarray
    split: int
    manifest: dict


def _tokens(z, n, log):
    # This is the sole reader of event token IDs. Forecasting never calls it.
    with z.open("y_train.npy") as fp:
        if np.lib.format.read_magic(fp) != (1, 0):
            raise ValueError("unknown token format")
        shape, order, dt = np.lib.format.read_array_header_1_0(fp)
        if len(shape) != 1 or shape[0] < n or order or dt != np.int64:
            raise ValueError("unknown tokens")
        buf = fp.read(n*8)
    log["y_train"] = dict(shape=shape, rows=n, sha256=digest(buf))
    return np.frombuffer(buf, np.int64, n)


def _idx(filename, header, width, rows, log):
    with (ROOT/"data"/"FashionMNIST"/"raw"/filename).open("rb") as f:
        if tuple(np.frombuffer(f.read(len(header)*4), ">u4")) != header:
            raise ValueError("unknown IDX training member")
        buf = f.read(rows*width)
    log[filename] = dict(rows=rows, sha256=digest(buf))
    return np.frombuffer(buf, np.uint8, rows*width)


def ssc_members():
    """Choose membership before opening any labels. Order varies separately by birth."""
    ids = np.random.Generator(np.random.PCG64(1221)).permutation(SSC_ROWS)
    return ids[:4096], ids[4096:5120]


def _ssc_samples(z, rows, log):
    """Gather original training IDs in caller order without expanding the whole cache."""
    order = np.argsort(rows)
    ids = rows[order]
    if not len(ids) or ids[0] < 0 or ids[-1] >= SSC_ROWS or np.any(np.diff(ids) == 0):
        raise ValueError("invalid SSC rows")
    tail = (50, WIDTHS["ssc"])
    samples = np.empty((len(rows), *tail), dtype=np.uint8)
    h = sha256()
    with z.open("X_train.npy") as fp:
        if np.lib.format.read_magic(fp) != (1, 0):
            raise ValueError("unexpected SSC format")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fp)
        if shape != (SSC_ROWS, *tail) or fortran or dtype != np.uint8:
            raise ValueError("unexpected SSC training array")
        for lo in range(0, SSC_ROWS, 512):
            hi = min(lo+512, SSC_ROWS)
            buf = fp.read((hi-lo)*tail[0]*tail[1])
            h.update(buf)
            chunk = np.frombuffer(buf, np.uint8).reshape(hi-lo, *tail)
            i, j = np.searchsorted(ids, (lo, hi))
            samples[order[i:j]] = chunk[ids[i:j]-lo]
        if fp.read(1):
            raise ValueError("unexpected trailing SSC data")
    log["X_train"] = dict(shape=shape, dtype=str(dtype), rows=SSC_ROWS, sha256=h.hexdigest())
    return samples


def class_coverage(labels, train, classes):
    """Check the scored rows, not just the set available before warmup."""
    counts = {}
    for part, y in (("train", labels[:train]), ("scored", labels[train+WARMUP:])):
        if y.ndim != 1 or y.dtype.kind not in "iu" or (y < 0).any() or (y >= classes).any():
            raise ValueError("invalid class IDs")
        support = np.bincount(y, minlength=classes)
        if not support.all():
            raise ValueError(f"{part} covers only {np.count_nonzero(support)}/{classes} classes")
        counts[part] = support.tolist()
    return counts


def material(task, name, seed):
    if (task not in TASKS or name not in CLASSES or seed not in SEEDS
            or (task == "forecast" and name == "fashion")):
        raise ValueError("unknown development panel")
    log, labels = {}, None
    # Reserve the original validation subjects and official validation members.
    if name == "fashion":
        n = 5120
        subject = np.full(n, -1, np.int64)
        a = np.arange(4096)
        b = np.arange(4096, n)
        x = _idx("train-images-idx3-ubyte", (2051, 60000, 28, 28), 784, n, log).reshape(n, 1, -1)
        labels = _idx("train-labels-idx1-ubyte", (2049, 60000), 1, n, log)
    else:
        with ZipFile(CACHE/ARCHIVES[name]) as z:
            if name == "ssc":
                n = SSC_ROWS
                subject = np.full(n, -1, np.int64)
                a, b = ssc_members()
            elif name == "shd":
                n = 8156
                subject = _read(z, "spk_train", n, (), np.int64, log)
                a = np.flatnonzero(np.isin(subject, (2, 3, 6, 7, 8, 9)))
                b = np.flatnonzero(np.isin(subject, (10, 11)))
                a = np.random.default_rng(1221).permutation(a)[:2048]
            elif name == "dvs":
                n = 1176
                subject = _read(z, "user_train", n, (), np.int64, log)
                a = np.flatnonzero((1 <= subject) & (subject <= 15))
                b = np.flatnonzero((16 <= subject) & (subject <= 19))
            if name != "ssc":
                x = _read(z, "X_train", n, (50, WIDTHS[name]),
                          np.float32 if name == "shd" else np.uint8, log)
            if task == "associate":
                labels = _tokens(z, n, log)
    if task == "forecast":
        # Membership is independent of order and of label information.
        r = np.random.default_rng(14704)
        a, b = r.permutation(a)[:128], r.permutation(b)[:64]
        if (len(a), len(b)) != (128, 64) or labels is not None:
            raise ValueError("missing sequences or unexpected labels")
    if not len(a) or not len(b) or np.intersect1d(a, b).size:
        raise ValueError("invalid split")
    gen = [np.random.default_rng(s) for s in np.random.SeedSequence([seed, 72]).spawn(2)]
    rows = np.r_[gen[0].permutation(a), gen[1].permutation(b)]
    extra = {}
    if labels is not None:
        labels = labels[rows].astype(np.int64)
        extra["class_counts"] = class_coverage(labels, len(a), CLASSES[name])
        labels.flags.writeable = False
    if name == "ssc":
        extra["membership"] = "SSC training member, PCG64(1221), revision 2"
        with ZipFile(CACHE/ARCHIVES[name]) as z:
            samples = _ssc_samples(z, rows, log)
    else:
        samples = x[rows]
    samples.flags.writeable = False
    return Material(samples, labels, subject[rows], rows, len(a), dict(
        task=task, name=name, seed=seed, members=log, train=len(a), development=len(b),
        rows_sha256=digest(rows), subjects_sha256=digest(subject[rows]),
        samples_sha256=digest(samples), labels_sha256=None if labels is None else digest(labels),
        **extra))


def circuit(task, name, seed, depth, variant):
    if variant not in CONDITIONS[depth]:
        raise ValueError("unregistered arm")
    width = WIDTHS[name]
    paired = task == "associate"
    k = 96 if paired else len(fields(width))
    rate = 1/(512 if paired else 2048)
    layouts = [Layout(192//depth, 48, rate, 1/32, 5) for _ in range(depth)]
    direct = width if width == 784 else 10*width//4 if paired else 3*k
    layouts.append(Layout(k, 64 if depth else min(1024, direct), 2*rate, 0))
    case = "intact" if variant in ("old", "last", "fresh", "base", "early_cut") else variant
    fresh = tuple(variant != "old" and (variant != "last" or i == depth-1) for i in range(depth))
    opts = dict(fresh=fresh, case=case, cut=0 if variant == "early_cut" else None)
    if paired:
        code = population_code(CLASSES[name], k, [seed, 35])
        return conditioning(width, layouts, code, seed, **opts)
    return forecasting(width, layouts, seed, **opts)
