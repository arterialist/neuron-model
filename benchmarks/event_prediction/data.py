"""Read only prescribed training and validation member prefixes. No labels."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

CACHE = Path(__file__).resolve().parents[1] / "cache"
ARCHIVES = {"dvs": "dvs_gesture_T50_P8_M2.00.npz",
            "shd": "shd_T50_C140_M1.00.npz",
            "ssc": "ssc_T50_C140_M1.00.npz"}
SEEDS = (11, 23, 44, 77)


@dataclass(frozen=True)
class Cohort:
    samples: np.ndarray
    rows: np.ndarray
    subject: np.ndarray
    split: int
    manifest: dict


def _read(z, key, n, tail, dtype, log, *, prefix=False):
    if key not in {"X_train", "X_valid", "spk_train", "user_train"}:
        raise ValueError("unexpected archive member")
    with z.open(key + ".npy") as fp:
        if np.lib.format.read_magic(fp) != (1, 0):
            raise ValueError("unexpected array format")
        shape, fortran, dt = np.lib.format.read_array_header_1_0(fp)
        if (fortran or dt != dtype or shape[1:] != tail or shape[0] < n or
                (not prefix and shape[0] != n)):
            raise ValueError((key, shape, dt))
        size = n * int(np.prod(tail)) * dt.itemsize
        buf = fp.read(size)
    if len(buf) != size:
        raise ValueError("premature end of member")
    log[key] = dict(shape=shape, dtype=str(dt), rows=n, sha256=sha256(buf).hexdigest())
    x = np.frombuffer(buf, dtype=dt).reshape(n, *tail)
    if not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("malformed event or subject data")
    return x


def cohort(name, seed, cache=CACHE):
    if seed not in SEEDS:
        raise ValueError(seed)
    gen_a, gen_v = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    log = {}
    with ZipFile(cache / ARCHIVES[name]) as z:
        if name == "ssc":
            train = _read(z, "X_train", 4096, (50, 140), np.uint8, log, prefix=True)
            val = _read(z, "X_valid", 1024, (50, 140), np.uint8, log, prefix=True)
            a, v = gen_a.permutation(len(train)), gen_v.permutation(len(val))
            rows = np.r_[a, v]
            subjects = np.full(len(rows), -1)
            samples = np.concatenate((train[a], val[v])) > 0
        else:
            if name == "shd":
                subs = _read(z, "spk_train", 8156, (), np.int64, log)
                if set(subs) != {0, 1, 2, 3, 6, 7, 8, 9, 10, 11}:
                    raise ValueError("unexpected speaker membership")
                hold = subs < 2
                counts = _read(z, "X_train", len(subs), (50, 140), np.float32, log)
            else:
                subs = _read(z, "user_train", 1176, (), np.int64, log)
                if set(subs) != set(range(1, 24)):
                    raise ValueError("unexpected gesture users")
                hold = subs >= 20
                counts = _read(z, "X_train", len(subs), (50, 512), np.uint8, log)
            a, v = gen_a.permutation(np.flatnonzero(~hold)), gen_v.permutation(np.flatnonzero(hold))
            rows = np.r_[a, v]
            subjects = subs[rows]
            samples = (counts > 0)[rows]
    samples.flags.writeable = False
    return Cohort(samples, rows, subjects, len(a), dict(dataset=name, archive=ARCHIVES[name],
                  seed=seed, members=log, split=len(a), sha256=sha256(samples).hexdigest()))
