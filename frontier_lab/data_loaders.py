"""Real neuromorphic and multimodal dataset loaders for PAULA-D frontier experiments.

Provides zero-leakage speaker-disjoint splits for Spiking Heidelberg Digits (SHD),
real DVS event parsing for N-MNIST .bin recordings, and paired Audio-Visual digits
combining SHD English spoken digits (0-9) with saccadic event-encoded MNIST digits.
"""

from __future__ import annotations

import glob
import os
import struct
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import h5py
import numpy as np


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "cache"


def _bin_shd_split(
    h5_path: Path,
    n_bins: int = 50,
    n_channels: int = 140,
    max_time: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read an SHD HDF5 file and bin events into [N, T, C] float32 arrays."""
    orig_channels = 700
    chan_div = max(1, orig_channels // n_channels)
    actual_c = (orig_channels + chan_div - 1) // chan_div

    with h5py.File(h5_path, "r") as f:
        labels = np.asarray(f["labels"][:], dtype=np.int64)
        speakers = np.asarray(f["extra"]["speaker"][:], dtype=np.int64)
        times_ds = f["spikes"]["times"]
        units_ds = f["spikes"]["units"]
        n = len(labels)
        X = np.zeros((n, n_bins, actual_c), dtype=np.float32)

        for i in range(n):
            t = np.asarray(times_ds[i], dtype=np.float64)
            u = np.asarray(units_ds[i], dtype=np.int64)
            if t.size == 0:
                continue
            valid = (t >= 0.0) & (t < max_time) & (u >= 0) & (u < orig_channels)
            if not np.any(valid):
                continue
            tb = np.clip((t[valid] / max_time * n_bins).astype(np.int64), 0, n_bins - 1)
            cb = np.clip(u[valid] // chan_div, 0, actual_c - 1)
            np.add.at(X[i], (tb, cb), 1.0)

    return X[:, :, :n_channels], labels, speakers


def load_shd(
    data_dir: Optional[Path] = None,
    n_bins: int = 50,
    n_channels: int = 140,
    max_time: float = 1.0,
    val_speakers: Sequence[int] = (0, 1),
    use_cache: bool = True,
) -> Dict[str, np.ndarray]:
    """Load official SHD train/test splits plus a speaker-disjoint validation split.

    Hyperparameter tuning MUST use train_sub / val splits only; never inspect test.
    """
    data_root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cache_dir = DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"shd_T{n_bins}_C{n_channels}_M{max_time:.2f}.npz"

    if use_cache and cache_file.exists():
        d = np.load(cache_file)
        X_train = d["X_train"]
        y_train = d["y_train"]
        spk_train = d["spk_train"]
        X_test = d["X_test"]
        y_test = d["y_test"]
        spk_test = d["spk_test"]
    else:
        shd_dir = data_root / "shd"
        shd_dir.mkdir(parents=True, exist_ok=True)
        for sp_name in ("train", "test"):
            h5_path = shd_dir / f"shd_{sp_name}.h5"
            if not h5_path.exists():
                import gzip
                import shutil
                import urllib.request

                gz_path = shd_dir / f"shd_{sp_name}.h5.gz"
                url = f"https://zenkelab.org/datasets/shd/shd_{sp_name}.h5.gz"
                print(f"Downloading {url} -> {gz_path} ...", flush=True)
                urllib.request.urlretrieve(url, gz_path)
                print(f"Decompressing {gz_path} -> {h5_path} ...", flush=True)
                with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
                    shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
                gz_path.unlink(missing_ok=True)

        X_train, y_train, spk_train = _bin_shd_split(
            shd_dir / "shd_train.h5", n_bins=n_bins, n_channels=n_channels, max_time=max_time
        )
        X_test, y_test, spk_test = _bin_shd_split(
            shd_dir / "shd_test.h5", n_bins=n_bins, n_channels=n_channels, max_time=max_time
        )
        if use_cache:
            np.savez_compressed(
                cache_file,
                X_train=X_train,
                y_train=y_train,
                spk_train=spk_train,
                X_test=X_test,
                y_test=y_test,
                spk_test=spk_test,
            )

    val_mask = np.isin(spk_train, list(val_speakers))
    tr_sub_mask = ~val_mask
    return {
        "X_train": X_train,
        "y_train": y_train,
        "spk_train": spk_train,
        "X_train_sub": X_train[tr_sub_mask],
        "y_train_sub": y_train[tr_sub_mask],
        "spk_train_sub": spk_train[tr_sub_mask],
        "X_val": X_train[val_mask],
        "y_val": y_train[val_mask],
        "spk_val": spk_train[val_mask],
        "X_test": X_test,
        "y_test": y_test,
        "spk_test": spk_test,
    }


def _read_idx_images(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Bad MNIST image magic {magic} in {path}")
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Bad MNIST label magic {magic} in {path}")
        return np.frombuffer(f.read(), dtype=np.uint8).astype(np.int64)


def encode_saccadic_mnist(
    images: np.ndarray,
    n_bins: int = 30,
    pool: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Convert 28x28 grayscale digits into ON/OFF temporal edge-saccade spike frames.

    Models three physiological micro-saccades across n_bins ticks (horizontal, vertical,
    diagonal shifts) producing temporal ON (positive diff) and OFF (negative diff) spike
    channels on downsampled (28//pool)x(28//pool) spatial grids.
    """
    n, h, w = images.shape
    ph, pw = h // pool, w // pool
    # Reshape-pool by max/mean over pool x pool blocks
    imgs = images.astype(np.float32) / 255.0
    pooled = imgs[:, : ph * pool, : pw * pool].reshape(n, ph, pool, pw, pool).mean(axis=(2, 4))
    n_pix = ph * pw
    out = np.zeros((n, n_bins, 2 * n_pix), dtype=np.float32)

    # Saccadic motion trajectory across T ticks
    for t in range(n_bins):
        phase = t / max(1, n_bins - 1)
        if phase < 0.34:
            dx = int(round(2 * np.sin(np.pi * phase / 0.34)))
            dy = 0
        elif phase < 0.67:
            dx = 0
            dy = int(round(2 * np.sin(np.pi * (phase - 0.34) / 0.33)))
        else:
            dx = int(round(2 * np.cos(np.pi * (phase - 0.67) / 0.33)))
            dy = int(round(2 * np.sin(np.pi * (phase - 0.67) / 0.33)))
        shifted = np.roll(pooled, shift=(dy, dx), axis=(1, 2))
        prev_shift = np.roll(pooled, shift=(dy - 1 if phase > 0.34 else 0, dx - 1 if phase <= 0.34 else 0), axis=(1, 2))
        diff = (shifted - prev_shift).reshape(n, n_pix)
        # First tick also injects coarse static onset contrast
        if t < 3:
            diff = diff + 0.5 * pooled.reshape(n, n_pix)
        on_spikes = np.maximum(diff, 0.0)
        off_spikes = np.maximum(-diff, 0.0)
        out[:, t, :n_pix] = on_spikes
        out[:, t, n_pix:] = off_spikes

    if rng is not None:
        # Optional subtle jitter across time bins
        pass
    return out


def load_nmnist(
    data_dir: Optional[Path] = None,
    n_bins: int = 30,
    pool: int = 2,
    max_per_class: int = 400,
    max_time_us: int = 310_000,
    seed: int = 11,
    use_cache: bool = True,
) -> Dict[str, np.ndarray]:
    """Load real Prophesee/ATIS DVS recordings from N-MNIST .bin files.

    Parses standard 5-byte neuromorphic AER packets (x, y, polarity + 23-bit timestamp in us)
    across all 10 digit classes and returns a stratified 80/20 train/test split.
    """
    data_root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cache_dir = DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"nmnist_T{n_bins}_P{pool}_N{max_per_class}_S{seed}.npz"

    if use_cache and cache_file.exists():
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    nmnist_test_dir = data_root / "nmnist" / "NMNIST" / "Test"
    if not nmnist_test_dir.exists():
        raise FileNotFoundError(f"N-MNIST Test dir not found at {nmnist_test_dir}")

    grid = 34 // pool
    n_pix = grid * grid
    n_channels = 2 * n_pix

    xs, ys = [], []
    rng = np.random.default_rng(seed)

    for digit in range(10):
        files = sorted(glob.glob(str(nmnist_test_dir / str(digit) / "*.bin")))
        if not files:
            raise FileNotFoundError(f"No .bin files for digit {digit} in {nmnist_test_dir}")
        if max_per_class > 0 and len(files) > max_per_class:
            idx = np.sort(rng.choice(len(files), size=max_per_class, replace=False))
            files = [files[int(i)] for i in idx]

        for fp in files:
            raw = np.fromfile(fp, dtype=np.uint8)
            n_ev = raw.size // 5
            if n_ev == 0:
                continue
            ev = raw[: n_ev * 5].reshape(n_ev, 5)
            x = ev[:, 0].astype(np.int64) // pool
            y = ev[:, 1].astype(np.int64) // pool
            p = (ev[:, 2] >> 7).astype(np.int64)
            ts = (
                ((ev[:, 2].astype(np.int64) & 0x7F) << 16)
                | (ev[:, 3].astype(np.int64) << 8)
                | ev[:, 4].astype(np.int64)
            )
            valid = (x >= 0) & (x < grid) & (y >= 0) & (y < grid) & (ts >= 0) & (ts < max_time_us)
            frame = np.zeros((n_bins, n_channels), dtype=np.float32)
            if np.any(valid):
                tb = np.clip((ts[valid] * n_bins // max_time_us), 0, n_bins - 1)
                ch = p[valid] * n_pix + (y[valid] * grid + x[valid])
                np.add.at(frame, (tb, ch), 1.0)
            xs.append(frame)
            ys.append(digit)

    X_all = np.stack(xs, axis=0)
    y_all = np.asarray(ys, dtype=np.int64)

    # Stratified 80/20 split
    tr_idx, te_idx = [], []
    for c in range(10):
        c_idx = np.flatnonzero(y_all == c)
        perm = rng.permutation(c_idx)
        n_tr = int(0.8 * len(perm))
        tr_idx.append(perm[:n_tr])
        te_idx.append(perm[n_tr:])
    tr_idx = np.concatenate(tr_idx)
    te_idx = np.concatenate(te_idx)
    tr_idx = tr_idx[rng.permutation(len(tr_idx))]
    te_idx = te_idx[rng.permutation(len(te_idx))]

    out = {
        "X_train": X_all[tr_idx],
        "y_train": y_all[tr_idx],
        "X_test": X_all[te_idx],
        "y_test": y_all[te_idx],
    }
    if use_cache:
        np.savez_compressed(cache_file, **out)
    return out


def load_av_digits(
    data_dir: Optional[Path] = None,
    n_bins: int = 40,
    n_audio_channels: int = 140,
    mnist_pool: int = 2,
    seed: int = 11,
    use_cache: bool = True,
) -> Dict[str, np.ndarray]:
    """Pair English spoken digits 0-9 from SHD (labels < 10, speaker-disjoint train/test)
    with saccadic event-encoded visual digits 0-9 from MNIST.
    """
    data_root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    cache_dir = DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"av_digits_T{n_bins}_A{n_audio_channels}_P{mnist_pool}_S{seed}.npz"

    if use_cache and cache_file.exists():
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    shd = load_shd(data_root, n_bins=n_bins, n_channels=n_audio_channels, use_cache=use_cache)
    raw_mnist = data_root / "mnist" / "raw"
    if not (raw_mnist / "train-images-idx3-ubyte").exists():
        # Fallback to torchvision automatic download (writes under data_root/MNIST/raw)
        alt_raw = data_root / "MNIST" / "raw"
        if not (alt_raw / "train-images-idx3-ubyte").exists():
            from torchvision import datasets

            datasets.MNIST(root=str(data_root), train=True, download=True)
            datasets.MNIST(root=str(data_root), train=False, download=True)
        raw_mnist = alt_raw
    m_tr_img = _read_idx_images(raw_mnist / "train-images-idx3-ubyte")
    m_tr_lbl = _read_idx_labels(raw_mnist / "train-labels-idx1-ubyte")
    m_te_img = _read_idx_images(raw_mnist / "t10k-images-idx3-ubyte")
    m_te_lbl = _read_idx_labels(raw_mnist / "t10k-labels-idx1-ubyte")

    m_tr_vis = encode_saccadic_mnist(m_tr_img, n_bins=n_bins, pool=mnist_pool)
    m_te_vis = encode_saccadic_mnist(m_te_img, n_bins=n_bins, pool=mnist_pool)

    rng = np.random.default_rng(seed)

    def _pair(X_aud, y_aud, spk_aud, vis_pool, vis_lbl):
        keep = y_aud < 10
        Xa = X_aud[keep]
        ya = y_aud[keep]
        sa = spk_aud[keep]
        Xv = np.zeros((len(ya), n_bins, vis_pool.shape[2]), dtype=np.float32)
        for c in range(10):
            aud_idx = np.flatnonzero(ya == c)
            vis_cand = np.flatnonzero(vis_lbl == c)
            chosen = rng.choice(vis_cand, size=len(aud_idx), replace=len(aud_idx) > len(vis_cand))
            Xv[aud_idx] = vis_pool[chosen]
        return Xa, Xv, ya, sa

    Xa_tr, Xv_tr, y_tr, s_tr = _pair(
        shd["X_train"], shd["y_train"], shd["spk_train"], m_tr_vis, m_tr_lbl
    )
    Xa_te, Xv_te, y_te, s_te = _pair(
        shd["X_test"], shd["y_test"], shd["spk_test"], m_te_vis, m_te_lbl
    )

    out = {
        "Xa_train": Xa_tr,
        "Xv_train": Xv_tr,
        "y_train": y_tr,
        "spk_train": s_tr,
        "Xa_test": Xa_te,
        "Xv_test": Xv_te,
        "y_test": y_te,
        "spk_test": s_te,
    }
    if use_cache:
        np.savez_compressed(cache_file, **out)
    return out


def _bin_events_h5(
    h5_path: Path,
    n_bins: int = 50,
    n_channels: int = 140,
    max_time: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read an SHD/SSC HDF5 split and bin spikes into [N, T, C] uint8 counts."""
    orig_channels = 700
    chan_div = max(1, orig_channels // n_channels)
    actual_c = (orig_channels + chan_div - 1) // chan_div

    with h5py.File(h5_path, "r") as f:
        labels = np.asarray(f["labels"][:], dtype=np.int64)
        times_ds = f["spikes"]["times"]
        units_ds = f["spikes"]["units"]
        n = len(labels)
        X = np.zeros((n, n_bins, actual_c), dtype=np.int32)
        for i in range(n):
            t = np.asarray(times_ds[i], dtype=np.float64)
            u = np.asarray(units_ds[i], dtype=np.int64)
            if t.size == 0:
                continue
            valid = (t >= 0.0) & (t < max_time) & (u >= 0) & (u < orig_channels)
            if not np.any(valid):
                continue
            tb = np.clip((t[valid] / max_time * n_bins).astype(np.int64), 0, n_bins - 1)
            cb = np.clip(u[valid] // chan_div, 0, actual_c - 1)
            np.add.at(X[i], (tb, cb), 1)

    return np.clip(X[:, :, :n_channels], 0, 255).astype(np.uint8), labels


def load_ssc(
    data_dir: Optional[Path] = None,
    n_bins: int = 50,
    n_channels: int = 140,
    max_time: float = 1.0,
    use_cache: bool = True,
) -> Dict[str, np.ndarray]:
    """Load Spiking Speech Commands (35 classes) with disk-conscious streaming download.

    Downloads ssc_train/valid/test.h5.gz one split at a time, decompresses, bins into
    compact uint8 [N, T, C] arrays in cache, and immediately deletes temporary .h5/.h5.gz.
    """
    import gzip
    import shutil
    import urllib.request

    _ = data_dir  # cache is canonical under DEFAULT_CACHE_DIR
    cache_dir = DEFAULT_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"ssc_T{n_bins}_C{n_channels}_M{max_time:.2f}.npz"

    if use_cache and cache_file.exists():
        d = np.load(cache_file)
        return {k: d[k] for k in d.files}

    tmp_dir = cache_dir / "_tmp_ssc"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://zenkelab.org/datasets/ssc"
    splits: Dict[str, np.ndarray] = {}

    try:
        for sp_name, prefix in [("valid", "va"), ("test", "te"), ("train", "tr")]:
            gz_path = tmp_dir / f"ssc_{sp_name}.h5.gz"
            h5_path = tmp_dir / f"ssc_{sp_name}.h5"
            url = f"{base_url}/ssc_{sp_name}.h5.gz"
            print(f"Downloading {url} -> {gz_path} ...", flush=True)
            urllib.request.urlretrieve(url, gz_path)
            print(f"Decompressing {gz_path} -> {h5_path} ...", flush=True)
            with gzip.open(gz_path, "rb") as f_in, open(h5_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
            gz_path.unlink(missing_ok=True)
            print(f"Binning {h5_path} (T={n_bins}, C={n_channels}) ...", flush=True)
            X_sp, y_sp = _bin_events_h5(h5_path, n_bins=n_bins, n_channels=n_channels, max_time=max_time)
            h5_path.unlink(missing_ok=True)
            splits[f"X_{sp_name}"] = X_sp
            splits[f"y_{sp_name}"] = y_sp
            print(f"  Cached split '{sp_name}': X={X_sp.shape}, y={y_sp.shape}, classes={len(np.unique(y_sp))}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if use_cache:
        np.savez_compressed(cache_file, **splits)
        print(f"Saved compact SSC cache to {cache_file}", flush=True)
    return splits
