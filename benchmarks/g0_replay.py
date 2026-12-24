"""Reproduce the G0 plastic-delay condition, one run per process.

Set PYTHONPATH to the checkout with the selected package, build the native
kernel and run from its root. The two inference calls share a trained state.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch


def fingerprint(x: np.ndarray) -> str:
    return hashlib.sha256(x.tobytes()).hexdigest()


@torch.no_grad()
def replay(package: str, threads: int, seed: int) -> dict:
    torch.set_num_threads(threads)
    driver = importlib.import_module(package + ".exp11a_resonant_hdp_paula_shd_ssc")
    native = importlib.import_module(package + ".paula_spiking_rs.bridge")
    if not native.rust_available():
        raise RuntimeError(
            "Build paula_spiking_rs first. A fallback would change the experiment."
        )
    root = Path(driver.__file__).resolve().parent
    with np.load(root / "cache/shd_T80_C140_M1.00.npz") as d:
        x, y = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
        xe, ye = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)
    if x.shape != (8156, 80, 140) or xe.shape != (2264, 80, 140):
        raise ValueError("Wrong SHD split or binning")
    arrays = {
        name: fingerprint(value)
        for name, value in zip(
            ("X_train", "y_train", "X_test", "y_test"), (x, y, xe, ye)
        )
    }
    data = json.loads(Path(__file__).with_name("g0_replay.json").read_text())["data"]
    for name, digest in arrays.items():
        if digest != data[name][2]:
            raise ValueError(f"Different SHD array {name}")
    dims, cfg, _ = driver._make_cfg_v11("G0_Round10_U2_HDP_384_4Win", max_delay=32)
    net = driver.PAULASpikingNetwork(
        140,
        dims,
        20,
        cfg=cfg,
        learn_hidden=True,
        hidden_delay_mode="uniform",
        hid_init_scale=4.2,
        seed=seed,
    )
    if (
        not cfg.plastic_delays
        or not cfg.use_rust_kernel
        or torch.get_num_threads() != threads
    ):
        raise RuntimeError("Unexpected G0 configuration")
    rng = np.random.default_rng(seed)
    mse = net.pretrain_predictive_unsupervised(
        x, epochs=5, batch_size=64, lr_scale=0.6, seed=seed
    )
    print(f"Pretraining MSE {mse}", file=sys.stderr, flush=True)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y)
    history = []
    for ep in range(18):
        scale = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / 18.0)))
        order = rng.permutation(len(xt))
        spikes = []
        for i in range(0, len(xt), 64):
            idx = order[i : i + 64]
            step = net.train_step_online(xt[idx], yt[idx], lr_scale=scale)
            spikes.append(step["spikes"])
        history.append(float(np.mean(spikes)))
        print(f"Epoch {ep + 1}, mean spikes {history[-1]}", file=sys.stderr, flush=True)
    p64 = net.predict_scores(xe, batch_size=64).argmax(axis=1)
    p128 = net.predict_scores(xe, batch_size=128).argmax(axis=1)
    return {
        "package": package,
        "threads": threads,
        "seed": seed,
        "backend": "rust",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "kernel": hashlib.sha256(native._LIB_PATH.read_bytes()).hexdigest(),
        "arrays": arrays,
        "pretrain_mse": mse,
        "epoch_spikes": history,
        "spikes": history[-1],
        "correct64": int((p64 == ye).sum()),
        "correct128": int((p128 == ye).sum()),
        "flips": int((p64 != p128).sum()),
        "predictions_sha256": fingerprint(p64),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package", choices=["benchmarks", "frontier_lab"], default="benchmarks"
    )
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.package, args.threads, args.seed), indent=2))
