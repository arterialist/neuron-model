"""Compare early G0 training and intervene on the two global HDP normalizers.

Run in a standalone process with both historical packages on PYTHONPATH.
All indices of pretraining batches in the output are one-based.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

CACHE = Path("benchmarks/cache/shd_T80_C140_M1.00.npz")
RUNG = "G0_Round10_U2_HDP_384_4Win"
STEPS = 8
NAMES = (
    "u_i_info",
    "delays",
    "W_rec",
    "v_w",
    "v_d",
    "v_rec",
    "F_avg",
    "W_pred_aux",
    "v_pred_aux",
    "R_pred_aux",
    "delta_vec",
    "inv_lambda_vec",
    "u_i_retro",
    "rec_mask",
    "lpl_mu",
    "lpl_var",
    "M_vector",
)


def digest(x: torch.Tensor) -> str:
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


class StopProbe(Exception):
    pass


@torch.no_grad()
def early(x: np.ndarray, seed: int, package: str, threads: int, rms_threads: int):
    torch.set_num_threads(threads)
    m = importlib.import_module(package + ".exp11a_resonant_hdp_paula_shd_ssc")
    kernel = importlib.import_module(package + ".paula_spiking_network")
    if not kernel.rust_available():
        raise RuntimeError("Build the native kernel in both source trees first")
    dims, cfg, _ = m._make_cfg_v11(RUNG, max_delay=32)
    net = m.PAULASpikingNetwork(
        140, dims, 20, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=seed
    )
    lyr = net.hidden_layers[0]
    forward, mean = lyr.forward_sequence, torch.mean
    states, spikes, factors = [], [], []

    def observe(*args, **kwargs):
        states.append({k: digest(getattr(lyr, k)) for k in NAMES})
        if len(states) > STEPS:
            raise StopProbe
        out = forward(*args, **kwargs)
        spikes.append(digest(out["O_seq"]))
        return out

    def reduce(x, *args, **kwargs):
        if tuple(x.shape) not in ((79, 64, 384), (80, 64, 384)) or args or kwargs:
            return mean(x, *args, **kwargs)
        if rms_threads != threads:
            torch.set_num_threads(rms_threads)
        try:
            y = mean(x)
        finally:
            if rms_threads != threads:
                torch.set_num_threads(threads)
        factors.append(float(y.sqrt()))
        return y

    with (
        patch.object(lyr, "forward_sequence", observe),
        patch.object(torch, "mean", reduce),
    ):
        try:
            net.pretrain_predictive_unsupervised(
                x, epochs=5, batch_size=64, lr_scale=0.6, seed=seed
            )
        except StopProbe:
            pass
    if len(factors) != 2 * STEPS or len(states) != STEPS + 1:
        raise RuntimeError("Unexpected number of reductions or updates")
    return states, spikes, factors


def probe(x: np.ndarray, seed: int) -> dict:
    a = early(x, seed, "benchmarks", 2, 2)
    b = early(x, seed, "benchmarks", 6, 6)
    c = early(x, seed, "benchmarks", 6, 2)
    same_revision_test = {}
    for n, ref in [(2, a), (6, b)]:
        other = early(x, seed, "frontier_lab", n, n)
        same_revision_test[str(n)] = other == ref
    if a[0][0] != b[0][0]:
        raise ValueError("Different initial tensors")
    first = next((i for i in range(1, STEPS + 1) if a[0][i] != b[0][i]), None)
    result = {
        "seed": seed,
        "initial_tensors_equal": True,
        "old_and_new_agree_by_threads": same_revision_test,
        "first_different_update": first,
        "two_means_at_two_restore_two_thread_trace": (a == c),
        "identical_spikes_through_probe": a[1] == b[1],
    }
    if first is not None:
        i = 2 * (first - 1)
        result["rms_local_and_task"] = {"two": a[2][i : i + 2], "six": b[2][i : i + 2]}
        result["tensors_changed"] = [
            k for k in NAMES if a[0][first][k] != b[0][first][k]
        ]
    return result


if __name__ == "__main__":
    with np.load(CACHE) as d:
        x = d["X_train"].astype(np.float32)
    print(
        json.dumps(
            {
                "batches": STEPS,
                "tensors": list(NAMES),
                "comparisons": [probe(x, s) for s in (11, 23, 44)],
            },
            indent=2,
        )
    )
