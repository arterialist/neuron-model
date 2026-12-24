"""First spike mismatches on G0 pretraining batches, without changing their order."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.exp11a_resonant_hdp_paula_shd_ssc import (
    PAULASpikingNetwork,
    _make_cfg_v11,
)
from benchmarks.paula_spiking_network import rust_available

if not rust_available():
    raise RuntimeError("build kernel first")

d = np.load("benchmarks/cache/shd_T80_C140_M1.00.npz")
x = d["X_train"].astype(np.float32)


class Enough(Exception):
    pass


@torch.no_grad()
def observe(n: int, step_limit: int, freeze_local: bool = False) -> list[np.ndarray]:
    torch.set_num_threads(n)
    dims, cfg, _ = _make_cfg_v11("G0_Round10_U2_HDP_384_4Win", max_delay=32)
    net = PAULASpikingNetwork(
        140, dims, 20, cfg=cfg, learn_hidden=True, hid_init_scale=4.2, seed=11
    )
    layer = net.hidden_layers[0]
    records = []
    forward = layer.forward_sequence

    def wrapped(*args, **kwargs):
        if len(records) == step_limit:
            raise Enough
        out = forward(*args, **kwargs)
        records.append(np.packbits(out["O_seq"].numpy().astype("uint8").ravel()))
        return out

    original = torch.mean

    def local(x, *args, **kwargs):
        if not freeze_local or tuple(x.shape) != (79, 64, 384) or args or kwargs:
            return original(x, *args, **kwargs)
        torch.set_num_threads(2)
        try:
            return original(x)
        finally:
            torch.set_num_threads(n)

    with (
        patch.object(layer, "forward_sequence", wrapped),
        patch.object(torch, "mean", local),
    ):
        try:
            net.pretrain_predictive_unsupervised(
                x, epochs=5, batch_size=64, lr_scale=0.6, seed=11
            )
        except Enough:
            pass
    if len(records) != step_limit:
        raise RuntimeError("Truncated spike trace")
    return records


a, b, c = observe(2, 64), observe(6, 64), observe(6, 64, True)
print(
    json.dumps(
        {
            "seed": 11,
            "batch_mismatches": [int(np.unpackbits(x ^ y).sum()) for x, y in zip(a, b)],
            "local_only_restores": all(np.array_equal(x, y) for x, y in zip(a, c)),
            "hashes": [
                hashlib.sha256(np.asarray(s).tobytes()).hexdigest() for s in [a, b]
            ],
        },
        indent=2,
    )
)
