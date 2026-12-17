"""Excluded histories for Python PAULA, NetworkCore and stream parity."""
import argparse

import numpy as np

from verify_persistence import verify_graph
from neuron.streams.overlap import CASES, PERIOD, overlap


def verify(code, h, levels, case):
    # No task, no synthetic study seeds. All codes, both outcomes, sustained
    # extremes and a mixed suffix long enough for the longest return.
    x = np.vstack([np.zeros((4, 4)), np.ones((4, 4)),
                   (np.arange(16)[:, None] >> np.arange(4)) & 1,
                   np.random.default_rng(9534).integers(2, size=(h+7, 4))])
    t = np.zeros((len(x), PERIOD, 5), dtype=np.float32)
    t[:, 0, :-1] = x
    t[0, 0, -1] = 1.
    params = (code, h, levels, case)
    g = overlap(*params).graph
    for native in (True, False):
        verify_graph(g, t, native, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    verify("A", 1, 16, "intact")
    verify("four", 4, 64, "intact")
    verify("full", 20, 16, "intact")
    if args.controls:
        for k, variant in enumerate(CASES[1:]):
            verify(("B", "C", "four")[k % 3], 4, 16, variant)
