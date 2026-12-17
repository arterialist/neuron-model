"""Disjoint electrical fixtures. No recording or study generator access."""
import argparse

import numpy as np

from verify_persistence import verify_graph
from neuron.streams.contrast import CASES, PERIOD, Link, contrast


def verify(h, r, levels, case, rule):
    # Initial OFF, extreme ON, changes of sign and a binary prefix. Age all
    # axons including those used only in one of the comparison circuits.
    n = h+r+13
    t = np.zeros((n, PERIOD, 3), dtype=np.float32)
    t[:, 0, :2] = np.random.default_rng(9371).integers(2, size=(n, 2))
    t[:3, 0, :2] = [[0, 0], [1, 1], [1, 0]]
    t[0, 0, -1] = 1.
    links = (Link(0, 1, h, r), Link(1, 1, 1, 2))
    g = contrast(2, links, rule, levels, case).graph
    for native in (True, False):
        verify_graph(g, t, native, (h, r, levels, case, rule))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    verify(1, 2, 64, "intact", "cue")
    verify(4, 8, 16, "intact", "outcome")
    verify(20, 60, 8, "intact", "cue")
    if args.controls:
        for i, variant in enumerate(CASES[1:]):
            verify(1, 3, 8, variant, ("outcome", "cue")[i % 2])
