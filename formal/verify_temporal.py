"""Detached electrode fixtures and full-port temporal reader verification."""
import argparse

import numpy as np

from verify_persistence import verify_graph
from neuron.streams.interference import PERIOD, afferents
from neuron.streams.temporal_readout import CASES, temporal_readout


def fixture(r):
    # Cyclic wiring and a common contact, independent of the study codes.
    return tuple(tuple((j+k) % 8 for k in range(r-1)) for j in range(8))+(tuple(range(8)),)


def verify(r, h, level, width, lesion):
    columns = fixture(r)
    priors = tuple((3*i+1) % 17 for i in range(len(columns)))
    rng = np.random.default_rng(493742)
    x = np.vstack([rng.integers(2, size=(13, 4)),
                   np.tile([1, 0, 0, 1], (6, 1)),
                   np.tile([0, 1, 0, 0], (8, 1)),
                   rng.integers(2, size=(h+5, 4))])
    t = np.zeros((len(x), PERIOD, 5), np.float32)
    t[:, 0] = afferents(x, start=0)
    params = (r, h, level, width, lesion)
    g = temporal_readout(columns, h, level=level, width=width, initial=priors, lesion=lesion).graph
    for native in (True, False):
        verify_graph(g, t, native, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    verify(4, 20, 7, 4, "intact")
    verify(2, 1, 4, 2, "intact")
    verify(2, 4, 1, 4, "intact")
    if args.controls:
        for i, lesion in enumerate(CASES[1:]):
            r = (2, 4)[i % 2]
            verify(r, 4, 4 if r == 2 else 7, 4, lesion)
