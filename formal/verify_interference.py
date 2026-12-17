"""Excluded interference fixtures. No parity family, study dose or blind support."""
import argparse

import numpy as np

from verify_persistence import verify_graph
from neuron.streams.interference import LESIONS, PERIOD, afferents, interference


def verify(dense, h, mode, levels=16, lesion="intact", offset=0.):
    if dense:
        columns = tuple((j,) for j in range(8))*2+(tuple(range(8)),)*2
    else:
        columns = tuple((j, (j+1) % 8) for j in range(8))
    rng = np.random.default_rng(9467)
    x = np.vstack([rng.integers(2, size=(9, 4)),
                   np.tile([1, 0, 1, 1], (7, 1)),
                   np.tile([0, 0, 1, 0], (9, 1)),
                   rng.integers(2, size=(h+7, 4))])
    t = np.zeros((len(x), PERIOD, 5), dtype=np.float32)
    t[:, 0] = afferents(x, start=0)
    params = (len(columns), h, mode, levels, lesion, offset)
    g = interference(columns, h, mode, levels=levels, lesion=lesion, offset=offset).graph
    for native in (True, False):
        verify_graph(g, t, native, params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    verify(True, 20, "quarter")
    verify(False, 1, "count")
    verify(True, 4, "linear", 64)
    verify(False, 4, "fast", offset=1/256)
    verify(True, 1, "fast_prior", 64, offset=-1/1024)
    if args.controls:
        for i, lesion in enumerate(LESIONS[1:]):
            verify(i % 2, 4, ("quarter", "fast", "count")[i % 3], lesion=lesion)
