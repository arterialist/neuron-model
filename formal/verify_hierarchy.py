"""Full-port reference checks on unscored electrical fixtures."""
import argparse

import numpy as np

from neuron.streams.hierarchy import CONTROLS, Layout, hierarchy, presentation
from neuron.streams.event_hierarchy import conditioning, forecasting
from verify_persistence import verify_graph


def verify(case="intact", *, depth=4, seed=9371, always=False, cut=None):
    rng = np.random.default_rng(seed)
    layers = [Layout(5, 4, .25, .375, 3)] * (depth-1) + [Layout(4, 4, .125, .125)]
    code = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 1, 1, 0]], bool)
    c = hierarchy(5, layers, code, seed, fresh=tuple(i % 2 == 0 for i in range(depth-1)),
                  case=case, observed_always=always, cut=cut)
    x = rng.integers(2, size=(10, 5))
    y = np.eye(3)[[1, 2, 2, 1, 1, 0, 2, 2, 1, 0]]
    y[[4, 5]] = 0
    tape = presentation(c, x, y, birth=True)
    label = (case, depth, always, cut)
    for native in (True, False):
        verify_graph(c.graph, tape, native, label)


def verify_sensing(native):
    # Separate wiring tests for continuous frame history, pooled windows,
    # raw image currents, long axonal lags and shuttered symbol presentation.
    rng = np.random.default_rng(6119)
    for kind, width, count in (("forecast", 140, 35), ("image", 784, 3), ("event", 140, 3)):
        cfg = (Layout(5, 4, .125, .25, 3), Layout(count, 5, .0625, .25))
        if kind == "forecast":
            f = forecasting(width, cfg, 6119, fresh=(True,))
            seq = f.exposures(rng.integers(3, size=(5, width)), birth=True)
        else:
            f = conditioning(width, cfg, np.eye(count, dtype=bool), 6119,
                             fresh=(True,), case="shift")
            samples = 160*rng.binomial(1, .17, size=(4, f.frames, width))
            seq = f.exposures(samples, [0, 1, 2, -1], birth=True)
        verify_graph(f.cortex.graph, seq.reshape(-1, f.cortex.period, f.inputs if
                     kind == "forecast" else width+count+1), native, kind)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--controls", action="store_true")
    verify()
    if args.parse_args().controls:
        verify(depth=1)
        verify(depth=2, always=True)
        verify(depth=3, cut=0)
        for movement in CONTROLS[1:]:
            verify(movement, depth=3)
        for use_native in (True, False):
            verify_sensing(use_native)
