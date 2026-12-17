"""Differential verification on fixed, excluded electrode histories.

Use the original Python reference, the original NetworkCore and the
single-stream executable. Check every tick, cell, wired port and sensory
input. Unwired padding in the reference has no corresponding stream port.
"""
import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuron.streams.persistence import CASES, PERIOD, persistence


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def tapes():
    # A positive and a negative mismatch. Four recipients with all four
    # pairs at the probe. Additional unstructured events span the boundary.
    order = "ABAAABBAAAABA" + "A"*4
    sensor = np.array([[1, 1, 0, 0] if k == "A" else [0, 0, 1, 1] for k in order])
    recipients = np.zeros_like(sensor)
    recipients[11:13] = [[1, 0, 1, 0], [0, 1, 1, 0]]
    extra = np.random.default_rng(984).integers(2, size=(9, 8))
    y = np.vstack([np.hstack([sensor, recipients]), extra])
    t = np.zeros((len(y), PERIOD, y.shape[1]+1), dtype=np.float32)
    t[:, 0, :-1] = y
    t[0, 0, -1] = 1.
    return t


def observe(ref, graph):
    e = ref.network._rust_engine
    if e is None:
        ns = list(ref.network.network.neurons.values())
        state = [(n.S, n.O, n.t_last_fire, n.F_avg, n.r, n.t_ref, *n.M_vector, n.b) for n in ns]
        weights = [n.postsynaptic_points[j].u_i.info for n, row in zip(ns, graph.inputs)
                   for j in range(max(1, len(row)))]
    else:
        state = [(e.get_s(i), e.get_o(i), e.get_t_last_fire(i), e.get_f_avg(i),
                  e.get_r(i), e.get_t_ref(i), *e.get_m_vec(i), e.get_b(i))
                 for i in range(len(graph.cells))]
        weights = [e.get_ui_info(i, j) for i, row in enumerate(graph.inputs)
                   for j in range(max(1, len(row)))]
    return np.asarray(state), np.asarray(weights)


def verify(native, case="intact"):
    p = persistence((range(4), range(4, 8)), (1, 1, 1, 1, 0, 0, 0, 0), case=case)
    verify_graph(p.graph, tapes(), native, case)


def verify_graph(g, x, native, case):
    """Compare full traces for one static graph and a frames × ticks × inputs tape."""
    start = perf_counter()
    engine = g.compile()
    ref = g.reference(native=native)
    ports = [(i, p) for i, row in enumerate(g.inputs) for p in range(max(1, len(row)))]
    soma = [k for k, (_, p) in enumerate(ports) if p == 0]
    active = [(k, g.inputs[i][p]) for k, (i, p) in enumerate(ports) if g.inputs[i]]
    src = [edge.src for _, edge in active]
    release = np.array([edge.release for _, edge in active])
    fixed = np.array([edge.fixed for _, edge in active])
    idx = [k for k, _ in active]
    adr = np.array([i for i, _ in ports])
    delay = np.array([g.inputs[i][p].delay if g.inputs[i] else 0 for i, p in ports])
    eta = np.array([c.eta for c in g.cells])
    previous = np.zeros(len(g.cells))
    weights = np.array([g.inputs[i][p].weight if g.inputs[i] else 1. for i, p in ports])
    pending = np.zeros((64, len(g.cells)))
    tick = 0
    discrepancy = 0.
    for sample in x:
        # Limit the live trace to a few MB, spanning all axonal boundaries.
        for data in np.array_split(sample, 4):
            packet = engine.run(data, trace=ports)
            outputs = packet.spikes()
            for frame, actual, logged in zip(data, outputs, packet.trace, strict=True):
                expected = ref.step(frame)
                state, after = observe(ref, g)
                values = logged[soma, :8]
                # Deterministic references and this graph share binary64 state.
                if not np.array_equal(actual, expected):
                    raise ValueError(("output", tick, np.flatnonzero(actual != expected)))
                np.testing.assert_array_equal(state[:, 4], state[:, 8])
                np.testing.assert_array_equal(logged[:, 8], after)
                np.testing.assert_array_equal(values[:, 1:3], state[:, 1:3])
                check(np.isfinite(logged).all(), "nonfinite trace")
                discrepancy = max(discrepancy, float(np.abs(values-state[:, :8]).max()))
                if discrepancy > 1e-11:
                    raise ValueError(("state", tick, np.unravel_index(
                        np.argmax(np.abs(values-state[:, :8])), values.shape), discrepancy))
                # Derive every arriving release, pre-update potential and soma
                # current from the previous reference spike vector and ports.
                info = np.zeros(len(ports))
                info[idx] = previous[src]*release
                info[:len(g.receptors)] = frame
                potential = info*weights
                potential[idx] += info[idx]*fixed
                np.testing.assert_array_equal(logged[:, 9], info)
                np.testing.assert_array_equal(logged[:, 10], potential)
                np.add.at(pending, ((delay+tick) % 64, adr), potential)
                np.testing.assert_array_equal(logged[soma, 11], pending[tick % 64])
                pending[tick % 64] = 0.
                delta = after-weights
                check((delta[eta[adr] == 0] == 0.).all(), "nonplastic change")
                check((delta[info == 0] == 0.).all(), "change on absent information")
                previous, weights = expected, after
                tick += 1
    check(tick == len(x)*x.shape[1] and tick == engine.tick, "timing coverage")
    print(dict(case=case, native=native, ticks=tick, cells=len(g.cells), ports=len(ports),
               peak_error=discrepancy, elapsed=perf_counter()-start), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true", help="also test intervention anatomies")
    for case in CASES if parser.parse_args().controls else ("intact",):
        verify(True, case)
        verify(False, case)
