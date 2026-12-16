"""Compare a complete predictive circuit to the rational Lean oracle on four ports."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from neuron.streams.graph import Cell, Graph
from neuron.streams.prediction import doublets

FIELDS = "S O t_last_fire F_avg r b t_ref M0 M1 w0 w1".split()


def fixture():
    g = Graph()
    cue, y = g.sensors("receptors", 2)
    doublets(g, "prediction", [[cue]], [y], bins=1, lag=7, rho=16/31)
    t = np.arange(154)
    x = np.column_stack(((t % 9 == 0) & (t < 153), (t % 9 == 7) & ((t < 90) | (t >= 135))))
    return g, x.astype(np.float32)


def evidence_fixture(late):
    g = Graph()
    cue, on, off = g.sensors("receptors", 3)
    relay = g.population("relay", 1, Cell(.5))[0]
    plastic = g.population("comparator", 1, Cell(.5, eta=2**-20))[0]
    out = g.population("output", 1, Cell(.5))[0]
    for d in (0, 6, 4 if late else 1):
        g.connect(cue, relay, 1., delay=d)
    g.connect(relay, plastic, .5+5*2**-24, mod=(1., 0.))
    g.connect(on, plastic, 1., mod=(0., 13/16))
    g.connect(off, plastic, 0., mod=(0., 3/16), fixed=-1.)
    g.connect(plastic, out, 1.)
    g.connect(cue, out, -2., delay=8)
    g.connect(cue, out, -2., delay=6 if late else 3)
    t = np.arange(190)
    signal = (t >= 45) & (t < 81)
    x = np.column_stack(((t % 9 == 0) & (t < 189), (t % 9 == 7) & signal, (t % 9 == 7) & ~signal))
    return g, x.astype(np.float32)


def reference(g, x, native):
    ref = g.reference(native=native)
    neurons = ref.network.network.neurons
    engine = ref.network._rust_engine
    rows = []
    width = max(map(len, g.inputs))
    for frame in x:
        ref.step(frame)
        if native:
            row = [[engine.get_s(i), engine.get_o(i), engine.get_t_last_fire(i), engine.get_f_avg(i),
                    engine.get_r(i), engine.get_b(i), engine.get_t_ref(i), *engine.get_m_vec(i),
                    *[engine.get_ui_info(i, port) if port < max(2, len(g.inputs[i])) else 0
                      for port in range(width)]] for i in range(len(g.cells))]
        else:
            row = [[n.S, n.O, n.t_last_fire, n.F_avg, n.r, n.b, n.t_ref, *n.M_vector,
                    *[n.postsynaptic_points[port].u_i.info if port < n.params.num_inputs else 0
                      for port in range(width)]]
                   for n in neurons.values()]
        rows.append(row)
    return np.asarray(rows)


def sparse(g, x):
    n = len(g.cells)
    ports = [(i, 0) for i in range(n)]
    ports.extend((i, s) for i in range(n) for s in range(1, len(g.inputs[i])))
    result = g.compile().run(x, trace=ports)
    t = result.trace
    w = np.zeros((len(x), n, max(map(len, g.inputs))))
    for col, (cell, port) in enumerate(ports):
        w[:, cell, port] = t[:, col, 8]
    np.testing.assert_array_equal(result.spikes(), t[:, :n, 1])
    return np.concatenate((t[:, :n, [0, 1, 2, 3, 4, 4, 5, 6, 7]], w), axis=2)


def tensor(g, x):
    import torch
    from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig

    delay = max(8, max(e.delay for inputs in g.inputs for e in inputs))

    def params(c):
        return PAULASpikingConfig(
            delta_decay=1., beta_avg=0.875, eta_post=c.eta, weight_decay_tau=0., rh_decay=c.rho,
            nm_plasticity_kappa=1., c=1, lambda_param=1., p=1., r_base=c.threshold, b_base=c.threshold,
            gamma=(0., 0.), w_r=(0., -c.teaching_drop), w_b=(0., -c.teaching_drop),
            w_tref=(0., 0.), w_min=0. if c.eta else -100., w_max=1. if c.eta else 100.,
            plasticity_mode="reward_hebb", metaplastic_consolidation=False, max_delay=delay,
        )

    net = PAULAConnectome([(str(i), 1, params(c)) for i, c in enumerate(g.cells)],
                          max_syns=max(map(len, g.inputs)), wheel_size=max(16, delay+1), device=torch.device("cpu"))
    for i, ports in enumerate(g.inputs):
        net.set_tref_bounds(2., float(max(2, len(ports))), region=str(i))
    net.reset_vanilla_state()
    net.t_last_fire.fill_(-1_000_000.)
    for i in g.receptors:
        for s in (0, 1):
            net.add_synapse(i, s, distance_to_hillock=0, u_info=float(s == 0), u_adapt=(1., 1.))
    terminals = {}
    for i, contacts in enumerate(g.inputs):
        for s, e in enumerate(contacts):
            net.add_synapse(i, s, distance_to_hillock=e.delay, u_info=e.weight,
                            u_plast=e.fixed, u_adapt=(1., 1.))
            terms = terminals.setdefault(e.src, {})
            channel = (e.release, e.mod)
            if channel not in terms:
                terms[channel] = len(terms)
                net.add_terminal(e.src, terms[channel], u_o_info=e.release, u_o_mod=e.mod,
                                 distance_from_hillock=1)
            net.add_edge(e.src, terms[channel], i, s, delay=1)
    rows = []
    for t, frame in enumerate(x):
        net.step_tick_vanilla(current_tick=t, ext_spikes=[(i, 0, float(v)) for i, v in enumerate(frame)],
                              dt=1.0, enable_retrograde=False)
        rows.append(torch.column_stack((net.S, net.O, net.t_last_fire, net.F_avg, net.r, net.b,
                                        net.t_ref, net.M_vector, net.u_i_info)).cpu().numpy().copy())
    return np.stack(rows)


def check(scenario, data, g, x):
    if any(d["tick"] != tick for tick, row in enumerate(data) for d in row):
        raise ValueError("invalid oracle tick sequence")
    fields = FIELDS if max(map(len, g.inputs)) == 2 else [*FIELDS, "w2"]
    target = np.array([[[d[k] for k in fields] for d in row] for row in data])
    assert target.shape == (len(x), len(g.cells), len(fields))
    assert target[:, -1, 1].sum() > 0 and not target[np.arange(len(x)) % 9 != 3, -1, 1].any()
    if scenario.startswith("evidence"):
        sign = 1 if scenario == "evidence_late" else -1
        assert abs(target[8, 4, 9] - (.5+(5+sign*3)*2**-24)) < 1e-12
        assert target[8, 4, 11] > 0 if sign == 1 else target[8, 4, 11] == 0
    for name, run, tol in [("Python", lambda: reference(g, x, False), 1e-11),
                           ("NetworkCore", lambda: reference(g, x, True), 1e-11),
                           ("StreamKernel", lambda: sparse(g, x), 1e-11),
                           ("PAULAConnectome", lambda: tensor(g, x), 2e-6)]:
        actual = run()
        if actual.shape != target.shape or not np.isfinite(actual).all() or not np.isfinite(target).all():
            raise ValueError((name, actual.shape, target.shape))
        np.testing.assert_array_equal(actual[:, :, 1:3], target[:, :, 1:3])
        if scenario.startswith("evidence"):
            np.testing.assert_allclose(actual[:, :, 9:], target[:, :, 9:], atol=1e-12, rtol=0)
        np.testing.assert_allclose(actual, target, atol=tol, rtol=0)
        print(f"PASS {scenario} {name}, {len(x)} ticks, max absolute error {np.max(np.abs(actual-target)):.3g}")


def main():
    oracle = HERE / ".lake/build/bin/paula-oracle"
    data = json.loads(subprocess.check_output([oracle]))
    check("predictive_doublet", data["predictive_doublet"], *fixture())
    for scenario, late in (("evidence_safe", False), ("evidence_late", True)):
        check(scenario, data[scenario], *evidence_fixture(late))


if __name__ == "__main__":
    main()
