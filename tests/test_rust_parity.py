"""Exact numerical parity & lifecycle tests for the Rust PAULA core vs pure Python."""

import copy
import os
import pickle
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest

from neuron import _rust_bridge
from neuron.network import NeuronNetwork
from neuron.network_config import NetworkConfig
from neuron.neuron import Neuron, NeuronParameters
from neuron.nn_core import NNCore
from neuron.ablation_registry import get_neuron_class_for_ablation
from neuron.extensions.graded import GradedNeuron


def _clone_network_pure_python(net: NeuronNetwork) -> NeuronNetwork:
    """Deep-copy a pure-Python NeuronNetwork before Rust attaches."""
    return copy.deepcopy(net)


def _run_python_only(net: NeuronNetwork, n_ticks: int, drive_fn):
    """Run `net` with Rust temporarily disabled inside _rust_bridge."""
    orig = os.environ.get("PAULA_DISABLE_RUST")
    os.environ["PAULA_DISABLE_RUST"] = "1"
    try:
        summaries = []
        for t in range(n_ticks):
            drive_fn(net, t)
            summaries.append(net.run_tick())
        return summaries
    finally:
        if orig is None:
            os.environ.pop("PAULA_DISABLE_RUST", None)
        else:
            os.environ["PAULA_DISABLE_RUST"] = orig


def _assert_networks_match(py_net: NeuronNetwork, rs_net: NeuronNetwork, rtol: float = 1e-6, atol: float = 1e-6):
    assert py_net.current_tick == rs_net.current_tick
    for nid, py_n in py_net.network.neurons.items():
        rs_n = rs_net.network.neurons[nid]
        assert np.isclose(py_n.S, rs_n.S, rtol=rtol, atol=atol), f"N{nid} S mismatch: {py_n.S} vs {rs_n.S}"
        assert np.isclose(py_n.O, rs_n.O, rtol=rtol, atol=atol), f"N{nid} O mismatch: {py_n.O} vs {rs_n.O}"
        assert np.isclose(py_n.F_avg, rs_n.F_avg, rtol=rtol, atol=atol)
        assert np.isclose(py_n.r, rs_n.r, rtol=rtol, atol=atol)
        assert np.isclose(py_n.b, rs_n.b, rtol=rtol, atol=atol)
        assert np.isclose(py_n.t_ref, rs_n.t_ref, rtol=rtol, atol=atol)
        assert py_n.t_last_fire == rs_n.t_last_fire
        np.testing.assert_allclose(py_n.M_vector, rs_n.M_vector, rtol=rtol, atol=atol)
        for sid, py_pp in py_n.postsynaptic_points.items():
            rs_pp = rs_n.postsynaptic_points[sid]
            assert np.isclose(py_pp.u_i.info, rs_pp.u_i.info, rtol=rtol, atol=atol), (
                f"N{nid} S{sid} u_i.info mismatch: {py_pp.u_i.info} vs {rs_pp.u_i.info}"
            )
            assert np.isclose(py_pp.u_i.plast, rs_pp.u_i.plast, rtol=rtol, atol=atol)
            assert np.isclose(py_pp.potential, rs_pp.potential, rtol=rtol, atol=atol)
        for tid, py_tp in py_n.presynaptic_points.items():
            rs_tp = rs_n.presynaptic_points[tid]
            assert np.isclose(py_tp.u_o.info, rs_tp.u_o.info, rtol=rtol, atol=atol)
            np.testing.assert_allclose(py_tp.u_o.mod, rs_tp.u_o.mod, rtol=rtol, atol=atol)


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_random_network_parity():
    random.seed(123)
    np.random.seed(123)
    rs_net = NeuronNetwork(num_neurons=15, synapses_per_neuron=6, record_history=True)
    py_net = _clone_network_pure_python(rs_net)

    free = list(rs_net.network.free_synapses)

    def drive(net, t):
        for i, (nid, sid) in enumerate(free):
            val = 0.8 + 0.3 * np.sin(0.2 * t + i)
            mod = np.array([0.2, 0.1]) if (t % 5 == 0 and i % 2 == 0) else None
            net.set_external_input(nid, sid, float(val), mod=mod)

    py_sums = _run_python_only(py_net, 80, drive)
    rs_sums = []
    for t in range(80):
        drive(rs_net, t)
        rs_sums.append(rs_net.run_tick())

    assert rs_net._rust_engine is not None
    for ps, rs in zip(py_sums, rs_sums):
        assert ps["tick"] == rs["tick"]
        assert ps["fired_neurons"] == rs["fired_neurons"]
        assert ps["total_events"] == rs["total_events"]
    _assert_networks_match(py_net, rs_net, atol=1e-6)
    assert list(py_net.history["network_activity"]) == list(rs_net.history["network_activity"])


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
@pytest.mark.parametrize(
    "mode,kappa,wd_tau,w_min",
    [
        ("legacy_multiplicative", 0.0, 0.0, -100.0),
        ("error_correcting", 0.0, 50.0, 0.0),
        ("error_correcting", 2.0, 0.0, -100.0),
        ("reward_hebb", 1.5, 100.0, 0.0),
    ],
)
def test_plasticity_modes_parity(mode, kappa, wd_tau, w_min):
    rs_net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    for nid in (0, 1):
        p = NeuronParameters(
            num_inputs=2,
            plasticity_mode=mode,
            nm_plasticity_kappa=kappa,
            weight_decay_tau=wd_tau,
            w_min=w_min,
            lambda_param=5.0,
            c=4,
            r_base=0.6,
            b_base=0.8,
        )
        n = Neuron(nid, p, log_level="CRITICAL")
        n.add_synapse(0, 1)
        n.add_synapse(1, 2)
        n.postsynaptic_points[0].u_i.info = 1.2
        n.postsynaptic_points[0].u_i.plast = 0.5
        n.postsynaptic_points[1].u_i.info = 0.9
        n.postsynaptic_points[1].u_i.plast = 0.5
        n.add_axon_terminal(0, 1)
        n.presynaptic_points[0].u_o.info = 1.1
        n.presynaptic_points[0].u_o.mod[:] = [0.1, -0.2]
        rs_net.network.neurons[nid] = n
    rs_net.network.connections.append((0, 0, 1, 1))
    rs_net.network.optimize_runtime_connections()
    py_net = _clone_network_pure_python(rs_net)

    def drive(net, t):
        net.set_external_input(0, 0, 1.4, mod=np.array([0.05, 0.4]))
        net.set_external_input(1, 0, 0.7 if t % 3 == 0 else 0.0)

    _run_python_only(py_net, 60, drive)
    for t in range(60):
        drive(rs_net, t)
        rs_net.run_tick()

    _assert_networks_match(py_net, rs_net, atol=1e-6)


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
@pytest.mark.parametrize(
    "ablation",
    [
        "tref_frozen",
        "retrograde_disabled",
        "weight_update_disabled",
        "thresholds_frozen",
        "directional_error_disabled",
    ],
)
def test_ablation_variants_parity(ablation):
    cls = get_neuron_class_for_ablation(ablation)
    rs_net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    for nid in (0, 1):
        n = cls(nid, NeuronParameters(num_inputs=2, lambda_param=6.0, c=5), log_level="CRITICAL")
        n.add_synapse(0, 1)
        n.add_synapse(1, 1)
        n.postsynaptic_points[0].u_i.info = 1.5
        n.postsynaptic_points[0].u_i.plast = 1.0
        n.postsynaptic_points[1].u_i.info = 1.5
        n.postsynaptic_points[1].u_i.plast = 1.0
        n.add_axon_terminal(0, 1)
        n.presynaptic_points[0].u_o.info = 1.2
        rs_net.network.neurons[nid] = n
    rs_net.network.connections.append((0, 0, 1, 1))
    rs_net.network.optimize_runtime_connections()
    py_net = _clone_network_pure_python(rs_net)

    def drive(net, t):
        net.set_external_input(0, 0, 1.3, mod=np.array([0.3, 0.2]))

    _run_python_only(py_net, 50, drive)
    for t in range(50):
        drive(rs_net, t)
        rs_net.run_tick()

    _assert_networks_match(py_net, rs_net, atol=1e-6)


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_real_json_network_and_direct_loader_parity():
    net_path = Path(__file__).resolve().parents[1] / "networks" / "mnist_6L_144N_full_conn.json"
    if not net_path.exists():
        pytest.skip("mnist_6L_144N_full_conn.json not found")

    rs_net = NetworkConfig.load_network_config(net_path)
    py_net = _clone_network_pure_python(rs_net)
    direct_eng = NetworkConfig.load_rust_engine(net_path)
    assert direct_eng is not None

    drive_keys = list(rs_net.network.external_inputs.keys())

    def drive(net, t):
        for i, (nid, sid) in enumerate(drive_keys):
            net.set_external_input(nid, sid, 0.7 if (i + t) % 2 == 0 else 0.3)

    py_sums = _run_python_only(py_net, 40, drive)
    rs_sums = []
    for t in range(40):
        drive(rs_net, t)
        rs_sums.append(rs_net.run_tick())
        for i, (nid, sid) in enumerate(drive_keys):
            direct_eng.set_external_input(
                int(nid), int(sid), 0.7 if (i + t) % 2 == 0 else 0.3
            )
        direct_eng.step_tick()

    for ps, rs in zip(py_sums, rs_sums):
        assert ps["fired_neurons"] == rs["fired_neurons"]
        assert ps["total_events"] == rs["total_events"]
    _assert_networks_match(py_net, rs_net, atol=1e-6)

    # Compare direct JSON Rust loader vs Python state
    for idx, nid in enumerate(direct_eng.idx_to_id):
        assert abs(direct_eng.get_s(idx) - py_net.network.neurons[nid].S) <= 1e-6
        assert abs(direct_eng.get_f_avg(idx) - py_net.network.neurons[nid].F_avg) <= 1e-6


class _DuckTopo:
    def __init__(self, neurons, connections):
        self.neurons = neurons
        self.connections = connections
        self.num_neurons = len(neurons)
        self.connection_cache = {}
        self.fast_connection_cache = {}
        self.free_synapses = []
        self.external_inputs = {}
        for s, st, t, ts in connections:
            self.connection_cache.setdefault((s, st), []).append((t, ts))
            self.fast_connection_cache.setdefault((s, st), []).append(
                (neurons[t].input_buffer, ts)
            )

    def set_external_input(self, key, info, mod=None):
        if key not in self.external_inputs:
            self.external_inputs[key] = {"info": 0.0, "mod": np.zeros(2), "plast": 0.0}
        self.external_inputs[key]["info"] = info
        if mod is not None:
            self.external_inputs[key]["mod"] = mod


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_duck_typed_topology_inter_tick_mutation_and_pickle():
    """Verify `_EmptyTopology`-style callers (`S +=`, `M_vector[i] =`, `pickle`) match Python."""
    def make_duck():
        neurons = {}
        for nid in (0, 1, 2):
            n = Neuron(nid, NeuronParameters(num_inputs=2, lambda_param=8.0, c=4), log_level="CRITICAL")
            n.add_synapse(0, 1)
            n.add_synapse(1, 2)
            n.postsynaptic_points[0].u_i.info = 1.2
            n.postsynaptic_points[0].u_i.plast = 1.0
            n.postsynaptic_points[1].u_i.info = 1.2
            n.postsynaptic_points[1].u_i.plast = 1.0
            n.add_axon_terminal(0, 1)
            n.presynaptic_points[0].u_o.info = 1.5
            neurons[nid] = n
        conns = [(0, 0, 1, 0), (1, 0, 2, 0)]
        neurons[1].register_source(0, 0, 0)
        neurons[2].register_source(0, 1, 0)
        net = NeuronNetwork.__new__(NeuronNetwork)
        net.network = _DuckTopo(neurons, conns)
        net.current_tick = 0
        net.max_history = 100
        net.max_delay = 10
        net.wheel_size = 11
        net.presynaptic_wheel = [[] for _ in range(11)]
        net.retrograde_wheel = [[] for _ in range(11)]
        net.history = {"ticks": [], "neuron_states": {}, "network_activity": []}
        net.record_history = False
        return net

    rs_net = make_duck()
    py_net = _clone_network_pure_python(rs_net)

    for t in range(30):
        # Inter-tick mutations like active-inference C. elegans & zebrafish
        for net in (rs_net, py_net):
            net.network.neurons[0].S += 0.15
            net.network.neurons[1].M_vector[0] = 0.0
            net.network.neurons[0].presynaptic_points[0].u_o.mod[:] = [0.1, -0.05]
            net.network.set_external_input((0, 0), 0.9, mod=np.array([0.2, 0.3]))
        _run_python_only(py_net, 1, lambda *_: None)
        rs_net.run_tick()

    _assert_networks_match(py_net, rs_net, atol=1e-6)

    # Pickle round-trip while Rust is attached
    for n in rs_net.network.neurons.values():
        n.logger = None
    blob = pickle.dumps(rs_net, protocol=pickle.HIGHEST_PROTOCOL)
    restored = pickle.loads(blob)
    restored.run_tick()
    assert restored._rust_engine is not None


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_graded_extension_falls_back_to_python_cleanly():
    net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    g = GradedNeuron(
        0,
        NeuronParameters(num_inputs=1, lambda_param=4.0),
        log_level="CRITICAL",
        metadata={"graded_gain": 0.5, "graded_S0": 0.0, "graded_max": 2.0},
    )
    g.add_synapse(0, 1)
    g.postsynaptic_points[0].u_i.info = 1.0
    g.postsynaptic_points[0].u_i.plast = 0.0
    g.add_axon_terminal(0, 1)
    net.network.neurons[0] = g
    net.set_external_input(0, 0, 2.0)
    res = net.run_tick()
    assert getattr(net, "_rust_engine", None) is None
    assert res["total_events"] >= 0


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_nncore_mutations_and_reset_preserve_consistency():
    net = NeuronNetwork(num_neurons=4, synapses_per_neuron=3)
    core = NNCore()
    core.neural_net = net
    core.do_n_ticks(5)
    assert net._rust_engine is not None

    state = core.get_network_state()
    assert state["core_state"]["current_tick"] == 5
    nid0 = next(iter(net.network.neurons.keys()))
    detail = core.get_neuron(nid0)
    assert detail is not None and "pq_len" in detail

    # Topology edit detaches cleanly
    assert core.delete_neuron(nid0)
    assert net._rust_engine is None
    core.do_n_ticks(3)
    assert net._rust_engine is not None

    # Reset keeps input_buffer identity
    nid1 = next(iter(net.network.neurons.keys()))
    buf = net.network.neurons[nid1].input_buffer
    net.reset_simulation()
    assert net.network.neurons[nid1].input_buffer is buf
    assert net.current_tick == 0


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
@pytest.mark.parametrize("num_inputs", [0, 1])
def test_low_indegree_t_ref_bound_parity(num_inputs: int):
    """When num_inputs <= 1 and c > 1, lower_t_ref_bound > upper_t_ref_bound; match np.clip."""
    net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    n0 = Neuron(
        0,
        NeuronParameters(num_inputs=num_inputs, lambda_param=4.0, c=4, plasticity_mode="none"),
        log_level="CRITICAL",
    )
    if num_inputs == 1:
        n0.add_synapse(0, 1)
        n0.postsynaptic_points[0].u_i.info = 1.0
        n0.postsynaptic_points[0].u_i.plast = 0.0
        net.network.free_synapses = [(0, 0)]
    n0.add_axon_terminal(0, 1)
    net.network.neurons[0] = n0
    net.network._ext_vec = None

    py_net = _clone_network_pure_python(net)

    def drive(target, _t):
        if num_inputs == 1:
            target.set_external_input(0, 0, 1.5)

    _run_python_only(py_net, 10, drive)
    for t in range(10):
        drive(net, t)
        net.run_tick()

    assert net._rust_engine is not None
    _assert_networks_match(py_net, net, atol=1e-6)


@pytest.mark.skipif(not _rust_bridge.is_rust_available(), reason="Rust extension not built")
def test_fractional_distance_and_conv_json_parity():
    """Fractional distance_to_hillock uses ceil(dist) delay & delta_decay**dist; conv JSON loads."""
    net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    n0 = Neuron(
        0,
        NeuronParameters(num_inputs=1, lambda_param=4.0, delta_decay=0.9, plasticity_mode="none"),
        log_level="CRITICAL",
    )
    n0.add_synapse(0, 6.123724356957945)
    n0.postsynaptic_points[0].u_i.info = 1.0
    n0.postsynaptic_points[0].u_i.plast = 0.0
    n0.add_axon_terminal(0, 1.5)
    net.network.neurons[0] = n0
    net.network.free_synapses = [(0, 0)]

    py_net = _clone_network_pure_python(net)
    drive = lambda tnet, tick: tnet.set_external_input(0, 0, 2.0 if tick == 0 else 0.0)
    _run_python_only(py_net, 12, drive)
    for t in range(12):
        drive(net, t)
        net.run_tick()
    assert net._rust_engine is not None
    _assert_networks_match(py_net, net, atol=1e-6)

    json_path = Path("networks/conv_cifar10rgb_4l_4k2s3k1s2k1s2k1s.json")
    if json_path.exists():
        eng = NetworkConfig.load_rust_engine(json_path)
        py_cfg_net = NetworkConfig.load_network_config(json_path)
        rs_cfg_net = NetworkConfig.load_network_config(json_path)
        free = list(py_cfg_net.network.free_synapses)[:50]
        drive_cfg = lambda tnet, tick: [
            tnet.set_external_input(nid, sid, 0.8 if (tick + i) % 3 == 0 else 0.1)
            for i, (nid, sid) in enumerate(free)
        ]
        _run_python_only(py_cfg_net, 20, drive_cfg)
        for t in range(20):
            drive_cfg(rs_cfg_net, t)
            rs_cfg_net.run_tick()
        _assert_networks_match(py_cfg_net, rs_cfg_net, atol=1e-5)
        assert eng.n_neurons == len(rs_cfg_net.network.neurons)


