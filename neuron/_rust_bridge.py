"""Bridge between Python PAULA objects and the Rust `_paula_rust` extension."""

from __future__ import annotations

import os
from typing import Any, Optional

import numpy as np

_RUST_MODULE: Any = None
_RUST_CHECKED = False


def is_rust_disabled() -> bool:
    val = os.environ.get("PAULA_DISABLE_RUST", "").strip().lower()
    return val in ("1", "true", "yes")


def get_rust_module() -> Any:
    """Return the compiled `neuron._paula_rust` module, or None if unavailable/disabled."""
    global _RUST_MODULE, _RUST_CHECKED
    if is_rust_disabled():
        return None
    if not _RUST_CHECKED:
        _RUST_CHECKED = True
        try:
            from . import _paula_rust  # type: ignore[attr-defined]

            _RUST_MODULE = _paula_rust
        except ImportError:
            _RUST_MODULE = None
    return _RUST_MODULE


def is_rust_available() -> bool:
    return get_rust_module() is not None


def can_accelerate_network(network_sim: Any) -> bool:
    """Return True iff every neuron and event in `network_sim` is eligible for Rust."""
    if get_rust_module() is None:
        return False

    from .neuron import Neuron

    topo = getattr(network_sim, "network", None)
    if topo is None:
        return False
    neurons = getattr(topo, "neurons", None)
    if not neurons:
        return False

    # Check if any non-tuple or retrograde events are currently in the Python wheels.
    for slot in getattr(network_sim, "retrograde_wheel", ()):
        if slot:
            return False
    for slot in getattr(network_sim, "presynaptic_wheel", ()):
        for sig in slot:
            ev = getattr(sig, "event", None)
            if not (isinstance(ev, tuple) and len(ev) == 3):
                return False

    base_tick = Neuron.tick
    base_hc = Neuron._hillock_current
    for n in neurons.values():
        if not isinstance(n, Neuron):
            return False
        if type(n).tick is not base_tick or type(n)._hillock_current is not base_hc:
            return False
        # Instance-level overrides (e.g. RecordingNeuron monkey-patching `neuron.tick = ...`)
        ndict = getattr(n, "__dict__", None)
        if ndict and ("tick" in ndict or "_hillock_current" in ndict):
            return False
        if getattr(n, "_debug_ticks", False):
            return False
        # Verify contiguous/valid synapse IDs matching input_buffer bounds
        buf = getattr(n, "input_buffer", None)
        if buf is None:
            return False
        num_inputs = int(n.params.num_inputs)
        if len(n.postsynaptic_points) != num_inputs:
            return False
        for sid in n.postsynaptic_points.keys():
            if not (0 <= int(sid) < num_inputs):
                return False

    return True


def build_rust_engine(network_sim: Any) -> Any:
    """Compile a `RustNetworkEngine` from a Python `NeuronNetwork` and bind `_rust_ref`s."""
    mod = get_rust_module()
    if mod is None:
        return None

    topo = network_sim.network
    neurons = topo.neurons
    neuron_ids = [int(nid) for nid in neurons.keys()]

    neuron_f64_params = []
    neuron_meta_params = []
    neuron_vec_params = []
    neuron_states = []
    neuron_synapses = []
    neuron_terminals = []
    neuron_input_buffers = []
    neuron_prop_queues = []
    synapse_sources = []

    for idx, nid in enumerate(neuron_ids):
        n = neurons[nid]
        p = n.params
        neuron_f64_params.append([
            float(p.delta_decay),
            float(p.beta_avg),
            float(p.eta_post),
            float(p.eta_retro),
            float(getattr(p, "lr_error", 0.05)),
            float(getattr(p, "rh_decay", 0.1)),
            float(getattr(p, "nm_plasticity_kappa", 0.0)),
            float(getattr(p, "weight_decay_tau", 0.0)),
            float(getattr(p, "weight_baseline", 1.0)),
            float(p.lambda_param),
            float(p.p),
            float(p.r_base),
            float(p.b_base),
            float(getattr(p, "w_min", -100.0)),
            float(getattr(p, "w_max", 100.0)),
            float(getattr(p, "nm_internal", 1.0)),
        ])
        ablation_str = ",".join(sorted(n._ablation)) if getattr(n, "_ablation", None) else ""
        neuron_meta_params.append((
            int(p.c),
            int(getattr(p, "nm_reward_index", 1)),
            int(getattr(p, "nm_stress_index", 0)),
            int(p.num_inputs),
            int(p.num_neuromodulators),
            str(getattr(p, "plasticity_mode", "legacy_multiplicative")),
            ablation_str,
        ))
        neuron_vec_params.append((
            [float(x) for x in p.gamma],
            [float(x) for x in p.w_r],
            [float(x) for x in p.w_b],
            [float(x) for x in p.w_tref],
        ))
        neuron_states.append((
            float(n.S),
            float(n.O),
            float(n.t_last_fire),
            float(n.F_avg),
            float(n.r),
            float(n.b),
            float(n.t_ref),
            float(n.upper_t_ref_bound),
            float(n.lower_t_ref_bound),
            [float(x) for x in n.M_vector],
        ))

        syns = []
        for sid, pp in n.postsynaptic_points.items():
            sid_i = int(sid)
            dist = float(n.distances.get(sid, 0.0))
            adapt_list = [float(x) for x in pp.u_i.adapt]
            syns.append((
                sid_i,
                dist,
                float(pp.potential),
                float(pp.u_i.info),
                float(pp.u_i.plast),
                adapt_list,
            ))
        neuron_synapses.append(syns)

        terms = []
        for tid, tp in n.presynaptic_points.items():
            tid_i = int(tid)
            dist = float(n.distances.get(tid, 0.0))
            mod_list = [float(x) for x in tp.u_o.mod]
            terms.append((
                tid_i,
                dist,
                float(tp.u_o.info),
                mod_list,
                float(tp.u_i_retro),
            ))
        neuron_terminals.append(terms)

        for sid, src_pair in n.synapse_sources.items():
            if src_pair:
                synapse_sources.append((nid, int(sid), int(src_pair[0]), int(src_pair[1])))

        buf = np.ascontiguousarray(n.input_buffer, dtype=np.float32)
        neuron_input_buffers.append(buf.ravel().tolist())

        pq = []
        for arr_tick, _tgt_node, v_local, src_sid in n.propagation_queue:
            pq.append((float(arr_tick), float(v_local), int(src_sid)))
        neuron_prop_queues.append(pq)

    conns = [(int(s), int(st), int(t), int(ts)) for s, st, t, ts in topo.connections]

    pre_events = []
    for slot in getattr(network_sim, "presynaptic_wheel", ()):
        for sig in slot:
            ev = sig.event
            if isinstance(ev, tuple) and len(ev) == 3:
                pre_events.append((int(ev[0]), int(ev[1]), float(ev[2]), int(sig.arrival_tick)))

    min_delay = 1
    max_delay = 1
    try:
        from . import network as net_mod

        min_delay = int(net_mod.MIN_CONNECTION_SIGNAL_TRAVEL_TICKS)
        max_delay = int(net_mod.MAX_CONNECTION_SIGNAL_TRAVEL_TICKS)
    except Exception:
        pass

    engine = mod.RustNetworkEngine.build_from_python(
        neuron_ids,
        neuron_f64_params,
        neuron_meta_params,
        neuron_vec_params,
        neuron_states,
        neuron_synapses,
        neuron_terminals,
        conns,
        synapse_sources,
        neuron_input_buffers,
        neuron_prop_queues,
        pre_events,
        int(network_sim.current_tick),
        min_delay,
        max_delay,
        int(getattr(network_sim, "wheel_size", 11)),
    )

    # Clear Python queues now owned by Rust
    for slot in getattr(network_sim, "presynaptic_wheel", ()):
        slot.clear()
    for nid in neuron_ids:
        neurons[nid].propagation_queue.clear()

    # Bind `_rust_ref` on Python objects so attribute reads/writes hit Rust directly
    dirty_tracker = getattr(network_sim, "_rust_dirty_objects", None)
    if dirty_tracker is None:
        dirty_tracker = []
        network_sim._rust_dirty_objects = dirty_tracker
    else:
        dirty_tracker.clear()

    for idx, nid in enumerate(neuron_ids):
        n = neurons[nid]
        n._bind_rust(engine, idx, dirty_tracker)

    return engine


def sync_and_detach_rust(network_sim: Any) -> None:
    """Materialize all Rust state back into Python objects and detach `_rust_engine`."""
    engine = getattr(network_sim, "_rust_engine", None)
    if engine is None:
        return
    topo = network_sim.network
    neurons = topo.neurons

    # Sync any pending dirty M_vector / u_o.mod caches first
    sync_dirty_caches_to_rust(network_sim)

    for idx, nid in enumerate(engine.idx_to_id):
        n = neurons.get(nid)
        if n is not None:
            n._unbind_rust(engine, idx)

    # Restore traveling wheel events if any
    from .network import TravelingSignal
    from .neuron import RetrogradeSignalEvent

    pre_evs, retro_evs = engine.get_traveling_events()
    ws = int(getattr(network_sim, "wheel_size", 11))
    for src_id, term_id, info, arr_tick in pre_evs:
        slot = arr_tick % ws
        network_sim.presynaptic_wheel[slot].append(
            TravelingSignal((src_id, term_id, info), arr_tick)
        )
    for tgt_id, term_id, err_info, em0, em1, arr_tick in retro_evs:
        slot = arr_tick % ws
        ev = RetrogradeSignalEvent(
            source_neuron_id=-1,
            source_synapse_id=-1,
            target_neuron_id=tgt_id,
            target_terminal_id=term_id,
            error_vector=np.array([err_info, 0.0, em0, em1], dtype=np.float64),
            timestamp=float(engine.current_tick),
        )
        network_sim.retrograde_wheel[slot].append(TravelingSignal(ev, arr_tick))

    network_sim.current_tick = int(engine.current_tick)
    network_sim._rust_engine = None
    network_sim._rust_topo_sig = None


def sync_dirty_caches_to_rust(network_sim: Any) -> None:
    """Push any Python-accessed numpy array caches (`M_vector`, `u_o.mod`, `u_i.adapt`) into Rust."""
    engine = getattr(network_sim, "_rust_engine", None)
    if engine is None:
        return
    tracked = getattr(network_sim, "_rust_dirty_objects", None)
    if not tracked:
        return
    for kind, obj in tracked:
        if kind == "neuron_m":
            cache = obj._m_vec_cache
            if cache is not None:
                engine.set_m_vec(obj._rust_ref[1], [float(x) for x in cache])
                obj._m_vec_cache = None
        elif kind == "uo_mod":
            cache = obj._mod_cache
            if cache is not None and obj._rust_ref is not None:
                eng, n_idx, tid = obj._rust_ref[0], obj._rust_ref[1], obj._rust_ref[2]
                eng.set_uo_mod(n_idx, tid, [float(x) for x in cache])
                obj._mod_cache = None
        elif kind == "ui_adapt":
            cache = obj._adapt_cache
            if cache is not None and obj._rust_ref is not None:
                eng, n_idx, sid = obj._rust_ref[0], obj._rust_ref[1], obj._rust_ref[2]
                eng.set_ui_adapt(n_idx, sid, [float(x) for x in cache])
                obj._adapt_cache = None
    tracked.clear()
