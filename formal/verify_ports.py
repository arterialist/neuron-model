#!/usr/bin/env python3
"""
Differential Port Conformance Harness against the Compiled Lean 4 Oracle (`paula-oracle`).

Runs identical multi-tick trajectories on:
  1. Lean 4 exact rational oracle (`./.lake/build/bin/paula-oracle`)
  2. Pure Python reference (`neuron/neuron.py :: Neuron.tick`)
  3. Compiled Rust SoA port (`neuron/_paula_rust` via `NetworkSimulation`)
  4. PyTorch vectorized port (`frontier_lab/paula_spiking_network.py :: PAULASpikingLayer.step_tick_vanilla`)

Any future Rust, PyTorch, C++, JAX, or FPGA port can plug into `PORTS` below and be
checked tick-by-tick against the Lean 4 reference specification.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "2")

FORMAL_DIR = Path(__file__).resolve().parent
NEURON_MODEL_DIR = FORMAL_DIR.parent
sys.path.insert(0, str(NEURON_MODEL_DIR))

import numpy as np
import torch

torch.set_num_threads(2)

from neuron.network import NeuronNetwork
from neuron.neuron import Neuron, NeuronParameters
from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig, PAULASpikingLayer

SCENARIOS = [
    {
        "name": "reward_hebb_multitick",
        "mode": "reward_hebb",
        "kappa": 0.5,
        "tau": 0.0,
        "w": [1.5, 1.0],
        "u_plast": [0.0, 0.0],
        "delays": [1, 3],
        "ticks": 30,
        "mod_on": True,
    },
    {
        "name": "error_correcting_multitick",
        "mode": "error_correcting",
        "kappa": 0.5,
        "tau": 0.0,
        "w": [1.5, 1.0],
        "u_plast": [0.0, 0.0],
        "delays": [1, 3],
        "ticks": 25,
        "mod_on": True,
    },
    {
        "name": "legacy_multiplicative_ltd_ltp",
        "mode": "legacy_multiplicative",
        "kappa": 0.0,
        "tau": 0.0,
        "w": [10.0, 2.0],
        "u_plast": [0.0, 0.0],
        "delays": [1, 2],
        "ticks": 8,
        "mod_on": False,
    },
    {
        "name": "passive_decay_and_uplast",
        "mode": "reward_hebb",
        "kappa": 0.0,
        "tau": 20.0,
        "w": [1.5, 1.0],
        "u_plast": [1.0, 1.0],
        "delays": [1, 2],
        "ticks": 20,
        "mod_on": False,
    },
]

FIELDS = ["S", "O", "t_last_fire", "F_avg", "M0", "M1", "r", "b", "t_ref", "w0", "w1"]


def make_inputs(n: int, mod_on: bool) -> List[Dict[str, Any]]:
    rows = []
    for t in range(n):
        i0 = 2.0 if (t % 3 == 0) else (1.0 if (t % 3 == 1) else 0.0)
        i1 = 1.5 if (t % 4 == 0) else 0.0
        m0 = 0.5 if (mod_on and t % 5 == 0) else 0.0
        m1 = 0.8 if (mod_on and t % 7 == 0) else 0.0
        rows.append({"i0": i0, "i1": i1, "m0": m0, "m1": m1})
    return rows


def build_python_neuron(sc: Dict[str, Any]) -> Neuron:
    params = NeuronParameters(
        delta_decay=0.95,
        beta_avg=0.99,
        eta_post=0.01,
        eta_retro=0.01,
        lr_error=0.05,
        rh_decay=0.1,
        nm_plasticity_kappa=sc["kappa"],
        weight_decay_tau=sc["tau"],
        weight_baseline=0.5,
        c=5,
        lambda_param=5.0,
        p=1.0,
        r_base=1.0,
        b_base=1.2,
        gamma=np.array([0.9, 0.95], dtype=np.float64),
        w_r=np.array([-0.1, 0.05], dtype=np.float64),
        w_b=np.array([-0.1, 0.05], dtype=np.float64),
        w_tref=np.array([-5.0, 5.0], dtype=np.float64),
        num_inputs=2,
        num_neuromodulators=2,
        plasticity_mode=sc["mode"],
        w_min=-100.0,
        w_max=100.0,
    )
    n = Neuron(neuron_id=0, params=params, log_level="CRITICAL")
    n.lower_t_ref_bound = 5.0
    n.upper_t_ref_bound = 15.0
    n.t_ref = 15.0
    n.t_last_fire = -1_000_000.0
    for sid in range(2):
        n.add_synapse(sid, distance_to_hillock=sc["delays"][sid])
        syn = n.postsynaptic_points[sid]
        syn.u_i.info = sc["w"][sid]
        syn.u_i.plast = sc["u_plast"][sid]
        syn.u_i.adapt = np.array([0.2, 0.3] if sid == 0 else [0.4, 0.1], dtype=np.float64)
    return n


def run_python_port(sc: Dict[str, Any]) -> List[Dict[str, float]]:
    n = build_python_neuron(sc)
    inps = make_inputs(sc["ticks"], sc["mod_on"])
    trace = []
    for t, inp in enumerate(inps):
        n.input_buffer.fill(0.0)
        n.input_buffer[0, 0] = inp["i0"]
        n.input_buffer[1, 0] = inp["i1"]
        n.input_buffer[0, 2] = inp["m0"]
        n.input_buffer[0, 3] = inp["m1"]
        n.tick(current_tick=t, external_inputs={}, dt=1.0)
        trace.append({
            "tick": t,
            "S": float(n.S),
            "O": float(n.O),
            "t_last_fire": float(n.t_last_fire),
            "F_avg": float(n.F_avg),
            "M0": float(n.M_vector[0]),
            "M1": float(n.M_vector[1]),
            "r": float(n.r),
            "b": float(n.b),
            "t_ref": float(n.t_ref),
            "w0": float(n.postsynaptic_points[0].u_i.info),
            "w1": float(n.postsynaptic_points[1].u_i.info),
        })
    return trace


def run_rust_port(sc: Dict[str, Any]) -> List[Dict[str, float]]:
    os.environ.pop("PAULA_DISABLE_RUST", None)
    n = build_python_neuron(sc)
    sim = NeuronNetwork(num_neurons=1, synapses_per_neuron=2, record_history=False)
    sim.network.neurons = {0: n}
    sim.network.connections = []
    sim.network.outgoing_map = {}
    sim.network.incoming_map = {}
    sim.network.connection_mapping = {}
    sim.network._topo_version = getattr(sim.network, "_topo_version", 0) + 1
    sim._ensure_rust_engine()
    if getattr(sim, "_rust_engine", None) is None:
        raise RuntimeError("Rust engine `_paula_rust` did not activate on single-neuron NeuronNetwork")
    inps = make_inputs(sc["ticks"], sc["mod_on"])
    trace = []
    for t, inp in enumerate(inps):
        mod_vals = np.array([inp["m0"], inp["m1"]], dtype=np.float64) if (inp["m0"] != 0.0 or inp["m1"] != 0.0) else None
        sim.set_external_input(0, 0, inp["i0"], mod_vals)
        sim.set_external_input(0, 1, inp["i1"], None)
        sim.run_tick()
        trace.append({
            "tick": t,
            "S": float(n.S),
            "O": float(n.O),
            "t_last_fire": float(n.t_last_fire),
            "F_avg": float(n.F_avg),
            "M0": float(n.M_vector[0]),
            "M1": float(n.M_vector[1]),
            "r": float(n.r),
            "b": float(n.b),
            "t_ref": float(n.t_ref),
            "w0": float(n.postsynaptic_points[0].u_i.info),
            "w1": float(n.postsynaptic_points[1].u_i.info),
        })
    return trace


def run_pytorch_port(sc: Dict[str, Any]) -> List[Dict[str, float]]:
    cfg = PAULASpikingConfig(
        delta_decay=0.95,
        beta_avg=0.99,
        eta_post=0.01,
        lr_error=0.05,
        weight_decay_tau=sc["tau"],
        weight_baseline=0.5,
        rh_decay=0.1,
        nm_plasticity_kappa=sc["kappa"],
        c=5,
        lambda_param=5.0,
        p=1.0,
        r_base=1.0,
        b_base=1.2,
        gamma=(0.9, 0.95),
        w_r=(-0.1, 0.05),
        w_b=(-0.1, 0.05),
        w_tref=(-5.0, 5.0),
        w_min=-100.0,
        w_max=100.0,
        plasticity_mode=sc["mode"],
        metaplastic_consolidation=False,
        max_delay=4,
    )
    lyr = PAULASpikingLayer(in_dim=2, out_dim=1, cfg=cfg, device=torch.device("cpu"))
    lyr.lower_t_ref_bound = 5.0
    lyr.upper_t_ref_bound = 15.0
    lyr._reset_persistent_tick_state()
    lyr.t_ref.fill_(15.0)
    lyr.t_last_fire.fill_(-1_000_000.0)
    lyr.u_i_info[:, 0] = torch.tensor(sc["w"], dtype=torch.float32)
    lyr.u_i_plast[:, 0] = torch.tensor(sc["u_plast"], dtype=torch.float32)
    lyr.u_i_adapt[0, 0, :] = torch.tensor([0.2, 0.3], dtype=torch.float32)
    lyr.u_i_adapt[1, 0, :] = torch.tensor([0.4, 0.1], dtype=torch.float32)
    lyr.delays[:, 0] = torch.tensor(sc["delays"], dtype=torch.float32)
    lyr.learn_weights = True
    lyr.learn_delays = False

    inps = make_inputs(sc["ticks"], sc["mod_on"])
    trace = []
    for t, inp in enumerate(inps):
        info_in = torch.tensor([inp["i0"], inp["i1"]], dtype=torch.float32)
        mod_in = torch.tensor([[inp["m0"], inp["m1"]], [0.0, 0.0]], dtype=torch.float32)
        lyr.step_tick_vanilla(info_in=info_in, current_tick=t, mod_in=mod_in)
        trace.append({
            "tick": t,
            "S": float(lyr.S[0].item()),
            "O": float(lyr.O[0].item()),
            "t_last_fire": float(lyr.t_last_fire[0].item()),
            "F_avg": float(lyr.F_avg[0].item()),
            "M0": float(lyr.M_vector[0, 0].item()),
            "M1": float(lyr.M_vector[0, 1].item()),
            "r": float(lyr.r[0].item()),
            "b": float(lyr.b[0].item()),
            "t_ref": float(lyr.t_ref[0].item()),
            "w0": float(lyr.u_i_info[0, 0].item()),
            "w1": float(lyr.u_i_info[1, 0].item()),
        })
    return trace


def build_connectome_3n_sim(use_rust: bool) -> tuple[NeuronNetwork, List[Neuron]]:
    if use_rust:
        os.environ.pop("PAULA_DISABLE_RUST", None)
    else:
        os.environ["PAULA_DISABLE_RUST"] = "1"
    # Reset cached rust bridge check when toggling env var
    import neuron._rust_bridge as rb
    rb._RUST_CHECKED = False
    rb._RUST_MODULE = None

    w_init = [[1.5, 0.8], [1.4, 1.0], [1.6, 1.0]]
    uo_info = [4.0, 4.0, 3.5]
    uo_mod = [[0.2, 0.3], [0.1, 0.4], [0.0, 0.2]]
    neurons: List[Neuron] = []
    for nid in range(3):
        sc = {
            "mode": "reward_hebb",
            "kappa": 0.5,
            "tau": 0.0,
            "w": w_init[nid],
            "u_plast": [0.0, 0.0],
            "delays": [1, 2],
        }
        n = build_python_neuron(sc)
        n.id = nid
        n._ablation.add("retrograde_disabled")
        n.add_axon_terminal(0, distance_from_hillock=1)
        n.presynaptic_points[0].u_o.info = uo_info[nid]
        n.presynaptic_points[0].u_o.mod = np.array(uo_mod[nid], dtype=np.float64)
        neurons.append(n)

    sim = NeuronNetwork(num_neurons=3, synapses_per_neuron=2, record_history=False)
    sim.network.neurons = {nid: neurons[nid] for nid in range(3)}
    # Closed-loop recurrent connectome: 0 -> 1(syn 0), 1 -> 2(syn 0), 2 -> 0(syn 1)
    sim.network.connections = [
        (0, 0, 1, 0),
        (1, 0, 2, 0),
        (2, 0, 0, 1),
    ]
    sim.network.optimize_runtime_connections()
    sim.network._topo_version = getattr(sim.network, "_topo_version", 0) + 1
    if use_rust:
        sim._ensure_rust_engine()
        if getattr(sim, "_rust_engine", None) is None:
            raise RuntimeError("Rust engine `_paula_rust` did not activate on 3-neuron connectome")
    return sim, neurons


def run_connectome_3n_port(use_rust: bool) -> List[List[Dict[str, float]]]:
    sim, neurons = build_connectome_3n_sim(use_rust=use_rust)
    trace: List[List[Dict[str, float]]] = []
    for t in range(30):
        if t % 2 == 0:
            sim.set_external_input(0, 0, 2.0, None)
        else:
            sim.set_external_input(0, 0, 0.0, None)
        sim.run_tick()
        row = []
        for n in neurons:
            row.append({
                "tick": t,
                "S": float(n.S),
                "O": float(n.O),
                "t_last_fire": float(n.t_last_fire),
                "F_avg": float(n.F_avg),
                "M0": float(n.M_vector[0]),
                "M1": float(n.M_vector[1]),
                "r": float(n.r),
                "b": float(n.b),
                "t_ref": float(n.t_ref),
                "w0": float(n.postsynaptic_points[0].u_i.info),
                "w1": float(n.postsynaptic_points[1].u_i.info),
            })
        trace.append(row)
    return trace


def run_connectome_3n_pytorch_port() -> List[List[Dict[str, float]]]:
    cfg = PAULASpikingConfig(
        delta_decay=0.95,
        beta_avg=0.99,
        eta_post=0.01,
        lr_error=0.05,
        weight_decay_tau=0.0,
        weight_baseline=0.5,
        rh_decay=0.1,
        nm_plasticity_kappa=0.5,
        c=5,
        lambda_param=5.0,
        p=1.0,
        r_base=1.0,
        b_base=1.2,
        gamma=(0.9, 0.95),
        w_r=(-0.1, 0.05),
        w_b=(-0.1, 0.05),
        w_tref=(-5.0, 5.0),
        w_min=-100.0,
        w_max=100.0,
        plasticity_mode="reward_hebb",
        metaplastic_consolidation=False,
        max_delay=4,
    )
    conn = PAULAConnectome(
        [("r0", 1, cfg), ("r1", 1, cfg), ("r2", 1, cfg)],
        max_syns=2,
        wheel_size=16,
        device=torch.device("cpu"),
    )
    conn.lower_t_ref_bound.fill_(5.0)
    conn.upper_t_ref_bound.fill_(15.0)
    conn.reset_vanilla_state()
    conn.t_ref.fill_(15.0)
    conn.t_last_fire.fill_(-1_000_000.0)

    w_init = [[1.5, 0.8], [1.4, 1.0], [1.6, 1.0]]
    uo_info = [4.0, 4.0, 3.5]
    uo_mod = [(0.2, 0.3), (0.1, 0.4), (0.0, 0.2)]
    for nid in range(3):
        conn.add_synapse(nid, 0, distance_to_hillock=1, u_info=w_init[nid][0], u_plast=0.0, u_adapt=(0.2, 0.3))
        conn.add_synapse(nid, 1, distance_to_hillock=2, u_info=w_init[nid][1], u_plast=0.0, u_adapt=(0.4, 0.1))
        conn.add_terminal(nid, 0, u_o_info=uo_info[nid], u_o_mod=uo_mod[nid], distance_from_hillock=1)

    conn.add_edge(0, 0, 1, 0, delay=1)
    conn.add_edge(1, 0, 2, 0, delay=1)
    conn.add_edge(2, 0, 0, 1, delay=1)

    trace: List[List[Dict[str, float]]] = []
    for t in range(30):
        ext = [(0, 0, 2.0)] if (t % 2 == 0) else [(0, 0, 0.0)]
        conn.step_tick_vanilla(current_tick=t, ext_spikes=ext, dt=1.0, enable_retrograde=False)
        row = []
        for ni in range(3):
            row.append({
                "tick": t,
                "S": float(conn.S[ni].item()),
                "O": float(conn.O[ni].item()),
                "t_last_fire": float(conn.t_last_fire[ni].item()),
                "F_avg": float(conn.F_avg[ni].item()),
                "M0": float(conn.M_vector[ni, 0].item()),
                "M1": float(conn.M_vector[ni, 1].item()),
                "r": float(conn.r[ni].item()),
                "b": float(conn.b[ni].item()),
                "t_ref": float(conn.t_ref[ni].item()),
                "w0": float(conn.u_i_info[ni, 0].item()),
                "w1": float(conn.u_i_info[ni, 1].item()),
            })
        trace.append(row)
    return trace


def max_err(ref: List[Dict[str, float]], cand: List[Dict[str, float]]) -> Dict[str, float]:
    return max_err_connectome([[r] for r in ref], [[c] for c in cand])


def max_err_connectome(
    ref: List[List[Dict[str, float]]], cand: List[List[Dict[str, float]]]
) -> Dict[str, float]:
    """Reject missing events and invalid numbers before comparing tolerances."""
    if not ref or not ref[0] or len(ref) != len(cand):
        raise ValueError(f"invalid trace lengths: {len(ref)} and {len(cand)}")
    errs = {f: 0.0 for f in FIELDS}
    for t, (rt, ct) in enumerate(zip(ref, cand, strict=True)):
        if len(rt) != len(ref[0]) or len(ct) != len(rt):
            raise ValueError(f"unexpected population size at tick {t}")
        for i, (rn, cn) in enumerate(zip(rt, ct, strict=True)):
            if rn["tick"] != t or cn["tick"] != t:
                raise ValueError(f"misaligned trace at tick {t}, cell {i}")
            for f in FIELDS:
                a, b = rn[f], cn[f]
                if not math.isfinite(a) or not math.isfinite(b):
                    raise ValueError(f"nonfinite {f} at tick {t}, cell {i}")
                if f in ("O", "t_last_fire") and a != b:
                    raise ValueError(f"event mismatch in {f} at tick {t}, cell {i}: {a} vs {b}")
                errs[f] = max(errs[f], abs(a - b))
    errs["MAX_ALL"] = max(errs.values())
    return errs


def main() -> int:
    oracle_bin = FORMAL_DIR / ".lake" / "build" / "bin" / "paula-oracle"
    if not oracle_bin.exists():
        print(f"ERROR: Lean oracle not built at {oracle_bin}. Run `lake build` first.")
        return 2
    out = subprocess.check_output([str(oracle_bin)], text=True)
    golden = json.loads(out)

    ports = [
        ("Pure Python (neuron.py)", run_python_port, 1e-6),
        ("Compiled Rust (sim.rs)", run_rust_port, 1e-6),
        ("PyTorch (PAULASpikingLayer)", run_pytorch_port, 1e-4),
    ]

    print("=" * 94)
    print("PAULA LEAN 4 GOLDEN ORACLE — CROSS-LANGUAGE PORT CONFORMANCE REPORT")
    print("=" * 94)
    any_fail = False
    for sc in SCENARIOS:
        name = sc["name"]
        ref = golden[name]
        print(f"\nScenario: {name} ({sc['ticks']} ticks, mode={sc['mode']}, kappa={sc['kappa']}, tau={sc['tau']})")
        for pname, fn, tol in ports:
            cand = fn(sc)
            errs = max_err(ref, cand)
            passed = errs["MAX_ALL"] <= tol
            status = "PASS" if passed else "FAIL"
            if not passed:
                any_fail = True
            worst_k = max(FIELDS, key=lambda k: errs[k])
            print(
                f"  [{status}] {pname:<28} | max_err={errs['MAX_ALL']:.3e} "
                f"(worst={worst_k}: {errs[worst_k]:.3e}, tol={tol:.0e})"
            )
    # Multi-neuron closed-loop connectome verification (0 -> 1 -> 2 -> 0)
    print(f"\nScenario: connectome_3n_closed_loop (30 ticks, 3-neuron closed-loop recurrent connectome 0->1->2->0)")
    ref_c = golden["connectome_3n_closed_loop"]
    for cname, fn_c, tol in [
        ("Pure Python NeuronNetwork", lambda: run_connectome_3n_port(use_rust=False), 1e-5),
        ("Compiled Rust NetworkCore", lambda: run_connectome_3n_port(use_rust=True), 1e-5),
        ("PyTorch PAULAConnectome", run_connectome_3n_pytorch_port, 1e-4),
    ]:
        cand_c = fn_c()
        errs = max_err_connectome(ref_c, cand_c)
        passed = errs["MAX_ALL"] <= tol
        status = "PASS" if passed else "FAIL"
        if not passed:
            any_fail = True
        worst_k = max(FIELDS, key=lambda k: errs[k])
        spikes_per_n = [sum(1 for t_row in cand_c if t_row[ni]["O"] > 0) for ni in range(3)]
        print(
            f"  [{status}] {cname:<28} | max_err={errs['MAX_ALL']:.3e} "
            f"(worst={worst_k}: {errs[worst_k]:.3e}, spikes={spikes_per_n}, tol={tol:.0e})"
        )

    print("\n" + "=" * 94)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
