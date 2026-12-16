"""Adversarial trajectory checks. No datasets, classification heads or game files."""
import pytest
import torch

from formal.verify_ports import FIELDS, max_err, max_err_connectome
from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig


def test_trace_shape_and_event_checks():
    r = dict.fromkeys(FIELDS, 0.0)
    r["tick"] = 0
    assert max_err([r], [r])["MAX_ALL"] == 0
    for candidate in ([], [[]], [[r, r]], [[r], [r]]):
        with pytest.raises(ValueError):
            max_err_connectome([[r]], candidate)
    for field, corrupted in (("O", 1e-10), ("tick", 1), ("t_last_fire", 1),
                             ("w0", float("nan")), ("M0", float("inf"))):
        with pytest.raises(ValueError):
            max_err([r], [{**r, field: corrupted}])
    with pytest.raises(ValueError):
        max_err([], [])


def circuit():
    cfg = PAULASpikingConfig(
        c=1, r_base=1, b_base=1, lambda_param=1, delta_decay=1,
        gamma=(0, 0), w_r=(0, 0), w_b=(0, 0), w_tref=(0, 0),
        eta_post=0, eta_retro=0.5, plasticity_mode="reward_hebb",
    )
    conn = PAULAConnectome([("pair", 2, cfg)], max_syns=2, device=torch.device("cpu"))
    conn.set_tref_bounds(2, 2)
    return conn


def test_terminal_modulation_precedes_simultaneous_return():
    # The arrival uses the current modulator. A simultaneous return can
    # change the subsequent arrival, never the one already being delivered.
    conn = circuit()
    for cell in range(2):
        for syn in range(2):
            conn.add_synapse(cell, syn, distance_to_hillock=0,
                             u_info=2.0 if cell == 0 else 0.0, u_adapt=(1, 1))
    conn.add_terminal(0, 2, u_o_mod=(1, 0))
    conn.add_edge(0, 2, 1, 0)
    observed = []
    for t in range(5):
        _, out = conn.step_tick_vanilla(t, [(0, 0, 1)])
        assert out.tolist() == [1.0, 0.0]
        observed.append(conn.M_vector[1, 0].item())
    assert observed == [0, 1, 1, 0.5, 0]


def test_dendritic_ring_boundary():
    conn = circuit()
    for d in (-1, 0.5, 64, 65):
        with pytest.raises(ValueError, match="dendritic delay"):
            conn.add_synapse(0, 0, distance_to_hillock=d)
        assert not conn.syn_present.any()
    conn.add_synapse(0, 0, distance_to_hillock=63, u_info=2)
    for t in range(65):
        _, out = conn.step_tick_vanilla(t, [(0, 0, 1)] if t == 0 else [])
        assert bool(out[0]) == (t == 63)


def test_axonal_wheel_boundary():
    conn = circuit()
    conn.add_terminal(0)
    for d in (0, 1.5, conn.wheel_size, conn.wheel_size + 1):
        with pytest.raises(ValueError, match="axonal delay"):
            conn.add_edge(0, 0, 1, 0, delay=d)
        assert not conn.edges_by_src[0]
