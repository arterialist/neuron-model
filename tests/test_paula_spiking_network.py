"""Fidelity and invariant unit tests for frontier_lab/paula_spiking_network.py."""

from __future__ import annotations

import os
import numpy as np
import pytest


def test_vanilla_paula_matches_reference_neuron():
    """Exact tick-by-tick fidelity (< 1e-6) against neuron.neuron.Neuron (Python reference)."""
    torch = pytest.importorskip("torch")
    os.environ["PAULA_DISABLE_RUST"] = "1"
    from neuron.neuron import Neuron, NeuronParameters
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    rng = np.random.default_rng(123)
    in_dim, out_dim = 3, 2
    delays = [1, 2, 4]
    T = 18

    cfg = PAULASpikingConfig(
        delta_decay=0.92,
        beta_avg=0.95,
        c=3,
        lambda_param=6.0,
        p=1.0,
        r_base=0.45,
        b_base=0.95,
        gamma=(0.90, 0.92),
        w_r=(-0.05, 0.02),
        w_b=(-0.05, 0.02),
        w_tref=(-2.0, 2.0),
        eta_post=0.04,
        plasticity_mode="reward_hebb",
        rh_decay=0.05,
        nm_plasticity_kappa=1.0,
        max_delay=6,
    )

    ref_neurons = []
    init_w = rng.uniform(0.3, 1.2, size=(in_dim, out_dim)).astype(np.float32)
    init_adapt = rng.uniform(0.2, 0.8, size=(in_dim, out_dim, 2)).astype(np.float32)
    for j in range(out_dim):
        np_p = NeuronParameters(
            delta_decay=cfg.delta_decay,
            beta_avg=cfg.beta_avg,
            eta_post=cfg.eta_post,
            eta_retro=0.0,
            plasticity_mode=cfg.plasticity_mode,
            rh_decay=cfg.rh_decay,
            nm_plasticity_kappa=cfg.nm_plasticity_kappa,
            nm_reward_index=cfg.nm_reward_index,
            nm_stress_index=cfg.nm_stress_index,
            c=cfg.c,
            lambda_param=cfg.lambda_param,
            p=cfg.p,
            r_base=cfg.r_base,
            b_base=cfg.b_base,
            gamma=np.array(cfg.gamma, dtype=np.float64),
            w_r=np.array(cfg.w_r, dtype=np.float64),
            w_b=np.array(cfg.w_b, dtype=np.float64),
            w_tref=np.array(cfg.w_tref, dtype=np.float64),
            num_neuromodulators=2,
            num_inputs=in_dim,
            w_min=cfg.w_min,
            w_max=cfg.w_max,
            nm_internal=0.0,
        )
        nu = Neuron(neuron_id=100 + j, params=np_p, log_level="CRITICAL")
        for i in range(in_dim):
            nu.add_synapse(i, delays[i])
            nu.postsynaptic_points[i].u_i.info = float(init_w[i, j])
            nu.postsynaptic_points[i].u_i.plast = 0.0
            nu.postsynaptic_points[i].u_i.adapt = init_adapt[i, j].astype(np.float64)
        ref_neurons.append(nu)

    layer = PAULASpikingLayer(in_dim=in_dim, out_dim=out_dim, cfg=cfg, device=torch.device("cpu"))
    layer.u_i_info.copy_(torch.from_numpy(init_w))
    layer.u_i_plast.zero_()
    layer.u_i_adapt.copy_(torch.from_numpy(init_adapt))
    for i in range(in_dim):
        layer.delays[i, :] = float(delays[i])
    layer._reset_persistent_tick_state()

    spikes = (rng.random((T, in_dim)) < 0.45).astype(np.float32)
    mods = rng.uniform(0.0, 0.8, size=(T, in_dim, 2)).astype(np.float32)

    for t in range(T):
        ext_list = []
        for j, nu in enumerate(ref_neurons):
            ext: dict = {}
            for i in range(in_dim):
                nu.input_buffer[i, 0] = spikes[t, i]
                nu.input_buffer[i, 1] = 0.0
                nu.input_buffer[i, 2:] = mods[t, i]
                ext[i] = {"mod": mods[t, i].astype(np.float64)}
            nu.tick(ext, current_tick=t, dt=1.0)
            ext_list.append(nu)

        S_t, O_t = layer.step_tick_vanilla(
            torch.from_numpy(spikes[t]),
            current_tick=t,
            mod_in=torch.from_numpy(mods[t]),
            dt=1.0,
        )

        for j, nu in enumerate(ref_neurons):
            assert abs(float(S_t[j]) - float(nu.S)) < 1e-5, f"t={t} S mismatch"
            assert abs(float(O_t[j]) - float(nu.O)) < 1e-6, f"t={t} O mismatch"
            assert abs(float(layer.F_avg[j]) - float(nu.F_avg)) < 1e-6, f"t={t} F_avg mismatch"
            assert np.max(np.abs(layer.M_vector[j].numpy() - nu.M_vector)) < 1e-6, f"t={t} M_vector mismatch"
            assert abs(float(layer.r[j]) - float(nu.r)) < 1e-6, f"t={t} r mismatch"
            assert abs(float(layer.b[j]) - float(nu.b)) < 1e-6, f"t={t} b mismatch"
            assert abs(float(layer.t_ref[j]) - float(nu.t_ref)) < 1e-5, f"t={t} t_ref mismatch"
            for i in range(in_dim):
                assert abs(float(layer.u_i_info[i, j]) - float(nu.postsynaptic_points[i].u_i.info)) < 1e-5


def test_plastic_delays_align_coincidence():
    """Local delay plasticity shifts d(v, H) so offset spikes converge at hillock and raise peak S."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    cfg = PAULASpikingConfig(
        delta_decay=0.95,
        gamma_e=0.80,
        lambda_param=6.0,
        r_base=0.22,
        b_base=0.60,
        c=3,
        eligibility_traces=True,
        plastic_delays=True,
        eta_delay=2.4,
        max_delay=12,
        psi_width=0.55,
    )
    layer = PAULASpikingLayer(in_dim=2, out_dim=1, cfg=cfg, init_delay_mode="zero", learn_weights=True, seed=7)
    layer.u_i_info.fill_(1.05)
    layer.delays[0, 0] = 2.0
    layer.delays[1, 0] = 2.0
    layer._dirty_bins = True

    # Channel 0 spikes at t=5, channel 1 spikes at t=12 -> optimal relative delay d[0] - d[1] ≈ 7
    X = torch.zeros((1, 28, 2), dtype=torch.float32)
    X[0, 5, 0] = 1.0
    X[0, 12, 1] = 1.0

    # Initially unaligned spikes never cross threshold (0 spikes); once aligned, they coincide and fire
    out0 = layer.forward_sequence(X, record_eligibility=True)

    for _ in range(90):
        out = layer.forward_sequence(X, record_eligibility=True)
        # Reward neuron when coincident spikes arrive
        nm = torch.tensor([[1.0]], dtype=torch.float32)
        layer.apply_three_factor_update(
            out["e_w"], nm, lr_w=0.0, e_d=out["e_d"], lr_d=cfg.eta_delay
        )

    out1 = layer.forward_sequence(X, record_eligibility=False)
    d0 = float(layer.delays[0, 0])
    d1 = float(layer.delays[1, 0])
    assert d0 > d1 + 2.5, f"Expected delay[0] ({d0:.2f}) to shift later toward delay[1] ({d1:.2f})"
    assert out1["mean_spikes"] > out0["mean_spikes"], (
        f"Expected coincidence alignment to trigger firing: before={out0['mean_spikes']}, after={out1['mean_spikes']}"
    )


def test_retrograde_credit_trains_hidden_layer():
    """Both aligned_retro and symmetric_retro train hidden PAULA layer to solve Temporal XOR >= 90%."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    T = 26
    # 4 patterns with IDENTICAL total spike counts (each channel fires once): only timing encodes class!
    # Class 0: (early, early) or (late, late); Class 1: (early, late) or (late, early)
    patterns = []
    for t0, label in [((5, 5), 0), ((15, 15), 0), ((5, 15), 1), ((15, 5), 1)]:
        x = np.zeros((T, 2), dtype=np.float32)
        x[t0[0], 0] = 1.0
        x[t0[1], 1] = 1.0
        patterns.append((x, label))

    X_np = np.stack([p[0] for p in patterns] * 4, axis=0)
    y_np = np.array([p[1] for p in patterns] * 4, dtype=np.int64)

    def _run_mode(retro_mode: str, learn_hid: bool) -> Tuple[float, float]:
        cfg = PAULASpikingConfig(
            delta_decay=0.95,
            gamma_e=0.85,
            lambda_param=6.0,
            r_base=0.20,
            b_base=0.55,
            c=3,
            max_delay=12,
            homeostatic_r=True,
            f_target=0.10,
            k_homeo=1.6,
            ei_shunting=True,
            g_shunt=1.0,
            eligibility_traces=True,
            retrograde_credit=retro_mode,
            plastic_delays=True,
            psi_width=0.80,
            eta_post=0.25,
            eta_delay=0.35,
            eta_ro=0.40,
            wd_ro=0.005,
            rh_decay=0.002,
            ro_temp=0.25,
        )
        net = PAULASpikingNetwork(2, [4], 2, cfg=cfg, learn_hidden=learn_hid, hidden_delay_mode="zero", hid_init_scale=1.2, seed=19)
        rng = np.random.default_rng(19)
        X_t = torch.from_numpy(X_np[:4])
        y_t = torch.from_numpy(y_np[:4])
        for _ in range(80):
            perm = rng.permutation(4)
            for idx in perm:
                net.train_step_online(X_t[idx : idx + 1], y_t[idx : idx + 1])
        scores = net.predict_scores(X_np[:4], batch_size=4)
        acc = float((scores.argmax(axis=1) == y_np[:4]).mean() * 100.0)
        return acc, net.last_hidden_m_mag

    acc_frozen, m_frozen = _run_mode("none", False)
    acc_align, m_align = _run_mode("aligned_retro", True)
    acc_sym, m_sym = _run_mode("symmetric_retro", True)

    assert m_frozen == 0.0
    assert m_align > 0.0 and m_sym > 0.0
    assert acc_align >= 90.0 and acc_align > acc_frozen, f"aligned_retro={acc_align}, frozen={acc_frozen}"
    assert acc_sym >= 90.0 and acc_sym > acc_frozen, f"symmetric_retro={acc_sym}, frozen={acc_frozen}"


def test_ei_shunting_homeostasis_and_metaplasticity():
    """Verify homeostatic r, E-I shunting + gain invariance, and u_i.plast consolidation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    rng = np.random.default_rng(5)
    X_base = torch.from_numpy((rng.random((12, 24, 20)) < 0.2).astype(np.float32))

    # 1. Homeostatic r adjusts F_avg toward f_target and input_shunt + E-I bounds 10x/0.1x surge
    cfg_shunt = PAULASpikingConfig(
        homeostatic_r=True,
        f_target=0.10,
        k_homeo=2.5,
        ei_shunting=True,
        g_shunt=2.5,
        input_shunt_norm=True,
        max_delay=4,
    )
    lay = PAULASpikingLayer(20, 24, cfg_shunt, init_scale=2.0, seed=5)
    for _ in range(10):
        out_b = lay.forward_sequence(X_base, update_homeo_f_avg=True)
    out_1 = lay.forward_sequence(X_base, update_homeo_f_avg=False)
    out_10 = lay.forward_sequence(X_base * 10.0, update_homeo_f_avg=False)
    out_01 = lay.forward_sequence(X_base * 0.1, update_homeo_f_avg=False)
    assert float(torch.max(torch.abs(out_1["V_mean"] - out_10["V_mean"]))) < 1e-4
    assert float(torch.max(torch.abs(out_1["V_mean"] - out_01["V_mean"]))) < 1e-4

    # Without shunting, 10x input causes firing rate / membrane surge
    cfg_no_shunt = PAULASpikingConfig(ei_shunting=False, input_shunt_norm=False, max_delay=4)
    lay_ns = PAULASpikingLayer(20, 24, cfg_no_shunt, init_scale=2.0, seed=5)
    o_ns1 = lay_ns.forward_sequence(X_base)
    o_ns10 = lay_ns.forward_sequence(X_base * 10.0)
    assert o_ns10["mean_spikes"] > o_ns1["mean_spikes"]

    # 2. Metaplastic consolidation via u_i.plast protects Task A synapses from conflicting Task B updates
    def _drift(use_consol: bool) -> float:
        c = PAULASpikingConfig(
            eligibility_traces=True,
            metaplastic_consolidation=use_consol,
            alpha_consol=3.0,
            beta_consol=12.0,
            lambda_param=4.0,
            r_base=0.15,
            b_base=0.45,
            max_delay=2,
        )
        l_m = PAULASpikingLayer(6, 4, c, init_scale=1.2, init_delay_mode="zero", seed=9)
        XA = torch.zeros((4, 12, 6), dtype=torch.float32)
        XA[:, 2:8, :3] = 1.0
        for _ in range(15):
            oa = l_m.forward_sequence(XA, record_eligibility=True)
            l_m.apply_three_factor_update(oa["e_w"], torch.ones((4, 4)), lr_w=0.15)
        wA_snapshot = l_m.u_i_info[:3, :].clone()
        XB = torch.zeros((4, 12, 6), dtype=torch.float32)
        XB[:, 2:8, :] = 1.0
        for _ in range(25):
            ob = l_m.forward_sequence(XB, record_eligibility=True)
            l_m.apply_three_factor_update(ob["e_w"], -torch.ones((4, 4)), lr_w=0.15)
        return float((l_m.u_i_info[:3, :] - wA_snapshot).abs().mean())

    drift_free = _drift(False)
    drift_cons = _drift(True)
    assert drift_cons < 0.35 * drift_free, f"Expected consolidation drift ({drift_cons:.4f}) << naive ({drift_free:.4f})"


def test_predictive_substrate_reduces_surprise_and_completes():
    """Verify readout-free label-free PAULAPredictiveSubstrate reduces surprise & completes sequences."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULAPredictiveSubstrate

    rng = np.random.default_rng(31)
    # Build two repeating sequential spike motifs over T=24, C=6 (zero labels used!)
    T, C = 24, 6
    motifs = []
    for c_start in (0, 3):
        m = np.zeros((T, C), dtype=np.float32)
        for t in range(1, T - 1):
            ch = (c_start + (t // 2)) % C
            m[t, ch] = 1.0
        motifs.append(m)

    X_np = np.stack([motifs[i % 2] for i in range(16)], axis=0)
    X_t = torch.from_numpy(X_np)

    cfg = PAULASpikingConfig(
        delta_decay=0.95,
        gamma_e=0.85,
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.65,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        f_target=0.14,
        k_homeo=1.5,
        ei_shunting=True,
        g_shunt=1.2,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        rms_eps=1e-3,
        heterogeneous_lambda=True,
        recurrent_ei=True,
        eta_post=0.03,
        eta_delay=0.06,
        eta_rec=0.015,
    )
    sub = PAULAPredictiveSubstrate(C, 32, cfg=cfg, eta_pred=0.04, hid_init_scale=2.5, seed=31)
    before_p = sub.predict_stream(X_np[:4], batch_size=4)
    before_c = sub.autonomous_complete(X_np[:4], cue_frac=0.4, batch_size=4)

    for _ in range(35):
        st = sub.train_step_self_supervised(X_t, learn_pred=True, learn_hidden=True)

    after_p = sub.predict_stream(X_np[:4], batch_size=4)
    after_c = sub.autonomous_complete(X_np[:4], cue_frac=0.4, batch_size=4)
    shuf_c = sub.autonomous_complete(X_np[:2], cue_frac=0.4, batch_size=2, cue_override_np=X_np[1:3])

    assert st["hidden_m"] > 0.0
    assert after_p["pred_mse"] < 0.65 * before_p["pred_mse"], f"mse before={before_p['pred_mse']:.4f}, after={after_p['pred_mse']:.4f}"
    assert after_p["pred_cos"] > after_p["persist_cos"] and after_p["pred_mse"] < after_p["persist_mse"]
    assert after_c["sensory_completion_cos"] > before_c["sensory_completion_cos"] + 0.15
    assert after_c["sensory_completion_cos"] > shuf_c["sensory_completion_cos"] + 0.10
