"""Fidelity and invariant unit tests for frontier_lab/paula_spiking_network.py."""

from __future__ import annotations

import os
import numpy as np
import pytest


def test_vanilla_paula_matches_reference_neuron(monkeypatch):
    """Exact tick-by-tick fidelity (< 1e-6) against neuron.neuron.Neuron (Python reference)."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("PAULA_DISABLE_RUST", "1")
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


def test_centered_diff_delay_and_deep_direct_retro():
    """Verify centered_diff delay learning converges & direct_retro trains 2-hidden Temporal XOR."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer, PAULASpikingNetwork

    # 1. Centered-diff delay convergence: align a 2-channel coincidence separated by 7 ticks
    cfg_d = PAULASpikingConfig(
        delta_decay=0.95,
        gamma_e=0.85,
        lambda_param=6.0,
        r_base=0.22,
        b_base=0.60,
        c=3,
        max_delay=12,
        eligibility_traces=True,
        plastic_delays=True,
        delay_elig_mode="centered_diff",
        local_rms_norm=True,
        psi_width=0.55,
    )
    lyr = PAULASpikingLayer(2, 1, cfg_d, init_delay_mode="zero", allow_negative_weights=False, seed=42)
    lyr.u_i_info.fill_(1.05)
    lyr.delays = torch.tensor([[2.0], [2.0]], dtype=torch.float32)
    lyr._dirty_bins = True

    X_cd = torch.zeros((4, 28, 2), dtype=torch.float32)
    X_cd[:, 5, 0] = 1.0
    X_cd[:, 12, 1] = 1.0
    d0_init = float(lyr.delays[0, 0].item())
    out_cd0 = lyr.forward_sequence(X_cd, record_traces=False)
    for _ in range(90):
        out = lyr.forward_sequence(X_cd, record_traces=True)
        # Target coincidence reward arrives around second channel arrival (t=12..18)
        mod = torch.zeros((28, 4, 1), dtype=torch.float32)
        mod[12:19, :, 0] = 1.0
        lyr.update_from_mod_seq(out, mod, lr_w=0.0, lr_d=0.08)
    out_cd1 = lyr.forward_sequence(X_cd, record_traces=False)
    d0_after = float(lyr.delays[0, 0].item())
    d1_after = float(lyr.delays[1, 0].item())
    assert d0_after > d1_after + 2.5, f"Centered-diff delay failed to align coincidence: d0={d0_after:.2f} vs d1={d1_after:.2f} (init={d0_init:.2f})"
    assert out_cd1["mean_spikes"] > out_cd0["mean_spikes"]

    # 2. Deep 2-hidden PAULA solves Temporal XOR cleanly with direct_retro + local_pred_aux_weight
    rng = np.random.default_rng(17)
    pats = np.zeros((4, 24, 2), dtype=np.float32)
    ys = np.array([0, 1, 1, 0], dtype=np.int64)
    for idx, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        pats[idx, 3:5, a] = 1.0
        pats[idx, 12:14, b] = 1.0
    X_xor = np.repeat(pats, 8, axis=0)
    y_xor = np.repeat(ys, 8, axis=0)

    cfg_deep = PAULASpikingConfig(
        delta_decay=0.95,
        heterogeneous_decay=True,
        decay_min=0.82,
        decay_max=0.97,
        sfa_enabled=True,
        sfa_inc=0.15,
        lambda_param=6.0,
        heterogeneous_lambda=True,
        r_base=0.18,
        b_base=0.55,
        c=3,
        max_delay=12,
        homeostatic_r=True,
        f_target=0.12,
        k_homeo=1.5,
        ei_shunting=True,
        g_shunt=1.2,
        eligibility_traces=True,
        delay_elig_mode="centered_diff",
        retrograde_credit="direct_retro",
        plastic_delays=True,
        local_rms_norm=True,
        n_ro_windows=4,
        local_pred_aux_weight=0.15,
        eta_post=0.025,
        eta_delay=0.06,
        eta_ro=0.05,
    )
    net = PAULASpikingNetwork(2, [32, 24], 2, cfg=cfg_deep, hid_init_scale=4.2, seed=17)
    X_t = torch.from_numpy(X_xor)
    y_t = torch.from_numpy(y_xor)
    for _ in range(70):
        perm = rng.permutation(len(X_xor))
        net.train_step_online(X_t[perm], y_t[perm])
    acc = float((net.predict_scores(X_xor).argmax(axis=1) == y_xor).mean() * 100.0)
    assert acc >= 85.0, f"Deep 2-hidden direct_retro Temporal XOR failed: {acc:.2f}%"


def test_cil_local_margin_reduces_forgetting():
    """Verify cil_mode + ro_norm_homeostasis + u_i.plast retains early tasks in 4-task (8-class) CIL."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    T, C = 24, 16
    # 8 classes sharing overlapping input band & high background interference (mirrors real SHD overlap)
    X_list, y_list = [], []
    rng = np.random.default_rng(29)
    for cls in range(8):
        for _ in range(20):
            x = (rng.random((T, C)) < 0.14).astype(np.float32) * 0.6
            # Each class has a temporal order motif over overlapping shared channels [0..7]
            c_a = cls % 4
            c_b = (cls // 4) * 2 + 4
            x[4:7, c_a] = 1.0
            x[12:15, c_b] = 1.0
            x[18:21, (c_a + c_b) % 8] = 1.0
            X_list.append(x)
            y_list.append(cls)
    X_all = np.stack(X_list, axis=0)
    y_all = np.asarray(y_list, dtype=np.int64)

    def _run_cil(use_cil: bool) -> float:
        cfg = PAULASpikingConfig(
            lambda_param=6.0,
            r_base=0.25,
            b_base=0.70,
            c=3,
            max_delay=8,
            homeostatic_r=True,
            ei_shunting=True,
            eligibility_traces=True,
            retrograde_credit="aligned_retro",
            plastic_delays=True,
            local_rms_norm=True,
            n_ro_windows=4,
            dendritic_kwta_frac=0.20 if use_cil else 0.0,
            metaplastic_consolidation=use_cil,
            alpha_consol=2.0,
            beta_consol=12.0,
            cil_mode=use_cil,
            ro_norm_homeostasis=use_cil,
            cil_comp_thresh=0.35,
            cil_neg_scale=0.35,
            eta_post=0.02 if not use_cil else 0.003,
            eta_ro=0.05,
            wd_ro=0.02,
        )
        net = PAULASpikingNetwork(C, [64], 8, cfg=cfg, learn_hidden=not use_cil, hid_init_scale=3.2, seed=29)
        if use_cil:
            net.pretrain_predictive_unsupervised(X_all, epochs=6, batch_size=16)
        for task_id in range(4):
            tm = (y_all >= 2 * task_id) & (y_all < 2 * (task_id + 1))
            xt = torch.from_numpy(X_all[tm])
            yt = torch.from_numpy(y_all[tm])
            for _ in range(25):
                perm = rng.permutation(len(xt))
                for s0 in range(0, len(xt), 8):
                    idx = perm[s0 : s0 + 8]
                    net.train_step_online(xt[idx], yt[idx])
        preds = net.predict_scores(X_all).argmax(axis=1)
        return float((preds == y_all).mean() * 100.0)

    acc_naive = _run_cil(False)
    acc_cil = _run_cil(True)
    assert acc_naive < 50.0, f"Expected naive softmax to forget in 4-task CIL, got {acc_naive:.2f}%"
    assert acc_cil >= 75.0 and acc_cil > acc_naive + 25.0, f"CIL failed: cil={acc_cil:.2f}% vs naive={acc_naive:.2f}%"


def test_deep_hierarchical_and_crossmodal_alerm_substrates():
    """Verify DeepPAULAPredictiveSubstrate & CrossModalPAULASubstrate work 100% label-free."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate, DeepPAULAPredictiveSubstrate

    T, Ca, Cv = 24, 6, 8
    motifs_a, motifs_v = [], []
    for k in range(2):
        ma = np.zeros((T, Ca), dtype=np.float32)
        mv = np.zeros((T, Cv), dtype=np.float32)
        for t in range(1, T - 1):
            ma[t, (k * 3 + (t // 2)) % Ca] = 1.0
            mv[t, (k * 4 + (t // 2)) % Cv] = 1.0
        motifs_a.append(ma)
        motifs_v.append(mv)

    Xa = np.stack([motifs_a[i % 2] for i in range(12)], axis=0)
    Xv = np.stack([motifs_v[i % 2] for i in range(12)], axis=0)

    # 1. DeepPAULAPredictiveSubstrate
    dsub = DeepPAULAPredictiveSubstrate(Ca, h1_dim=24, h2_dim=16, horizons=(1, 3), eta_pred=0.04, seed=11)
    before = dsub.evaluate_multi_horizon(Xa[:4], batch_size=4)
    for _ in range(25):
        dsub.train_step_predictive(torch.from_numpy(Xa))
    after = dsub.evaluate_multi_horizon(Xa[:4], batch_size=4)
    assert after[1]["pred_mse"] < 0.70 * before[1]["pred_mse"]
    assert after[3]["pred_mse"] < 0.80 * before[3]["pred_mse"]
    st = dsub.compute_surprise_trace(Xa[:4], batch_size=4)
    assert st["per_tick_mse"].shape == (4, T - 1)
    comp = dsub.autonomous_complete(Xa[:4], cue_frac=0.4, batch_size=4)
    assert comp["sensory_completion_cos"] > 0.25

    # 2. CrossModalPAULASubstrate
    csub = CrossModalPAULASubstrate(Ca, Cv, enc_dim=20, hub_dim=28, eta_pred=0.05, p_drop_mod=0.5, seed=11)
    h_before = csub.hallucinate_crossmodal(Xa[:4], Xv[:4], batch_size=4)
    for _ in range(70):
        csub.train_step_crossmodal(torch.from_numpy(Xa), torch.from_numpy(Xv))
    h_after = csub.hallucinate_crossmodal(Xa[:4], Xv[:4], batch_size=4)
    assert h_after["a2v_mse"] < 0.80 * h_before["a2v_mse"], f"a2v before={h_before['a2v_mse']:.4f}, after={h_after['a2v_mse']:.4f}"
    assert h_after["v2a_mse"] < 0.75 * h_before["v2a_mse"], f"v2a before={h_before['v2a_mse']:.4f}, after={h_after['v2a_mse']:.4f}"


def test_multibranch_nmda_dendrites_and_surprise_gating():
    """Verify multi-branch NMDA plateau dendrites + Rust sparse drive + surprise-gated branch allocation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    # Nonlinear XOR-like temporal channel-pair coincidence task where branch plateau helps
    rng = np.random.default_rng(71)
    T, C = 24, 12
    X_list, y_list = [], []
    for i in range(60):
        x = (rng.random((T, C)) < 0.08).astype(np.float32) * 0.4
        cls = i % 2
        if cls == 0:
            # Either (0,1) both fire at t=6 OR (4,5) both fire at t=6
            if (i // 2) % 2 == 0:
                x[5:8, 0] = 1.0
                x[5:8, 1] = 1.0
            else:
                x[5:8, 4] = 1.0
                x[5:8, 5] = 1.0
        else:
            # Mixed cross pairs (0,4) or (1,5)
            if (i // 2) % 2 == 0:
                x[5:8, 0] = 1.0
                x[5:8, 4] = 1.0
            else:
                x[5:8, 1] = 1.0
                x[5:8, 5] = 1.0
        X_list.append(x)
        y_list.append(cls)

    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)
    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=4,
        dendritic_nonlin="nmda_plateau",
        dendritic_decay=0.35,
        dendritic_surprise_gating=True,
        alpha_branch_consol=2.0,
        beta_branch_consol=8.0,
        eta_post=0.025,
        eta_delay=0.05,
        eta_ro=0.05,
    )
    net = PAULASpikingNetwork(C, [32], 2, cfg=cfg, learn_hidden=True, hid_init_scale=3.5, seed=71)
    assert net.hidden_layers[0].u_i_info.shape == (C, 32 * 4)
    assert net.hidden_layers[0].u_branch_plast.shape == (32, 4)

    xt = torch.from_numpy(X_np)
    yt = torch.from_numpy(y_np)
    for _ in range(35):
        net.train_step_online(xt, yt)

    acc = float((net.predict_scores(X_np).argmax(axis=1) == y_np).mean() * 100.0)
    ubp = net.hidden_layers[0].u_branch_plast
    assert acc >= 80.0, f"Expected multi-branch NMDA PAULA >= 80% on pair-coincidence, got {acc:.2f}%"
    assert float(ubp.max().item()) > 0.05 and torch.isfinite(ubp).all()


def test_online_ei_decorrelator_and_drift_free_cil():
    """Verify OnlineEIDecorrelator suppresses off-diagonal correlation (0% labels) and cil_drift_free shields Task 0."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import (
        OnlineEIDecorrelator,
        PAULASpikingConfig,
        PAULASpikingNetwork,
    )

    rng = np.random.default_rng(37)
    base = rng.normal(size=(200, 1)).astype(np.float32)
    z_corr = torch.from_numpy(base @ np.ones((1, 12), dtype=np.float32) + 0.15 * rng.normal(size=(200, 12)).astype(np.float32))

    dec = OnlineEIDecorrelator(12, eta=0.08, alpha=0.55)
    y0 = dec.transform(z_corr, update=False)
    c0 = (y0.T @ y0) / 200.0
    off0 = float((c0 * dec.off_diag_mask).abs().mean().item())
    for _ in range(60):
        dec.transform(z_corr, update=True)
    y1 = dec.transform(z_corr, update=False)
    c1 = (y1.T @ y1) / 200.0
    off1 = float((c1 * dec.off_diag_mask).abs().mean().item())
    assert off1 < 0.4 * off0, f"OnlineEIDecorrelator did not reduce off-diag correlation: {off0:.4f} -> {off1:.4f}"

    # Verify cil_drift_free on overlapping 4-task CIL
    T, C = 24, 16
    X_list, y_list = [], []
    for cls in range(8):
        for _ in range(18):
            x = (rng.random((T, C)) < 0.14).astype(np.float32) * 0.6
            x[4:7, cls % 4] = 1.0
            x[12:15, (cls // 4) * 2 + 4] = 1.0
            X_list.append(x)
            y_list.append(cls)
    X_all = np.stack(X_list, axis=0)
    y_all = np.asarray(y_list, dtype=np.int64)

    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="nmda_plateau",
        dendritic_surprise_gating=True,
        dendritic_kwta_frac=0.20,
        metaplastic_consolidation=True,
        alpha_consol=2.5,
        beta_consol=16.0,
        cil_mode=True,
        ro_norm_homeostasis=True,
        cil_drift_free=True,
        beta_col_shield=25.0,
        online_ei_decorr=True,
        eta_post=0.005,
        eta_ro=0.05,
        wd_ro=0.02,
    )
    net = PAULASpikingNetwork(C, [64], 8, cfg=cfg, learn_hidden=True, hid_init_scale=3.2, seed=37)
    net.pretrain_predictive_unsupervised(X_all[:36], epochs=4, batch_size=12)
    for task_id in range(4):
        tm = (y_all >= 2 * task_id) & (y_all < 2 * (task_id + 1))
        xt = torch.from_numpy(X_all[tm])
        yt = torch.from_numpy(y_all[tm])
        for _ in range(20):
            net.train_step_online(xt, yt)
    preds = net.predict_scores(X_all).argmax(axis=1)
    acc = float((preds == y_all).mean() * 100.0)
    assert acc >= 65.0, f"Expected cil_drift_free + dendritic_surprise_gating >= 65%, got {acc:.2f}%"


def test_balanced_v2_crossmodal_and_cocktail_party():
    """Verify balanced_v2 handles 100x modality scale mismatch & supports congruent visual rescue."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate

    T, Ca, Cv = 24, 6, 8
    motifs_a, motifs_v = [], []
    for k in range(3):
        ma = np.zeros((T, Ca), dtype=np.float32)
        mv = np.zeros((T, Cv), dtype=np.float32)
        for t in range(1, T - 1):
            ma[t, (k * 2 + (t // 2)) % Ca] = 5.0
            mv[t, (k * 3 + (t // 2)) % Cv] = 0.05
        motifs_a.append(ma)
        motifs_v.append(mv)

    Xa = np.stack([motifs_a[i % 3] for i in range(18)], axis=0)
    Xv = np.stack([motifs_v[i % 3] for i in range(18)], axis=0)

    csub = CrossModalPAULASubstrate(
        Ca, Cv, enc_dim=24, hub_dim=32, eta_pred=0.05, p_drop_mod=0.5, balanced_v2=True, n_branches=2, seed=19
    )
    h_before = csub.hallucinate_crossmodal(Xa[:6], Xv[:6], batch_size=6)
    for _ in range(80):
        csub.train_step_crossmodal(torch.from_numpy(Xa), torch.from_numpy(Xv))
    h_after = csub.hallucinate_crossmodal(Xa[:6], Xv[:6], batch_size=6)
    assert h_after["a2v_mse_drop_pct"] > 20.0, f"Expected positive a2v drop, got {h_after['a2v_mse_drop_pct']:.2f}%"
    assert h_after["v2a_mse_drop_pct"] > 20.0, f"Expected positive v2a drop, got {h_after['v2a_mse_drop_pct']:.2f}%"
    assert h_after["a2v_mse"] < 0.80 * h_before["a2v_mse"]

    cp = csub.evaluate_cocktail_party_denoising(Xa[:6], Xv[:6], drop_fracs=(0.5,), batch_size=6)
    assert 0.5 in cp and np.isfinite(cp[0.5]["congruent_vis_masked_mse"])
    assert cp[0.5]["congruent_vis_masked_mse"] < cp[0.5]["audio_only_masked_mse"]

    assert h_after["a2v_cos"] > h_after["a2v_shuffled_cos"] + 0.15
    assert h_after["v2a_cos"] > h_after["v2a_shuffled_cos"] + 0.15
    cs_match = csub.compute_congruence_surprise(Xa[:4], Xv[:4], batch_size=4)["combined_surprise"].mean()
    cs_mism = csub.compute_congruence_surprise(Xa[:4], Xv[1:5], batch_size=4)["combined_surprise"].mean()
    assert cs_mism > cs_match, f"Expected mism ({cs_mism:.4f}) > match ({cs_match:.4f})"


def test_bipolar_nmda_bac_coincidence_and_branch_matched_traces():
    """Verify multi-timescale dendritic_decay_vec + bac_coincidence + LPL aux neuromodulation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(103)
    T, C = 28, 12
    X_list, y_list = [], []
    # Class 0: slow early burst (t=4..8) paired with fast late pulse (t=18..19)
    # Class 1: same total spikes, reversed or unpaired coincidence
    for i in range(64):
        x = (rng.random((T, C)) < 0.05).astype(np.float32) * 0.3
        cls = i % 2
        if cls == 0:
            x[4:9, 0:2] = 1.0
            x[17:19, 4:6] = 1.0
        else:
            x[4:9, 2:4] = 1.0
            x[17:19, 4:6] = 1.0
        X_list.append(x)
        y_list.append(cls)

    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)
    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bac_coincidence",
        dendritic_decay_vec=(0.0, 0.55),
        bac_gain=0.35,
        lpl_aux_weight=0.20,
        lpl_decorr_weight=0.15,
        eta_post=0.025,
        eta_delay=0.05,
        eta_ro=0.05,
    )
    net = PAULASpikingNetwork(C, [32], 2, cfg=cfg, learn_hidden=True, hid_init_scale=3.5, seed=103)
    xt, yt = torch.from_numpy(X_np), torch.from_numpy(y_np)
    for _ in range(30):
        net.train_step_online(xt, yt)
    acc = float((net.predict_scores(X_np).argmax(axis=1) == y_np).mean() * 100.0)
    assert acc >= 85.0, f"Expected BAC+LPL PAULA >= 85%, got {acc:.2f}%"
    assert torch.isfinite(net.hidden_layers[0].u_i_info).all()


def test_live_hidden_neuron_consolidation_and_novelty_recruitment():
    """Verify neuron_consolidation + novelty_recruit_bonus retain Task 0 with live hidden plasticity."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(109)
    T, C = 24, 16
    X_list, y_list = [], []
    for cls in range(8):
        for _ in range(20):
            x = (rng.random((T, C)) < 0.10).astype(np.float32) * 0.5
            x[4:7, (2 * cls) % C] = 1.0
            x[12:15, (2 * cls + 1) % C] = 1.0
            X_list.append(x)
            y_list.append(cls)
    X_all = np.stack(X_list, axis=0)
    y_all = np.asarray(y_list, dtype=np.int64)

    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        plastic_delays=True,
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        dendritic_kwta_frac=0.20,
        metaplastic_consolidation=True,
        alpha_consol=2.5,
        beta_consol=16.0,
        cil_mode=True,
        ro_norm_homeostasis=True,
        cil_drift_free=True,
        beta_col_shield=25.0,
        neuron_consolidation=True,
        alpha_neuron_consol=0.30,
        beta_neuron_consol=16.0,
        novelty_recruit_bonus=0.20,
        eta_post=0.008,
        eta_ro=0.05,
        wd_ro=0.02,
    )
    net = PAULASpikingNetwork(C, [64], 8, cfg=cfg, learn_hidden=True, hid_init_scale=3.2, seed=109)
    for task_id in range(4):
        tm = (y_all >= 2 * task_id) & (y_all < 2 * (task_id + 1))
        xt = torch.from_numpy(X_all[tm])
        yt = torch.from_numpy(y_all[tm])
        for _ in range(20):
            net.train_step_online(xt, yt)
    preds = net.predict_scores(X_all).argmax(axis=1)
    acc = float((preds == y_all).mean() * 100.0)
    unp = net.hidden_layers[0].u_neuron_plast
    assert acc >= 75.0, f"Expected live-hidden recruited CIL >= 75%, got {acc:.2f}%"
    assert float(unp.max().item()) > 0.05 and torch.isfinite(unp).all()


def test_apical_pc_hierarchical_mmn_and_generative_imagination():
    """Verify DeepPAULAPredictiveSubstrate apical_pc_mode learns transition grammar A->B MMN & recall."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import DeepPAULAPredictiveSubstrate

    T1, C = 16, 8
    # 2 orthogonal patterns for slot A/B: grammar is 0->1 and 1->0; oddball is 0->0 and 1->1
    p0 = np.zeros((T1, C), dtype=np.float32)
    p1 = np.zeros((T1, C), dtype=np.float32)
    for t in range(1, T1 - 1):
        p0[t, t % 4] = 1.0
        p1[t, 4 + (t % 4)] = 1.0
    pats = [p0, p1]

    gram = np.stack([np.concatenate([pats[i % 2], pats[1 - (i % 2)]], axis=0) for i in range(24)], axis=0)
    odd = np.stack([np.concatenate([pats[i % 2], pats[i % 2]], axis=0) for i in range(24)], axis=0)

    sub = DeepPAULAPredictiveSubstrate(
        C,
        h1_dim=28,
        h2_dim=20,
        horizons=(1, 3),
        eta_pred=0.05,
        z1_decay=0.45,
        z2_decay=0.82,
        apical_pc_mode=True,
        gram_lag=12,
        apical_burst_gain=0.25,
        td_imag_gain=0.45,
        seed=17,
    )
    for _ in range(45):
        sub.train_step_predictive(torch.from_numpy(gram))

    st_g = sub.compute_surprise_trace(gram[:8], batch_size=8)
    st_o = sub.compute_surprise_trace(odd[:8], batch_size=8)
    st_les = sub.compute_surprise_trace(odd[:8], batch_size=8, lesion_mode="no_topdown")
    assert "apical_mmn_mse" in st_g and "l2_gram_mmn_mse" in st_g
    ap_g = float(st_g["apical_mmn_mse"][:, T1 + 2 : -2].mean())
    ap_o = float(st_o["apical_mmn_mse"][:, T1 + 2 : -2].mean())
    assert ap_o > ap_g * 1.10, f"Expected apical oddball MMN ({ap_o:.4f}) > grammatical ({ap_g:.4f})"
    assert float(st_les["apical_mmn_mse"].mean()) == 0.0

    im = sub.autonomous_imagination_rollout(
        gram[:8], cue_ticks=T1, rollout_steps=(10,), oddball_future_np=odd[:8], batch_size=8
    )
    assert im["horizons"][10]["associative_recall_acc_pct"] >= 75.0


def test_contrastive_lpl_v3_crossmodal_hub():
    """Verify CrossModalPAULASubstrate contrastive_lpl_v3 aligns classes across A/V zero-shot."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import CrossModalPAULASubstrate

    T, Ca, Cv = 24, 6, 8
    motifs_a, motifs_v = [], []
    for k in range(3):
        ma = np.zeros((T, Ca), dtype=np.float32)
        mv = np.zeros((T, Cv), dtype=np.float32)
        for t in range(1, T - 1):
            ma[t, (k * 2 + (t // 2)) % Ca] = 4.0
            mv[t, (k * 3 + (t // 2)) % Cv] = 0.05
        motifs_a.append(ma)
        motifs_v.append(mv)

    Xa = np.stack([motifs_a[i % 3] for i in range(18)], axis=0)
    Xv = np.stack([motifs_v[i % 3] for i in range(18)], axis=0)

    csub = CrossModalPAULASubstrate(
        Ca, Cv, enc_dim=24, hub_dim=32, eta_pred=0.05, p_drop_mod=0.5, contrastive_lpl_v3=True, n_branches=2, seed=29
    )
    for _ in range(70):
        csub.train_step_crossmodal(torch.from_numpy(Xa), torch.from_numpy(Xv))
    h_after = csub.hallucinate_crossmodal(Xa[:6], Xv[:6], batch_size=6)
    assert h_after["a2v_mse_drop_pct"] > 20.0
    assert h_after["v2a_mse_drop_pct"] > 20.0
    assert h_after["a2v_cos"] > h_after["a2v_shuffled_cos"] + 0.15
    ea, ev = csub.extract_hub_embeddings(Xa[:3], Xv[:3], batch_size=3)
    ea_n = ea / (np.linalg.norm(ea, axis=1, keepdims=True) + 1e-8)
    ev_n = ev / (np.linalg.norm(ev, axis=1, keepdims=True) + 1e-8)
    sims = ea_n @ ev_n.T
    r1 = float((sims.argmax(axis=1) == np.arange(3)).mean() * 100.0)
    assert r1 >= 99.0, f"Expected 100% 3-class cross-modal alignment, got {r1:.1f}%"


def test_centered_bac_gain_preservation_and_sensory_jitter():
    """Verify centered_bac preserves zero-apical firing rate and sensory jitter/chan_drop stay finite."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    rng = np.random.default_rng(141)
    T, C = 30, 14
    X = torch.from_numpy((rng.random((16, T, C)) < 0.15).astype(np.float32))
    cfg_lin = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        max_delay=8,
        n_branches=2,
        dendritic_nonlin="none",
        dendritic_decay_vec=(0.0, 0.45),
        input_time_jitter=2,
        input_chan_drop=0.10,
    )
    cfg_cbac = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        max_delay=8,
        n_branches=2,
        dendritic_nonlin="centered_bac",
        dendritic_decay_vec=(0.0, 0.45),
        bac_gain=0.35,
        input_time_jitter=2,
        input_chan_drop=0.10,
    )
    l_lin = PAULASpikingLayer(C, 24, cfg=cfg_lin, seed=141)
    l_cb = PAULASpikingLayer(C, 24, cfg=cfg_cbac, seed=141)
    # Zero-apical branch test: when apical weights=0, centered_bac must match linear exactly
    l_cb.u_i_info[:, 1::2] = 0.0
    l_lin.u_i_info[:, 1::2] = 0.0
    l_lin._dirty_bins = True
    l_cb._dirty_bins = True
    o_lin = l_lin.forward_sequence(X, training=False)["mean_spikes"]
    o_cb = l_cb.forward_sequence(X, training=False)["mean_spikes"]
    assert abs(o_lin - o_cb) < 1e-4, f"Zero-apical centered_bac should match linear ({o_lin:.4f} vs {o_cb:.4f})"

    # With training jitter active, output remains deterministic under training=False
    o_tr = l_cb.forward_sequence(X, training=True)
    assert torch.isfinite(o_tr["O_seq"]).all()
    assert o_tr["mean_spikes"] < 8.0


def test_homeostatic_decorr_lpl_and_csdp_no_rate_collapse():
    """Verify homeostatic_decorr LPL and pretrain_csdp_unsupervised prevent firing-rate explosion."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(142)
    T, C = 28, 16
    X_list = []
    for i in range(48):
        x = (rng.random((T, C)) < 0.06).astype(np.float32) * 0.4
        cls = i % 3
        x[4:10, cls * 4 : cls * 4 + 4] = 1.0
        x[14:20, cls * 4 + 1 : cls * 4 + 3] = 1.0
        X_list.append(x)
    X_np = np.stack(X_list, axis=0)

    cfg = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        f_target=0.10,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_decay_vec=(0.0, 0.45),
        lpl_aux_weight=0.25,
        lpl_decorr_weight=0.20,
        lpl_mode="homeostatic_decorr",
        lpl_unsup_only=True,
        eta_post=0.015,
    )
    net1 = PAULASpikingNetwork(C, [32], 3, cfg=cfg, learn_hidden=True, hid_init_scale=4.0, seed=142)
    net1.pretrain_predictive_unsupervised(X_np, epochs=4, batch_size=24, seed=142)
    feats1, sp1 = net1.extract_hidden_activity(X_np, batch_size=24)
    assert sp1 < 8.0, f"HDP-LPL saturated spikes: {sp1:.2f}"
    assert np.isfinite(feats1).all()

    net2 = PAULASpikingNetwork(C, [32], 3, cfg=cfg, learn_hidden=True, hid_init_scale=4.0, seed=142)
    st = net2.pretrain_csdp_unsupervised(X_np, epochs=4, batch_size=24, seed=142)
    feats2, sp2 = net2.extract_hidden_activity(X_np, batch_size=24)
    assert sp2 < 8.0 and st["mean_spikes"] < 8.0, f"CSDP saturated spikes: {sp2:.2f}"
    assert np.isfinite(feats2).all() and feats2.std() > 1e-4


def test_disjoint_assembly_recruitment_cil_shield():
    """Verify neuron_alloc_temp > 0 concentrates plasticity on uncommitted neurons + cil_ro_hid_shield."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=6,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=2,
        metaplastic_consolidation=True,
        alpha_consol=2.0,
        beta_consol=16.0,
        cil_mode=True,
        cil_drift_free=True,
        neuron_consolidation=True,
        alpha_neuron_consol=0.25,
        beta_neuron_consol=20.0,
        neuron_alloc_temp=2.5,
        cil_ro_hid_shield=True,
        eta_post=0.01,
        eta_ro=0.04,
    )
    net = PAULASpikingNetwork(12, [16], 4, cfg=cfg, learn_hidden=True, hid_init_scale=3.2, seed=77)
    # Mark first half of hidden neurons as strongly consolidated
    net.hidden_layers[0].u_neuron_plast[:8] = 5.0
    net.hidden_layers[0].u_neuron_plast[8:] = 0.0
    w_before_cons = net.hidden_layers[0].u_i_info[:, :8].clone()
    w_before_free = net.hidden_layers[0].u_i_info[:, 8:].clone()

    rng = np.random.default_rng(77)
    xb = torch.from_numpy((rng.random((16, 16, 12)) < 0.25).astype(np.float32))
    yb = torch.from_numpy((np.arange(16) % 4).astype(np.int64))
    for _ in range(5):
        net.train_step_online(xb, yb)

    dw_cons = float((net.hidden_layers[0].u_i_info[:, :8] - w_before_cons).abs().mean().item())
    dw_free = float((net.hidden_layers[0].u_i_info[:, 8:] - w_before_free).abs().mean().item())
    assert dw_free > dw_cons * 5.0, f"Expected uncommitted dw ({dw_free:.5f}) >> consolidated ({dw_cons:.5f})"
    assert torch.isfinite(net.readout_layer.u_i_info).all()


def test_symbolic_assembly_paula_substrate_4way_lesions():
    """Verify SymbolicAssemblyPAULASubstrate masters bigram, nonadj, & merge with causal 4-way lesions."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    T1, C = 16, 10
    pats = []
    for k in range(4):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 4] for i in range(40)], axis=0)
    y_words = np.asarray([i % 4 for i in range(40)], dtype=np.int64)

    # Phrases: Bigram A -> (A+1)%4; NonAdj A -> D -> (A+1)%4; Merge A -> B -> (A+B)%4
    rng = np.random.default_rng(91)
    gram_bi, odd_bi = [], []
    gram_na, odd_na = [], []
    gram_mg, odd_mg = [], []
    for i in range(48):
        a = i % 4
        b_bi = (a + 1) % 4
        c_bi = (a + 2) % 4
        d_mid = int(rng.integers(0, 4))
        b_sec = int((i // 4) % 4)
        c_mg = (a + b_sec) % 4
        c_mg_odd = (c_mg + 1) % 4
        gram_bi.append(np.concatenate([pats[a], pats[b_bi]], axis=0))
        odd_bi.append(np.concatenate([pats[a], pats[c_bi]], axis=0))
        gram_na.append(np.concatenate([pats[a], pats[d_mid], pats[b_bi]], axis=0))
        odd_na.append(np.concatenate([pats[a], pats[d_mid], pats[c_bi]], axis=0))
        gram_mg.append(np.concatenate([pats[a], pats[b_sec], pats[c_mg]], axis=0))
        odd_mg.append(np.concatenate([pats[a], pats[b_sec], pats[c_mg_odd]], axis=0))

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=20, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, seed=91
    )
    sub.train_sensory_unsupervised(X_words, epochs=5, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=4, epochs=15, batch_size=16)
    sub.train_grammar_sequence_unsupervised(np.stack(gram_bi), n_words=2, epochs=12, batch_size=16, update_branches=("adj",))
    sub.train_grammar_sequence_unsupervised(np.stack(gram_na), n_words=3, epochs=12, batch_size=16, update_branches=("ctx",))
    sub.train_grammar_sequence_unsupervised(np.stack(gram_mg), n_words=3, epochs=18, batch_size=16, update_branches=("merge",))

    r_bi = sub.evaluate_grammar_mmn(np.stack(gram_bi)[:16], np.stack(odd_bi)[:16], n_words=2, task_type="bigram")["auroc"]
    r_na = sub.evaluate_grammar_mmn(np.stack(gram_na)[:16], np.stack(odd_na)[:16], n_words=3, task_type="nonadj")["auroc"]
    r_mg = sub.evaluate_grammar_mmn(np.stack(gram_mg)[:16], np.stack(odd_mg)[:16], n_words=3, task_type="merge")["auroc"]
    assert r_bi >= 0.85 and r_na >= 0.85 and r_mg >= 0.85, f"Expected intact >= 0.85, got bi={r_bi:.2f} na={r_na:.2f} mg={r_mg:.2f}"

    # Causal lesions: no_wm_ctx leaves bigram intact while collapsing nonadj & merge
    bi_noctx = sub.evaluate_grammar_mmn(np.stack(gram_bi)[:16], np.stack(odd_bi)[:16], n_words=2, task_type="bigram", lesion_mode="no_wm_ctx")["auroc"]
    na_noctx = sub.evaluate_grammar_mmn(np.stack(gram_na)[:16], np.stack(odd_na)[:16], n_words=3, task_type="nonadj", lesion_mode="no_wm_ctx")["auroc"]
    mg_nomrg = sub.evaluate_grammar_mmn(np.stack(gram_mg)[:16], np.stack(odd_mg)[:16], n_words=3, task_type="merge", lesion_mode="no_merge")["auroc"]
    na_nomrg = sub.evaluate_grammar_mmn(np.stack(gram_na)[:16], np.stack(odd_na)[:16], n_words=3, task_type="nonadj", lesion_mode="no_merge")["auroc"]
    assert bi_noctx >= 0.85 and na_noctx < 0.65, f"no_wm_ctx failed dissociation: bi={bi_noctx:.2f}, na={na_noctx:.2f}"
    assert na_nomrg >= 0.85 and mg_nomrg < 0.65, f"no_merge failed dissociation: na={na_nomrg:.2f}, mg={mg_nomrg:.2f}"

    # Sensory deviant MMN survives WM lesion
    x_dev = X_words[:16].copy()
    x_dev[:, 3:12, :] = x_dev[:, 11:2:-1, :]
    sens_nowm = sub.evaluate_sensory_deviant_mmn(X_words[:16], x_dev, lesion_mode="no_wm", win_start=4, win_end=13)
    assert sens_nowm >= 0.70, f"Expected sensory deviant MMN >= 0.70 under no_wm, got {sens_nowm:.2f}"


def test_retro_rms_norm_and_ro_scale_norm():
    """Verify retro_rms_norm + ro_scale_norm eliminate width dilution on wide hidden layers."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(151)
    xb = torch.from_numpy((rng.random((16, 32, 20)) < 0.12).astype(np.float32))
    yb = torch.from_numpy((np.arange(16) % 4).astype(np.int64))

    cfg384 = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=4,
        retro_rms_norm=True,
        retro_target_rms=0.08,
        ro_scale_norm=True,
        eta_post=0.015,
        eta_ro=0.025,
    )
    cfg640 = PAULASpikingConfig(**vars(cfg384))
    n384 = PAULASpikingNetwork(20, [384], 4, cfg=cfg384, learn_hidden=True, hid_init_scale=4.0, seed=151)
    n640 = PAULASpikingNetwork(20, [640], 4, cfg=cfg640, learn_hidden=True, hid_init_scale=4.0, seed=151)

    st384 = n384.train_step_online(xb, yb)
    st640 = n640.train_step_online(xb, yb)
    assert 0.03 <= st640["hidden_m"] <= 0.15, f"Expected normalized hidden_m in [0.03, 0.15], got {st640['hidden_m']:.4f}"
    assert abs(st640["hidden_m"] - st384["hidden_m"]) < 0.02
    assert torch.isfinite(n640.hidden_layers[0].u_i_info).all()
    assert torch.isfinite(n640.readout_layer.u_i_info).all()


def test_resonant_subthreshold_sfa_paula():
    """Verify sfa_resonant=True runs with Rust sparse drive + symplectic recovery & trains cleanly."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(152)
    T, C = 32, 14
    X_list, y_list = [], []
    for i in range(40):
        cls = i % 2
        x = (rng.random((T, C)) < 0.04).astype(np.float32) * 0.2
        # Rhythmic bursts at period 4 (cls 0) vs period 8 (cls 1)
        period = 4 if cls == 0 else 8
        for t in range(2, T - 2, period):
            x[t : t + 2, cls * 4 : cls * 4 + 4] = 1.0
        X_list.append(x)
        y_list.append(cls)
    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)

    cfg_base = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.30,
        b_base=0.75,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        sfa_enabled=True,
        sfa_inc=0.25,
        sfa_resonant=False,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=4,
        eta_post=0.02,
        eta_ro=0.04,
        use_rust_kernel=True,
    )
    cfg_res = PAULASpikingConfig(**vars(cfg_base))
    cfg_res.sfa_resonant = True
    cfg_res.sfa_res_a = 0.35

    net_base = PAULASpikingNetwork(C, [32], 2, cfg=cfg_base, learn_hidden=True, hid_init_scale=3.8, seed=152)
    net_res = PAULASpikingNetwork(C, [32], 2, cfg=cfg_res, learn_hidden=True, hid_init_scale=3.8, seed=152)
    o_base = net_base.hidden_layers[0].forward_sequence(torch.from_numpy(X_np[:8]))["O_seq"]
    o_res = net_res.hidden_layers[0].forward_sequence(torch.from_numpy(X_np[:8]))["O_seq"]
    assert torch.isfinite(o_res).all()
    assert float(o_res.sum(dim=1).mean().item()) > 0.2
    assert float((o_base - o_res).abs().mean().item()) > 1e-4

    xt, yt = torch.from_numpy(X_np), torch.from_numpy(y_np)
    for _ in range(25):
        net_res.train_step_online(xt, yt)
    acc = float((net_res.predict_scores(X_np).argmax(axis=1) == y_np).mean() * 100.0)
    assert acc >= 85.0, f"Expected resonant PAULA >= 85%, got {acc:.2f}%"


def test_zero_data_sleep_replay_consolidation():
    """Verify sleep_replay_consolidation runs with 0 raw data & keeps unseen columns bit-exact."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(153)
    T, C = 20, 12
    X_list, y_list = [], []
    for cls in range(4):
        for _ in range(16):
            x = (rng.random((T, C)) < 0.08).astype(np.float32) * 0.4
            x[4:8, cls * 2 : cls * 2 + 2] = 1.0
            X_list.append(x)
            y_list.append(cls)
    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)

    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=6,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        metaplastic_consolidation=True,
        alpha_consol=2.5,
        beta_consol=20.0,
        cil_mode=True,
        ro_norm_homeostasis=True,
        cil_drift_free=True,
        beta_col_shield=25.0,
        neuron_consolidation=True,
        alpha_neuron_consol=0.25,
        beta_neuron_consol=20.0,
        eta_post=0.008,
        eta_ro=0.05,
        wd_ro=0.02,
    )
    net = PAULASpikingNetwork(C, [32], 6, cfg=cfg, learn_hidden=True, hid_init_scale=3.5, seed=153)
    net.pretrain_predictive_unsupervised(X_np[:32], epochs=3, batch_size=16, seed=153)

    # Train only on classes 0..3; classes 4..5 remain completely unseen
    xt, yt = torch.from_numpy(X_np), torch.from_numpy(y_np)
    for _ in range(18):
        net.train_step_online(xt, yt)

    w_unseen_before = net.readout_layer.u_i_info[:, 4:].clone()
    st_ro = net.sleep_replay_consolidation(mode="readout_src", n_steps=20, batch_size=16, seed=153)
    assert st_ro["replayed_classes"] == 4.0
    assert float((net.readout_layer.u_i_info[:, 4:] - w_unseen_before).abs().max().item()) == 0.0

    w_unseen_before2 = net.readout_layer.u_i_info[:, 4:].clone()
    st_gen = net.sleep_replay_consolidation(mode="generative_src", n_steps=15, batch_size=16, T_dream=T, seed=154)
    assert st_gen["replayed_classes"] == 4.0
    assert float((net.readout_layer.u_i_info[:, 4:] - w_unseen_before2).abs().max().item()) == 0.0
    assert torch.isfinite(net.hidden_layers[0].u_i_info).all()
    assert torch.isfinite(net.readout_layer.u_i_info).all()


def test_symbolic_relational_zero_shot_and_lesions():
    """Verify SymbolicAssemblyPAULASubstrate HDP-LPL & L_rel zero-shot ABA/ABB transfer + slot-0 lesion."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    T1, C = 16, 12
    pats = []
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 6] for i in range(60)], axis=0)
    y_words = np.asarray([i % 6 for i in range(60)], dtype=np.int64)

    # Train relational rule ABA ONLY on classes {0..3}
    rng = np.random.default_rng(155)
    tr_aba, tr_abb = [], []
    for i in range(48):
        a = i % 4
        b = (a + 1 + int(rng.integers(0, 3))) % 4
        tr_aba.append(np.concatenate([pats[a], pats[b], pats[a]], axis=0))
        tr_abb.append(np.concatenate([pats[a], pats[b], pats[b]], axis=0))

    # Zero-shot test ONLY on unseen held-out classes {4, 5}!
    te_aba, te_abb, te_abc = [], [], []
    for i in range(32):
        a = 4 if (i % 2 == 0) else 5
        b = 5 if a == 4 else 4
        c = 0 if a == 4 else 1  # distinct third symbol so ABC has no repetition
        te_aba.append(np.concatenate([pats[a], pats[b], pats[a]], axis=0))
        te_abb.append(np.concatenate([pats[a], pats[b], pats[b]], axis=0))
        te_abc.append(np.concatenate([pats[a], pats[b], pats[c]], axis=0))

    sub = SymbolicAssemblyPAULASubstrate(
        C,
        h_sens=32,
        n_assemblies=24,
        k_asm=4,
        n_ro_windows=2,
        merge_dim=64,
        max_delay=6,
        n_branches=1,
        use_hdp_lpl=True,
        seed=155,
    )
    sub.train_sensory_unsupervised(X_words, epochs=4, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=6, epochs=14, batch_size=16)
    sub.train_relational_rule_unsupervised(np.stack(tr_aba), n_words=3, rule_name="aba")
    sub.train_relational_rule_unsupervised(np.stack(tr_abb), n_words=3, rule_name="abb")

    r_zs = sub.evaluate_relational_rule_mmn(np.stack(te_aba), np.stack(te_abc), n_words=3, rule_name="aba")
    assert r_zs["auroc"] > 0.90, f"Expected zero-shot ABA vs ABC > 0.90, got {r_zs['auroc']:.3f}"

    r_norel = sub.evaluate_relational_rule_mmn(
        np.stack(te_aba), np.stack(te_abc), n_words=3, lesion_mode="no_rel", rule_name="aba"
    )
    r_nowm = sub.evaluate_relational_rule_mmn(
        np.stack(te_aba), np.stack(te_abc), n_words=3, lesion_mode="no_wm", rule_name="aba"
    )
    assert r_norel["auroc"] == 0.50 and r_nowm["auroc"] == 0.50

    aba_noctx = sub.evaluate_relational_rule_mmn(
        np.stack(te_aba), np.stack(te_abc), n_words=3, lesion_mode="no_wm_ctx", rule_name="aba"
    )["auroc"]
    abb_noctx = sub.evaluate_relational_rule_mmn(
        np.stack(te_abb), np.stack(te_abc), n_words=3, lesion_mode="no_wm_ctx", rule_name="abb"
    )["auroc"]
    assert aba_noctx < 0.60, f"Expected no_wm_ctx to collapse ABA vs ABC, got {aba_noctx:.3f}"
    assert abb_noctx > 0.90, f"Expected no_wm_ctx to preserve ABB vs ABC, got {abb_noctx:.3f}"


def test_rms_matched_kolen_pollack_alignment():
    """Verify kp_rms_matched=True aligns u_i_retro with u_i_info without weight transport."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(161)
    T, C, H, K = 24, 14, 40, 4
    xb = torch.from_numpy((rng.random((24, T, C)) < 0.14).astype(np.float32))
    yb = torch.from_numpy((np.arange(24) % K).astype(np.int64))

    for n_br in (1, 2):
        cfg = PAULASpikingConfig(
            lambda_param=8.0,
            r_base=0.35,
            b_base=0.80,
            homeostatic_r=True,
            ei_shunting=True,
            eligibility_traces=True,
            retrograde_credit="kolen_pollack_retro",
            kp_rms_matched=True,
            local_rms_norm=True,
            n_ro_windows=4,
            n_branches=n_br,
            dendritic_nonlin="bipolar_nmda" if n_br > 1 else "none",
            eta_post=0.04,
            eta_ro=0.05,
            wd_ro=0.05,
            rh_decay=0.30,
        )
        net = PAULASpikingNetwork(C, [32, H], K, cfg=cfg, learn_hidden=True, hid_init_scale=3.5, seed=161)
        w1_0 = net.hidden_layers[1].u_i_info
        if n_br > 1:
            w1_0 = w1_0.view(net.hidden_layers[1].in_dim, net.hidden_layers[1].out_dim, n_br).mean(dim=2)
        hid_cos0 = float(
            F.cosine_similarity(w1_0.reshape(-1), net.hidden_layers[1].u_i_retro.reshape(-1), dim=0).item()
        )
        for _ in range(90):
            net.train_step_online(xb, yb)

        ro_cos = float(
            F.cosine_similarity(
                net.readout_layer.u_i_info.reshape(-1),
                net.readout_layer.u_i_retro.reshape(-1),
                dim=0,
            ).item()
        )
        w1 = net.hidden_layers[1].u_i_info
        if n_br > 1:
            w1 = w1.view(net.hidden_layers[1].in_dim, net.hidden_layers[1].out_dim, n_br).mean(dim=2)
        hid_cos = float(
            F.cosine_similarity(w1.reshape(-1), net.hidden_layers[1].u_i_retro.reshape(-1), dim=0).item()
        )
        assert ro_cos > 0.75, f"Expected readout KP cos > 0.75 (n_br={n_br}), got {ro_cos:.3f}"
        assert hid_cos > 0.75 and hid_cos > hid_cos0 + 0.50, (
            f"Expected hidden KP cos > 0.75 (n_br={n_br}), got {hid_cos0:.3f} -> {hid_cos:.3f}"
        )
        assert torch.isfinite(net.readout_layer.u_i_retro).all()


def test_hlop_paula_orthogonal_subspace_projection():
    """Verify HLOP Sanger extraction produces orthonormal H_sub and suppresses old-task interference."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    rng = np.random.default_rng(162)
    T, C = 20, 16
    # Old task lives purely in first 4 channels
    x_old = np.zeros((32, T, C), dtype=np.float32)
    x_old[:, :, :4] = rng.uniform(0.2, 1.0, size=(32, T, 4)).astype(np.float32)
    x_old_t = torch.from_numpy(x_old)

    cfg = PAULASpikingConfig(
        hlop_subspace_dim=12,
        hlop_eta=0.05,
        hlop_proj_strength=0.85,
        local_rms_norm=False,
    )
    lyr = PAULASpikingLayer(C, 8, cfg=cfg, seed=162)
    st = lyr.consolidate_hlop_subspace(x_old_t, n_new=4, steps=30, batch_size=16)
    assert st["active_dims"] == 4.0 and st["capture_ratio"] > 0.85

    h_act = lyr.H_sub[:4]
    gram = h_act @ h_act.T
    assert float((gram - torch.eye(4)).abs().max().item()) < 1e-4

    # Measure old-task interference before vs after _apply_grad_update orthogonal projection
    x_mean = x_old_t.mean(dim=1)  # [32, C]
    grad_raw = (x_mean.T @ torch.ones((32, 8), dtype=torch.float32)) / 32.0 + 0.1 * torch.ones((C, 8))
    w_before = lyr.u_i_info.clone()
    lyr._apply_grad_update(grad_raw, lr_w=1.0, wd=0.0)
    dw_orth = lyr.u_i_info - w_before
    proj_raw = float((x_mean @ grad_raw).norm().item())
    proj_orth = float((x_mean @ dw_orth).norm().item())
    assert proj_orth < 0.25 * proj_raw, f"Expected HLOP old-task projection < 0.25x raw ({proj_orth:.4f} vs {proj_raw:.4f})"


def test_symbolic_recursive_abba_abab_zero_shot():
    """Verify SymbolicAssemblyPAULASubstrate 4-word recursive ABBA vs ABAB zero-shot & slot lesions."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    T1, C = 16, 12
    pats = []
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 6] for i in range(60)], axis=0)
    y_words = np.asarray([i % 6 for i in range(60)], dtype=np.int64)

    rng = np.random.default_rng(163)
    tr_abba, te_abba, te_abab, te_abcd = [], [], [], []
    for i in range(48):
        a = i % 4
        b = (a + 1 + int(rng.integers(0, 3))) % 4
        tr_abba.append(np.concatenate([pats[a], pats[b], pats[b], pats[a]], axis=0))
    for i in range(32):
        a = 4 if (i % 2 == 0) else 5
        b = 5 if a == 4 else 4
        c = 0 if a == 4 else 1
        d = 2 if a == 4 else 3
        te_abba.append(np.concatenate([pats[a], pats[b], pats[b], pats[a]], axis=0))
        te_abab.append(np.concatenate([pats[a], pats[b], pats[a], pats[b]], axis=0))
        te_abcd.append(np.concatenate([pats[a], pats[b], pats[c], pats[d]], axis=0))

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=24, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, use_hdp_lpl=True, seed=163
    )
    sub.train_sensory_unsupervised(X_words, epochs=4, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=6, epochs=14, batch_size=16)
    sub.train_recursive_rule_unsupervised(np.stack(tr_abba), rule_name="abba")

    r_int = sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abab), rule_name="abba")
    r_abcd = sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abcd), rule_name="abba")
    assert r_int["auroc"] > 0.90 and r_abcd["auroc"] > 0.90
    assert sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abab), lesion_mode="no_rel")["auroc"] == 0.50
    assert sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abab), lesion_mode="no_wm")["auroc"] == 0.50

    r_s0 = sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abab), lesion_mode="no_wm_slot0")
    r_s1 = sub.evaluate_recursive_rule_mmn(np.stack(te_abba), np.stack(te_abab), lesion_mode="no_wm_slot1")
    assert r_s0["mean_r03_gram"] < 0.05 and r_s1["mean_r13_odd"] < 0.05


def test_online_pfc_surprise_gated_rule_switching():
    """Verify cue-free online surprise-gated PFC rule switching beats rigid un-gated adaptation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    T1, C = 16, 12
    pats = []
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 6] for i in range(60)], axis=0)
    y_words = np.asarray([i % 6 for i in range(60)], dtype=np.int64)

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=24, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, use_hdp_lpl=True, seed=164
    )
    sub.train_sensory_unsupervised(X_words, epochs=4, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=6, epochs=14, batch_size=16)

    rng = np.random.default_rng(164)
    stream, p_aba, p_abb = [], [], []
    bl = 30
    for b_idx, rule in enumerate(("aba", "abb", "aba")):
        for _ in range(bl):
            a, b = rng.choice(6, size=2, replace=False)
            seq = [pats[a], pats[b], pats[a]] if rule == "aba" else [pats[a], pats[b], pats[b]]
            stream.append(np.concatenate(seq, axis=0))
    for _ in range(20):
        a, b = rng.choice(6, size=2, replace=False)
        p_aba.append(np.concatenate([pats[a], pats[b], pats[a]], axis=0))
        p_abb.append(np.concatenate([pats[a], pats[b], pats[b]], axis=0))

    res_gated = sub.run_online_rule_switching_stream(
        np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl, surprise_gated=True
    )
    res_rigid = sub.run_online_rule_switching_stream(
        np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl, surprise_gated=False
    )
    assert res_gated["mean_burst_ratio"] > 1.5, f"Expected surprise burst > 1.5, got {res_gated['mean_burst_ratio']:.2f}"
    assert res_gated["switch_trials_to_criterion"][0] < 12
    assert res_gated["block_aurocs"][1] > 0.90
    assert res_gated["mean_ttc"] < res_rigid["mean_ttc"]


def test_ro_cosine_homeo_and_b1_streaming():
    """Verify ro_cosine_homeo preserves readout column norm, kp_cos ~ 1.0, and B=1 streaming works cleanly."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(171)
    T, C, K = 24, 16, 4
    X_list, y_list = [], []
    for i in range(48):
        cls = i % K
        x = (rng.random((T, C)) < 0.04).astype(np.float32) * 0.3
        x[3:9, cls * 4 : cls * 4 + 2] = 1.0
        x[12:18, cls * 4 + 2 : cls * 4 + 4] = 1.0
        X_list.append(x)
        y_list.append(cls)
    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)

    cfg = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="kolen_pollack_retro",
        kp_rms_matched=True,
        ro_cosine_homeo=True,
        ro_cosine_gain=12.0,
        ro_label_smooth=0.05,
        local_rms_norm=True,
        rms_beta=0.99,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        eta_post=0.008,
        eta_ro=0.025,
        eta_delay=0.015,
    )
    net = PAULASpikingNetwork(C, [32], K, cfg=cfg, learn_hidden=True, hid_init_scale=3.8, seed=171)
    xt = torch.from_numpy(X_np)
    yt = torch.from_numpy(y_np)
    for ep in range(6):
        for i in range(len(xt)):
            st = net.train_step_online(xt[i : i + 1], yt[i : i + 1])
            assert np.isfinite(st["acc"]) and np.isfinite(st["spikes"])

    acc = float((net.predict_scores(X_np, batch_size=16).argmax(axis=1) == y_np).mean() * 100.0)
    assert acc >= 85.0, f"Expected B=1 ro_cosine_homeo acc >= 85%, got {acc:.2f}%"
    cn = net.readout_layer.u_i_info.norm(dim=0)
    tgt_n = 0.5 * float(np.sqrt(float(net.readout_layer.in_dim)))
    assert float((cn - tgt_n).abs().max().item()) < 1e-4
    kp_cos = float(
        F.cosine_similarity(
            net.readout_layer.u_i_info.reshape(-1),
            net.readout_layer.u_i_retro.reshape(-1),
            dim=0,
        ).item()
    )
    assert kp_cos > 0.90, f"Expected KP cosine > 0.90 under ro_cosine_homeo, got {kp_cos:.3f}"


def test_boundary_free_auto_hlop_and_auto_sleep():
    """Verify autonomous task-boundary-free HLOP + Sleep triggers solely from internal surprise (0 external hooks)."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(172)
    T, C = 24, 16
    X_list, y_list = [], []
    for cls in range(6):
        for _ in range(32):
            x = (rng.random((T, C)) < 0.04).astype(np.float32) * 0.25
            ch0 = (cls * 2) % C
            ch1 = (cls * 2 + 1) % C
            x[4:10, ch0] = 1.0
            x[12:18, ch1] = 1.0
            X_list.append(x)
            y_list.append(cls)
    X_all = np.stack(X_list, axis=0)
    y_all = np.asarray(y_list, dtype=np.int64)

    cfg = PAULASpikingConfig(
        lambda_param=6.0,
        r_base=0.25,
        b_base=0.70,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="aligned_retro",
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        metaplastic_consolidation=True,
        alpha_consol=2.5,
        beta_consol=16.0,
        cil_mode=True,
        ro_norm_homeostasis=True,
        cil_drift_free=True,
        beta_col_shield=25.0,
        neuron_consolidation=True,
        novelty_recruit_bonus=0.20,
        hlop_subspace_dim=16,
        hlop_eta=0.04,
        hlop_proj_strength=0.85,
        hlop_online_streaming=True,
        hlop_work_dim=4,
        auto_sleep_enabled=True,
        auto_sleep_mode="generative_src",
        auto_sleep_steps=15,
        wake_pred_observer=True,
        eta_pred_aux=0.015,
        surprise_trigger_delta=0.10,
        surprise_min_steps=20,
        surprise_warmup_steps=15,
        eta_post=0.008,
        eta_ro=0.05,
        wd_ro=0.02,
    )
    net = PAULASpikingNetwork(C, [48], 6, cfg=cfg, learn_hidden=True, hid_init_scale=3.2, seed=172)

    # Single flat continual stream: Task 0 -> Task 1 -> Task 2 with ZERO task-boundary calls!
    stream_x, stream_y = [], []
    for tid in range(3):
        tm = (y_all >= 2 * tid) & (y_all < 2 * (tid + 1))
        xt, yt = X_all[tm], y_all[tm]
        for ep in range(12):
            perm = rng.permutation(len(xt))
            for s0 in range(0, len(xt), 16):
                idx = perm[s0 : s0 + 16]
                stream_x.append(xt[idx])
                stream_y.append(yt[idx])

    for xb, yb in zip(stream_x, stream_y):
        net.train_step_online(torch.from_numpy(xb), torch.from_numpy(yb))

    n_trig = len(net.auto_trigger_steps)
    used_dims = int(net.hidden_layers[0]._hlop_used)
    h_act = net.hidden_layers[0].H_sub[:used_dims]
    gram = h_act @ h_act.T
    assert 1 <= n_trig <= 6, f"Expected 1..6 autonomous surprise triggers, got {n_trig} at {net.auto_trigger_steps}"
    assert used_dims >= 4 and float((gram - torch.eye(used_dims)).abs().max().item()) < 1e-4
    acc = float((net.predict_scores(X_all, batch_size=32).argmax(axis=1) == y_all).mean() * 100.0)
    assert acc >= 75.0, f"Expected boundary-free continual acc >= 75%, got {acc:.2f}%"


def test_spiking_stage3_wm_nmda_coincidence_and_lesions():
    """Verify 100% spiking Stage-3 circuit produces real {0,1} spikes, 0-shot ABBA/ABAB, and lesion dissociation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingCognitivePAULACircuit, SymbolicAssemblyPAULASubstrate

    T1, C = 16, 12
    pats = []
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 6] for i in range(60)], axis=0)
    y_words = np.asarray([i % 6 for i in range(60)], dtype=np.int64)

    rng = np.random.default_rng(173)
    tr_abba, te_abba, te_abab, te_abcd = [], [], [], []
    for i in range(40):
        a = i % 4
        b = (a + 1 + int(rng.integers(0, 3))) % 4
        tr_abba.append(np.concatenate([pats[a], pats[b], pats[b], pats[a]], axis=0))
    for i in range(28):
        a = 4 if (i % 2 == 0) else 5
        b = 5 if a == 4 else 4
        c = 0 if a == 4 else 1
        d = 2 if a == 4 else 3
        te_abba.append(np.concatenate([pats[a], pats[b], pats[b], pats[a]], axis=0))
        te_abab.append(np.concatenate([pats[a], pats[b], pats[a], pats[b]], axis=0))
        te_abcd.append(np.concatenate([pats[a], pats[b], pats[c], pats[d]], axis=0))

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=24, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, use_hdp_lpl=True, seed=173
    )
    sub.train_sensory_unsupervised(X_words, epochs=4, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=6, epochs=14, batch_size=16)

    circ = SpikingCognitivePAULACircuit(sub, n_wm_slots=3, t_word=14, seed=173)
    O_sym, O_on = circ.encode_continuous_spike_stream(np.stack(te_abba[:4]), n_words=4)
    trial_out = circ.run_spiking_trial(O_sym, O_on, n_rel=6)
    for k_name in ("O_wm", "O_D", "O_rel", "O_acc_pos", "O_acc_neg"):
        tens = trial_out[k_name]
        assert torch.all((tens == 0.0) | (tens == 1.0)), f"{k_name} must be strictly binary {{0, 1}} spikes"
    assert float(trial_out["O_wm"].sum().item()) > 0.0
    assert float(trial_out["O_D"].sum().item()) > 0.0
    assert float(trial_out["O_rel"].sum().item()) > 0.0

    circ.train_spiking_rule_unsupervised(np.stack(tr_abba), n_words=4, rule_name="abba")
    r_abab = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba")
    r_abcd = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abcd), n_words=4, rule_name="abba")
    assert r_abab["auroc"] > 0.90, f"Expected spiking ABBA vs ABAB > 0.90, got {r_abab['auroc']:.3f}"
    assert r_abcd["auroc"] > 0.90, f"Expected spiking ABBA vs ABCD > 0.90, got {r_abcd['auroc']:.3f}"

    assert circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_wm")["auroc"] == 0.50
    assert circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_nmda_coinc")["auroc"] == 0.50
    r_s0 = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_wm_slot0")
    assert r_s0["r03_gram"] == 0.0 and r_s0["r02_odd"] == 0.0


def test_spiking_pfc_m_stress_rule_switching_no_if_branch():
    """Verify cue-free spiking PFC attractor + continuous M_stress switching outperforms ACC-M_stress lesion."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingCognitivePAULACircuit, SymbolicAssemblyPAULASubstrate

    T1, C = 16, 12
    pats = []
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        pats.append(p)
    X_words = np.stack([pats[i % 6] for i in range(60)], axis=0)
    y_words = np.asarray([i % 6 for i in range(60)], dtype=np.int64)

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=24, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, use_hdp_lpl=True, seed=174
    )
    sub.train_sensory_unsupervised(X_words, epochs=4, batch_size=16)
    sub.train_assemblies_grounded(X_words, y_words, num_classes=6, epochs=14, batch_size=16)
    circ = SpikingCognitivePAULACircuit(sub, n_wm_slots=3, t_word=14, seed=174)

    rng = np.random.default_rng(174)
    stream, p_aba, p_abb = [], [], []
    bl = 30
    for rule in ("aba", "abb", "aba"):
        for _ in range(bl):
            a, b = rng.choice(6, size=2, replace=False)
            seq = [pats[a], pats[b], pats[a]] if rule == "aba" else [pats[a], pats[b], pats[b]]
            stream.append(np.concatenate(seq, axis=0))
    for _ in range(18):
        a, b = rng.choice(6, size=2, replace=False)
        p_aba.append(np.concatenate([pats[a], pats[b], pats[a]], axis=0))
        p_abb.append(np.concatenate([pats[a], pats[b], pats[b]], axis=0))

    res_intact = circ.run_spiking_rule_switching_stream(
        np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl
    )
    res_lesion = circ.run_spiking_rule_switching_stream(
        np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl, lesion_mode="no_acc_m_stress"
    )
    assert res_intact["mean_burst_ratio"] > 1.3, f"Expected ACC spike burst > 1.3, got {res_intact['mean_burst_ratio']:.2f}"
    assert res_intact["block_aurocs"][1] > 0.85, f"Expected post-switch block AUROC > 0.85, got {res_intact['block_aurocs']}"
    assert res_intact["mean_post_switch_auroc"] > res_lesion["mean_post_switch_auroc"]
    assert res_intact["mean_m_stress"] > 0.02 and res_lesion["mean_m_stress"] == 0.0


def test_calibrated_spiking_stage3_noisy_assemblies_no_abcd_inversion():
    """Verify calibrated_spiking=True resolves ABCD inversion on ~60% noisy assemblies with real {0,1} spikes."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingCognitivePAULACircuit, SymbolicAssemblyPAULASubstrate

    T1, C = 16, 16
    pats = []
    # Base patterns sharing 1 distract/overlap channel to stress-test cross-token false coincidence (~60% purity)
    for k in range(6):
        p = np.zeros((T1, C), dtype=np.float32)
        p[2:7, (2 * k) % C] = 1.0
        p[7:12, (2 * k + 1) % C] = 1.0
        p[4:10, 14 + (k % 2)] = 0.75  # shared speaker-style distractor band
        pats.append(p)
    rng = np.random.default_rng(181)
    X_words, y_words = [], []
    for i in range(96):
        c_id = i % 6
        x = pats[c_id] + (rng.random((T1, C)) < 0.08).astype(np.float32) * 0.6
        X_words.append(x.astype(np.float32))
        y_words.append(c_id)
    X_words_np = np.stack(X_words, axis=0)

    def _noisy(d_id: int) -> np.ndarray:
        return (pats[d_id] + (rng.random((T1, C)) < 0.12).astype(np.float32) * 0.7).astype(np.float32)

    tr_abba, te_abba, te_abab, te_abcd = [], [], [], []
    for i in range(48):
        a = i % 4
        b = (a + 1 + int(rng.integers(0, 3))) % 4
        tr_abba.append(np.concatenate([_noisy(a), _noisy(b), _noisy(b), _noisy(a)], axis=0))
    for i in range(28):
        a = 4 if (i % 2 == 0) else 5
        b = 5 if a == 4 else 4
        c = 0 if a == 4 else 1
        d = 2 if a == 4 else 3
        te_abba.append(np.concatenate([_noisy(a), _noisy(b), _noisy(b), _noisy(a)], axis=0))
        te_abab.append(np.concatenate([_noisy(a), _noisy(b), _noisy(a), _noisy(b)], axis=0))
        te_abcd.append(np.concatenate([_noisy(a), _noisy(b), _noisy(c), _noisy(d)], axis=0))

    sub = SymbolicAssemblyPAULASubstrate(
        C, h_sens=32, n_assemblies=24, k_asm=4, n_ro_windows=2, merge_dim=64, max_delay=6, n_branches=1, use_hdp_lpl=True, seed=181
    )
    sub.train_sensory_unsupervised(X_words_np, epochs=5, batch_size=16)
    sub.train_assemblies_unsupervised(X_words_np, epochs=10, batch_size=16, jitter=1, seed=181)

    circ = SpikingCognitivePAULACircuit(
        sub, n_wm_slots=3, t_word=14, calibrated_spiking=True, nmda_noise_floor=1.15, rel_lat_inh=0.28, seed=181
    )
    O_sym, O_on = circ.encode_continuous_spike_stream(np.stack(te_abba[:4]), n_words=4)
    tr = circ.run_spiking_trial(O_sym, O_on, n_rel=6)
    for k_name in ("O_wm", "O_D", "O_rel", "O_acc_pos", "O_acc_neg"):
        tens = tr[k_name]
        assert torch.all((tens == 0.0) | (tens == 1.0)), f"{k_name} must remain strictly binary {{0, 1}}"

    circ.train_spiking_rule_unsupervised(np.stack(tr_abba), n_words=4, rule_name="abba")
    r_abab = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba")
    r_abcd = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abcd), n_words=4, rule_name="abba")
    assert r_abab["auroc"] > 0.85, f"Expected calibrated ABBA vs ABAB > 0.85, got {r_abab['auroc']:.3f}"
    assert r_abcd["auroc"] > 0.85, f"Expected calibrated ABBA vs ABCD > 0.85 (no inversion), got {r_abcd['auroc']:.3f}"

    assert circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_wm")["auroc"] == 0.50
    assert circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_nmda_coinc")["auroc"] == 0.50
    r_s0 = circ.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba", lesion_mode="no_wm_slot0")
    assert r_s0["r03_gram"] == 0.0 and r_s0["r02_odd"] == 0.0

    # Cue-free switching check
    stream, p_aba, p_abb = [], [], []
    bl = 30
    for rule in ("aba", "abb", "aba"):
        for _ in range(bl):
            a, b = rng.choice(6, size=2, replace=False)
            seq = [_noisy(a), _noisy(b), _noisy(a)] if rule == "aba" else [_noisy(a), _noisy(b), _noisy(b)]
            stream.append(np.concatenate(seq, axis=0))
    for _ in range(18):
        a, b = rng.choice(6, size=2, replace=False)
        p_aba.append(np.concatenate([_noisy(a), _noisy(b), _noisy(a)], axis=0))
        p_abb.append(np.concatenate([_noisy(a), _noisy(b), _noisy(b)], axis=0))
    res_in = circ.run_spiking_rule_switching_stream(np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl)
    res_les = circ.run_spiking_rule_switching_stream(
        np.stack(stream), np.stack(p_aba), np.stack(p_abb), ("aba", "abb", "aba"), bl, lesion_mode="no_acc_m_stress"
    )
    assert res_in["block_aurocs"][1] > 0.80 and res_in["mean_post_switch_auroc"] > res_les["mean_post_switch_auroc"]

    # Also verify Földiák E-I decorrelation + flat_sdr=True emits strict {0,1} spikes and resolves ABCD inversion
    sub_sdr = SymbolicAssemblyPAULASubstrate(
        C,
        h_sens=32,
        n_assemblies=48,
        k_asm=8,
        n_ro_windows=2,
        merge_dim=64,
        max_delay=6,
        n_branches=1,
        use_hdp_lpl=True,
        use_ei_decorr=True,
        flat_sdr=True,
        seed=181,
    )
    sub_sdr.train_sensory_unsupervised(X_words_np, epochs=5, batch_size=16)
    sub_sdr.train_assemblies_unsupervised(X_words_np, epochs=10, batch_size=16, jitter=1, seed=181)
    circ_sdr = SpikingCognitivePAULACircuit(
        sub_sdr, n_wm_slots=3, t_word=14, calibrated_spiking=True, nmda_noise_floor=1.2, rel_lat_inh=0.28, seed=181
    )
    O_sym_s, O_on_s = circ_sdr.encode_continuous_spike_stream(np.stack(te_abba[:4]), n_words=4)
    tr_s = circ_sdr.run_spiking_trial(O_sym_s, O_on_s, n_rel=6)
    for k_name in ("O_wm", "O_D", "O_rel", "O_acc_pos", "O_acc_neg"):
        tens = tr_s[k_name]
        assert torch.all((tens == 0.0) | (tens == 1.0)), f"SDR {k_name} must remain strictly binary {{0, 1}}"
    circ_sdr.train_spiking_rule_unsupervised(np.stack(tr_abba), n_words=4, rule_name="abba")
    r_sdr_abab = circ_sdr.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abab), n_words=4, rule_name="abba")
    r_sdr_abcd = circ_sdr.evaluate_spiking_rule_mmn(np.stack(te_abba), np.stack(te_abcd), n_words=4, rule_name="abba")
    assert r_sdr_abab["auroc"] > 0.85, f"Expected Földiák E-I SDR ABBA vs ABAB > 0.85, got {r_sdr_abab['auroc']:.3f}"
    assert r_sdr_abcd["auroc"] > 0.85, f"Expected Földiák E-I SDR ABBA vs ABCD > 0.85, got {r_sdr_abcd['auroc']:.3f}"


def test_multiview_eidecorr_unsupervised_assemblies_zero_labels():
    """Verify multi-view E-I decorrelated unsupervised assembly learning achieves >75% purity across pitch/time shifts."""
    pytest.importorskip("torch")
    from frontier_lab.exp10c_symbolic_assembly_grammar import _diagnostic_assembly_purity
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    rng = np.random.default_rng(182)
    T1, C, K = 18, 24, 6
    X_list, y_list = [], []
    for i in range(144):
        cls = i % K
        pitch_sh = int(rng.integers(-2, 3))
        t_sh = int(rng.integers(-1, 2))
        x = (rng.random((T1, C)) < 0.03).astype(np.float32) * 0.3
        c0 = int(np.clip(2 + cls * 3 + pitch_sh, 0, C - 2))
        t0 = int(np.clip(3 + t_sh, 0, T1 - 8))
        x[t0 : t0 + 4, c0 : c0 + 2] = 1.0
        c1 = int(np.clip(c0 + 2, 0, C - 2))
        x[t0 + 4 : t0 + 8, c1 : c1 + 2] = 1.0
        X_list.append(x)
        y_list.append(cls)
    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)

    sub = SymbolicAssemblyPAULASubstrate(
        C,
        h_sens=48,
        n_assemblies=24,
        k_asm=4,
        n_ro_windows=2,
        max_delay=6,
        n_branches=2,
        use_hdp_lpl=True,
        use_resonant_sens=True,
        use_ei_decorr=True,
        seed=182,
    )
    sub.train_sensory_unsupervised(X_np, epochs=5, batch_size=24)
    sub.train_assemblies_unsupervised(
        X_np,
        epochs=14,
        batch_size=24,
        jitter=2,
        multiview_contrastive=True,
        freq_shift=2,
        chan_drop=0.08,
        neg_repel=0.20,
        seed=182,
    )
    pur = _diagnostic_assembly_purity(sub, X_np, y_np)
    S_w = sub.encode_sequence_assemblies(X_np, n_words=1, batch_size=24)[0]
    active_asm = int((S_w.argmax(dim=1).bincount(minlength=sub.n_assemblies) > 0).sum().item())
    assert pur > 75.0, f"Expected multi-view EI-decorr 0%-label purity > 75%, got {pur:.2f}%"
    assert active_asm >= 6, f"Expected >= 6 distinct active assemblies, got {active_asm}"


def test_local_synaptic_scaling_homeostasis_anchors_rate():
    """Verify synaptic_scaling_homeo keeps hidden firing rate anchored near f_target under kp_rms_matched."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    rng = np.random.default_rng(183)
    T, C, K = 30, 16, 4
    X_list, y_list = [], []
    for i in range(48):
        cls = i % K
        x = (rng.random((T, C)) < 0.08).astype(np.float32) * 0.5
        x[4:10, cls * 4 : cls * 4 + 2] = 1.2
        x[15:21, cls * 4 + 2 : cls * 4 + 4] = 1.2
        X_list.append(x)
        y_list.append(cls)
    xt = torch.from_numpy(np.stack(X_list, axis=0))
    yt = torch.from_numpy(np.asarray(y_list, dtype=np.int64))

    cfg = PAULASpikingConfig(
        lambda_param=8.0,
        r_base=0.35,
        b_base=0.80,
        c=3,
        max_delay=8,
        homeostatic_r=True,
        f_target=0.085,
        k_homeo=2.5,
        synaptic_scaling_homeo=True,
        syn_scale_eta=0.04,
        ei_shunting=True,
        eligibility_traces=True,
        retrograde_credit="kolen_pollack_retro",
        kp_rms_matched=True,
        local_rms_norm=True,
        n_ro_windows=4,
        n_branches=2,
        dendritic_nonlin="bipolar_nmda",
        eta_post=0.02,
        eta_ro=0.03,
        eta_delay=0.04,
    )
    net = PAULASpikingNetwork(C, [32], K, cfg=cfg, learn_hidden=True, hid_init_scale=4.0, seed=183)
    sp_hist = []
    for _ in range(35):
        st = net.train_step_online(xt, yt)
        sp_hist.append(st["spikes"])
    assert torch.isfinite(net.hidden_layers[0].u_i_info).all()
    assert torch.isfinite(net.readout_layer.u_i_retro).all()
    assert sp_hist[-1] < 6.0, f"Expected anchored hidden spikes < 6.0, got {sp_hist[-1]:.2f}"
    kp_cos = float(
        F.cosine_similarity(
            net.readout_layer.u_i_info.reshape(-1),
            net.readout_layer.u_i_retro.reshape(-1),
            dim=0,
        ).item()
    )
    assert kp_cos > 0.85, f"Expected kp_cos > 0.85 with synaptic_scaling_homeo, got {kp_cos:.3f}"


def _make_synthetic_sdr_vocab(rng: np.random.Generator, n_items: int = 6, A: int = 48, k_asm: int = 6, n_per_item: int = 32):
    """Create disjoint noisy binary SDR clusters for unit testing spiking hippocampal graphs."""
    import torch

    S_all = []
    by_item: list[np.ndarray] = []
    offset = 0
    for c in range(n_items):
        base = np.zeros(A, dtype=np.float32)
        base[c * k_asm : (c + 1) * k_asm] = 1.0
        idxs = []
        for _ in range(n_per_item):
            s = base.copy()
            # 1 bit flip noise while keeping exact k_asm SDR count
            drop_i = int(rng.integers(c * k_asm, (c + 1) * k_asm))
            add_i = int(rng.integers(0, A))
            s[drop_i] = 0.0
            s[add_i] = 1.0
            S_all.append(s)
            idxs.append(offset)
            offset += 1
        by_item.append(np.asarray(idxs, dtype=np.int64))
    return torch.from_numpy(np.stack(S_all, axis=0)), by_item


def test_spiking_hippocampal_paula_transitive_inference_and_swr_sleep():
    """Verify binary spiking CA3 replay, latency-distance scaling, causal lesions, and 0%-data SWR sleep."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingHippocampalPAULAGraph, SymbolicAssemblyPAULASubstrate

    A, k_asm, N_items = 48, 6, 6
    rng = np.random.default_rng(191)
    S_te, by_item = _make_synthetic_sdr_vocab(rng, n_items=N_items, A=A, k_asm=k_asm, n_per_item=36)

    sub = SymbolicAssemblyPAULASubstrate(16, h_sens=16, n_assemblies=A, k_asm=k_asm, flat_sdr=True, seed=191)
    hp = SpikingHippocampalPAULAGraph(sub, stop_thresh=0.63, seed=191)
    chain = [0, 1, 2, 3, 4, 5]
    Su = [S_te[by_item[chain[i]]] for i in range(N_items - 1)]
    Sv = [S_te[by_item[chain[i + 1]]] for i in range(N_items - 1)]
    hp.train_adjacent_pairs_online(Su, Sv, epochs=40, n_per_pair=32, peer_cleanup=True, seed=191)

    rb = hp.run_algebraic_replay_batch(S_te[by_item[0][:8]], S_te[by_item[4][:8]], n_hops=5)
    assert torch.all((rb["O_ca3"] == 0.0) | (rb["O_ca3"] == 1.0)), "O_ca3 must stay strictly binary {0, 1}"
    assert torch.all((rb["O_stop"] == 0.0) | (rb["O_stop"] == 1.0)), "O_stop must stay strictly binary {0, 1}"

    alg = hp.evaluate_transitive_chain(S_te, by_item, chain, mode="algebraic", n_hops=5, n_q=28, seed=191)
    assert alg["non_adj_acc"] > 85.0, f"Expected Algebraic non_adj_acc > 85%, got {alg['non_adj_acc']:.1f}%"
    assert alg["interior_acc"] > 85.0, f"Expected Algebraic interior_acc > 85%, got {alg['interior_acc']:.1f}%"
    assert alg["d4_lat"] > alg["d1_lat"] + 1.5, f"Expected linear replay latency scaling d4_lat({alg['d4_lat']:.2f}) > d1_lat({alg['d1_lat']:.2f})+1.5"

    # Offline SWR sleep (0% stored data)
    ctrl = hp.evaluate_transitive_chain(S_te, by_item, chain, mode="control_1step", n_hops=5, n_q=28, seed=191)
    hp.consolidate_swr_sleep(epochs=42, n_ripples=160, n_hops=5, seed=191)
    gs = hp.run_geometric_1step_batch(S_te[by_item[0][:8]], S_te[by_item[4][:8]], use_sr=True)
    assert torch.all((gs["O_sr"] == 0.0) | (gs["O_sr"] == 1.0)), "O_sr must stay strictly binary {0, 1}"
    geom = hp.evaluate_transitive_chain(S_te, by_item, chain, mode="geometric", n_hops=5, n_q=28, seed=191)
    assert geom["non_adj_acc"] > 85.0, f"Expected SWR Geometric non_adj_acc > 85%, got {geom['non_adj_acc']:.1f}%"
    assert ctrl["non_adj_acc"] < 60.0, f"Expected 1-step Control without sleep < 60%, got {ctrl['non_adj_acc']:.1f}%"

    # Causal lesions must drop performance cleanly
    l_stdp = hp.evaluate_transitive_chain(S_te, by_item, chain, mode="algebraic", n_hops=5, n_q=20, lesion_mode="no_stdp_fwd", seed=191)
    l_nmda = hp.evaluate_transitive_chain(S_te, by_item, chain, mode="algebraic", n_hops=5, n_q=20, lesion_mode="no_goal_nmda", seed=191)
    assert l_stdp["non_adj_acc"] == 50.0 and l_nmda["non_adj_acc"] == 50.0


def test_spiking_hippocampal_paula_disjoint_bridge_stitching():
    """Verify zero-retraining cross-chain insight after observing a single bridge edge (C -> D)."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingHippocampalPAULAGraph, SymbolicAssemblyPAULASubstrate

    A, k_asm, N_items = 48, 6, 6
    rng = np.random.default_rng(192)
    S_te, by_item = _make_synthetic_sdr_vocab(rng, n_items=N_items, A=A, k_asm=k_asm, n_per_item=36)

    sub = SymbolicAssemblyPAULASubstrate(16, h_sens=16, n_assemblies=A, k_asm=k_asm, flat_sdr=True, seed=192)
    hp = SpikingHippocampalPAULAGraph(sub, stop_thresh=0.63, seed=192)

    # Disjoint chains: (0->1->2) and (3->4->5)
    disj_edges = [(0, 1), (1, 2), (3, 4), (4, 5)]
    hp.train_adjacent_pairs_online(
        [S_te[by_item[u]] for u, _ in disj_edges],
        [S_te[by_item[v]] for _, v in disj_edges],
        epochs=40,
        n_per_pair=32,
        peer_cleanup=True,
        seed=192,
    )

    def _cross_acc(mode: str) -> float:
        accs = []
        for i in (0, 1, 2):
            for j in (3, 4, 5):
                if i == 2 and j == 3:
                    continue
                ui = rng.choice(by_item[i], size=24, replace=True)
                vi = rng.choice(by_item[j], size=24, replace=True)
                if mode == "algebraic":
                    sf = hp.run_algebraic_replay_batch(S_te[ui], S_te[vi], n_hops=5)["hit_score"]
                    sr = hp.run_algebraic_replay_batch(S_te[vi], S_te[ui], n_hops=5)["hit_score"]
                else:
                    sf = hp.run_geometric_1step_batch(S_te[ui], S_te[vi], use_sr=True)["score"]
                    sr = hp.run_geometric_1step_batch(S_te[vi], S_te[ui], use_sr=True)["score"]
                accs.append(float(((sf > sr).to(torch.float32) + 0.5 * (sf == sr).to(torch.float32)).mean().item()) * 100.0)
        return float(np.mean(accs))

    before_alg = _cross_acc("algebraic")
    assert before_alg < 65.0, f"Expected pre-bridge cross-chain ~chance (<65%), got {before_alg:.1f}%"

    # Expose ONLY single bridge (2 -> 3), ZERO retraining of Chain 1 or Chain 2
    hp.train_adjacent_pairs_online(
        [S_te[by_item[2]]],
        [S_te[by_item[3]]],
        epochs=20,
        n_per_pair=32,
        peer_cleanup=True,
        update_stop=True,
        reset=False,
        seed=192,
    )
    after_alg = _cross_acc("algebraic")
    hp.consolidate_swr_sleep(epochs=42, n_ripples=160, n_hops=5, seed=192)
    after_geom = _cross_acc("geometric")
    assert after_alg > 80.0, f"Expected post-bridge Algebraic > 80%, got {after_alg:.1f}%"
    assert after_geom > 80.0, f"Expected post-bridge SWR Geometric > 80%, got {after_geom:.1f}%"


def test_spiking_hippocampal_paula_2d_tree_desirability_routing():
    """Verify reverse VTE desirability relaxation solves 2D Depth-3 tree reachability and bifurcation routing."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingHippocampalPAULAGraph, SymbolicAssemblyPAULASubstrate

    A, k_asm, N_items = 56, 6, 7
    rng = np.random.default_rng(193)
    S_te, by_item = _make_synthetic_sdr_vocab(rng, n_items=N_items, A=A, k_asm=k_asm, n_per_item=36)

    sub = SymbolicAssemblyPAULASubstrate(16, h_sens=16, n_assemblies=A, k_asm=k_asm, flat_sdr=True, seed=193)
    hp = SpikingHippocampalPAULAGraph(sub, seed=193)
    tree_edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
    hp.train_adjacent_pairs_online(
        [S_te[by_item[u]] for u, _ in tree_edges],
        [S_te[by_item[v]] for _, v in tree_edges],
        epochs=55,
        n_per_pair=32,
        peer_cleanup=False,
        train_reverse=True,
        seed=193,
    )

    refs = []
    for d in range(N_items):
        r = S_te[by_item[d]].mean(dim=0)
        refs.append(r / (r.norm() + 1e-8))

    reach = {(0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (1, 3), (1, 4), (2, 5), (2, 6)}
    pos_sc, neg_sc = [], []
    for u in range(N_items):
        for v in range(N_items):
            if u == v:
                continue
            su = S_te[rng.choice(by_item[u], size=20, replace=True)]
            sv = S_te[rng.choice(by_item[v], size=20, replace=True)]
            rel = hp.relax_backward_desirability(sv, n_sweeps=2, n_hops=3, seed=193)
            assert torch.all((rel["O_rev"] == 0.0) | (rel["O_rev"] == 1.0)), "O_rev must stay binary {0, 1}"
            sc = (su * rel["Z_des"]).sum(dim=1).cpu().numpy()
            if (u, v) in reach:
                pos_sc.append(sc)
            else:
                neg_sc.append(sc)
    auroc = SymbolicAssemblyPAULASubstrate._binary_auroc(np.concatenate(pos_sc), np.concatenate(neg_sc))
    assert auroc > 0.92, f"Expected 2D Tree reachability AUROC > 0.92, got {auroc:.3f}"

    def _eval_routing(no_rev: bool = False):
        h1_accs, lf_accs = [], []
        for leaf, mid in [(3, 1), (4, 1), (5, 2), (6, 2)]:
            su = S_te[rng.choice(by_item[0], size=28, replace=True)]
            sv = S_te[rng.choice(by_item[leaf], size=28, replace=True)]
            rel = hp.relax_backward_desirability(
                sv,
                n_sweeps=2,
                n_hops=3,
                lesion_mode=("no_bwd_desirability" if no_rev else None),
                seed=193,
            )
            pl = hp.plan_goal_directed_rollout(su, sv, rel["Z_des"], max_hops=3, seed=193)
            assert torch.all((pl["O_plan"] == 0.0) | (pl["O_plan"] == 1.0)), "O_plan must stay binary {0, 1}"
            s1 = (pl["O_plan"][:, 0] * refs[1]).sum(dim=1)
            s2 = (pl["O_plan"][:, 0] * refs[2]).sum(dim=1)
            win = (s1 > s2) if mid == 1 else (s2 > s1)
            h1_accs.append(float((win.to(torch.float32) + 0.5 * (s1 == s2).to(torch.float32)).mean().item()) * 100.0)
            lf_accs.append(float((pl["hit_hop"] <= 2.0).to(torch.float32).mean().item()) * 100.0)
        return float(np.mean(h1_accs)), float(np.mean(lf_accs))

    h1_int, lf_int = _eval_routing(no_rev=False)
    h1_nr, _ = _eval_routing(no_rev=True)
    assert h1_int > 90.0, f"Expected 2D Tree hop1_route > 90%, got {h1_int:.1f}%"
    assert lf_int > 85.0, f"Expected 2D Tree leaf_arrive > 85%, got {lf_int:.1f}%"
    assert h1_nr < 65.0, f"Expected no_bwd_desirability lesion hop1_route < 65%, got {h1_nr:.1f}%"


def test_spiking_hippocampal_paula_shortest_path_and_tolman_detour():
    """Verify optimal shortest-path routing, Tolman zero-shot detouring, and causal lesions across symmetric orientations."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SpikingHippocampalPAULAGraph, SymbolicAssemblyPAULASubstrate

    A, k_asm, N_items = 48, 6, 6
    rng = np.random.default_rng(194)
    S_te, by_item = _make_synthetic_sdr_vocab(rng, n_items=N_items, A=A, k_asm=k_asm, n_per_item=36)

    sub = SymbolicAssemblyPAULASubstrate(16, h_sens=16, n_assemblies=A, k_asm=k_asm, flat_sdr=True, seed=194)

    refs = []
    for d in range(N_items):
        r = S_te[by_item[d]].mean(dim=0)
        refs.append(r / (r.norm() + 1e-8))

    metrics: dict[str, list[float]] = {
        "open_ps": [],
        "open_arr": [],
        "open_h": [],
        "blks_pl": [],
        "blks_arr": [],
        "blks_h": [],
        "blkl_ps": [],
        "blkb_arr": [],
        "norev_ps": [],
        "nonmda_ps": [],
        "nofwd_arr": [],
        "noobs_pl": [],
    }

    for oi, (short_n, (b0, b1, b2)) in enumerate([(1, (2, 3, 4)), (2, (1, 3, 4))]):
        hp = SpikingHippocampalPAULAGraph(sub, seed=194 + oi)
        edges = [(0, short_n), (short_n, 5), (0, b0), (b0, b1), (b1, b2), (b2, 5)]
        hp.train_adjacent_pairs_online(
            [S_te[by_item[u]] for u, _ in edges],
            [S_te[by_item[v]] for _, v in edges],
            epochs=55,
            n_per_pair=32,
            peer_cleanup=False,
            train_reverse=True,
            seed=194 + oi,
        )

        def _eval_diam(block=(), rev_lesion=None, plan_lesion=None):
            su = S_te[rng.choice(by_item[0], size=36, replace=True)]
            sg = S_te[rng.choice(by_item[5], size=36, replace=True)]
            ov = [S_te[rng.choice(by_item[b], size=36, replace=True)] for b in block]
            rel = hp.relax_backward_desirability(
                sg, obs_list=ov, n_sweeps=3, n_hops=5, lesion_mode=rev_lesion, seed=194 + oi
            )
            pl = hp.plan_goal_directed_rollout(
                su, sg, rel["Z_des"], obs_list=ov, max_hops=5, lesion_mode=plan_lesion, seed=194 + oi
            )
            assert torch.all((rel["O_rev"] == 0.0) | (rel["O_rev"] == 1.0)), "O_rev must stay binary {0, 1}"
            assert torch.all((pl["O_plan"] == 0.0) | (pl["O_plan"] == 1.0)), "O_plan must stay binary {0, 1}"
            sS = (pl["O_plan"][:, 0] * refs[short_n]).sum(dim=1)
            sL = (pl["O_plan"][:, 0] * refs[b0]).sum(dim=1)
            pS = float(((sS > sL).to(torch.float32) + 0.5 * (sS == sL).to(torch.float32)).mean().item()) * 100.0
            arr = float((pl["hit_hop"] <= 5.0).to(torch.float32).mean().item()) * 100.0
            vh = pl["hit_hop"][pl["hit_hop"] <= 5.0]
            mh = float(vh.mean().item()) if len(vh) > 0 else 6.0
            return pS, 100.0 - pS, arr, mh

        op = _eval_diam()
        bs = _eval_diam(block=(short_n,))
        bl = _eval_diam(block=(b0,))
        bb = _eval_diam(block=(short_n, b0))
        nr = _eval_diam(rev_lesion="no_bwd_desirability")
        nn = _eval_diam(plan_lesion="no_nmda_gate")
        nf = _eval_diam(plan_lesion="no_stdp_fwd")
        no = _eval_diam(block=(short_n,), rev_lesion="no_obs_gaba", plan_lesion="no_obs_gaba")

        metrics["open_ps"].append(op[0])
        metrics["open_arr"].append(op[2])
        metrics["open_h"].append(op[3])
        metrics["blks_pl"].append(bs[1])
        metrics["blks_arr"].append(bs[2])
        metrics["blks_h"].append(bs[3])
        metrics["blkl_ps"].append(bl[0])
        metrics["blkb_arr"].append(bb[2])
        metrics["norev_ps"].append(nr[0])
        metrics["nonmda_ps"].append(nn[0])
        metrics["nofwd_arr"].append(nf[2])
        metrics["noobs_pl"].append(no[1])

    avg = {k: float(np.mean(v)) for k, v in metrics.items()}
    assert avg["open_ps"] > 90.0, f"Expected Diamond_Open P(Short) > 90%, got {avg['open_ps']:.1f}%"
    assert avg["open_arr"] > 85.0, f"Expected Diamond_Open Arrive_G > 85%, got {avg['open_arr']:.1f}%"
    assert avg["open_h"] <= 2.2, f"Expected Diamond_Open mean_hops <= 2.2, got {avg['open_h']:.2f}"

    assert avg["blks_pl"] > 85.0, f"Expected Diamond_BlockShort P(Long) > 85%, got {avg['blks_pl']:.1f}%"
    assert avg["blks_arr"] > 80.0, f"Expected Diamond_BlockShort Arrive_G > 80%, got {avg['blks_arr']:.1f}%"
    assert avg["blks_h"] >= 3.2, f"Expected Diamond_BlockShort mean_hops >= 3.2, got {avg['blks_h']:.2f}"

    assert avg["blkl_ps"] > 90.0, f"Expected Diamond_BlockLong P(Short) > 90%, got {avg['blkl_ps']:.1f}%"
    assert avg["blkb_arr"] < 20.0, f"Expected Diamond_BlockBoth Arrive_G < 20%, got {avg['blkb_arr']:.1f}%"

    assert 35.0 <= avg["norev_ps"] <= 65.0, f"Expected no_bwd_desirability ~50%, got {avg['norev_ps']:.1f}%"
    assert 35.0 <= avg["nonmda_ps"] <= 65.0, f"Expected no_nmda_gate ~50%, got {avg['nonmda_ps']:.1f}%"
    assert avg["nofwd_arr"] == 0.0, f"Expected no_stdp_fwd Arrive_G == 0%, got {avg['nofwd_arr']:.1f}%"
    assert avg["noobs_pl"] < 25.0, f"Expected no_obs_gaba BlockShort P(Long) < 25%, got {avg['noobs_pl']:.1f}%"


def test_lcne_boundary_free_variable_task_sizes():
    """Verify Model-H LC-NE spiking novelty neuron + live-weight sleep handle variable task sizes cleanly."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingNetwork

    T, C = 28, 18
    for split_seed, splits in ((175, [[0], [1, 2, 3], [4, 5]]), (176, [[0, 1, 2, 3], [4], [5]])):
        rng = np.random.default_rng(split_seed)
        X_list, y_list = [], []
        for cls in range(6):
            for _ in range(16):
                x = (rng.random((T, C)) < 0.04).astype(np.float32) * 0.25
                x[3:10, cls * 3 : cls * 3 + 3] = 1.0
                x[14:21, (cls * 3 + 1) % C : (cls * 3 + 1) % C + 2] = 1.0
                X_list.append(x)
                y_list.append(cls)
        X_all = np.stack(X_list, axis=0)
        y_all = np.asarray(y_list, dtype=np.int64)

        cfg = PAULASpikingConfig(
            lambda_param=6.0,
            r_base=0.25,
            b_base=0.70,
            c=3,
            max_delay=8,
            homeostatic_r=True,
            ei_shunting=True,
            eligibility_traces=True,
            retrograde_credit="aligned_retro",
            local_rms_norm=True,
            n_ro_windows=4,
            n_branches=2,
            dendritic_nonlin="bipolar_nmda",
            metaplastic_consolidation=True,
            alpha_consol=2.5,
            beta_consol=18.0,
            cil_mode=True,
            ro_norm_homeostasis=True,
            cil_drift_free=True,
            beta_col_shield=25.0,
            neuron_consolidation=True,
            alpha_neuron_consol=0.25,
            beta_neuron_consol=18.0,
            hlop_subspace_dim=16,
            hlop_eta=0.04,
            hlop_proj_strength=0.80,
            hlop_online_streaming=True,
            auto_sleep_enabled=True,
            auto_sleep_mode="readout_src",
            auto_sleep_steps=20,
            eta_post=0.008,
            eta_ro=0.05,
            wd_ro=0.02,
        )
        net = PAULASpikingNetwork(C, [48], 6, cfg=cfg, learn_hidden=True, hid_init_scale=3.2, seed=split_seed)
        assert not hasattr(net, "_sleep_anchor_w")

        for clist in splits:
            tm = np.isin(y_all, clist)
            xt, yt = X_all[tm], y_all[tm]
            for _ in range(12):
                perm = rng.permutation(len(xt))
                for s0 in range(0, len(xt), 16):
                    idx = perm[s0 : s0 + 16]
                    net.train_step_online(torch.from_numpy(xt[idx]), torch.from_numpy(yt[idx]))

        n_trig = len(net.auto_trigger_steps)
        used_dims = int(net.hidden_layers[0]._hlop_used)
        h_act = net.hidden_layers[0].H_sub[:used_dims]
        gram = h_act @ h_act.T
        assert 1 <= n_trig <= 6, f"Expected 1..6 LC-NE triggers for {splits}, got {n_trig}"
        assert used_dims >= 4 and float((gram - torch.eye(used_dims)).abs().max().item()) < 1e-4
        acc = float((net.predict_scores(X_all, batch_size=32).argmax(axis=1) == y_all).mean() * 100.0)
        assert acc >= 85.0, f"Expected LC-NE continual acc >= 85% for {splits}, got {acc:.2f}%"


def test_causal_streaming_ei_spiking_stage2_no_topk():
    """Verify strictly causal OnlineEIDecorrelator + spiking E-I Stage-2 emits binary SDRs with >2.5x SNR."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import SymbolicAssemblyPAULASubstrate

    rng = np.random.default_rng(177)
    T, C, K = 24, 18, 6
    X_list, y_list = [], []
    for i in range(120):
        cls = i % K
        x = (rng.random((T, C)) < 0.04).astype(np.float32) * 0.3
        x[3:10, cls * 3 : cls * 3 + 3] = 1.0
        x[13:20, (cls * 3 + 1) % C : (cls * 3 + 1) % C + 2] = 1.0
        X_list.append(x)
        y_list.append(cls)
    X_np = np.stack(X_list, axis=0)
    y_np = np.asarray(y_list, dtype=np.int64)

    sub = SymbolicAssemblyPAULASubstrate(
        C,
        h_sens=64,
        n_assemblies=72,
        k_asm=6,
        n_ro_windows=2,
        merge_dim=64,
        max_delay=6,
        n_branches=2,
        use_hdp_lpl=True,
        use_ei_decorr=True,
        spiking_ei_stage2=True,
        flat_sdr=True,
        seed=177,
    )
    sub.train_sensory_unsupervised(X_np, epochs=5, batch_size=24, seed=177)
    sub.train_assemblies_unsupervised(X_np, epochs=8, batch_size=24, seed=177)

    feats_n, _ = sub._extract_sens_feat_tensor(torch.from_numpy(X_np), training=False, update_mu=False)
    S = sub.discretize_feats(feats_n)
    assert torch.all((S == 0.0) | (S == 1.0)), "Spiking E-I Stage-2 SDR must be strictly binary {0, 1}"
    assert torch.isfinite(sub.W_sym).all() and torch.isfinite(sub.r_sym).all()

    p = S.mean(dim=0, keepdim=True)
    Sc = S - p
    sim = (Sc @ Sc.T) / max(1.0, float(sub.k_asm))
    eye_m = ~torch.eye(len(S), dtype=torch.bool)
    yt = torch.from_numpy(y_np)
    same_m = (yt.unsqueeze(1) == yt.unsqueeze(0)) & eye_m
    diff_m = yt.unsqueeze(1) != yt.unsqueeze(0)
    same_ov = float(sim[same_m].mean().item())
    diff_ov = float(sim[diff_m].abs().mean().item())
    snr = same_ov / max(1e-6, diff_ov)
    assert same_ov > 0.10 and snr > 2.5, f"Expected same_ov>0.10 & SNR>2.5, got same={same_ov:.3f}, snr={snr:.2f}"


def test_pure_paula_hippocampal_circuit_full_suite():
    """Verify PurePAULAHippocampalCircuit passes TI + SWR sleep, Bridge, 2D Tree, Diamond, & 4-way lesions."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PurePAULAHippocampalCircuit

    A, k = 64, 6

    def _make_codes(n_nodes: int, seed: int) -> torch.Tensor:
        r = np.random.default_rng(seed)
        P = torch.zeros((n_nodes, A), dtype=torch.float32)
        for i in range(n_nodes):
            P[i, r.choice(A, size=k, replace=False)] = 1.0
        return P

    # 1. 7-item TI + 0%-data Bi-Poo STDP SWR sleep
    P7 = _make_codes(7, 11)
    hip_ti = PurePAULAHippocampalCircuit(A, k_est=k, seed=11)
    hip_ti.learn_transitions([P7[i : i + 1].repeat(16, 1) for i in range(6)], [P7[i + 1 : i + 2].repeat(16, 1) for i in range(6)], epochs=35)
    na_hits = []
    lat_d1, lat_d5 = [], []
    for i in range(7):
        for j in range(i + 2, 7):
            rf = hip_ti.run_spiking_plan(P7[i : i + 1], P7[j : j + 1], T_rev=0, T_plan=72, lesion_mode="no_reverse")
            rb = hip_ti.run_spiking_plan(P7[j : j + 1], P7[i : i + 1], T_rev=0, T_plan=72, lesion_mode="no_reverse")
            for k_sp in ("O_rev_seq", "O_plan_seq", "O_gdet_seq"):
                assert torch.all((rf[k_sp] == 0.0) | (rf[k_sp] == 1.0)), f"{k_sp} must be binary {{0, 1}}"
            sf, sb = float(rf["goal_spikes"].item()), float(rb["goal_spikes"].item())
            na_hits.append(1.0 if sf > sb else (0.5 if sf == sb else 0.0))
            tf = float(rf["first_hit_t"].item())
            if tf >= 0:
                if j - i == 1:
                    lat_d1.append(tf)
                elif j - i == 5:
                    lat_d5.append(tf)
    r_d1 = hip_ti.run_spiking_plan(P7[0:1], P7[1:2], T_rev=0, T_plan=72, lesion_mode="no_reverse")
    r_d5 = hip_ti.run_spiking_plan(P7[0:1], P7[5:6], T_rev=0, T_plan=72, lesion_mode="no_reverse")
    assert float(np.mean(na_hits) * 100.0) >= 80.0
    assert float(r_d5["first_hit_t"].item()) > float(r_d1["first_hit_t"].item()) + 4.0

    hip_ti.sleep_swr_replay(n_episodes=400, T_swr=40, lr_swr=0.45, seed=11)
    assert hip_ti.evaluate_swr_one_step_ti(P7) >= 85.0

    # 2. Disjoint Bridge Stitching (0->1->2 + 3->4->5, then incremental bridge 2->3)
    P6 = _make_codes(6, 22)
    hb = PurePAULAHippocampalCircuit(A, k_est=k, seed=22)
    hb.learn_transitions([P6[i : i + 1].repeat(16, 1) for i in (0, 1, 3, 4)], [P6[i + 1 : i + 2].repeat(16, 1) for i in (0, 1, 3, 4)], epochs=35, reset=True)
    assert float(hb.run_spiking_plan(P6[0:1], P6[5:6], T_rev=0, T_plan=72, lesion_mode="no_reverse")["goal_spikes"].item()) == 0.0
    hb.learn_transitions([P6[2:3].repeat(16, 1)], [P6[3:4].repeat(16, 1)], epochs=25, reset=False)
    assert float(hb.run_spiking_plan(P6[0:1], P6[5:6], T_rev=0, T_plan=72, lesion_mode="no_reverse")["goal_spikes"].item()) > 0.0
    assert float(hb.run_spiking_plan(P6[5:6], P6[0:1], T_rev=0, T_plan=72, lesion_mode="no_reverse")["goal_spikes"].item()) == 0.0

    # 3. 2D Depth-3 Tree (multi-seed)
    for lm, lo, hi in ((None, 85.0, 100.1), ("no_reverse", 35.0, 65.0), ("no_nmda_gating", 35.0, 65.0)):
        hits = []
        for sd in range(4):
            Pt = _make_codes(7, 100 + sd)
            ht = PurePAULAHippocampalCircuit(A, k_est=k, seed=100 + sd)
            et = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]
            ht.learn_transitions([Pt[u : u + 1].repeat(16, 1) for u, _ in et], [Pt[v : v + 1].repeat(16, 1) for _, v in et], epochs=35)
            for leaf, c_node, w_node in ((3, 1, 2), (4, 1, 2), (5, 2, 1), (6, 2, 1)):
                out = ht.run_spiking_plan(Pt[0:1], Pt[leaf : leaf + 1], T_rev=52, T_plan=64, lesion_mode=lm)
                osq = out["O_plan_seq"][4:28].sum(dim=0)[0]
                sc, sw = float((osq * Pt[c_node]).sum().item()), float((osq * Pt[w_node]).sum().item())
                hits.append(1.0 if sc > sw else (0.5 if sc == sw else 0.0))
        acc_t = float(np.mean(hits) * 100.0)
        assert lo <= acc_t <= hi, f"2D Tree lesion={lm} acc={acc_t:.1f}% outside [{lo}, {hi}]"

    # 4. Symmetric Diamond + Tolman Detour + 4-way causal lesions (multi-seed)
    d_stats = {n: [] for n in ("Open", "BlkS", "BlkL", "BlkB", "NoRev", "NoNMDA", "NoFwd", "NoObs", "tOpen", "tBlkS")}
    for sd in range(6):
        Pd = _make_codes(6, 200 + sd)
        hd = PurePAULAHippocampalCircuit(A, k_est=k, seed=200 + sd)
        ed = [(0, 1), (1, 5), (0, 2), (2, 3), (3, 4), (4, 5)]
        hd.learn_transitions([Pd[u : u + 1].repeat(16, 1) for u, _ in ed], [Pd[v : v + 1].repeat(16, 1) for _, v in ed], epochs=35)
        m1 = Pd[1] * (1.0 - Pd[0])
        m2 = Pd[2] * (1.0 - Pd[0])
        for name, obs, lm, want_short in (
            ("Open", None, None, True),
            ("BlkS", Pd[1:2], None, False),
            ("BlkL", Pd[2:3], None, True),
            ("BlkB", torch.clamp(Pd[1:2] + Pd[2:3], 0.0, 1.0), None, True),
            ("NoRev", None, "no_reverse", True),
            ("NoNMDA", None, "no_nmda_gating", True),
            ("NoFwd", None, "no_fwd", True),
            ("NoObs", Pd[1:2], "no_obs_gaba", False),
        ):
            out = hd.run_spiking_plan(Pd[0:1], Pd[5:6], O_obs=obs, T_rev=52, T_plan=72, lesion_mode=lm)
            osq = out["O_plan_seq"][1:24].sum(dim=0)[0]
            ss = float((osq * m1).sum().item() / max(1.0, float(m1.sum().item())))
            sl = float((osq * m2).sum().item() / max(1.0, float(m2.sum().item())))
            arr = 1.0 if float(out["goal_spikes"].item()) > 0 else 0.0
            ft = float(out["first_hit_t"].item())
            if name in ("BlkB", "NoFwd"):
                d_stats[name].append(arr * 100.0)
            else:
                sc = (1.0 if ss > sl else (0.5 if ss == sl else 0.0)) if want_short else (1.0 if sl > ss else (0.5 if sl == ss else 0.0))
                d_stats[name].append(sc * 100.0)
            if name == "Open" and ft >= 0:
                d_stats["tOpen"].append(ft)
            if name == "BlkS" and ft >= 0:
                d_stats["tBlkS"].append(ft)

    assert np.mean(d_stats["Open"]) >= 80.0
    assert np.mean(d_stats["BlkS"]) >= 85.0
    assert np.mean(d_stats["tBlkS"]) > np.mean(d_stats["tOpen"]) + 2.0
    assert np.mean(d_stats["BlkL"]) >= 85.0
    assert np.mean(d_stats["BlkB"]) <= 15.0
    assert np.mean(d_stats["NoRev"]) <= 65.0
    assert np.mean(d_stats["NoNMDA"]) <= 65.0
    assert np.mean(d_stats["NoFwd"]) == 0.0
    assert np.mean(d_stats["NoObs"]) <= 30.0


def test_forensic_purity_static_audit():
    """Verify Single Unified PAULAConnectome Standard and zero Python inter-layer bridges via AST & runtime checks."""
    import ast
    from pathlib import Path
    from frontier_lab.paula_spiking_network import (
        PAULAConnectome,
        PAULASpikingConfig,
        PAULASpikingNetwork,
        PurePAULAHippocampalCircuit,
        SpikingCognitivePAULACircuit,
        SymbolicAssemblyPAULASubstrate,
    )

    src_path = Path(__file__).resolve().parents[1] / "frontier_lab" / "paula_spiking_network.py"
    src = src_path.read_text(encoding="utf-8")
    banned = (
        "sb @ sb.T",
        "_last_seen_count",
        "_sleep_anchor_w",
        "_sleep_anchor_mask",
        "_is_same_concept",
        "feats_raw.mean(dim=0)",
        "_lcne_S",
        "_lcne_a",
        "_lcne_fam",
        "0.93 ** t",
        "self.lcne_layer",
        "self.sym_layer",
        "self.ca3_rev_layer",
        "self.ca3_fwd_layer",
        "self.ca3_auto_layer",
        "self.goal_det_layer",
        "self.obs_gaba_layer",
        "self.phase_layer",
        "self.wm_layer",
        "self.coinc_layer",
        "self.rel_layer_3",
        "self.acc_pos_layer_3",
        "self.pfc_layer",
        "for t_lc in range(8)",
        "_spiking_obs_gaba",
    )
    found = [tok for tok in banned if tok in src]
    assert not found, f"Forensic audit failed: found banned tokens {found} in paula_spiking_network.py"

    # AST audit of method bodies
    tree = ast.parse(src)

    def _find_class(cname: str) -> ast.ClassDef:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cname:
                return node
        raise AssertionError(f"Missing class {cname}")

    def _find_method(cls_node: ast.ClassDef, mname: str) -> ast.FunctionDef:
        for node in cls_node.body:
            if isinstance(node, ast.FunctionDef) and node.name == mname:
                return node
        raise AssertionError(f"Missing method {cls_node.name}.{mname}")

    def _called_attr_names(node: ast.AST) -> set[str]:
        out: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Attribute):
                    out.add(fn.attr)
                elif isinstance(fn, ast.Name):
                    out.add(fn.id)
        return out

    def _assigned_var_names(node: ast.AST) -> set[str]:
        out: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                out.add(sub.id)
            elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name):
                out.add(sub.target.id)
        return out

    # 1. Zero Python if-orchestrator calls to commit_hlop_working / sleep_replay_consolidation in train_step_online
    net_cls = _find_class("PAULASpikingNetwork")
    tso_fn = _find_method(net_cls, "train_step_online")
    tso_calls = _called_attr_names(tso_fn)
    assert "commit_hlop_working" not in tso_calls
    assert "sleep_replay_consolidation" not in tso_calls

    # 2. Zero torch.topk or inline LIF vars inside SymbolicAssemblyPAULASubstrate._spiking_ei_discretize
    sym_cls = _find_class("SymbolicAssemblyPAULASubstrate")
    ei_fn = _find_method(sym_cls, "_spiking_ei_discretize")
    assert "topk" not in _called_attr_names(ei_fn)
    assert not ({"S_sym", "ref_sym"} & _assigned_var_names(ei_fn))

    # 3. Zero inline LIF vars inside PurePAULAHippocampalCircuit
    hip_cls = _find_class("PurePAULAHippocampalCircuit")
    assert not ({"S_r", "S_f", "ref_r", "ref_f", "S_gdet", "S_swr", "ref_swr"} & _assigned_var_names(hip_cls))

    # 4. Zero inline LIF vars inside SpikingCognitivePAULACircuit
    cog_cls = _find_class("SpikingCognitivePAULACircuit")
    assert not ({"S_ph", "S_wm", "S_cc", "S_rel", "S_pfc"} & _assigned_var_names(cog_cls))

    # Runtime isinstance(..., PAULAConnectome) & anatomical slice checks across all 4 brain circuits
    net = PAULASpikingNetwork(8, [16], 4, cfg=PAULASpikingConfig(hlop_online_streaming=True, auto_sleep_enabled=True))
    assert isinstance(net.connectome, PAULAConnectome)
    for r_n in ("hidden_0", "readout", "acc_err", "lcne"):
        assert r_n in net.connectome.slices

    sub = SymbolicAssemblyPAULASubstrate(8, h_sens=16, n_assemblies=24, k_asm=3, merge_dim=16, spiking_ei_stage2=True)
    assert isinstance(sub.connectome, PAULAConnectome)
    assert "sym" in sub.connectome.slices

    hip = PurePAULAHippocampalCircuit(32, k_est=4.0)
    assert isinstance(hip.connectome, PAULAConnectome)
    for r_n in ("obs_gaba", "ca3_rev", "ca3_fwd", "ca3_auto", "goal_det"):
        assert r_n in hip.connectome.slices

    cog = SpikingCognitivePAULACircuit(sub)
    assert isinstance(cog.connectome, PAULAConnectome)
    for r_n in ("phase", "wm", "coinc", "rel_3", "acc_pos_3", "acc_neg_3", "rel_6", "acc_pos_6", "acc_neg_6", "pfc"):
        assert r_n in cog.connectome.slices


def test_step_tick_vanilla_parity_all_plasticity_modes(monkeypatch):
    """Verify exact (< 1e-5) step_tick_vanilla vs neuron.Neuron.tick parity across all modes & fixes."""
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("PAULA_DISABLE_RUST", "1")
    from neuron.neuron import Neuron, NeuronParameters
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    def _run_parity(
        *,
        in_dim: int,
        out_dim: int,
        delays: list[int],
        mode: str,
        init_w_val: float,
        mod_scale_stress: float,
        mod_scale_reward: float,
        metaplastic: bool = False,
        weight_decay_tau: float = 0.0,
        seed: int = 42,
    ) -> float:
        T = 14
        rng = np.random.default_rng(seed)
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
            lr_error=0.05,
            plasticity_mode=mode,
            rh_decay=0.05,
            nm_plasticity_kappa=1.0,
            metaplastic_consolidation=metaplastic,
            weight_decay_tau=weight_decay_tau,
            weight_baseline=1.0,
            max_delay=4,
            use_rust_kernel=False,
        )
        init_w = np.full((in_dim, out_dim), init_w_val, dtype=np.float32)
        init_p = np.full((in_dim, out_dim), 0.35 if metaplastic else 0.0, dtype=np.float32)
        init_adapt = rng.uniform(0.2, 0.8, size=(in_dim, out_dim, 2)).astype(np.float32)

        ref_neurons = []
        for j in range(out_dim):
            np_p = NeuronParameters(
                delta_decay=cfg.delta_decay,
                beta_avg=cfg.beta_avg,
                eta_post=cfg.eta_post,
                eta_retro=0.0,
                plasticity_mode=cfg.plasticity_mode,
                lr_error=cfg.lr_error,
                rh_decay=cfg.rh_decay,
                nm_plasticity_kappa=cfg.nm_plasticity_kappa,
                nm_reward_index=cfg.nm_reward_index,
                nm_stress_index=cfg.nm_stress_index,
                weight_decay_tau=cfg.weight_decay_tau,
                weight_baseline=cfg.weight_baseline,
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
            nu = Neuron(neuron_id=200 + j, params=np_p, log_level="CRITICAL")
            for i in range(in_dim):
                nu.add_synapse(i, delays[i])
                nu.postsynaptic_points[i].u_i.info = float(init_w[i, j])
                nu.postsynaptic_points[i].u_i.plast = float(init_p[i, j])
                nu.postsynaptic_points[i].u_i.adapt = init_adapt[i, j].astype(np.float64)
            ref_neurons.append(nu)

        layer = PAULASpikingLayer(in_dim=in_dim, out_dim=out_dim, cfg=cfg, device=torch.device("cpu"))
        layer.u_i_info.copy_(torch.from_numpy(init_w))
        layer.u_i_plast.copy_(torch.from_numpy(init_p))
        layer.u_i_adapt.copy_(torch.from_numpy(init_adapt))
        for i in range(in_dim):
            layer.delays[i, :] = float(delays[i])
        layer._reset_persistent_tick_state()

        spikes = (rng.random((T, in_dim)) < 0.55).astype(np.float32)
        mods = np.zeros((T, in_dim, 2), dtype=np.float32)
        mods[:, :, 0] = rng.uniform(0.05, 0.9, size=(T, in_dim)).astype(np.float32) * float(mod_scale_stress)
        mods[:, :, 1] = rng.uniform(0.05, 0.9, size=(T, in_dim)).astype(np.float32) * float(mod_scale_reward)

        for t in range(T):
            for j, nu in enumerate(ref_neurons):
                ext: dict = {}
                for i in range(in_dim):
                    nu.input_buffer[i, 0] = spikes[t, i]
                    nu.input_buffer[i, 1] = 0.0
                    nu.input_buffer[i, 2:] = mods[t, i]
                    ext[i] = {"mod": mods[t, i].astype(np.float64)}
                nu.tick(ext, current_tick=t, dt=1.0)

            S_t, O_t = layer.step_tick_vanilla(
                torch.from_numpy(spikes[t]),
                current_tick=t,
                mod_in=torch.from_numpy(mods[t]),
                dt=1.0,
            )

            for j, nu in enumerate(ref_neurons):
                assert abs(float(S_t[j]) - float(nu.S)) < 1e-5, f"{mode} t={t} S mismatch"
                assert abs(float(O_t[j]) - float(nu.O)) < 1e-6, f"{mode} t={t} O mismatch"
                assert np.max(np.abs(layer.M_vector[j].numpy() - nu.M_vector)) < 1e-5, f"{mode} t={t} M mismatch"
                for i in range(in_dim):
                    assert abs(float(layer.u_i_info[i, j]) - float(nu.postsynaptic_points[i].u_i.info)) < 1e-5, (
                        f"{mode} t={t} w[{i},{j}] mismatch"
                    )
        return float(ref_neurons[0].postsynaptic_points[0].u_i.info)

    # 1. reward_hebb (LTP + LTD)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="reward_hebb", init_w_val=1.2, mod_scale_stress=0.2, mod_scale_reward=1.0)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="reward_hebb", init_w_val=1.2, mod_scale_stress=1.0, mod_scale_reward=0.0)

    # 2. error_correcting with lr_error=0.05 (LTP + LTD)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="error_correcting", init_w_val=1.2, mod_scale_stress=0.2, mod_scale_reward=1.0)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="error_correcting", init_w_val=1.2, mod_scale_stress=1.0, mod_scale_reward=0.0)

    # 3. legacy_multiplicative (LTP at w=1.0, and LTD at w=10.0 preserving full LTD < 9.5)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="legacy_multiplicative", init_w_val=1.0, mod_scale_stress=0.2, mod_scale_reward=1.0)
    w_ltd_end = _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="legacy_multiplicative", init_w_val=10.0, mod_scale_stress=1.0, mod_scale_reward=0.0)
    assert w_ltd_end < 9.5, f"Expected full LTD at w0=10.0 (<9.5), got {w_ltd_end:.4f}"

    # 4. metaplastic_consolidation=True (forward V_local uses u_i_info + u_i_plast)
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="reward_hebb", init_w_val=1.2, mod_scale_stress=0.2, mod_scale_reward=1.0, metaplastic=True)

    # 5. passive per-tick weight_decay_tau
    _run_parity(in_dim=3, out_dim=2, delays=[1, 2, 3], mode="reward_hebb", init_w_val=2.5, mod_scale_stress=0.2, mod_scale_reward=1.0, weight_decay_tau=50.0)

    # 6. Square layer (in_dim == out_dim == 2) disambiguates per-input mod_in
    _run_parity(in_dim=2, out_dim=2, delays=[1, 2], mode="reward_hebb", init_w_val=1.2, mod_scale_stress=0.3, mod_scale_reward=1.0)


def test_paula_connectome_parity_with_neuron_network_and_rust():
    """Verify closed-loop 3-neuron PAULAConnectome matches NeuronNetwork, Rust NetworkCore, and Lean 4 oracle (< 1e-5)."""
    import json
    import subprocess
    from pathlib import Path
    import torch
    import neuron._rust_bridge as rb
    from neuron.network import NeuronNetwork
    from neuron.neuron import Neuron, NeuronParameters
    from frontier_lab.paula_spiking_network import PAULAConnectome, PAULASpikingConfig

    w_init = [[1.5, 0.8], [1.4, 1.0], [1.6, 1.0]]
    uo_info = [4.0, 4.0, 3.5]
    uo_mod = [[0.2, 0.3], [0.1, 0.4], [0.0, 0.2]]
    fields = ("S", "O", "F_avg", "M0", "M1", "r", "b", "t_ref", "w0", "w1")

    def _build_ref_sim(use_rust: bool, eta_retro: float) -> tuple[NeuronNetwork, list[Neuron]]:
        orig_disable = os.environ.get("PAULA_DISABLE_RUST")
        if use_rust:
            os.environ.pop("PAULA_DISABLE_RUST", None)
        else:
            os.environ["PAULA_DISABLE_RUST"] = "1"
        rb._RUST_CHECKED = False
        rb._RUST_MODULE = None
        try:
            return _build_ref_sim_inner(use_rust, eta_retro)
        finally:
            if orig_disable is None:
                os.environ.pop("PAULA_DISABLE_RUST", None)
            else:
                os.environ["PAULA_DISABLE_RUST"] = orig_disable
            rb._RUST_CHECKED = False
            rb._RUST_MODULE = None

    def _build_ref_sim_inner(use_rust: bool, eta_retro: float) -> tuple[NeuronNetwork, list[Neuron]]:

        neurons: list[Neuron] = []
        for nid in range(3):
            params = NeuronParameters(
                delta_decay=0.95,
                beta_avg=0.99,
                eta_post=0.01,
                eta_retro=eta_retro,
                lr_error=0.05,
                rh_decay=0.1,
                nm_plasticity_kappa=0.5,
                weight_decay_tau=0.0,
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
                plasticity_mode="reward_hebb",
                w_min=-100.0,
                w_max=100.0,
            )
            nu = Neuron(neuron_id=0, params=params, log_level="CRITICAL")
            nu.id = nid
            nu.lower_t_ref_bound = 5.0
            nu.upper_t_ref_bound = 15.0
            nu.t_ref = 15.0
            nu.t_last_fire = -1_000_000.0
            for sid, d_v, ad in ((0, 1, [0.2, 0.3]), (1, 2, [0.4, 0.1])):
                nu.add_synapse(sid, distance_to_hillock=d_v)
                nu.postsynaptic_points[sid].u_i.info = w_init[nid][sid]
                nu.postsynaptic_points[sid].u_i.plast = 0.0
                nu.postsynaptic_points[sid].u_i.adapt = np.array(ad, dtype=np.float64)
            if eta_retro == 0.0:
                nu._ablation.add("retrograde_disabled")
            nu.add_axon_terminal(0, distance_from_hillock=1)
            nu.presynaptic_points[0].u_o.info = uo_info[nid]
            nu.presynaptic_points[0].u_o.mod = np.array(uo_mod[nid], dtype=np.float64)
            neurons.append(nu)

        sim = NeuronNetwork(num_neurons=3, synapses_per_neuron=2, record_history=False)
        sim.network.neurons = {nid: neurons[nid] for nid in range(3)}
        sim.network.connections = [(0, 0, 1, 0), (1, 0, 2, 0), (2, 0, 0, 1)]
        sim.network.optimize_runtime_connections()
        sim.network._topo_version = getattr(sim.network, "_topo_version", 0) + 1
        if use_rust:
            sim._ensure_rust_engine()
            assert getattr(sim, "_rust_engine", None) is not None, "Rust engine did not activate"
        return sim, neurons

    def _build_paula_connectome(eta_retro: float) -> PAULAConnectome:
        cfg = PAULASpikingConfig(
            delta_decay=0.95,
            beta_avg=0.99,
            eta_post=0.01,
            eta_retro=eta_retro,
            lr_error=0.05,
            rh_decay=0.1,
            nm_plasticity_kappa=0.5,
            weight_decay_tau=0.0,
            weight_baseline=0.5,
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
            max_delay=4,
            use_rust_kernel=False,
        )
        conn = PAULAConnectome([("n0", 1, cfg), ("n1", 1, cfg), ("n2", 1, cfg)], max_syns=2, nm_internal=1.0)
        conn.set_tref_bounds(5.0, 15.0)
        for nid in range(3):
            conn.add_synapse(nid, 0, distance_to_hillock=1, u_info=w_init[nid][0], u_adapt=(0.2, 0.3))
            conn.add_synapse(nid, 1, distance_to_hillock=2, u_info=w_init[nid][1], u_adapt=(0.4, 0.1))
            conn.add_terminal(nid, 0, u_o_info=uo_info[nid], u_o_mod=(uo_mod[nid][0], uo_mod[nid][1]), distance_from_hillock=1)
        conn.add_edge(0, 0, 1, 0, delay=1)
        conn.add_edge(1, 0, 2, 0, delay=1)
        conn.add_edge(2, 0, 0, 1, delay=1)
        return conn

    # 1. Exact 3-neuron closed-loop rollout (retrograde disabled) vs Python, Rust, and Lean 4 oracle
    sim_py, n_py = _build_ref_sim(use_rust=False, eta_retro=0.0)
    sim_rs, n_rs = _build_ref_sim(use_rust=True, eta_retro=0.0)
    conn = _build_paula_connectome(eta_retro=0.0)

    oracle_bin = Path("/Users/arterialist/Projects/agi-research/paula-formal/.lake/build/bin/paula-oracle")
    lean_trace = json.loads(subprocess.check_output([str(oracle_bin)], text=True))["connectome_3n_closed_loop"] if oracle_bin.exists() else None

    spk_counts = [0, 0, 0]
    for t in range(30):
        drive = 2.0 if (t % 2 == 0) else 0.0
        sim_py.set_external_input(0, 0, drive, None)
        sim_rs.set_external_input(0, 0, drive, None)
        sim_py.run_tick()
        sim_rs.run_tick()
        conn.step_tick_vanilla(t, [(0, 0, drive)] if drive > 0.0 else [], dt=1.0, enable_retrograde=False)

        for nid in range(3):
            spk_counts[nid] += int(conn.O[nid].item() > 0.0)
            row_c = {
                "S": float(conn.S[nid].item()),
                "O": float(conn.O[nid].item()),
                "F_avg": float(conn.F_avg[nid].item()),
                "M0": float(conn.M_vector[nid, 0].item()),
                "M1": float(conn.M_vector[nid, 1].item()),
                "r": float(conn.r[nid].item()),
                "b": float(conn.b[nid].item()),
                "t_ref": float(conn.t_ref[nid].item()),
                "w0": float(conn.u_i_info[nid, 0].item()),
                "w1": float(conn.u_i_info[nid, 1].item()),
            }
            for ref_name, n_ref in (("Python NeuronNetwork", n_py[nid]), ("Rust NetworkCore", n_rs[nid])):
                ref_d = {
                    "S": float(n_ref.S),
                    "O": float(n_ref.O),
                    "F_avg": float(n_ref.F_avg),
                    "M0": float(n_ref.M_vector[0]),
                    "M1": float(n_ref.M_vector[1]),
                    "r": float(n_ref.r),
                    "b": float(n_ref.b),
                    "t_ref": float(n_ref.t_ref),
                    "w0": float(n_ref.postsynaptic_points[0].u_i.info),
                    "w1": float(n_ref.postsynaptic_points[1].u_i.info),
                }
                for f in fields:
                    assert abs(row_c[f] - ref_d[f]) < 1e-5, f"{ref_name} t={t} n={nid} {f}: {row_c[f]} vs {ref_d[f]}"
            if lean_trace is not None:
                for f in fields:
                    assert abs(row_c[f] - lean_trace[t][nid][f]) < 1e-5, f"Lean t={t} n={nid} {f}"

    assert all(sc >= 3 for sc in spk_counts), f"Expected all 3 loop neurons to fire persistently, got {spk_counts}"

    # 2. Closed-loop retrograde plasticity parity (eta_retro=0.01) vs NeuronNetwork
    sim_ret, n_ret = _build_ref_sim(use_rust=False, eta_retro=0.01)
    conn_ret = _build_paula_connectome(eta_retro=0.01)
    for t in range(30):
        drive = 2.0 if (t % 2 == 0) else 0.0
        sim_ret.set_external_input(0, 0, drive, None)
        sim_ret.run_tick()
        conn_ret.step_tick_vanilla(t, [(0, 0, drive)] if drive > 0.0 else [], dt=1.0, enable_retrograde=True)
        for nid in range(3):
            assert abs(float(conn_ret.S[nid].item()) - float(n_ret[nid].S)) < 1e-5
            assert abs(conn_ret.u_o_info[nid] - float(n_ret[nid].presynaptic_points[0].u_o.info)) < 1e-5
            assert np.max(np.abs(np.array(conn_ret.u_o_mod[nid]) - n_ret[nid].presynaptic_points[0].u_o.mod)) < 1e-5
    assert abs(conn_ret.u_o_info[0] - uo_info[0]) > 1e-3, "Retrograde learning must update presynaptic u_o.info"


def test_unified_connectome_cortico_hippocampal_and_isolation():
    """Verify fused Cortico-Hippocampal PAULAConnectome runs on one clock with binary spikes & synaptic isolation."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import (
        PAULAConnectome,
        PAULASpikingConfig,
        PurePAULAHippocampalCircuit,
        SymbolicAssemblyPAULASubstrate,
    )

    rng = np.random.default_rng(191)
    A, k = 32, 4
    sub = SymbolicAssemblyPAULASubstrate(
        12, h_sens=24, n_assemblies=A, k_asm=k, spiking_ei_stage2=True, flat_sdr=True, seed=191
    )
    hip = PurePAULAHippocampalCircuit(A, k_est=k, seed=191)
    P = torch.zeros((4, A), dtype=torch.float32)
    for i in range(4):
        P[i, rng.choice(A, size=k, replace=False)] = 1.0
    hip.learn_transitions([P[i : i + 1].repeat(16, 1) for i in range(3)], [P[i + 1 : i + 2].repeat(16, 1) for i in range(3)], epochs=35)
    hip.attach_stage2_substrate(sub)

    assert "sym" in hip.connectome.slices and "ca3_fwd" in hip.connectome.slices and "goal_det" in hip.connectome.slices
    out = hip.run_spiking_plan(P[0:1], P[3:4], T_rev=16, T_plan=48)
    for key in ("O_rev_seq", "O_plan_seq", "O_gdet_seq"):
        assert torch.all((out[key] == 0.0) | (out[key] == 1.0)), f"{key} must be strictly binary {{0, 1}}"
    assert float(out["goal_spikes"].item()) > 0.0

    # Synaptic isolation invariant: an unconnected region must receive 0 spikes regardless of activity elsewhere
    iso_cfg = PAULASpikingConfig(lambda_param=3.0, r_base=0.4, b_base=0.6, c=2, max_delay=0, use_rust_kernel=False)
    iso_conn = PAULAConnectome([("src", 8, iso_cfg), ("isolated", 8, iso_cfg)], seed=191)
    st = iso_conn.init_state(4)
    I_ext = torch.zeros((4, iso_conn.N), dtype=torch.float32)
    I_ext[:, iso_conn.slices["src"]] = 2.0
    iso_tot = 0.0
    for t in range(20):
        o_t = iso_conn.step_tick(st, t, I_ext=I_ext)
        iso_tot += float(o_t[:, iso_conn.slices["isolated"]].sum().item())
    assert iso_tot == 0.0, f"Unconnected region leaked {iso_tot} spikes without synaptic edges"

    # Dale's Law invariant: silent presynaptic neurons in a center_f_avg region must NEVER turn W_inh excitatory
    dale_conn = PAULAConnectome([("inh_src", 8, iso_cfg), ("dst", 8, iso_cfg)], seed=191)
    sl_isrc = dale_conn.slices["inh_src"]
    sl_idst = dale_conn.slices["dst"]
    dale_conn.use_z_trace[sl_isrc] = True
    dale_conn.center_f_avg[sl_isrc] = True
    dale_conn.F_avg[sl_isrc] = 0.25
    dale_conn.connect_regions("inh_src", "dst", 2.0 * torch.eye(8, dtype=torch.float32), kind="inh")
    st_d = dale_conn.init_state(2)
    I_ext_d = torch.zeros((2, dale_conn.N), dtype=torch.float32)
    I_ext_d[:, sl_isrc.start] = 2.0  # only neuron 0 fires; neurons 1..7 remain silent
    for t in range(10):
        dale_conn.step_tick(st_d, t, I_ext=I_ext_d)
        assert float(st_d["S"][:, sl_idst].max().item()) <= 0.0, (
            "Silent center_f_avg presynaptic neurons leaked positive excitation through W_inh"
        )


def test_stc_hlop_continuous_htag_projection():
    """Verify continuous Frey-Morris H_tag protects non-contiguous tagged HLOP rows without zeroing untagged rows."""
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_spiking_network import PAULASpikingConfig, PAULASpikingLayer

    cfg = PAULASpikingConfig(
        hlop_subspace_dim=4,
        hlop_online_streaming=True,
        hlop_proj_strength=1.0,
        local_rms_norm=False,
        metaplastic_consolidation=False,
        plastic_delays=False,
        use_rust_kernel=False,
    )
    lyr = PAULASpikingLayer(in_dim=4, out_dim=2, cfg=cfg, learn_weights=True, seed=7)
    assert lyr.H_sub is not None and lyr.H_tag is not None
    lyr.H_sub.copy_(torch.eye(4, dtype=torch.float32))
    # Non-contiguous capture: row 3 captured (1.0), rows 0..2 plastic (0.0)
    lyr.H_tag.copy_(torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float32))
    lyr._hlop_used = 1
    lyr._hlop_active = True
    lyr.u_i_info.zero_()

    grad = torch.ones((4, 2), dtype=torch.float32)
    lyr._apply_grad_update(grad, lr_w=1.0, wd=0.0)
    # Row 3 gradient must be projected out (~0), rows 0..2 must remain intact (~1.0)
    assert torch.allclose(lyr.u_i_info[3], torch.zeros(2), atol=1e-5)
    assert torch.allclose(lyr.u_i_info[:3], torch.ones((3, 2)), atol=1e-5)


def test_dvs_gesture_aedat31_parser_synthetic():
    """Verify _parse_aedat31_bytes decodes AEDAT 3.1 headers, overflow timestamps, and polarity coordinates."""
    import struct
    from frontier_lab.data_loaders import _parse_aedat31_bytes

    header = b"#!AER-DAT3.1\r\n#Format: RAW\r\n#!-END-HEADER\r\n"
    # Encode 2 polarity events: (x=17, y=42, p=1, t=123456) and (x=120, y=5, p=0, t=234567) with overflow=1
    w0_a = (17 << 17) | (42 << 2) | (1 << 1) | 1
    w0_b = (120 << 17) | (5 << 2) | (0 << 1) | 1
    pkt_hdr = struct.pack("<HHIIIIII", 1, 1, 8, 0, 1, 2, 2, 2)
    payload = struct.pack("<IIII", w0_a, 123456, w0_b, 234567)
    t, x, y, p = _parse_aedat31_bytes(header + pkt_hdr + payload)

    assert len(t) == 2
    assert list(x) == [17, 120]
    assert list(y) == [42, 5]
    assert list(p) == [1, 0]
    assert int(t[0]) == ((1 << 32) | 123456)
    assert int(t[1]) == ((1 << 32) | 234567)












