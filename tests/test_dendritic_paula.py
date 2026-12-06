"""Unit and invariant tests for DendriticPAULANeuron, DendriticPAULAPopulation, and rank_order_fuse."""

import numpy as np
import pytest

from neuron.extensions.dendritic_paula import (
    DendriticPAULANeuron,
    DendriticPAULAPopulation,
    HierarchicalPAULAD,
    rank_order_fuse,
)
from neuron.network import NeuronNetwork
from neuron.neuron import Neuron, NeuronParameters


def _make_params(num_inputs=10, c=10, lam=20.0, **overrides):
    kw = dict(
        num_inputs=num_inputs,
        num_neuromodulators=2,
        c=c,
        lambda_param=lam,
        r_base=0.8,
        b_base=1.1,
        gamma=np.array([0.9, 0.9]),
        beta_avg=0.99,
        w_r=np.array([-0.1, 0.05]),
        w_b=np.array([-0.1, 0.05]),
        w_tref=np.array([-20.0, 10.0]),
        eta_post=0.01,
        eta_retro=0.01,
    )
    kw.update(overrides)
    return NeuronParameters(**kw)


def test_default_opt_in_is_bit_identical_to_native_neuron():
    rng = np.random.default_rng(1234)
    p1 = _make_params(num_inputs=8)
    p2 = _make_params(num_inputs=8)
    base = Neuron(1, p1, log_level="WARNING")
    ext = DendriticPAULANeuron(1, p2, log_level="WARNING", metadata={})
    for sid in range(8):
        w = float(rng.uniform(0.2, 1.5))
        d = int(rng.integers(1, 5))
        base.add_synapse(sid, distance_to_hillock=d)
        ext.add_synapse(sid, distance_to_hillock=d)
        base.postsynaptic_points[sid].u_i.info = w
        ext.postsynaptic_points[sid].u_i.info = w
        ext.postsynaptic_points[sid].u_i.plast = base.postsynaptic_points[sid].u_i.plast
        ext.postsynaptic_points[sid].u_i.adapt = base.postsynaptic_points[sid].u_i.adapt.copy()
    base.add_axon_terminal(0, distance_from_hillock=2)
    ext.add_axon_terminal(0, distance_from_hillock=2)
    ext.presynaptic_points[0].u_o.info = base.presynaptic_points[0].u_o.info
    ext.presynaptic_points[0].u_o.mod = base.presynaptic_points[0].u_o.mod.copy()

    for tick in range(200):
        vec = rng.uniform(0.0, 1.0, size=8) * (rng.random(8) < 0.35)
        mod = rng.uniform(0.0, 0.5, size=2)
        base.input_buffer[:, 0] = vec
        ext.input_buffer[:, 0] = vec
        ext_in = {0: {"info": float(vec[0]), "mod": mod.copy(), "plast": 0.0}}
        ev_b = base.tick(ext_in, tick, dt=1.0)
        ev_e = ext.tick(ext_in, tick, dt=1.0)
        assert ev_b == ev_e
        assert base.S == ext.S
        assert base.O == ext.O
        assert base.r == ext.r
        assert base.b == ext.b
        assert np.array_equal(base.M_vector, ext.M_vector)
        for sid in range(8):
            assert base.postsynaptic_points[sid].u_i.info == ext.postsynaptic_points[sid].u_i.info


def test_single_neuron_and_population_exact_equivalence():
    rng = np.random.default_rng(7)
    n_inputs = 12
    n_branches = 6
    max_delay = 16
    meta = {
        "dendritic_paula": True,
        "num_branches": n_branches,
        "max_delay": max_delay,
        "beta_z": 0.90,
        "psp_decay": 0.5,
        "shunting_mode": "cosine",
        "eta_branch": 0.25,
        "eta_neg": 0.10,
        "eta_delay": 0.30,
        "consolidation_gamma": 0.4,
        "novelty_threshold": 0.65,
        "recruit_m0_threshold": 0.5,
        "lock_kappa": 2.0,
        "use_instant_mod": True,
    }
    params = _make_params(num_inputs=n_inputs)
    cell = DendriticPAULANeuron(10, params, log_level="WARNING", metadata=meta)
    for sid in range(n_inputs):
        cell.add_synapse(sid, distance_to_hillock=1)

    pop = DendriticPAULAPopulation(
        num_neurons=1,
        num_inputs=n_inputs,
        num_branches=n_branches,
        max_delay=max_delay,
        beta_z=0.90,
        psp_decay=0.5,
        shunting_mode="cosine",
        eta_branch=0.25,
        eta_neg=0.10,
        eta_delay=0.30,
        consolidation_gamma=0.4,
        novelty_threshold=0.65,
        recruit_m0_threshold=0.5,
        lock_kappa=2.0,
    )

    # Synchronize non-zero initial weights/delays/masks across branches to exercise full shunting + delay taps
    init_w = rng.uniform(0.0, 1.0, size=(n_branches, n_inputs))
    init_d = rng.uniform(0.0, max_delay, size=(n_branches, n_inputs))
    init_mask = np.array([True, True, True, False, False, False])
    cell.branch_weights = init_w.copy()
    cell.branch_delays = init_d.copy()
    cell.branch_active_mask = init_mask.copy()
    pop.weights[0] = init_w.copy()
    pop.delays[0] = init_d.copy()
    pop.active_mask[0] = init_mask.copy()

    for t in range(50):
        x = (rng.random(n_inputs) < 0.35).astype(np.float64) * rng.uniform(0.5, 2.0, size=n_inputs)
        branch_c, w_c, max_c, d_c, ages_c = cell.step_dendrites_forward(x, ctx=None)
        branch_p, max_p, w_p, ages_p = pop.step(x, ctx=None)

        assert np.max(np.abs(branch_c - branch_p[0])) < 1e-12
        assert abs(max_c - float(max_p[0])) < 1e-12
        assert w_c == int(w_p[0])
        assert np.max(np.abs(ages_c - ages_p)) < 1e-12
        assert np.max(np.abs(d_c - pop._last_delayed_x[0])) < 1e-12

    # Also verify plasticity equivalence on an episode ending at peak tick
    cell2 = DendriticPAULANeuron(11, _make_params(num_inputs=n_inputs), log_level="WARNING", metadata=meta)
    for sid in range(n_inputs):
        cell2.add_synapse(sid, distance_to_hillock=1)
    pop2 = DendriticPAULAPopulation(
        num_neurons=1, num_inputs=n_inputs, num_branches=n_branches, max_delay=max_delay,
        beta_z=0.90, psp_decay=0.5, shunting_mode="cosine", eta_branch=0.25,
        eta_neg=0.10, eta_delay=0.30, consolidation_gamma=0.4,
        novelty_threshold=0.65, recruit_m0_threshold=0.5, lock_kappa=2.0,
    )
    seq = (rng.random((12, n_inputs)) < 0.4).astype(np.float64)
    pop2.learn_episode(seq, target_neuron=0, m0_target=1.0, m1_target=1.0)
    # Run cell2 step-by-step; since branch 0 starts at 0, any tick before peak has 0 activation so winner peak tick = 0
    cell2.reset_additional_state()
    for t in range(1):
        b_c, w_c, m_c, dx_c, ag_c = cell2.step_dendrites_forward(seq[t])
    cell2.apply_local_plasticity(1.0, 1.0, w_c, m_c, dx_c, ag_c)
    assert np.max(np.abs(cell2.branch_weights - pop2.weights[0])) < 1e-12
    assert np.max(np.abs(cell2.branch_delays - pop2.delays[0])) < 1e-12
    assert np.array_equal(cell2.branch_active_mask, pop2.active_mask[0])


def test_divisive_shunting_scale_invariance():
    n = 16
    meta = {
        "dendritic_paula": True,
        "num_branches": 4,
        "max_delay": 8,
        "shunting_mode": "cosine",
        "shunting_eps": 1e-9,
        "psp_decay": 0.0,
    }
    cell = DendriticPAULANeuron(2, _make_params(num_inputs=n), log_level="WARNING", metadata=meta)
    for sid in range(n):
        cell.add_synapse(sid, distance_to_hillock=1)

    rng = np.random.default_rng(42)
    pattern = rng.uniform(0.1, 1.0, size=n)
    # Teach pattern at unit scale on tick 1
    cell.input_buffer[:, 0] = pattern
    cell.tick({0: {"info": float(pattern[0]), "mod": np.array([0.0, 1.0]), "plast": 0.0}}, 0)

    # Clear traces and test 1x, 10x, 0.1x scaling
    acts = []
    for scale in (1.0, 10.0, 0.1):
        cell.z_trace.fill(0.0)
        cell.u_trace.fill(0.0)
        cell.x_hist.fill(0.0)
        _, _, max_act, _, _ = cell.step_dendrites_forward(pattern * scale)
        acts.append(max_act)

    assert abs(acts[0] - 1.0) < 1e-6
    assert abs(acts[0] - acts[1]) < 1e-6
    assert abs(acts[0] - acts[2]) < 1e-6


def test_exact_alpha_spike_age_and_local_delay_wave_alignment():
    n = 10
    meta = {
        "dendritic_paula": True,
        "num_branches": 2,
        "max_delay": 30,
        "beta_z": 0.92,
        "psp_decay": 0.85,
        "shunting_mode": "cosine",
        "eta_branch": 0.5,
        "eta_delay": 0.8,
        "delay_plasticity_enabled": True,
        "recruit_enabled": False,
    }
    cell = DendriticPAULANeuron(3, _make_params(num_inputs=n), log_level="WARNING", metadata=meta)
    for sid in range(n):
        cell.add_synapse(sid, distance_to_hillock=1)

    # 1. Exact O(1) spike-age recovery for an isolated spike at t0=2 on channel 0
    for t in range(15):
        s = np.zeros(n)
        if t == 2:
            s[0] = 1.0
        _, _, _, _, ages = cell.step_dendrites_forward(s)
        if t >= 2:
            assert abs(ages[0] - (t - 2)) < 1e-10

    # 2. Spatiotemporal wave alignment across 10 channels firing sequentially (t = 2, 4, ..., 20)
    cell.reset_additional_state()
    wave_seq = np.zeros((26, n), dtype=np.float64)
    for ch in range(n):
        wave_seq[2 + 2 * ch, ch] = 1.0
    anchor_t = 22  # All spikes happened before anchor_t; lags are [20, 18, ..., 2]
    expected_lags = np.array([anchor_t - (2 + 2 * ch) for ch in range(n)], dtype=np.float64)

    # Run population baseline vs delay-plastic training over 6 presentations
    pop_plastic = DendriticPAULAPopulation(
        num_neurons=1, num_inputs=n, num_branches=2, max_delay=30,
        beta_z=0.92, psp_decay=0.85, eta_branch=0.5, eta_delay=0.7,
        consolidation_gamma=0.0, delay_plasticity_enabled=True, recruit_enabled=False,
    )
    pop_frozen = DendriticPAULAPopulation(
        num_neurons=1, num_inputs=n, num_branches=2, max_delay=30,
        beta_z=0.92, psp_decay=0.85, eta_branch=0.5, eta_delay=0.0,
        consolidation_gamma=0.0, delay_plasticity_enabled=False, recruit_enabled=False,
    )

    # Measure forward wave peak vs reversed wave peak
    rev_seq = wave_seq[:, ::-1].copy()
    for _ in range(8):
        # Train at the end of the sequence so delays align the entire wave to the same tick
        pop_plastic.reset_temporal_state()
        for t in range(anchor_t + 1):
            pop_plastic.step(wave_seq[t])
        # Direct local M1 update at anchor_t
        ages = pop_plastic._last_ages
        b_p = 0
        pop_plastic.delays[0, b_p] += 0.7 * (ages - pop_plastic.delays[0, b_p])
        pop_plastic.delays[0, b_p] = np.clip(pop_plastic.delays[0, b_p], 0.0, 30.0)
        # Re-sample with updated delays
        d_x = pop_plastic.x_hist[
            (pop_plastic._hist_ptr - np.round(pop_plastic.delays[0, b_p]).astype(int)) % pop_plastic._hist_len,
            np.arange(n),
        ]
        pop_plastic.weights[0, b_p] = d_x / (np.linalg.norm(d_x) + 1e-8)

        pop_frozen.reset_temporal_state()
        for t in range(anchor_t + 1):
            pop_frozen.step(wave_seq[t])
        d_xf = pop_frozen._last_delayed_x[0, 0]
        pop_frozen.weights[0, 0] = d_xf / (np.linalg.norm(d_xf) + 1e-8)

    # Verify arrival-time spread collapsed onto simultaneous arrival and forward > reversed selectivity
    aligned_arrival = np.array([2 + 2 * ch for ch in range(n)], dtype=np.float64) + pop_plastic.delays[0, 0]
    spread_before = np.std([2 + 2 * ch for ch in range(n)])
    spread_after = np.std(aligned_arrival)
    assert spread_after < 0.2 * spread_before, f"spread_after={spread_after}, spread_before={spread_before}"
    assert np.max(np.abs(pop_plastic.delays[0, 0] - expected_lags)) < 0.25

    # Compare order-selectivity: forward wave vs reversed wave
    fwd_p, _, _ = pop_plastic.run_episode(wave_seq)
    rev_p, _, _ = pop_plastic.run_episode(rev_seq)
    fwd_f, _, _ = pop_frozen.run_episode(wave_seq)
    rev_f, _, _ = pop_frozen.run_episode(rev_seq)
    gap_plastic = float(fwd_p[0] - rev_p[0])
    gap_frozen = float(fwd_f[0] - rev_f[0])
    assert gap_plastic > 0.35, f"Expected strong order selectivity, got {gap_plastic}"
    assert gap_plastic > 2.0 * max(0.05, gap_frozen)


def test_m0_branch_recruitment_preserves_consolidated_pattern():
    n = 16
    pop = DendriticPAULAPopulation(
        num_neurons=2,
        num_inputs=n,
        num_branches=4,
        max_delay=8,
        beta_z=0.90,
        psp_decay=0.5,
        shunting_mode="cosine",
        eta_branch=0.3,
        consolidation_gamma=0.8,
        novelty_threshold=0.5,
        recruit_m0_threshold=0.5,
        recruit_enabled=True,
    )
    pat_a = np.zeros((10, n))
    pat_a[:, :4] = 1.0
    pat_b = np.zeros((10, n))
    pat_b[:, 8:12] = 1.0  # Orthogonal pattern for neuron 0

    for _ in range(4):
        pop.learn_episode(pat_a, target_neuron=0, m0_target=0.0, m1_target=1.0)
    score_a_before, _, _ = pop.run_episode(pat_a)

    # Now expose neuron 0 to orthogonal Pattern B with M_0 surprise -> recruits branch 1
    res = pop.learn_episode(pat_b, target_neuron=0, m0_target=1.0, m1_target=1.0)
    assert res["recruited"] is True
    assert int(pop.active_mask[0].sum()) == 2

    score_a_after, _, _ = pop.run_episode(pat_a)
    score_b_after, _, _ = pop.run_episode(pat_b)
    assert abs(score_a_after[0] - score_a_before[0]) / max(score_a_before[0], 1e-8) < 0.01
    assert score_b_after[0] > 0.90


def test_network_integration_and_reset_additional_state():
    net = NeuronNetwork(num_neurons=0, synapses_per_neuron=0)
    params = _make_params(num_inputs=6, c=4, lam=5.0, r_base=0.4, b_base=0.6)
    n0 = DendriticPAULANeuron(
        0,
        params,
        log_level="WARNING",
        metadata={"dendritic_paula": True, "num_branches": 4, "max_delay": 8, "soma_drive_gain": 2.0},
    )
    for sid in range(6):
        n0.add_synapse(sid, distance_to_hillock=1)
    n0.add_axon_terminal(0, distance_from_hillock=1)
    net.network.neurons[0] = n0
    net.network.optimize_runtime_connections()

    for tick in range(15):
        net.set_external_input(0, 0, 1.0, mod=np.array([0.0, 1.0]))
        net.set_external_input(0, 1, 1.0, mod=np.array([0.0, 0.0]))
        net.run_tick()

    assert n0.dendritic_update_count > 0
    assert np.linalg.norm(n0.branch_weights[0]) > 0.0

    net.reset_simulation()
    assert n0.dendritic_update_count == 0
    assert np.linalg.norm(n0.branch_weights) == 0.0
    assert n0.recruit_count == 0
    assert n0.z_trace.sum() == 0.0


def test_rank_order_fuse_is_scale_invariant():
    mod_a = {"left": 1.2, "forward": 0.8, "right": 0.1}
    mod_b = {"forward": 0.9, "left": 0.85, "right": 0.05}
    fused_1 = rank_order_fuse([mod_a, mod_b], top_m=3)

    # Scale mod_b by 100x -> rank order and fused choice must remain identical!
    mod_b_scaled = {k: v * 100.0 for k, v in mod_b.items()}
    fused_2 = rank_order_fuse([mod_a, mod_b_scaled], top_m=3)
    assert fused_1 == fused_2
    assert max(fused_1, key=fused_1.get) in ("left", "forward")


def test_fast_episode_and_batch_equivalence_and_hierarchical():
    rng = np.random.default_rng(99)
    n_in = 14
    n_p = 6
    k = 5
    pop = DendriticPAULAPopulation(
        num_neurons=n_p, num_inputs=n_in, num_branches=k, max_delay=12,
        beta_z=0.90, psp_decay=0.70, shunting_mode="cosine",
        eta_branch=0.25, eta_neg=0.15, eta_delay=0.25,
        novelty_threshold=0.70, recruit_enabled=True, signed_weights=True,
        use_rank_readout=False,
    )
    seqs = [(rng.random((20, n_in)) < 0.35).astype(np.float64) for _ in range(12)]
    for i, s in enumerate(seqs):
        pop.learn_episode(s, target_neuron=i % n_p, m1_negative=0.2)

    X_test = np.stack(seqs[:6], axis=0)
    batch_scores = pop.evaluate_batch_fast(X_test, batch_size=3, use_rank=False)
    batch_traces = pop.evaluate_batch_fast(X_test, batch_size=3, use_rank=False, return_traces=True)
    for i in range(len(X_test)):
        s_slow, t_slow, b_slow = pop.run_episode(X_test[i], return_trace=False)
        ep_fast = pop.run_episode_fast(X_test[i], return_trace=True)
        ep_slow = pop.run_episode(X_test[i], return_trace=True)
        assert np.max(np.abs(s_slow - ep_fast["peak_scores"])) < 1e-11
        assert np.array_equal(t_slow, ep_fast["peak_ticks"])
        assert np.array_equal(b_slow, ep_fast["peak_branches"])
        assert np.max(np.abs(ep_slow["trace"] - ep_fast["trace"])) < 1e-11
        assert np.max(np.abs(s_slow - batch_scores[i])) < 1e-5
        assert np.max(np.abs(ep_slow["trace"] - batch_traces[i])) < 1e-5

    # Hierarchical 2-layer local training check
    hier = HierarchicalPAULAD(num_inputs=n_in, num_classes=3, l1_neurons=8, l1_branches=2, l1_max_delay=6, l2_branches=4, l2_max_delay=10)
    for i, s in enumerate(seqs[:9]):
        hier.learn_episode(s, label=i % 3, update_l1=True, m1_negative=0.1)
    h_scores = hier.predict_scores(X_test)
    assert h_scores.shape == (6, 3)
    assert np.all(np.isfinite(h_scores))


def test_rust_cdylib_matches_python_to_machine_precision():
    from frontier_lab.rust_paula_d import rust_eval_batch, rust_train_epoch

    rng = np.random.default_rng(2027)
    n_in, n_p, k = 18, 6, 8
    X = (rng.random((24, 28, n_in)) < 0.3).astype(np.float64) * rng.uniform(0.5, 2.0, size=(24, 28, n_in))
    targets = np.array([i % n_p for i in range(24)], dtype=np.int64)
    ctx = rng.normal(size=(24, 3))

    for signed_w in (False, True):
        for mode in ("cosine", "tanimoto", "l1_shunt"):
            kwargs = dict(
                num_neurons=n_p, num_inputs=n_in, num_branches=k, max_delay=12,
                beta_z=0.91, psp_decay=0.72, shunting_mode=mode, eta_branch=0.25,
                eta_neg=0.15, eta_delay=0.22, consolidation_gamma=0.5,
                novelty_threshold=0.72, recruit_enabled=True, signed_weights=signed_w,
                context_dim=3, use_rank_readout=False,
            )
            pop_py = DendriticPAULAPopulation(**kwargs)
            pop_rs = DendriticPAULAPopulation(**kwargs)

            for i in range(24):
                pop_py.learn_episode(X[i], target_neuron=int(targets[i]), ctx=ctx[i], m1_negative=0.25)
            rs_stat = rust_train_epoch(pop_rs, X, targets=targets, ctx=ctx, m1_negative=0.25)

            assert pop_py.recruit_count == pop_rs.recruit_count == rs_stat["recruited"]
            assert np.array_equal(pop_py.active_mask, pop_rs.active_mask)
            assert np.max(np.abs(pop_py.weights - pop_rs.weights)) < 1e-11
            assert np.max(np.abs(pop_py.delays - pop_rs.delays)) < 1e-11
            assert np.max(np.abs(pop_py.kappa - pop_rs.kappa)) < 1e-11
            assert np.max(np.abs(pop_py.context_weights - pop_rs.context_weights)) < 1e-11

            # Verify eval equivalence across all 24 samples
            rs_eval = rust_eval_batch(pop_rs, X, ctx=ctx, use_rank=False, return_traces=True)
            for i in range(24):
                ep = pop_py.run_episode(X[i], ctx=ctx[i], return_trace=True)
                assert np.max(np.abs(ep["peak_scores"] - rs_eval["peak_scores"][i])) < 1e-11
                assert np.array_equal(ep["peak_ticks"], rs_eval["peak_ticks"][i])
                assert np.array_equal(ep["peak_branches"], rs_eval["peak_branches"][i])
                assert np.max(np.abs(ep["trace"] - rs_eval["traces"][i])) < 1e-11


def test_decorrelated_readout_woodbury_and_class_il_order_invariance():
    from frontier_lab.paula_delay_cortex import PAULADecorrelatedReadout

    rng = np.random.default_rng(77)
    D, C, N = 64, 5, 120
    R = rng.normal(size=(N, D))
    y = np.array([i % C for i in range(N)], dtype=np.int64)

    ro_b1 = PAULADecorrelatedReadout(feat_dim=D, num_outputs=C, alpha=5.0)
    ro_b64 = PAULADecorrelatedReadout(feat_dim=D, num_outputs=C, alpha=5.0)
    ro_class_il = PAULADecorrelatedReadout(feat_dim=D, num_outputs=C, alpha=5.0)

    ro_b1.fit_stream(R, y, batch_size=1)
    ro_b64.fit_stream(R, y, batch_size=64)

    # Exact Class-Incremental sequential stream: class 0 -> class 1 -> ... -> class 4
    for c in range(C):
        mask = y == c
        ro_class_il.fit_stream(R[mask], y[mask], batch_size=16)

    assert np.max(np.abs(ro_b1.W - ro_b64.W)) < 1e-10
    assert np.max(np.abs(ro_b1.P - ro_b64.P)) < 1e-10
    assert np.max(np.abs(ro_b1.W - ro_class_il.W)) < 1e-10
    assert np.max(np.abs(ro_b1.P - ro_class_il.P)) < 1e-10


def test_paula_delay_cortex_shunting_scale_invariance_and_local_delay_adapt():
    from frontier_lab.paula_delay_cortex import PAULADelayCortex

    rng = np.random.default_rng(19)
    X = (rng.random((12, 30, 40)) < 0.25).astype(np.float64) * rng.uniform(0.5, 2.0, size=(12, 30, 40))

    ctx_shunt = PAULADelayCortex(
        n_inputs=40, h_neurons=64, fan_in=8, fan_rec=4, max_in_delay=10,
        shunting_enabled=True, shunting_eps=1e-9, thresh_min=0.0, thresh_max=0.0,
        rec_rho=0.6, seed=11,
    )
    f_1 = ctx_shunt.forward(X)
    f_10 = ctx_shunt.forward(X * 10.0)
    f_01 = ctx_shunt.forward(X * 0.1)
    assert np.max(np.abs(f_1 - f_10)) < 1e-4
    assert np.max(np.abs(f_1 - f_01)) < 1e-3

    ctx_noshunt = PAULADelayCortex(
        n_inputs=40, h_neurons=64, fan_in=8, fan_rec=4, max_in_delay=10,
        shunting_enabled=False, thresh_min=0.0, thresh_max=0.0,
        rec_rho=0.6, seed=11,
    )
    fn_1 = ctx_noshunt.forward(X)
    fn_10 = ctx_noshunt.forward(X * 10.0)
    assert np.max(np.abs(fn_1 - fn_10)) > 1.0  # Unnormalized scales wildly

    # Unsupervised delay adapt on sequential wave collapses arrival spread across cortical afferents
    wave = np.zeros((1, 24, 16), dtype=np.float64)
    for ch in range(16):
        wave[0, ch, ch] = 1.0
    ctx_ad = PAULADelayCortex(
        n_inputs=16, h_neurons=32, fan_in=16, fan_rec=0, max_in_delay=20,
        shunting_enabled=True, psp_decay=0.80, beta_z=0.92, rec_rho=0.0,
        thresh_min=0.0, thresh_max=0.0, tonotopic_frac=0.0, seed=5,
    )
    ctx_ad.in_w[:] = 1.0 / 16.0  # Uniform positive weights across channels
    arr_before = np.mean([np.std(ctx_ad.in_idx[h] + ctx_ad.in_d[h]) for h in range(32)])
    updates = ctx_ad.adapt_delays_unsupervised(np.repeat(wave, 15, axis=0), eta_d=0.4, topk_winners=32, min_act_thresh=0.0)
    assert updates > 0
    arr_after = np.mean([np.std(ctx_ad.in_idx[h] + ctx_ad.in_d[h]) for h in range(32)])
    assert arr_after < 0.75 * arr_before, f"arr_after={arr_after} >= 0.75 * {arr_before}"


def test_paula_d_v2_resonance_sfa_neurobench_and_columnar_order_invariance():
    from frontier_lab.paula_delay_cortex import (
        ColumnarBlockDecorrelatedReadout,
        PAULADelayCortex,
        PAULADelayCortexV2,
        PAULADecorrelatedReadout,
    )

    rng = np.random.default_rng(314)
    X = (rng.random((10, 40, 24)) < 0.3).astype(np.float64) * rng.uniform(0.4, 1.5, size=(10, 40, 24))

    # 1. Exact agreement between v1 and v2 when resonance & SFA are disabled
    c1 = PAULADelayCortex(n_inputs=24, h_neurons=64, fan_in=8, fan_rec=4, max_in_delay=12, n_phases=4, seed=11)
    c2 = PAULADelayCortexV2(
        n_inputs=24, h_neurons=64, fan_in=8, fan_rec=4, max_in_delay=12, n_phases=4,
        res_omega_max=0.0, sfa_beta=0.0, seed=11,
    )
    f1 = c1.forward(X)
    f2 = c2.forward(X)
    assert np.max(np.abs(f1 - f2)) < 1e-12
    assert 0.0 <= c2.last_sparsity <= 1.0
    assert c2.last_synops_per_sample > 0.0

    # 2. SFA increases activation sparsity; resonance produces bounded finite frequency-tuned features
    c2_sfa = PAULADelayCortexV2(
        n_inputs=24, h_neurons=64, fan_in=8, fan_rec=4, max_in_delay=12, n_phases=4,
        res_omega_max=2.5, sfa_beta=0.45, sfa_decay=0.92, seed=11,
    )
    f_sfa = c2_sfa.forward(X)
    assert np.all(np.isfinite(f_sfa))
    assert c2_sfa.last_sparsity > c2.last_sparsity

    # 3. Columnar-block readout cuts memory by ~Gx and remains Class-IL order-invariant (< 1e-10)
    D, C, N = 128, 4, 80
    R = rng.normal(size=(N, D))
    y = np.array([i % C for i in range(N)], dtype=np.int64)
    full = PAULADecorrelatedReadout(feat_dim=D, num_outputs=C, alpha=2.0)
    col_iid = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=8, alpha=2.0, n_phases=4)
    col_seq = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=8, alpha=2.0, n_phases=4)
    assert col_iid.memory_bytes < full.P.nbytes / 4

    col_iid.fit_stream(R, y, batch_size=32)
    for c in range(C):
        mask = y == c
        col_seq.fit_stream(R[mask], y[mask], batch_size=8)
    assert np.max(np.abs(col_iid.predict_scores(R) - col_seq.predict_scores(R))) < 1e-10
