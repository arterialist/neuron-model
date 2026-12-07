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
    col_iid = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=8, alpha=2.0, n_phases=4, fast_gram_mode=True)
    col_seq = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=8, alpha=2.0, n_phases=4, fast_gram_mode=True)
    col_wb = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=8, alpha=2.0, n_phases=4, fast_gram_mode=False)
    assert col_iid.memory_bytes < full.P.nbytes / 4

    col_iid.fit_stream(R, y, batch_size=32)
    col_wb.fit_stream(R, y, batch_size=32)
    for c in range(C):
        mask = y == c
        col_seq.fit_stream(R[mask], y[mask], batch_size=8)
    assert np.max(np.abs(col_iid.predict_scores(R) - col_seq.predict_scores(R))) < 1e-10
    assert np.max(np.abs(col_iid.predict_scores(R) - col_wb.predict_scores(R))) < 1e-11

    # Also verify exact < 1e-11 match against B=1 Sherman-Morrison for G=1
    sm1 = PAULADecorrelatedReadout(feat_dim=D, num_outputs=C, alpha=2.0)
    fg1 = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=1, alpha=2.0, fast_gram_mode=True)
    sm1.fit_stream(R, y, batch_size=1)
    fg1.fit_stream(R, y, batch_size=256)
    assert np.max(np.abs(sm1.predict_scores(R) - fg1.predict_scores(R))) < 1e-11

    # Verify interleaved minicolumns (G=4) are exact-order-invariant (< 1e-10)
    col_il_iid = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=4, alpha=2.0, fast_gram_mode=True, interleaved=True)
    col_il_seq = ColumnarBlockDecorrelatedReadout(feat_dim=D, num_outputs=C, n_columns=4, alpha=2.0, fast_gram_mode=True, interleaved=True)
    col_il_iid.fit_stream(R, y, batch_size=32)
    for c in range(C):
        mask = y == c
        col_il_seq.fit_stream(R[mask], y[mask], batch_size=8)
    assert np.max(np.abs(col_il_iid.predict_scores(R) - col_il_seq.predict_scores(R))) < 1e-10
    assert len(col_il_iid.col_indices[0]) == D // 4


def test_reliability_gated_rank_fuse_scale_invariance_and_dropout_recovery():
    from neuron.extensions.dendritic_paula import reliability_gated_rank_fuse

    rng = np.random.default_rng(123)
    N, C = 40, 10
    y = rng.integers(0, C, size=N)
    #Sharp signal in modality 1, weak/noisy in modality 2
    s1 = rng.normal(0.0, 0.1, size=(N, C))
    s1[np.arange(N), y] += 3.0
    s2 = rng.normal(0.0, 0.1, size=(N, C))
    s2[np.arange(N), y] += 2.5

    base = reliability_gated_rank_fuse([s1, s2], top_m=4)
    scaled_up = reliability_gated_rank_fuse([s1, s2 * 10.0], top_m=4)
    scaled_dn = reliability_gated_rank_fuse([s1, s2 * 0.1], top_m=4)
    assert np.max(np.abs(base - scaled_up)) < 1e-6
    assert np.max(np.abs(base - scaled_dn)) < 1e-6

    # Dropout of modality 2 (all zeros) must recover modality 1 cleanly!
    fused_drop = reliability_gated_rank_fuse([s1, np.zeros_like(s2)], top_m=4)
    acc_drop = float((fused_drop.argmax(axis=1) == y).mean())
    assert acc_drop == 1.0


def test_autonomous_branch_readout_context_free_reversal_and_lesion():
    from frontier_lab.paula_delay_cortex import PAULAAutonomousBranchReadout

    rng = np.random.default_rng(77)
    D, C = 32, 4
    # Construct separable features for two conflicting associations (Rule A and Rule B) on shared inputs
    W_true_A = rng.normal(size=(D, C))
    W_true_B = rng.normal(size=(D, C))

    def make_batches(W_true, n_batches=10, bs=48):
        out = []
        for _ in range(n_batches):
            X = rng.normal(size=(bs, D))
            X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
            y = (X @ W_true).argmax(axis=1)
            out.append((X, y))
        return out

    ro = PAULAAutonomousBranchReadout(feat_dim=D, num_outputs=C, num_branches=4, alpha=1.0)
    # Phase 1: Rule A (10 batches) - zero context vector!
    for Xb, yb in make_batches(W_true_A, n_batches=10):
        ro.step_stream_batch(Xb, yb)
    assert ro.n_recruited == 1

    # Phase 2: Unannounced Rule B (10 batches) - must autonomously recruit Branch 1
    for Xb, yb in make_batches(W_true_B, n_batches=10):
        ro.step_stream_batch(Xb, yb)
    assert ro.n_recruited == 2
    assert ro.active_branch == 1

    # Phase 3: Unannounced return to Rule A - must switch back to Branch 0 within <= 2 batches!
    p3_batches = make_batches(W_true_A, n_batches=6)
    ro.step_stream_batch(*p3_batches[0])
    if ro.active_branch != 0:
        ro.step_stream_batch(*p3_batches[1])
    assert ro.active_branch == 0, f"Expected auto switch back to Branch 0, got {ro.active_branch}"

    # Verify high recall on Rule A, and causal collapse if Branch 0 is lesioned
    X_val, y_val = make_batches(W_true_A, n_batches=1, bs=200)[0]
    acc_intact = float((ro.predict_active(X_val).argmax(axis=1) == y_val).mean())
    assert acc_intact > 0.85

    ro.lesion_branch(0)
    acc_lesioned = float((ro.predict_active(X_val).argmax(axis=1) == y_val).mean())
    assert acc_lesioned < 0.45


def test_paula_edelay_local_weight_and_delay_eligibility_reduces_loss():
    from frontier_lab.paula_delay_cortex import (
        HierarchicalA1A2PAULAD,
        PAULADelayCortexV2,
        PAULAeDelayCortex,
    )

    # 1. Verify forward_with_seq matches forward to machine precision
    rng = np.random.default_rng(101)
    X_rnd = (rng.random((6, 30, 12)) < 0.3).astype(np.float64)
    v2 = PAULADelayCortexV2(n_inputs=12, h_neurons=32, fan_in=6, max_in_delay=10, n_phases=3, res_omega_max=2.0, seed=11)
    f_only = v2.forward(X_rnd)
    f_seq, seq_out = v2.forward_with_seq(X_rnd)
    assert np.max(np.abs(f_only - f_seq)) < 1e-12
    assert seq_out.shape == (6, 30, 32)

    # 2. Construct pure timing-lag classification task where channel totals are IDENTICAL across classes!
    #    Class 0: ch0 fires at t=5, ch1 fires at t=5 (gap 0)
    #    Class 1: ch0 fires at t=5, ch1 fires at t=17 (gap 12)
    #    Class 2: ch0 fires at t=17, ch1 fires at t=5 (gap -12)
    n_samples, t_len, n_ch = 240, 32, 6
    X = np.zeros((n_samples, t_len, n_ch), dtype=np.float64)
    y = np.array([i % 3 for i in range(n_samples)], dtype=np.int64)
    for i in range(n_samples):
        jit = int(rng.integers(-1, 2))
        if y[i] == 0:
            X[i, 5 + jit, 0:2] = 1.0
            X[i, 5 + jit, 2:4] = 1.0
        elif y[i] == 1:
            X[i, 5 + jit, 0:2] = 1.0
            X[i, 17 + jit, 2:4] = 1.0
        else:
            X[i, 17 + jit, 0:2] = 1.0
            X[i, 5 + jit, 2:4] = 1.0

    X_tr, y_tr = X[:180], y[:180]
    X_te, y_te = X[180:], y[180:]

    # Compare PAULA-eDelay with feedback_mode="dfa" (zero weight transport) vs frozen delays/weights
    ed_full = PAULAeDelayCortex(
        n_inputs=n_ch, n_classes=3, h_neurons=48, fan_in=6, max_in_delay=18,
        n_phases=3, shunting_enabled=True, shunting_eps=1e-9, psp_decay=0.5, res_omega_max=1.5,
        lam_min=2.0, lam_max=5.0, tonotopic_frac=0.0, feedback_mode="dfa", seed=17,
    )
    ed_fixed_delay = PAULAeDelayCortex(
        n_inputs=n_ch, n_classes=3, h_neurons=48, fan_in=6, max_in_delay=18,
        n_phases=3, shunting_enabled=True, shunting_eps=1e-9, psp_decay=0.5, res_omega_max=1.5,
        lam_min=2.0, lam_max=5.0, tonotopic_frac=0.0, feedback_mode="dfa", seed=17,
    )

    init_delays = ed_full.in_d.copy()
    init_weights = ed_full.in_w.copy()

    l0, _ = ed_full.train_epoch(X_tr, y_tr, batch_size=30, eta_w=0.08, eta_d=0.40, eta_out=0.08)
    for _ in range(18):
        lf, _ = ed_full.train_epoch(X_tr, y_tr, batch_size=30, eta_w=0.08, eta_d=0.40, eta_out=0.08)
        ed_fixed_delay.train_epoch(X_tr, y_tr, batch_size=30, eta_w=0.08, eta_d=0.0, eta_out=0.08)

    assert lf < l0 * 0.5, f"Expected substantial local training loss reduction: {l0:.4f} -> {lf:.4f}"
    assert np.max(np.abs(ed_full.in_d - init_delays)) > 0.05
    assert np.max(np.abs(ed_full.in_w - init_weights)) > 0.05
    assert np.max(np.abs(ed_fixed_delay.in_d - init_delays)) == 0.0

    acc_full = float((ed_full.predict_scores(X_te).argmax(axis=1) == y_te).mean())
    assert acc_full > 0.90, f"Expected >90% on temporal lag discrimination via local eDelay, got {acc_full:.3f}"

    # Verify exact 10x / 0.1x scale invariance preserved after local delay+weight learning
    s_1 = ed_full.forward(X_te[:10])
    s_10 = ed_full.forward(X_te[:10] * 10.0)
    s_01 = ed_full.forward(X_te[:10] * 0.1)
    assert np.max(np.abs(s_1 - s_10)) < 1e-4
    assert np.max(np.abs(s_1 - s_01)) < 1e-3
    assert np.array_equal(ed_full.predict_scores(X_te * 10.0).argmax(axis=1), ed_full.predict_scores(X_te).argmax(axis=1))
    assert np.array_equal(ed_full.predict_scores(X_te * 0.1).argmax(axis=1), ed_full.predict_scores(X_te).argmax(axis=1))

    # 3. Verify HierarchicalA1A2PAULAD scale invariance & shape
    hier = HierarchicalA1A2PAULAD(raw_inputs=12, n_classes=3, use_on_off=True, h1=32, fan_in1=6, h2=24, fan_in2=8, n_phases=3, seed=7)
    hf1 = hier.forward(X_rnd)
    hf10 = hier.forward(X_rnd * 10.0)
    assert hf1.shape == (6, 3 * (32 + 24))
    assert np.max(np.abs(hf1 - hf10)) < 1e-3


def test_paula_cortex_v3_divisive_softwta_scale_invariance_and_learning():
    import pytest
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_cortex_v3 import (
        PAULAAuditorySTRFCortex,
        PAULADivisiveSoftWTALayer,
        PAULADivisiveVisionCortex,
        PAULAKrotovVisionCortex,
        PitchEquivariantPAULAD,
    )

    # Force CPU for deterministic < 1e-4 precision check
    layer = PAULADivisiveSoftWTALayer(
        in_channels=2, out_channels=16, kernel_size=(3, 3), padding=(1, 1),
        shunting_enabled=True, shunting_eps=1e-7, dual_polarity=True, device=torch.device("cpu"), seed=11,
    )
    rng = np.random.default_rng(7)
    X = torch.from_numpy((rng.random((20, 2, 12, 12)) + 0.1).astype(np.float32))
    cos_before = float((layer.forward(X) > 0).float().mean().item())
    stats = layer.fit_unsupervised(X, epochs=3, batch_size=10, patches_per_item=32, lr=0.15, temp=0.12, seed=11)
    assert stats["active_units"] >= 4
    assert all(not p.requires_grad for p in [layer.weight])

    out_1 = layer.forward(X)
    out_10 = layer.forward(X * 10.0)
    out_01 = layer.forward(X * 0.1)
    assert float((out_1 - out_10).abs().max().item()) < 1e-4
    assert float((out_1 - out_01).abs().max().item()) < 1e-3
    assert cos_before > 0.0

    # Audio STRF & Vision Cortex exact shape & scale invariance check
    aud = PAULAAuditorySTRFCortex(c1=16, c2=24, c3=32, shunting_eps=1e-7, unsupervised_epochs=1, device="cpu", seed=11)
    X_aud = (rng.random((6, 20, 28)) > 0.7).astype(np.float64) + 0.05
    aud.fit_unsupervised(X_aud)
    fa_1 = aud.extract_features(X_aud)
    fa_10 = aud.extract_features(X_aud * 10.0)
    assert fa_1.shape == (6, aud.feat_dim)
    assert np.max(np.abs(fa_1 - fa_10)) < 1e-4

    vis = PAULADivisiveVisionCortex(in_channels=3, c1=16, c2=24, c3=32, use_zca=True, unsupervised_epochs=1, device="cpu", seed=11)
    X_vis = rng.uniform(0.0, 1.0, size=(8, 3, 16, 16)).astype(np.float32)
    vis.fit_unsupervised(X_vis)
    fv_1 = vis.extract_features(X_vis)
    fv_10 = vis.extract_features(X_vis * 10.0)
    assert fv_1.shape == (8, vis.feat_dim)
    assert np.max(np.abs(fv_1 - fv_10)) < 1e-4

    pe = PitchEquivariantPAULAD(
        n_inputs=28,
        scales=[dict(h_neurons=32, fan_in=8, max_in_delay=8, psp_decay=0.6, res_omega_max=2.0)],
        freq_shifts=(-2, 0, 2), shunting_eps=1e-9, seed=11,
    )
    fp1 = pe.forward(X_aud)
    fp10 = pe.forward(X_aud * 10.0)
    assert fp1.shape == (6, pe.feat_dim)
    assert np.max(np.abs(fp1 - fp10)) < 1e-4

    kv = PAULAKrotovVisionCortex(in_channels=3, patch_size=4, k1=16, k2=8, use_v2=True, krotov_epochs=2, device="cpu", seed=11)
    X_kv = rng.uniform(0.0, 1.0, size=(12, 3, 18, 18)).astype(np.float32)
    kv.fit_unsupervised(X_kv, n_patches=500)
    fk1 = kv.extract_features(X_kv)
    fk10 = kv.extract_features(X_kv * 10.0)
    fk01 = kv.extract_features(X_kv * 0.1)
    assert fk1.shape == (12, kv.feat_dim)
    assert np.max(np.abs(fk1 - fk10)) < 1e-4
    assert np.max(np.abs(fk1 - fk01)) < 1e-4


def test_paula_cortex_v4_multiscale_continual_neurogenesis_and_auditory():
    import pytest
    torch = pytest.importorskip("torch")
    from frontier_lab.paula_cortex_v4 import (
        ContinualPAULAKrotovCortex,
        PAULAKrotovAuditorySTRF,
        PAULAMultiScaleKrotovCortex,
        PitchTimeEquivariantPAULAD,
    )
    from frontier_lab.paula_delay_cortex import ColumnarBlockDecorrelatedReadout

    rng = np.random.default_rng(42)

    # 1. PAULAMultiScaleKrotovCortex: scale invariance, active units, streaming vs batch equivalence
    X_img = rng.uniform(0.05, 1.0, size=(16, 3, 20, 20)).astype(np.float32)
    y_img = np.array([i % 4 for i in range(16)], dtype=np.int64)
    ms = PAULAMultiScaleKrotovCortex(
        in_channels=3, stream_specs=((6, 16), (4, 12)), use_v2=True, k2=10, c_lat=8,
        grid_sizes=(2,), pool_mode="avg_max_blend", krotov_epochs=2, device="cpu", seed=11,
    )
    st = ms.fit_unsupervised(X_img, n_patches=600)
    assert st["s0_ps6_active"] >= 4
    assert st["s1_ps4_active"] >= 4
    assert st["v2_active"] >= 3

    f1 = ms.extract_features(X_img, batch_size=8)
    f10 = ms.extract_features(X_img * 10.0, batch_size=8)
    f01 = ms.extract_features(X_img * 0.1, batch_size=8)
    assert f1.shape == (16, ms.feat_dim)
    assert np.max(np.abs(f1 - f10)) < 1e-4
    assert np.max(np.abs(f1 - f01)) < 1e-4

    ro_batch = ColumnarBlockDecorrelatedReadout(ms.feat_dim, 4, n_columns=2, alpha=0.5, fast_gram_mode=True)
    ro_stream = ColumnarBlockDecorrelatedReadout(ms.feat_dim, 4, n_columns=2, alpha=0.5, fast_gram_mode=True)
    ro_batch.fit_stream(f1, y_img, batch_size=8)
    ms.fit_readout_streaming(ro_stream, X_img, y_img, batch_size=8, bilateral_flip_train=False)
    assert np.max(np.abs(ro_batch.predict_scores(f1) - ro_stream.predict_scores(f1))) < 1e-4
    ro_batch.set_alpha(1.0)
    ro_stream.set_alpha(1.0)
    assert np.max(np.abs(ro_batch.predict_scores(f1) - ro_stream.predict_scores(f1))) < 1e-4

    # 2. ContinualPAULAKrotovCortex: exact 0.0 Cohort-0 drift after Cohort-1 recruitment
    X_t0 = rng.uniform(0.0, 0.4, size=(24, 3, 18, 18)).astype(np.float32)
    X_t1 = rng.uniform(0.5, 1.0, size=(24, 3, 18, 18)).astype(np.float32)
    X_t1[:, :, :9, :] *= 0.2
    y_t0 = np.array([i % 2 for i in range(24)], dtype=np.int64)
    y_t1 = np.array([2 + (i % 2) for i in range(24)], dtype=np.int64)

    cn = ContinualPAULAKrotovCortex(
        in_channels=3, n_classes=4, n_tasks=2, mode="neurogenesis", patch_size=4,
        k_total=32, k_base=16, krotov_epochs=2, device="cpu", seed=11,
    )
    cn.observe_and_train_task(0, X_t0, y_t0)
    w0_locked = cn.cohorts[0]["w"].clone()
    r0_before = cn.extract_cohort_features(X_t0, 0)
    st1 = cn.observe_and_train_task(1, X_t1, y_t1)
    assert st1["mean_novelty"] > 0.0
    assert st1["recruited_k"] > 0.0
    assert len(cn.cohorts) == 2
    assert float((cn.cohorts[0]["w"] - w0_locked).abs().max().item()) == 0.0
    assert np.max(np.abs(cn.extract_cohort_features(X_t0, 0) - r0_before)) == 0.0
    scores = cn.predict_scores(np.concatenate([X_t0[:4], X_t1[:4]], axis=0))
    cache_check = {}
    scores_c1 = cn.predict_scores_cached(np.concatenate([X_t0[:4], X_t1[:4]], axis=0), cache_check)
    scores_c2 = cn.predict_scores_cached(np.concatenate([X_t0[:4], X_t1[:4]], axis=0), cache_check)
    assert scores.shape == (8, 4)
    assert np.max(np.abs(scores - scores_c1)) == 0.0
    assert np.max(np.abs(scores - scores_c2)) == 0.0

    # 3. PAULAKrotovAuditorySTRF & PitchTimeEquivariantPAULAD: scale invariance & time-reversal sensitivity
    X_aud = np.zeros((8, 28, 36), dtype=np.float64)
    for i in range(8):
        for t in range(4, 14):
            X_aud[i, t, min(35, t + (i % 4) * 3)] = 1.0 + 0.2 * (i % 3)
    strf = PAULAKrotovAuditorySTRF(
        n_channels=36, kernel_size=(5, 7), stride=(1, 2), k_strf=16,
        n_phases=4, n_freq_bands=6, freq_shifts=(-2, 0, 2), krotov_epochs=2, device="cpu", seed=11,
    )
    st_s = strf.fit_unsupervised(X_aud, n_patches=400)
    assert st_s["strf_active"] >= 4
    fs1 = strf.forward(X_aud, batch_size=4)
    fs10 = strf.forward(X_aud * 10.0, batch_size=4)
    fs01 = strf.forward(X_aud * 0.1, batch_size=4)
    fs_rev = strf.forward(X_aud[:, ::-1, :].copy(), batch_size=4)
    assert fs1.shape == (8, strf.feat_dim)
    assert np.max(np.abs(fs1 - fs10)) < 1e-4
    assert np.max(np.abs(fs1 - fs01)) < 1e-4
    assert np.linalg.norm(fs1 - fs_rev) > 0.1

    pte = PitchTimeEquivariantPAULAD(
        n_inputs=36,
        scales=[dict(h_neurons=24, fan_in=8, max_in_delay=8, psp_decay=0.55, res_omega_max=2.0)],
        freq_shifts=(-2, 0, 2), time_scales=(0.85, 1.0, 1.15), onset_align=True, shunting_eps=1e-9, seed=11,
    )
    fp1 = pte.forward(X_aud)
    fp10 = pte.forward(X_aud * 10.0)
    fp01 = pte.forward(X_aud * 0.1)
    assert fp1.shape == (8, pte.feat_dim)
    assert np.max(np.abs(fp1 - fp10)) < 1e-4
    assert np.max(np.abs(fp1 - fp01)) < 1e-3

