"""Numerical parity & speedup tests for Rust spiking PAULA kernels."""

from __future__ import annotations

import time
import numpy as np
import torch

from frontier_lab.paula_spiking_rs.bridge import (
    rust_available,
    rust_forward_sequence,
    rust_sparse_drive,
)


def _torch_ref_drive(X: torch.Tensor, w_bin: torch.Tensor) -> torch.Tensor:
    B, T, _ = X.shape
    d_slots, _, out_dim = w_bin.shape
    out = torch.zeros((B, T, out_dim), dtype=torch.float32)
    for k in range(d_slots):
        if k >= T:
            break
        out[:, k:, :] += X[:, : T - k, :] @ w_bin[k]
    return out


def _torch_ref_forward(
    I_arr: torch.Tensor,
    r_eff: torch.Tensor,
    b_eff: torch.Tensor,
    inv_lam: torch.Tensor,
    W_rec: torch.Tensor | None,
    *,
    c_ref: float,
    p_spike: float,
    ei_shunting: bool,
    g_shunt: float,
    beta_inh: float,
    w_lat_inh: float,
    sfa_enabled: bool,
    sfa_inc: float,
    sfa_decay: float,
    kwta_k: int,
    psi_mode: str,
    psi_width: float,
    psi_spike_boost: float,
):
    B, T, H = I_arr.shape
    S = torch.zeros((B, H), dtype=torch.float32)
    O_prev = torch.zeros((B, H), dtype=torch.float32)
    t_last = torch.full((B, H), -1e9, dtype=torch.float32)
    a_sfa = torch.zeros((B, H), dtype=torch.float32)
    I_inh = torch.zeros((B,), dtype=torch.float32)

    O_seq = torch.zeros((B, T, H), dtype=torch.float32)
    psi_hist = torch.zeros((T, B, H), dtype=torch.float32)
    o_prev_hist = torch.zeros((T, B, H), dtype=torch.float32) if W_rec is not None else None
    v_sum = torch.zeros((B, H), dtype=torch.float32)
    inv_l = inv_lam.unsqueeze(0)

    for t in range(T):
        I_t = I_arr[:, t, :]
        if W_rec is not None:
            I_t = I_t + (O_prev @ W_rec)
        if o_prev_hist is not None:
            o_prev_hist[t] = O_prev
        if sfa_enabled:
            a_sfa = float(sfa_decay) * a_sfa + float(sfa_inc) * O_prev
        if ei_shunting:
            I_inh = float(beta_inh) * I_inh + (1.0 - float(beta_inh)) * O_prev.mean(dim=1)
            leak = (1.0 + float(g_shunt) * I_inh).unsqueeze(1)
            inh_sub = float(w_lat_inh) * I_inh.unsqueeze(1)
            S = torch.clamp(S + inv_l * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
        else:
            S = torch.clamp(S + inv_l * (-S + I_t), -1000.0, 1000.0)
        v_sum += S

        dt_fire = float(t) - t_last
        r_tick = r_eff + a_sfa if sfa_enabled else r_eff
        b_tick = b_eff + a_sfa if sfa_enabled else b_eff
        thresh = torch.where(dt_fire <= float(c_ref), b_tick, r_tick)
        thresh = torch.where(torch.abs(S) < 0.005, r_tick, thresh)
        fired = (S >= thresh) & (dt_fire >= float(c_ref))
        if kwta_k > 0:
            for b in range(B):
                if int(fired[b].sum().item()) > kwta_k:
                    idx_f = torch.nonzero(fired[b], as_tuple=False).squeeze(1)
                    margins = S[b, idx_f] - thresh[b, idx_f]
                    keep = torch.topk(margins, k=kwta_k, largest=True).indices
                    fired[b].zero_()
                    fired[b, idx_f[keep]] = True

        O_cur = torch.where(fired, torch.full_like(S, float(p_spike)), torch.zeros_like(S))
        S = torch.where(fired, torch.zeros_like(S), S)
        t_last = torch.where(fired, torch.full_like(t_last, float(t)), t_last)
        O_seq[:, t, :] = O_cur
        O_prev = O_cur

        if psi_mode == "membrane":
            psi = torch.ones_like(S)
        else:
            s_prox = torch.where(fired, thresh, S)
            scale_w = torch.clamp(thresh * float(psi_width), min=0.05)
            psi = torch.clamp(1.0 - torch.abs(s_prox - thresh) / scale_w, min=0.0)
            if psi_spike_boost > 0.0:
                psi = torch.clamp(psi + float(psi_spike_boost) * (O_cur / max(1e-6, float(p_spike))), max=2.0)
        psi_hist[t] = psi

    return O_seq, psi_hist, o_prev_hist, v_sum


def test_sparse_drive_parity_b32_and_b1():
    assert rust_available(), "libpaula_spiking.dylib failed to load"
    g = torch.Generator().manual_seed(7)
    for B in (32, 1):
        T, in_d, out_d, D = 80, 140, 256, 21
        X = (torch.rand((B, T, in_d), generator=g) > 0.88).to(torch.float32) * torch.rand((B, T, in_d), generator=g) * 2.0
        w_bin = torch.randn((D, in_d, out_d), generator=g) * 0.25
        ref = _torch_ref_drive(X, w_bin)
        rs = rust_sparse_drive(X, w_bin)
        diff = float((ref - rs).abs().max().item())
        assert diff < 1e-4, f"Sparse drive parity failed for B={B}: max_diff={diff}"


def test_forward_sequence_vanilla_and_evolved_parity():
    assert rust_available(), "libpaula_spiking.dylib failed to load"
    g = torch.Generator().manual_seed(19)
    B, T, H = 16, 60, 128
    I_arr = torch.randn((B, T, H), generator=g) * 0.65

    # (a) Vanilla config
    r_eff = torch.full((1, H), 0.35, dtype=torch.float32)
    b_eff = torch.full((1, H), 0.80, dtype=torch.float32)
    inv_lam = torch.full((H,), 1.0 / 10.0, dtype=torch.float32)
    o_ref, p_ref, _, v_ref = _torch_ref_forward(
        I_arr, r_eff, b_eff, inv_lam, None,
        c_ref=4.0, p_spike=1.0, ei_shunting=False, g_shunt=0.0, beta_inh=0.55, w_lat_inh=0.0,
        sfa_enabled=False, sfa_inc=0.0, sfa_decay=0.9, kwta_k=0, psi_mode="threshold",
        psi_width=0.7, psi_spike_boost=1.0,
    )
    o_rs, p_rs, _, v_rs = rust_forward_sequence(
        I_arr, r_eff, b_eff, inv_lam, None,
        c_ref=4.0, p_spike=1.0, ei_shunting=False, g_shunt=0.0, beta_inh=0.55, w_lat_inh=0.0,
        sfa_enabled=False, sfa_inc=0.0, sfa_decay=0.9, kwta_k=0, psi_mode="threshold",
        psi_width=0.7, psi_spike_boost=1.0, record_psi=True,
    )
    assert float((o_ref - o_rs).abs().max().item()) < 1e-4
    assert float((p_ref - p_rs).abs().max().item()) < 1e-4
    assert float((v_ref - v_rs).abs().max().item()) < 1e-4

    # (b) Evolved config with heterogeneous tau, SFA, E-I shunting, W_rec, k-WTA
    r_eff2 = 0.20 + 0.1 * torch.rand((B, H), generator=g)
    b_eff2 = r_eff2 + 0.45
    inv_lam2 = 1.0 / (4.0 + 18.0 * torch.rand((H,), generator=g))
    W_rec = torch.randn((H, H), generator=g) * 0.04
    W_rec.fill_diagonal_(0.0)
    o_ref2, p_ref2, op_ref2, v_ref2 = _torch_ref_forward(
        I_arr, r_eff2, b_eff2, inv_lam2, W_rec,
        c_ref=4.0, p_spike=1.0, ei_shunting=True, g_shunt=1.6, beta_inh=0.55, w_lat_inh=0.15,
        sfa_enabled=True, sfa_inc=0.35, sfa_decay=0.90, kwta_k=16, psi_mode="threshold",
        psi_width=0.7, psi_spike_boost=1.0,
    )
    o_rs2, p_rs2, op_rs2, v_rs2 = rust_forward_sequence(
        I_arr, r_eff2, b_eff2, inv_lam2, W_rec,
        c_ref=4.0, p_spike=1.0, ei_shunting=True, g_shunt=1.6, beta_inh=0.55, w_lat_inh=0.15,
        sfa_enabled=True, sfa_inc=0.35, sfa_decay=0.90, kwta_k=16, psi_mode="threshold",
        psi_width=0.7, psi_spike_boost=1.0, record_psi=True,
    )
    # Note: if two neurons happened to hit threshold within 1e-6 of each other, k-WTA tie could differ;
    # confirm no tiny boundary tie and check strict parity
    assert float((o_ref2 - o_rs2).abs().max().item()) < 1e-4
    assert float((p_ref2 - p_rs2).abs().max().item()) < 1e-4
    assert float((op_ref2 - op_rs2).abs().max().item()) < 1e-4
    assert float((v_ref2 - v_rs2).abs().max().item()) < 1e-4


def test_benchmark_rust_vs_pytorch():
    assert rust_available()
    g = torch.Generator().manual_seed(11)
    T, in_d, out_d, D = 80, 140, 384, 25
    w_bin = torch.randn((D, in_d, out_d), generator=g) * 0.2
    W_rec = torch.randn((out_d, out_d), generator=g) * 0.03
    r_eff = torch.full((1, out_d), 0.35)
    b_eff = torch.full((1, out_d), 0.80)
    inv_lam = torch.full((out_d,), 0.1)

    for B, reps in ((32, 8), (1, 40)):
        X = (torch.rand((B, T, in_d), generator=g) > 0.90).to(torch.float32)
        t0 = time.perf_counter()
        for _ in range(reps):
            ia = _torch_ref_drive(X, w_bin)
            _torch_ref_forward(
                ia, r_eff, b_eff, inv_lam, W_rec,
                c_ref=4.0, p_spike=1.0, ei_shunting=True, g_shunt=1.6, beta_inh=0.55, w_lat_inh=0.15,
                sfa_enabled=True, sfa_inc=0.3, sfa_decay=0.9, kwta_k=0, psi_mode="threshold",
                psi_width=0.7, psi_spike_boost=1.0,
            )
        dt_pt = (time.perf_counter() - t0) / reps

        t0 = time.perf_counter()
        for _ in range(reps):
            ia = rust_sparse_drive(X, w_bin)
            rust_forward_sequence(
                ia, r_eff, b_eff, inv_lam, W_rec,
                c_ref=4.0, p_spike=1.0, ei_shunting=True, g_shunt=1.6, beta_inh=0.55, w_lat_inh=0.15,
                sfa_enabled=True, sfa_inc=0.3, sfa_decay=0.9, kwta_k=0, psi_mode="threshold",
                psi_width=0.7, psi_spike_boost=1.0, record_psi=True,
            )
        dt_rs = (time.perf_counter() - t0) / reps
        speedup = dt_pt / max(1e-9, dt_rs)
        print(f"BENCH B={B}: PyTorch={dt_pt*1000:.2f}ms vs Rust={dt_rs*1000:.2f}ms -> {speedup:.2f}x speedup")
        assert speedup > 1.2, f"Expected meaningful speedup for B={B}, got {speedup:.2f}x"


if __name__ == "__main__":
    test_sparse_drive_parity_b32_and_b1()
    test_forward_sequence_vanilla_and_evolved_parity()
    test_benchmark_rust_vs_pytorch()
    print("ALL_RUST_SPIKING_TESTS_PASSED")
