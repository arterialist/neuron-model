"""Faithful End-to-End Spiking PAULA Network Engine (neuron_model.md & neuron.py).

Implements the Consolidated Formal Neuron Model (PAULA) in batched PyTorch
(strictly ``torch.no_grad()``, 0% backpropagation / autograd, 0% offline
ZCA/Krotov dictionaries, 0% closed-form matrix-inversion readouts):

Section 5 State Transitions (exact correspondence to neuron/neuron.py):
  5.A  Neuromodulation & Dynamic Parameters:
         M(t+1) = gamma * M(t) + (1 - gamma) * total_adapt_signal(t)
         F_avg(t+1) = beta_avg * F_avg(t) + (1 - beta_avg) * O(t)
         r(t+1) = r_base + w_r . M(t+1) [+ homeostatic excitation term if enabled]
         b(t+1) = b_base + w_b . M(t+1)
         t_ref(t+1) = clip(t_ref_homeo(F_avg) + w_tref . M(t+1), 2c, c * N_in)
  5.B  Input Processing & Propagation Queue:
         V_local = info_val * (u_i.info + u_i.plast)  [weighted local potential]
         Scheduled to arrive at axon hillock H at t_arrival = t + d(v, H)
  5.C  Signal Integration at Axon Hillock:
         I(t) = sum_{arriving at t} V_local * (delta_decay ** d(v, H))
  5.D  Somatic Firing (Model H):
         S(t+1) = S(t) + (dt / lambda) * (-(1 + g_shunt * I_inh) * S(t) + I(t) - inh_drive)
         Threshold = b if (t - t_last_fire) <= c else r  (or r if |S_pre| < 0.005)
         Fire O(t+1) = p if S(t+1) >= active_thresh and (t - t_last_fire) >= c else 0
         Reset S <- 0, t_last_fire <- t on spike
  5.E  Output, Plasticity & Retrograde Signaling:
         - Vanilla: exact tick-by-tick causal gating delta_t <= t_ref (+1 / -1) + reward_hebb
         - Evolved (all opt-in, ablatable):
             * Homeostatic threshold stabilization r & heterogeneous time constants lambda
             * Divisive E-I shunting + lateral inhibition + sparse plastic recurrent PAULA E-I synapses
             * O(1) local dendritic/somatic eligibility traces across graph delay bins [0..D_max]
             * Multi-delay readout dendrites (n_ro_windows) delivering temporal phases to graded readout
             * Time-resolved Presynaptic-terminal RetrogradeSignalEvent -> hidden M_vector
             * Local per-synapse adaptive RMS metaplasticity (v_w, v_d)
             * Local plastic graph edge delays d(v, H) via PAULA spike-age coincidence
             * Metaplastic structural consolidation using u_i.plast importance tags
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from frontier_lab.paula_spiking_rs.bridge import (
    rust_available,
    rust_forward_sequence,
    rust_sparse_drive,
)


@dataclass
class PAULASpikingConfig:
    """Configuration for a PAULA spiking neuron population / network."""

    # --- Native Formal Neuron Model parameters (neuron/neuron.py NeuronParameters) ---
    delta_decay: float = 0.95
    beta_avg: float = 0.99
    c: int = 4
    lambda_param: float = 12.0
    p: float = 1.0
    r_base: float = 0.45
    b_base: float = 0.9
    gamma: Tuple[float, float] = (0.95, 0.95)
    w_r: Tuple[float, float] = (-0.05, 0.02)
    w_b: Tuple[float, float] = (-0.05, 0.02)
    w_tref: Tuple[float, float] = (-5.0, 5.0)
    eta_post: float = 0.015
    eta_retro: float = 0.0
    plasticity_mode: str = "reward_hebb"  # "reward_hebb" | "error_correcting" | "legacy_multiplicative"
    rh_decay: float = 0.05
    nm_plasticity_kappa: float = 1.0
    nm_reward_index: int = 1
    nm_stress_index: int = 0
    w_min: float = -10.0
    w_max: float = 10.0
    max_delay: int = 15

    # --- Opt-in PAULA-native extensions (ALL default False / "none" / 1 == Vanilla PAULA) ---
    homeostatic_r: bool = False
    f_target: float = 0.10
    k_homeo: float = 1.5

    ei_shunting: bool = False
    g_shunt: float = 2.0
    beta_inh: float = 0.55
    rho_inh: float = 0.70
    w_lat_inh: float = 0.20

    eligibility_traces: bool = False
    gamma_e: float = 0.85  # Must satisfy gamma_e < delta_decay for coincidence delay alignment
    psi_width: float = 0.65
    psi_spike_boost: float = 1.0
    psi_mode: str = "threshold"  # "threshold" (spiking hidden) | "membrane" (integrated V_mean readout)

    retrograde_credit: str = "none"  # "none" | "aligned_retro" | "symmetric_retro"
    plastic_delays: bool = False
    eta_delay: float = 0.05

    metaplastic_consolidation: bool = False
    alpha_consol: float = 0.25
    beta_consol: float = 3.0

    input_shunt_norm: bool = False
    input_shunt_eps: float = 0.05

    # --- Round 6 Evolved PAULA extensions (opt-in, default off for vanilla parity) ---
    n_ro_windows: int = 1  # Staggered dendritic delay pathways to readout (e.g. 4 for speech/temporal)
    local_rms_norm: bool = False  # Strictly local O(1) per-synapse RMS metaplastic scaling
    rms_beta: float = 0.90
    rms_eps: float = 1e-3
    heterogeneous_lambda: bool = False  # Log-uniform per-neuron membrane time constants
    recurrent_ei: bool = False  # Sparse 1-tick recurrent PAULA synapses inside cortical sheet
    rec_density: float = 0.25
    rec_radius: float = 0.75
    eta_rec: float = 0.005
    p_release: float = 1.0  # Stochastic presynaptic vesicle release during training

    # Readout / neuromodulation competitive gain
    ro_temp: float = 1.0
    eta_ro: float = 0.03
    wd_ro: float = 0.02
    use_dale_clamp_on_ro: bool = False

    # --- Round 7 Dendritic-Predictive PAULA-ALERM extensions (opt-in, backward-compatible defaults) ---
    heterogeneous_decay: bool = False
    decay_min: float = 0.80
    decay_max: float = 0.97
    sfa_enabled: bool = False
    sfa_inc: float = 0.35
    sfa_decay: float = 0.90
    dendritic_kwta_frac: float = 0.0
    use_rust_kernel: bool = True

    delay_elig_mode: str = "spike_age"  # "spike_age" | "centered_diff"
    # retrograde_credit supports: "none" | "aligned_retro" | "symmetric_retro" | "direct_retro" | "kolen_pollack_retro"
    eta_kp: float = 0.015
    wd_kp: float = 0.05
    local_pred_aux_weight: float = 0.0
    eta_pred_aux: float = 0.015

    # Zero-replay Class-Incremental Continual Learning (CIL) & Multi-Scale Cortical Readout
    cil_mode: bool = False
    ro_norm_homeostasis: bool = False
    cil_margin: float = 0.25
    cil_comp_thresh: float = 0.35
    cil_neg_scale: float = 0.35
    multiscale_readout: bool = False
    deep_init_mult: float = 1.0


class PAULASpikingLayer:
    """Vectorized population of PAULA neurons faithful to neuron/neuron.py.

    Can execute:
      1. Exact single-tick vanilla mode (`step_tick_vanilla`) matching `neuron.Neuron.tick`
         within floating-point precision (< 1e-6).
      2. Fast multi-tick trial/micro-batch rollout (`forward_sequence`) with delayed graph
         edges `d(v, H)`, E-I divisive shunting, sparse recurrent PAULA synapses,
         O(1) eligibility traces, and local neuromodulated plasticity.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        cfg: Optional[PAULASpikingConfig] = None,
        *,
        init_scale: float = 0.25,
        init_delay_mode: str = "uniform",
        allow_negative_weights: bool = True,
        learn_weights: bool = True,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.cfg = cfg if cfg is not None else PAULASpikingConfig()
        self.learn_weights = bool(learn_weights)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cpu")

        g_rng = torch.Generator(device="cpu").manual_seed(self.seed)

        scale = float(init_scale) / max(1.0, float(np.sqrt(float(self.in_dim))))
        if allow_negative_weights:
            w_init = torch.randn((self.in_dim, self.out_dim), generator=g_rng, dtype=torch.float32) * scale
        else:
            w_init = torch.rand((self.in_dim, self.out_dim), generator=g_rng, dtype=torch.float32) * scale
        self.u_i_info = w_init.to(self.device)
        self.u_i_plast = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)
        self.u_i_adapt = torch.full((self.in_dim, self.out_dim, 2), 0.5, dtype=torch.float32, device=self.device)

        # Strictly local O(1) per-synapse RMS metaplastic accumulators
        self.v_w = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)
        self.v_d = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)

        # Axonal/dendritic graph distance d(v, H) in [0, max_delay]
        if init_delay_mode == "zero":
            d_init = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32)
        elif init_delay_mode == "half":
            d_init = torch.full((self.in_dim, self.out_dim), 0.5 * float(self.cfg.max_delay), dtype=torch.float32)
        else:
            d_init = torch.rand((self.in_dim, self.out_dim), generator=g_rng, dtype=torch.float32) * float(self.cfg.max_delay)
        self.delays = d_init.to(self.device)

        # Retrograde presynaptic feedback matrix aligned to PresynapticPoint.u_i_retro (weight-transport-free)
        r_fb = torch.randn((self.in_dim, self.out_dim), generator=g_rng, dtype=torch.float32)
        r_fb = r_fb / (r_fb.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.out_dim) / max(1, self.in_dim)))
        self.u_i_retro = r_fb.to(self.device)

        # Heterogeneous membrane time constants (log-uniform in [0.4*lambda, 2.2*lambda])
        if self.cfg.heterogeneous_lambda:
            log_u = torch.empty((self.out_dim,), dtype=torch.float32).uniform_(
                float(np.log(0.4 * max(2.0, float(self.cfg.lambda_param)))),
                float(np.log(2.2 * max(2.0, float(self.cfg.lambda_param)))),
                generator=g_rng,
            )
            self.inv_lambda_vec = (1.0 / torch.exp(log_u)).to(self.device)
        else:
            self.inv_lambda_vec = torch.full(
                (self.out_dim,), 1.0 / float(self.cfg.lambda_param), dtype=torch.float32, device=self.device
            )

        # Heterogeneous dendritic attenuation delta_decay across neurons (log-spaced)
        if self.cfg.heterogeneous_decay and self.out_dim > 1:
            d_lo = float(np.log(max(0.05, min(0.999, self.cfg.decay_min))))
            d_hi = float(np.log(max(0.05, min(0.999, self.cfg.decay_max))))
            self.delta_vec = torch.exp(torch.linspace(d_lo, d_hi, self.out_dim, dtype=torch.float32)).to(self.device)
        else:
            self.delta_vec = torch.full((self.out_dim,), float(self.cfg.delta_decay), dtype=torch.float32, device=self.device)

        self.kwta_k = (
            max(1, int(round(float(self.cfg.dendritic_kwta_frac) * self.out_dim)))
            if float(self.cfg.dendritic_kwta_frac) > 0.0 and self.out_dim > 1
            else 0
        )

        # Local hidden layer auxiliary predictive pathway (for deep local E_dir self-organization)
        if float(self.cfg.local_pred_aux_weight) > 0.0 or float(self.cfg.eta_pred_aux) > 0.0:
            self.W_pred_aux = torch.zeros((self.out_dim, self.in_dim), dtype=torch.float32, device=self.device)
            self.v_pred_aux = torch.zeros((self.out_dim, self.in_dim), dtype=torch.float32, device=self.device)
            r_aux = torch.randn((self.out_dim, self.in_dim), generator=g_rng, dtype=torch.float32)
            r_aux = r_aux / (r_aux.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.in_dim) / max(1, self.out_dim)))
            self.R_pred_aux = r_aux.to(self.device)
            self._z_aux_decay = 0.50
        else:
            self.W_pred_aux = None
            self.v_pred_aux = None
            self.R_pred_aux = None
            self._z_aux_decay = 0.50

        self.last_grad_w: Optional[torch.Tensor] = None

        # Sparse 1-tick recurrent PAULA connections (no self-loops, scaled spectral norm)
        if self.cfg.recurrent_ei and self.out_dim > 1:
            rec_mask = (torch.rand((self.out_dim, self.out_dim), generator=g_rng) < float(self.cfg.rec_density)).to(torch.float32)
            rec_mask.fill_diagonal_(0.0)
            w_rec = torch.randn((self.out_dim, self.out_dim), generator=g_rng, dtype=torch.float32) * rec_mask
            svals = torch.linalg.svdvals(w_rec)
            max_sv = float(svals[0].item()) if svals.numel() > 0 else 1.0
            if max_sv > 1e-6:
                w_rec = w_rec * (float(self.cfg.rec_radius) / max_sv)
            self.rec_mask = rec_mask.to(self.device)
            self.W_rec = w_rec.to(self.device)
            self.v_rec = torch.zeros((self.out_dim, self.out_dim), dtype=torch.float32, device=self.device)
            self.u_rec_plast = torch.zeros((self.out_dim, self.out_dim), dtype=torch.float32, device=self.device)
        else:
            self.rec_mask = None
            self.W_rec = None
            self.v_rec = None
            self.u_rec_plast = None

        self.F_avg = torch.zeros(self.out_dim, dtype=torch.float32, device=self.device)
        self.upper_t_ref_bound = float(self.cfg.c * self.in_dim)
        self.lower_t_ref_bound = float(2 * self.cfg.c)

        self._w_bin: Optional[torch.Tensor] = None
        self._dirty_bins: bool = True
        self._reset_persistent_tick_state()

    def _reset_persistent_tick_state(self) -> None:
        self.S = torch.zeros(self.out_dim, dtype=torch.float32, device=self.device)
        self.O = torch.zeros(self.out_dim, dtype=torch.float32, device=self.device)
        self.t_last_fire = torch.full((self.out_dim,), -1e9, dtype=torch.float32, device=self.device)
        self.F_avg = torch.zeros(self.out_dim, dtype=torch.float32, device=self.device)
        self.M_vector = torch.zeros((self.out_dim, 2), dtype=torch.float32, device=self.device)
        self.r = torch.full((self.out_dim,), float(self.cfg.r_base), dtype=torch.float32, device=self.device)
        self.b = torch.full((self.out_dim,), float(self.cfg.b_base), dtype=torch.float32, device=self.device)
        self.t_ref = torch.full((self.out_dim,), float(self.upper_t_ref_bound), dtype=torch.float32, device=self.device)
        d_slots = int(self.cfg.max_delay) + 1
        self.prop_ring = torch.zeros((d_slots, self.out_dim), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def _rebuild_delay_bins(self) -> None:
        """Build [D_max+1, in_dim, out_dim] attenuated synaptic tensor for O(T) arrival lookup."""
        d_max = int(self.cfg.max_delay)
        d_clamped = self.delays.clamp(0.0, float(d_max))
        if self.cfg.metaplastic_consolidation:
            w_eff = self.u_i_info
        else:
            w_eff = self.u_i_info + self.u_i_plast

        k0 = torch.floor(d_clamped).to(torch.long)
        frac = d_clamped - k0.to(torch.float32)
        k1 = torch.clamp(k0 + 1, max=d_max)

        k_arange = torch.arange(d_max + 1, dtype=torch.float32, device=self.device).unsqueeze(1)
        d_pows = torch.pow(self.delta_vec.unsqueeze(0), k_arange)  # [D_max+1, out_dim]

        w_bin = torch.zeros((d_max + 1, self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)
        w_bin.scatter_add_(0, k0.unsqueeze(0), ((1.0 - frac) * w_eff).unsqueeze(0))
        w_bin.scatter_add_(0, k1.unsqueeze(0), (frac * w_eff).unsqueeze(0))
        self._w_bin = w_bin * d_pows[:, None, :]
        self._dirty_bins = False

    @torch.no_grad()
    def step_tick_vanilla(
        self,
        info_in: torch.Tensor,
        current_tick: int,
        mod_in: Optional[torch.Tensor] = None,
        dt: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact tick-by-tick step matching neuron/neuron.py Neuron.tick Section 5.A-5.E."""
        cfg = self.cfg
        info_in = info_in.to(device=self.device, dtype=torch.float32)

        # --- 5.A: Neuromodulation & Dynamic Parameters ---
        if mod_in is not None:
            mod_t = mod_in.to(device=self.device, dtype=torch.float32)
            if mod_t.shape == (self.out_dim, 2):
                total_adapt = mod_t * self.u_i_adapt.sum(dim=0)
            else:
                total_adapt = torch.einsum("ik,ijk->jk", mod_t, self.u_i_adapt)
        else:
            total_adapt = torch.zeros((self.out_dim, 2), dtype=torch.float32, device=self.device)

        gamma_t = torch.tensor(cfg.gamma, dtype=torch.float32, device=self.device)
        self.M_vector = gamma_t * self.M_vector + (1.0 - gamma_t) * total_adapt
        self.F_avg = float(cfg.beta_avg) * self.F_avg + (1.0 - float(cfg.beta_avg)) * self.O

        w_r_t = torch.tensor(cfg.w_r, dtype=torch.float32, device=self.device)
        w_b_t = torch.tensor(cfg.w_b, dtype=torch.float32, device=self.device)
        w_tref_t = torch.tensor(cfg.w_tref, dtype=torch.float32, device=self.device)
        self.r = float(cfg.r_base) + (self.M_vector @ w_r_t)
        self.b = float(cfg.b_base) + (self.M_vector @ w_b_t)

        norm_f = torch.clamp(self.F_avg * float(cfg.c), 0.0, 1.0)
        t_ref_homeo = self.upper_t_ref_bound - (self.upper_t_ref_bound - self.lower_t_ref_bound) * norm_f
        self.t_ref = torch.clamp(t_ref_homeo + (self.M_vector @ w_tref_t), self.lower_t_ref_bound, self.upper_t_ref_bound)

        # --- 5.B: Input Processing & Propagation Scheduling ---
        active_mask = info_in > 0.0
        w_eff = self.u_i_info + (0.0 if cfg.metaplastic_consolidation else self.u_i_plast)
        V_local = info_in[:, None] * w_eff
        V_local = torch.where(active_mask[:, None], V_local, torch.zeros_like(V_local))

        d_slots = int(cfg.max_delay) + 1
        d_int = torch.round(self.delays.clamp(0.0, float(cfg.max_delay))).to(torch.long)
        decay_t = torch.pow(torch.tensor(float(cfg.delta_decay), dtype=torch.float32, device=self.device), d_int.to(torch.float32))
        V_att = V_local * decay_t

        for d_val in range(d_slots):
            slot = (current_tick + d_val) % d_slots
            d_mask = d_int == d_val
            if d_mask.any():
                self.prop_ring[slot] += torch.where(d_mask, V_att, torch.zeros_like(V_att)).sum(dim=0)

        # --- 5.C: Signal Integration at Axon Hillock ---
        cur_slot = current_tick % d_slots
        I_t = self.prop_ring[cur_slot].clone()
        self.prop_ring[cur_slot].zero_()

        # --- 5.D: Somatic Firing (Model H) ---
        dS = (float(dt) / float(cfg.lambda_param)) * (-self.S + I_t)
        self.S = torch.clamp(self.S + dS, -1000.0, 1000.0)

        dt_fire = float(current_tick) - self.t_last_fire
        active_thresh = torch.where(dt_fire <= float(cfg.c), self.b, self.r)
        active_thresh = torch.where(torch.abs(self.S) < 0.005, self.r, active_thresh)
        will_fire = (self.S >= active_thresh) & (dt_fire >= float(cfg.c))

        self.O = torch.where(will_fire, torch.full_like(self.S, float(cfg.p)), torch.zeros_like(self.S))
        self.S = torch.where(will_fire, torch.zeros_like(self.S), self.S)
        self.t_last_fire = torch.where(will_fire, torch.full_like(self.t_last_fire, float(current_tick)), self.t_last_fire)

        # --- 5.E: Dendritic Plasticity ---
        if self.learn_weights and cfg.eta_post > 0.0 and active_mask.any():
            delta_t = float(current_tick) - self.t_last_fire
            direction = torch.where(delta_t <= self.t_ref, torch.ones_like(delta_t), -torch.ones_like(delta_t))
            if cfg.nm_plasticity_kappa != 0.0:
                m_r = self.M_vector[:, cfg.nm_reward_index]
                m_s = self.M_vector[:, cfg.nm_stress_index]
                nm = torch.clamp(1.0 + float(cfg.nm_plasticity_kappa) * (m_r - m_s), min=0.0)
            else:
                nm = torch.ones(self.out_dim, dtype=torch.float32, device=self.device)

            if cfg.plasticity_mode == "reward_hebb":
                du = float(cfg.eta_post) * (
                    nm[None, :] * direction[None, :] * info_in[:, None] - float(cfg.rh_decay) * self.u_i_info
                )
            elif cfg.plasticity_mode == "error_correcting":
                du = float(cfg.eta_post) * nm[None, :] * direction[None, :] * (info_in[:, None] - self.u_i_info)
            else:
                E_mag = torch.abs(info_in[:, None] - self.u_i_info)
                du = float(cfg.eta_post) * direction[None, :] * E_mag * self.u_i_info * torch.clamp(
                    1.0 - self.u_i_info / 10.0, min=0.0
                ) - float(cfg.eta_post) * 0.02 * self.u_i_info

            du = torch.where(active_mask[:, None], du, torch.zeros_like(du))
            self.u_i_info = torch.clamp(self.u_i_info + du, float(cfg.w_min), float(cfg.w_max))
            self._dirty_bins = True

        return self.S.clone(), self.O.clone()

    @torch.no_grad()
    def forward_sequence(
        self,
        X_seq: torch.Tensor,
        *,
        record_eligibility: bool = False,
        record_traces: bool = False,
        update_homeo_f_avg: bool = False,
        training: bool = False,
        M_static: Optional[torch.Tensor] = None,
        vanilla_step_y: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Run T-tick PAULA Model-H rollout on [B, T, in_dim] input spike train.

        Strictly forward-time, zero backpropagation:
          - `record_traces=True`: keeps compact [T, B, in_dim] & [T, B, out_dim] local
            histories for O(D_max) flat torch.mm time-resolved plasticity (0 extra B*in*out RAM).
          - `record_eligibility=True`: materializes full per-sample [B, in_dim, out_dim]
            e_w / e_d (preserved for unit tests & small-B inspection).
        """
        cfg = self.cfg
        X = X_seq.to(device=self.device, dtype=torch.float32)
        if cfg.input_shunt_norm:
            g_aff = X.mean(dim=(1, 2), keepdim=True) + 1e-8
            X = X / g_aff * float(cfg.input_shunt_eps * 4.0)

        if training and float(cfg.p_release) < 1.0:
            p_rel = float(cfg.p_release)
            rel_mask = (torch.rand_like(X) < p_rel).to(torch.float32) / max(1e-4, p_rel)
            X = X * rel_mask

        if self._dirty_bins or self._w_bin is None:
            self._rebuild_delay_bins()
        w_bin = self._w_bin  # [D_max+1, in_dim, out_dim]

        B, T, _ = X.shape
        d_max = int(cfg.max_delay)

        r_vec = (
            float(cfg.r_base) + float(cfg.k_homeo) * (self.F_avg - float(cfg.f_target))
            if cfg.homeostatic_r
            else torch.full((self.out_dim,), float(cfg.r_base), dtype=torch.float32, device=self.device)
        )
        r_vec = torch.clamp(r_vec, min=0.02, max=5.0)
        b_vec = r_vec + max(0.1, float(cfg.b_base - cfg.r_base))

        if M_static is not None:
            w_r_t = torch.tensor(cfg.w_r, dtype=torch.float32, device=self.device)
            w_b_t = torch.tensor(cfg.w_b, dtype=torch.float32, device=self.device)
            r_eff = torch.clamp(r_vec[None, :] + (M_static @ w_r_t), min=0.02)
            b_eff = torch.clamp(b_vec[None, :] + (M_static @ w_b_t), min=0.08)
        else:
            r_eff = r_vec.unsqueeze(0)
            b_eff = b_vec.unsqueeze(0)

        need_elig = bool((record_eligibility or record_traces) and cfg.eligibility_traces)
        need_delay_elig = bool(need_elig and cfg.plastic_delays)
        need_spike_age_d = bool(need_delay_elig and cfg.delay_elig_mode != "centered_diff")
        run_vanilla_online = bool(vanilla_step_y is not None and not cfg.eligibility_traces and self.learn_weights)
        use_rust = bool(cfg.use_rust_kernel and rust_available() and (not run_vanilla_online) and self.device.type == "cpu")

        if use_rust:
            if d_max == 0:
                I_arr = X @ w_bin[0]
            else:
                I_arr = rust_sparse_drive(X, w_bin)
            O_seq, psi_hist, o_prev_hist, S_raw_sum = rust_forward_sequence(
                I_arr,
                r_eff,
                b_eff,
                self.inv_lambda_vec,
                self.W_rec,
                c_ref=float(cfg.c),
                p_spike=float(cfg.p),
                ei_shunting=bool(cfg.ei_shunting),
                g_shunt=float(cfg.g_shunt),
                beta_inh=float(cfg.beta_inh),
                w_lat_inh=float(cfg.w_lat_inh),
                sfa_enabled=bool(cfg.sfa_enabled),
                sfa_inc=float(cfg.sfa_inc),
                sfa_decay=float(cfg.sfa_decay),
                kwta_k=int(self.kwta_k),
                psi_mode=str(cfg.psi_mode),
                psi_width=float(cfg.psi_width),
                psi_spike_boost=float(cfg.psi_spike_boost),
                record_psi=need_elig,
            )
            if need_elig:
                z0 = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device)
                z0_hist = torch.zeros((T, B, self.in_dim), dtype=torch.float32, device=self.device)
                u0 = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device) if need_spike_age_d else None
                d0_hist = torch.zeros((T, B, self.in_dim), dtype=torch.float32, device=self.device) if need_spike_age_d else None
                ge = float(cfg.gamma_e)
                for t in range(T):
                    if need_spike_age_d and u0 is not None:
                        u0 = ge * (u0 + z0)
                    z0 = ge * z0 + X[:, t, :]
                    z0_hist[t] = z0
                    if need_spike_age_d and d0_hist is not None and u0 is not None:
                        d0_hist[t] = u0 - 0.5 * z0
        else:
            S = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
            O_prev = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
            t_last_fire = torch.full((B, self.out_dim), -1e9, dtype=torch.float32, device=self.device)
            a_sfa = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
            I_inh = torch.zeros((B,), dtype=torch.float32, device=self.device)

            # Precompute delayed feedforward arrivals across all ticks: I_arr[t] = sum_k X[t-k] @ w_bin[k]
            I_arr = torch.zeros((B, T, self.out_dim), dtype=torch.float32, device=self.device)
            for k in range(d_max + 1):
                if k >= T:
                    break
                I_arr[:, k:, :] += X[:, : T - k, :] @ w_bin[k]

            if need_elig:
                z0 = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device)
                z0_hist = torch.zeros((T, B, self.in_dim), dtype=torch.float32, device=self.device)
                if need_spike_age_d:
                    u0 = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device)
                    d0_hist = torch.zeros((T, B, self.in_dim), dtype=torch.float32, device=self.device)
                else:
                    d0_hist = None
                psi_hist = torch.zeros((T, B, self.out_dim), dtype=torch.float32, device=self.device)
                if self.W_rec is not None:
                    o_prev_hist = torch.zeros((T, B, self.out_dim), dtype=torch.float32, device=self.device)
                else:
                    o_prev_hist = None

            O_seq = torch.zeros((B, T, self.out_dim), dtype=torch.float32, device=self.device)
            S_raw_sum = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
            inv_lam = self.inv_lambda_vec.unsqueeze(0)

            if run_vanilla_online and vanilla_step_y is not None:
                y_oh_v = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
                y_oh_v.scatter_(1, vanilla_step_y.to(self.device).view(-1, 1), 1.0)
                nm_v = torch.clamp(1.0 + float(cfg.nm_plasticity_kappa) * (2.0 * y_oh_v - 1.0), min=0.0)
                du_acc = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)

            for t in range(T):
                I_t = I_arr[:, t, :]
                if self.W_rec is not None:
                    I_t = I_t + (O_prev @ self.W_rec)

                if need_elig and o_prev_hist is not None:
                    o_prev_hist[t] = O_prev

                if cfg.sfa_enabled:
                    a_sfa = float(cfg.sfa_decay) * a_sfa + float(cfg.sfa_inc) * O_prev

                if cfg.ei_shunting:
                    I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                    leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                    inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                    S = torch.clamp(S + inv_lam * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
                else:
                    S = torch.clamp(S + inv_lam * (-S + I_t), -1000.0, 1000.0)

                S_raw_sum += S
                dt_fire = float(t) - t_last_fire
                r_tick = (r_eff + a_sfa) if cfg.sfa_enabled else r_eff
                b_tick = (b_eff + a_sfa) if cfg.sfa_enabled else b_eff
                thresh = torch.where(dt_fire <= float(cfg.c), b_tick, r_tick)
                thresh = torch.where(torch.abs(S) < 0.005, r_tick, thresh)
                fired = (S >= thresh) & (dt_fire >= float(cfg.c))
                if self.kwta_k > 0:
                    for bi in range(B):
                        if int(fired[bi].sum().item()) > self.kwta_k:
                            idx_f = torch.nonzero(fired[bi], as_tuple=False).squeeze(1)
                            margins = S[bi, idx_f] - thresh[bi, idx_f]
                            keep = torch.topk(margins, k=self.kwta_k, largest=True).indices
                            fired[bi].zero_()
                            fired[bi, idx_f[keep]] = True

                O_cur = torch.where(fired, torch.full_like(S, float(cfg.p)), torch.zeros_like(S))
                S = torch.where(fired, torch.zeros_like(S), S)
                t_last_fire = torch.where(fired, torch.full_like(t_last_fire, float(t)), t_last_fire)
                O_seq[:, t, :] = O_cur
                O_prev = O_cur

                if need_elig:
                    if need_spike_age_d:
                        u0 = float(cfg.gamma_e) * (u0 + z0)
                    z0 = float(cfg.gamma_e) * z0 + X[:, t, :]
                    z0_hist[t] = z0
                    if need_spike_age_d and d0_hist is not None:
                        d0_hist[t] = u0 - 0.5 * z0

                    if cfg.psi_mode == "membrane":
                        psi = torch.ones_like(S)
                    else:
                        s_prox = torch.where(fired, thresh, S)
                        scale_w = torch.clamp(thresh * float(cfg.psi_width), min=0.05)
                        psi = torch.clamp(1.0 - torch.abs(s_prox - thresh) / scale_w, min=0.0)
                        if cfg.psi_spike_boost > 0.0:
                            psi = torch.clamp(psi + float(cfg.psi_spike_boost) * (O_cur / max(1e-6, float(cfg.p))), max=2.0)
                    psi_hist[t] = psi

                if run_vanilla_online:
                    direction = torch.where(
                        (float(t) - t_last_fire) <= float(self.upper_t_ref_bound * 0.5),
                        torch.ones_like(t_last_fire),
                        -torch.ones_like(t_last_fire),
                    )
                    xt = X[:, t, :]
                    act_mean = (xt > 0).to(torch.float32).mean(dim=0)
                    du_t = torch.einsum("bi,bj->ij", xt, nm_v * direction) / float(max(1, B))
                    du_acc += float(cfg.eta_ro) * (du_t - float(cfg.rh_decay) * self.u_i_info * act_mean[:, None])

            if run_vanilla_online:
                self.u_i_info = torch.clamp(self.u_i_info + du_acc / float(max(1, T)), float(cfg.w_min), float(cfg.w_max))
                self._dirty_bins = True

        decay_d = float(cfg.delta_decay)

        if update_homeo_f_avg and cfg.homeostatic_r:
            pop_rate = O_seq.mean(dim=(0, 1))
            alpha_f = 1.0 - float(cfg.beta_avg)
            rate_step = min(0.25, max(alpha_f, 0.05))
            self.F_avg = (1.0 - rate_step) * self.F_avg + rate_step * pop_rate

        out: Dict[str, Any] = {
            "O_seq": O_seq,
            "V_mean": S_raw_sum / float(max(1, T)),
            "mean_spikes": float(O_seq.sum(dim=1).mean().item()),
        }

        if record_traces and need_elig:
            out["z0_hist"] = z0_hist
            out["d0_hist"] = d0_hist
            out["psi_hist"] = psi_hist
            out["o_prev_hist"] = o_prev_hist

        if record_eligibility and need_elig:
            d_clamped = self.delays.clamp(0.0, float(d_max))
            k0 = torch.floor(d_clamped).to(torch.long)
            frac = d_clamped - k0.to(torch.float32)
            k1 = torch.clamp(k0 + 1, max=d_max)
            w_eff = self.u_i_info if cfg.metaplastic_consolidation else (self.u_i_info + self.u_i_plast)

            e_w = torch.zeros((B, self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)
            e_d = torch.zeros((B, self.in_dim, self.out_dim), dtype=torch.float32, device=self.device) if need_delay_elig else None

            inv_t = 1.0 / float(max(1, T))
            zero_pad = torch.zeros((1, B, self.in_dim), dtype=torch.float32, device=self.device)
            for k in range(d_max + 1):
                if k >= T:
                    break
                zk = z0_hist[: T - k].permute(1, 2, 0)
                psik = psi_hist[k:].permute(1, 0, 2)
                d_pow_k = torch.pow(self.delta_vec, float(k)).view(1, 1, self.out_dim)
                scale_k = inv_t * d_pow_k
                ck = torch.bmm(zk, psik) * scale_k
                if e_d is not None:
                    if cfg.delay_elig_mode == "centered_diff":
                        L = T - k
                        z_prev = torch.cat([zero_pad, z0_hist[: L - 1]], dim=0) if L > 1 else zero_pad
                        z_next = torch.cat([z0_hist[1:], zero_pad], dim=0) if k == 0 else z0_hist[1 : L + 1]
                        slope_k = 0.5 * (z_prev - z_next)
                        edk = torch.bmm(slope_k.permute(1, 2, 0), psik) * scale_k
                    elif d0_hist is not None:
                        dk = d0_hist[: T - k].permute(1, 2, 0)
                        edk = torch.bmm(dk, psik) * scale_k

                m0 = k0 == k
                if m0.any():
                    w0 = torch.where(m0, 1.0 - frac, torch.zeros_like(frac))
                    e_w += ck * w0.unsqueeze(0)
                    if e_d is not None:
                        e_d += edk * (w0 * w_eff).unsqueeze(0)
                m1 = k1 == k
                if m1.any() and torch.any(k0 < k):
                    w1 = torch.where(m1 & (k0 < k), frac, torch.zeros_like(frac))
                    e_w += ck * w1.unsqueeze(0)
                    if e_d is not None:
                        e_d += edk * (w1 * w_eff).unsqueeze(0)

            out["e_w"] = e_w
            if e_d is not None:
                out["e_d"] = e_d
            self.last_e_w = e_w
            self.last_e_d = e_d

        return out

    @torch.no_grad()
    def _apply_grad_update(
        self,
        grad_w: torch.Tensor,
        *,
        lr_w: float,
        wd: float = 0.0,
        grad_d: Optional[torch.Tensor] = None,
        lr_d: float = 0.0,
        imp_w: Optional[torch.Tensor] = None,
        grad_rec: Optional[torch.Tensor] = None,
        lr_rec: Optional[float] = None,
        clamp_nonneg: bool = False,
    ) -> None:
        cfg = self.cfg
        rms_eps = float(cfg.rms_eps)
        if cfg.local_rms_norm:
            beta = float(cfg.rms_beta)
            self.v_w = beta * self.v_w + (1.0 - beta) * (grad_w * grad_w)
            step_w = grad_w / (torch.sqrt(self.v_w) + rms_eps)
        else:
            step_w = grad_w

        self.last_grad_w = grad_w
        if cfg.metaplastic_consolidation:
            gate = 1.0 / (1.0 + float(cfg.beta_consol) * torch.clamp(self.u_i_plast, min=0.0))
            if cfg.cil_mode:
                dw = float(lr_w) * (gate * step_w - (gate * gate) * float(wd) * self.u_i_info)
            else:
                dw = float(lr_w) * gate * (step_w - float(wd) * self.u_i_info)
            if imp_w is not None:
                self.u_i_plast = torch.clamp(self.u_i_plast + float(cfg.alpha_consol) * imp_w, min=0.0, max=50.0)
        else:
            dw = float(lr_w) * (step_w - float(wd) * self.u_i_info)

        w_min = 0.0 if clamp_nonneg else float(cfg.w_min)
        self.u_i_info = torch.clamp(self.u_i_info + dw, w_min, float(cfg.w_max))
        if cfg.ro_norm_homeostasis:
            col_norms = self.u_i_info.norm(dim=0, keepdim=True)
            trained_cols = col_norms > 1e-4
            self.u_i_info = torch.where(trained_cols, self.u_i_info / torch.clamp(col_norms, min=1e-6), self.u_i_info)

        if grad_d is not None and lr_d > 0.0 and cfg.plastic_delays:
            if cfg.local_rms_norm:
                beta = float(cfg.rms_beta)
                self.v_d = beta * self.v_d + (1.0 - beta) * (grad_d * grad_d)
                step_d = grad_d / (torch.sqrt(self.v_d) + rms_eps)
            else:
                step_d = grad_d
            if cfg.metaplastic_consolidation:
                step_d = step_d / (1.0 + float(cfg.beta_consol) * torch.clamp(self.u_i_plast, min=0.0))
            self.delays = torch.clamp(self.delays + float(lr_d) * step_d, 0.0, float(cfg.max_delay))

        eff_lr_rec = float(cfg.eta_rec) if lr_rec is None else float(lr_rec)
        if grad_rec is not None and self.W_rec is not None and self.rec_mask is not None and eff_lr_rec > 0.0:
            gr = grad_rec * self.rec_mask
            if cfg.local_rms_norm and self.v_rec is not None:
                beta = float(cfg.rms_beta)
                self.v_rec = beta * self.v_rec + (1.0 - beta) * (gr * gr)
                step_r = gr / (torch.sqrt(self.v_rec) + rms_eps)
            else:
                step_r = gr
            if cfg.metaplastic_consolidation and self.u_rec_plast is not None:
                gate_r = 1.0 / (1.0 + float(cfg.beta_consol) * torch.clamp(self.u_rec_plast, min=0.0))
                d_rec = eff_lr_rec * gate_r * (step_r - float(wd) * self.W_rec)
            else:
                d_rec = eff_lr_rec * (step_r - float(wd) * self.W_rec)
            self.W_rec = torch.clamp(self.W_rec + d_rec, -2.0, 2.0) * self.rec_mask

        self._dirty_bins = True

    @torch.no_grad()
    def apply_three_factor_update(
        self,
        e_w: torch.Tensor,
        nm_signal: torch.Tensor,
        *,
        lr_w: float,
        wd: float = 0.0,
        e_d: Optional[torch.Tensor] = None,
        lr_d: float = 0.0,
        clamp_nonneg: bool = False,
    ) -> float:
        """Apply local three-factor neuromodulated update from materialized e_w / e_d."""
        B = max(1, int(nm_signal.shape[0]))
        m_r = torch.relu(nm_signal)
        m_s = torch.relu(-nm_signal)
        self.M_vector = 0.5 * self.M_vector + 0.5 * torch.stack([m_s.mean(dim=0), m_r.mean(dim=0)], dim=1)

        if not self.learn_weights:
            return float(nm_signal.abs().mean().item())

        grad_w = torch.einsum("bij,bj->ij", e_w, nm_signal) / float(B)
        grad_d = torch.einsum("bij,bj->ij", e_d, nm_signal) / float(B) if (e_d is not None and lr_d > 0.0) else None
        imp_w = (torch.einsum("bij,bj->ij", torch.abs(e_w), m_r) / float(B)) if self.cfg.metaplastic_consolidation else None
        self._apply_grad_update(grad_w, lr_w=lr_w, wd=wd, grad_d=grad_d, lr_d=lr_d, imp_w=imp_w, clamp_nonneg=clamp_nonneg)
        return float(nm_signal.abs().mean().item())

    @torch.no_grad()
    def update_from_mod_seq(
        self,
        trace_dict: Dict[str, Any],
        mod_seq: torch.Tensor,
        *,
        lr_w: float,
        wd: float = 0.0,
        lr_d: float = 0.0,
        lr_rec: Optional[float] = None,
        clamp_nonneg: bool = False,
    ) -> float:
        """Fast O(D_max) flat-matmul time-resolved PAULA plasticity (zero [B, in_dim, out_dim] alloc).

        Args:
            trace_dict: output of `forward_sequence(..., record_traces=True)`.
            mod_seq: [T, B, out_dim] time-resolved signed neuromodulator (M_reward - M_stress).
        """
        cfg = self.cfg
        T, B, _ = mod_seq.shape
        m_r_seq = torch.relu(mod_seq)
        m_s_seq = torch.relu(-mod_seq)
        self.M_vector = 0.5 * self.M_vector + 0.5 * torch.stack(
            [m_s_seq.mean(dim=(0, 1)), m_r_seq.mean(dim=(0, 1))], dim=1
        )
        m_mag = float(mod_seq.abs().mean().item())
        if not self.learn_weights:
            return m_mag

        z0_hist: torch.Tensor = trace_dict["z0_hist"]
        d0_hist: Optional[torch.Tensor] = trace_dict.get("d0_hist")
        psi_hist: torch.Tensor = trace_dict["psi_hist"]
        o_prev_hist: Optional[torch.Tensor] = trace_dict.get("o_prev_hist")

        mod_psi = mod_seq * psi_hist  # [T, B, out_dim]
        need_consol = bool(cfg.metaplastic_consolidation)
        if need_consol:
            pos_mod_psi = m_r_seq * psi_hist

        d_max = int(cfg.max_delay)
        d_clamped = self.delays.clamp(0.0, float(d_max))
        k0 = torch.floor(d_clamped).to(torch.long)
        frac = d_clamped - k0.to(torch.float32)
        k1 = torch.clamp(k0 + 1, max=d_max)
        w_eff = self.u_i_info if need_consol else (self.u_i_info + self.u_i_plast)

        grad_w = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device)
        need_gd = bool(lr_d > 0.0 and cfg.plastic_delays and (cfg.delay_elig_mode == "centered_diff" or d0_hist is not None))
        grad_d = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device) if need_gd else None
        imp_w = torch.zeros((self.in_dim, self.out_dim), dtype=torch.float32, device=self.device) if need_consol else None

        inv_bt = 1.0 / float(max(1, B * T))
        zero_pad = torch.zeros((1, B, self.in_dim), dtype=torch.float32, device=self.device)

        for k in range(d_max + 1):
            if k >= T:
                break
            zk_f = z0_hist[: T - k].reshape(-1, self.in_dim)          # [(T-k)*B, in_dim]
            mp_f = mod_psi[k:].reshape(-1, self.out_dim)              # [(T-k)*B, out_dim]
            d_pow_k = torch.pow(self.delta_vec, float(k)).unsqueeze(0)  # [1, out_dim]
            scale_k = inv_bt * d_pow_k
            ck = (zk_f.T @ mp_f) * scale_k                            # [in_dim, out_dim]

            if grad_d is not None:
                if cfg.delay_elig_mode == "centered_diff":
                    L = T - k
                    z_prev = torch.cat([zero_pad, z0_hist[: L - 1]], dim=0) if L > 1 else zero_pad
                    z_next = torch.cat([z0_hist[1:], zero_pad], dim=0) if k == 0 else z0_hist[1 : L + 1]
                    slope_k = (0.5 * (z_prev - z_next)).reshape(-1, self.in_dim)
                    edk = (slope_k.T @ mp_f) * scale_k
                elif d0_hist is not None:
                    dk_f = d0_hist[: T - k].reshape(-1, self.in_dim)
                    edk = (dk_f.T @ mp_f) * scale_k
            if imp_w is not None:
                ik = (torch.abs(zk_f).T @ pos_mod_psi[k:].reshape(-1, self.out_dim)) * scale_k

            m0 = k0 == k
            if m0.any():
                w0 = torch.where(m0, 1.0 - frac, torch.zeros_like(frac))
                grad_w += ck * w0
                if grad_d is not None:
                    grad_d += edk * (w0 * w_eff)
                if imp_w is not None:
                    imp_w += ik * w0
            m1 = k1 == k
            if m1.any() and torch.any(k0 < k):
                w1 = torch.where(m1 & (k0 < k), frac, torch.zeros_like(frac))
                grad_w += ck * w1
                if grad_d is not None:
                    grad_d += edk * (w1 * w_eff)
                if imp_w is not None:
                    imp_w += ik * w1

        grad_rec = None
        if o_prev_hist is not None and self.W_rec is not None and float(cfg.eta_rec) > 0.0:
            grad_rec = (o_prev_hist.reshape(-1, self.out_dim).T @ mod_psi.reshape(-1, self.out_dim)) * inv_bt
            if need_consol and self.u_rec_plast is not None:
                imp_rec = (o_prev_hist.reshape(-1, self.out_dim).T @ pos_mod_psi.reshape(-1, self.out_dim)) * inv_bt
                self.u_rec_plast = torch.clamp(self.u_rec_plast + float(cfg.alpha_consol) * imp_rec, min=0.0, max=50.0)

        self._apply_grad_update(
            grad_w,
            lr_w=lr_w,
            wd=wd,
            grad_d=grad_d,
            lr_d=lr_d,
            imp_w=imp_w,
            grad_rec=grad_rec,
            lr_rec=lr_rec,
            clamp_nonneg=clamp_nonneg,
        )
        return m_mag


class PAULASpikingNetwork:
    """Multi-layer end-to-end spiking PAULA network with online local & retrograde plasticity."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Sequence[int],
        num_classes: int,
        cfg: Optional[PAULASpikingConfig] = None,
        *,
        learn_hidden: bool = True,
        hidden_delay_mode: str = "uniform",
        hid_init_scale: Optional[float] = None,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.num_classes = int(num_classes)
        self.cfg = cfg if cfg is not None else PAULASpikingConfig()
        self.learn_hidden = bool(learn_hidden)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cpu")

        self.hidden_layers: List[PAULASpikingLayer] = []
        cur_dim = self.in_dim
        for idx, h_dim in enumerate(self.hidden_dims):
            hid_cfg = PAULASpikingConfig(**vars(self.cfg))
            hid_cfg.ro_norm_homeostasis = False
            if idx > 0:
                hid_cfg.input_shunt_norm = False
            base_scale = (
                float(hid_init_scale)
                if hid_init_scale is not None
                else (0.5 * float(self.cfg.lambda_param) if idx == 0 else 0.4 * float(self.cfg.lambda_param))
            )
            if idx > 0:
                base_scale = base_scale * float(self.cfg.deep_init_mult)
            self.hidden_layers.append(
                PAULASpikingLayer(
                    cur_dim,
                    h_dim,
                    hid_cfg,
                    init_scale=base_scale,
                    init_delay_mode=hidden_delay_mode,
                    allow_negative_weights=True,
                    learn_weights=self.learn_hidden,
                    seed=self.seed + 101 * (idx + 1),
                    device=self.device,
                )
            )
            cur_dim = h_dim

        self.n_ro_windows = max(1, int(self.cfg.n_ro_windows))
        self.direct_retro_mats: List[Optional[torch.Tensor]] = []
        g_dir = torch.Generator(device="cpu").manual_seed(self.seed + 777)
        for idx, h_dim in enumerate(self.hidden_dims):
            if idx == len(self.hidden_dims) - 1:
                self.direct_retro_mats.append(None)
            else:
                r_dim = h_dim * self.n_ro_windows if self.n_ro_windows > 1 else h_dim
                dm = torch.randn((r_dim, self.num_classes), generator=g_dir, dtype=torch.float32)
                dm = dm / (dm.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.num_classes) / max(1, r_dim)))
                self.direct_retro_mats.append(dm.to(self.device))

        ro_cfg = PAULASpikingConfig(**vars(self.cfg))
        ro_cfg.input_shunt_norm = False if self.hidden_layers else self.cfg.input_shunt_norm
        ro_cfg.ei_shunting = False
        ro_cfg.homeostatic_r = False
        ro_cfg.heterogeneous_lambda = False
        ro_cfg.heterogeneous_decay = False
        ro_cfg.sfa_enabled = False
        ro_cfg.dendritic_kwta_frac = 0.0
        ro_cfg.local_pred_aux_weight = 0.0
        ro_cfg.recurrent_ei = False
        ro_cfg.p_release = 1.0
        ro_cfg.psi_mode = "membrane" if self.cfg.eligibility_traces else self.cfg.psi_mode
        ro_cfg.r_base = 0.6
        ro_cfg.b_base = 1.2
        ro_cfg.lambda_param = min(float(self.cfg.lambda_param), 10.0)
        ro_cfg.max_delay = 0 if (self.hidden_layers or self.n_ro_windows > 1) else self.cfg.max_delay

        self.multiscale_readout = bool(
            self.cfg.multiscale_readout and len(self.hidden_dims) > 1 and self.n_ro_windows > 1
        )
        self._ms_offsets: List[Tuple[int, int]] = []
        if self.multiscale_readout:
            off = 0
            for h_dim in self.hidden_dims:
                sz = h_dim * self.n_ro_windows
                self._ms_offsets.append((off, off + sz))
                off += sz
            ro_in_dim = off
        else:
            ro_in_dim = cur_dim * self.n_ro_windows if self.n_ro_windows > 1 else cur_dim
        self.readout_layer = PAULASpikingLayer(
            ro_in_dim,
            self.num_classes,
            ro_cfg,
            init_scale=0.05 if self.n_ro_windows > 1 else 0.1,
            init_delay_mode="zero" if (self.hidden_layers or self.n_ro_windows > 1) else "uniform",
            allow_negative_weights=True,
            learn_weights=True,
            seed=self.seed + 999,
            device=self.device,
        )
        if self.cfg.ro_norm_homeostasis:
            self.readout_layer.u_i_info = self.readout_layer.u_i_info / torch.clamp(
                self.readout_layer.u_i_info.norm(dim=0, keepdim=True), min=1e-6
            )
        self.last_hidden_m_mag: float = 0.0

    @torch.no_grad()
    def _multiwindow_dendritic_pool(self, seq: torch.Tensor) -> torch.Tensor:
        """Staggered K_ro dendritic delay pathways transforming [B, T, D] -> [B, K_ro * D]."""
        chunks = torch.chunk(seq, self.n_ro_windows, dim=1)
        return torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)

    @torch.no_grad()
    def forward_batch(
        self,
        X_batch: torch.Tensor,
        *,
        record_traces: bool = False,
        update_homeostasis: bool = False,
        training: bool = False,
        vanilla_y: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], List[Dict[str, Any]], float]:
        cur = X_batch.to(device=self.device, dtype=torch.float32)
        if (not self.hidden_layers) and self.cfg.input_shunt_norm:
            g_aff = cur.mean(dim=(1, 2), keepdim=True) + 1e-8
            cur = cur / g_aff * float(self.cfg.input_shunt_eps * 4.0)

        hid_outs: List[Dict[str, Any]] = []
        tot_spikes = 0.0
        for layer in self.hidden_layers:
            out = layer.forward_sequence(
                cur,
                record_traces=record_traces,
                update_homeo_f_avg=update_homeostasis,
                training=training,
            )
            hid_outs.append(out)
            cur = out["O_seq"]
            tot_spikes += out["mean_spikes"]

        if self.n_ro_windows > 1:
            # Graded non-resetting multi-delay dendritic PAULA readout
            if self.multiscale_readout:
                ro_feat = torch.cat([self._multiwindow_dendritic_pool(o["O_seq"]) for o in hid_outs], dim=1)
            else:
                ro_feat = self._multiwindow_dendritic_pool(cur)  # [B, K_ro * D]
            w_ro = (
                self.readout_layer.u_i_info
                if self.readout_layer.cfg.metaplastic_consolidation
                else (self.readout_layer.u_i_info + self.readout_layer.u_i_plast)
            )
            if self.cfg.cil_mode:
                ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                w_ro = w_ro / torch.clamp(w_ro.norm(dim=0, keepdim=True), min=1e-6)
            V_ro = ro_feat @ w_ro
            mean_hid_spikes = tot_spikes / float(max(1, len(self.hidden_layers))) if self.hidden_layers else float(cur.sum(dim=1).mean().item())
            return V_ro, ro_feat, hid_outs, mean_hid_spikes

        ro_out = self.readout_layer.forward_sequence(
            cur,
            record_traces=record_traces,
            update_homeo_f_avg=False,
            training=False,
            vanilla_step_y=vanilla_y,
        )
        mean_hid_spikes = tot_spikes / float(max(1, len(self.hidden_layers))) if self.hidden_layers else ro_out["mean_spikes"]
        return ro_out["V_mean"], None, hid_outs + [ro_out], mean_hid_spikes

    @torch.no_grad()
    def _expand_window_retro(self, retro_flat: torch.Tensor, T: int, H: int) -> torch.Tensor:
        """Map [B, K_ro * H] retrograde signal into [T, B, H] tick-by-tick hidden modulation."""
        B = retro_flat.shape[0]
        if self.n_ro_windows <= 1:
            return retro_flat.unsqueeze(0).expand(T, B, H)
        rw = retro_flat.view(B, self.n_ro_windows, H)
        chunks = torch.tensor_split(torch.arange(T, device=self.device), self.n_ro_windows)
        mod_seq = torch.empty((T, B, H), dtype=torch.float32, device=self.device)
        for w_idx, tids in enumerate(chunks):
            if tids.numel() > 0:
                mod_seq[tids] = rw[:, w_idx, :].unsqueeze(0)
        return mod_seq

    @torch.no_grad()
    def train_step_online(
        self,
        X_batch: torch.Tensor,
        y_batch: torch.Tensor,
        *,
        lr_scale: float = 1.0,
    ) -> Dict[str, float]:
        """Perform one online trial or micro-batch PAULA update (0% backprop)."""
        cfg = self.cfg
        yb = y_batch.to(device=self.device, dtype=torch.long)
        lrs = float(lr_scale)

        if not cfg.eligibility_traces:
            V_ro, _, _, sp = self.forward_batch(
                X_batch, record_traces=False, update_homeostasis=True, training=True, vanilla_y=yb
            )
            acc = float((V_ro.argmax(dim=1) == yb).float().mean().item())
            return {"acc": acc, "spikes": sp, "hidden_m": 0.0}

        V_ro, ro_feat, outs, sp = self.forward_batch(
            X_batch, record_traces=True, update_homeostasis=True, training=True
        )
        T_len = int(X_batch.shape[1])

        y_oh = torch.zeros_like(V_ro)
        y_oh.scatter_(1, yb.view(-1, 1), 1.0)
        if cfg.cil_mode:
            delta_ro = torch.where(
                y_oh > 0.5,
                torch.relu(1.0 - V_ro),
                -float(cfg.cil_neg_scale) * torch.relu(V_ro - float(cfg.cil_comp_thresh)),
            )
            if cfg.metaplastic_consolidation:
                col_shield = 1.0 / (
                    1.0 + float(cfg.beta_consol) * self.readout_layer.u_i_plast.mean(dim=0, keepdim=True)
                )
                delta_ro = torch.where(delta_ro < 0.0, delta_ro * col_shield, delta_ro)
        else:
            probs = torch.softmax(V_ro / max(1e-4, float(cfg.ro_temp)), dim=1)
            delta_ro = y_oh - probs  # [B, C] -> M_reward = relu(delta), M_stress = relu(-delta)

        # Propagate RetrogradeSignalEvent upstream BEFORE updating downstream weights
        m_mag = 0.0
        kp_pending: List[Tuple[PAULASpikingLayer, torch.Tensor]] = []
        if self.hidden_layers and self.learn_hidden and cfg.retrograde_credit != "none":
            upstream_err = delta_ro
            down_layer = self.readout_layer
            x_in_dev = X_batch.to(device=self.device, dtype=torch.float32)
            if self.multiscale_readout:
                if cfg.retrograde_credit == "symmetric_retro":
                    fb_raw = (
                        self.readout_layer.u_i_info
                        if self.readout_layer.cfg.metaplastic_consolidation
                        else (self.readout_layer.u_i_info + self.readout_layer.u_i_plast)
                    )
                    rms = float(torch.sqrt(torch.mean(fb_raw * fb_raw)).item()) + 1e-6
                    target_rms = float(torch.sqrt(torch.mean(self.readout_layer.u_i_retro * self.readout_layer.u_i_retro)).item()) + 1e-6
                    ms_fb_mat = fb_raw * (target_rms / rms)
                else:
                    ms_fb_mat = self.readout_layer.u_i_retro

            for idx in range(len(self.hidden_layers) - 1, -1, -1):
                h_layer = self.hidden_layers[idx]
                h_out = outs[idx]
                if self.multiscale_readout:
                    o0, o1 = self._ms_offsets[idx]
                    retro_flat = delta_ro @ ms_fb_mat[o0:o1, :].T
                elif cfg.retrograde_credit == "direct_retro":
                    fb = self.readout_layer.u_i_retro if idx == len(self.hidden_layers) - 1 else self.direct_retro_mats[idx]
                    retro_flat = delta_ro @ fb.T
                else:
                    if cfg.retrograde_credit in ("aligned_retro", "kolen_pollack_retro"):
                        fb = down_layer.u_i_retro
                    else:
                        fb_raw = (
                            down_layer.u_i_info
                            if down_layer.cfg.metaplastic_consolidation
                            else (down_layer.u_i_info + down_layer.u_i_plast)
                        )
                        rms = float(torch.sqrt(torch.mean(fb_raw * fb_raw)).item()) + 1e-6
                        target_rms = float(torch.sqrt(torch.mean(down_layer.u_i_retro * down_layer.u_i_retro)).item()) + 1e-6
                        fb = fb_raw * (target_rms / rms)
                    retro_flat = upstream_err @ fb.T

                if (idx == len(self.hidden_layers) - 1 or cfg.retrograde_credit == "direct_retro" or self.multiscale_readout) and self.n_ro_windows > 1:
                    mod_seq = self._expand_window_retro(retro_flat, T_len, h_layer.out_dim)
                    upstream_next = retro_flat.view(retro_flat.shape[0], self.n_ro_windows, h_layer.out_dim).mean(dim=1)
                else:
                    mod_seq = retro_flat.unsqueeze(0).expand(T_len, retro_flat.shape[0], h_layer.out_dim)
                    upstream_next = retro_flat

                # Local dendritic predictive coding auxiliary E_dir on hidden layer idx (RMS-matched)
                if float(cfg.local_pred_aux_weight) > 0.0 and h_layer.W_pred_aux is not None and h_layer.R_pred_aux is not None and T_len > 1:
                    cur_in = x_in_dev if idx == 0 else outs[idx - 1]["O_seq"]
                    o_h = h_out["O_seq"]
                    B_cur = o_h.shape[0]
                    Z_aux = torch.zeros_like(o_h)
                    z_c = torch.zeros((B_cur, h_layer.out_dim), dtype=torch.float32, device=self.device)
                    az = h_layer._z_aux_decay
                    for tt in range(T_len):
                        z_c = az * z_c + (1.0 - az) * o_h[:, tt, :]
                        Z_aux[:, tt, :] = z_c
                    z_prev = Z_aux[:, :-1, :]
                    e_aux = cur_in[:, 1:, :] - (z_prev @ h_layer.W_pred_aux)
                    m_aux = (e_aux @ h_layer.R_pred_aux.T).permute(1, 0, 2)
                    rms_task = torch.sqrt(torch.mean(mod_seq * mod_seq)) + 1e-8
                    rms_aux = torch.sqrt(torch.mean(m_aux * m_aux)) + 1e-8
                    mod_seq = mod_seq.clone()
                    mod_seq[:-1] = mod_seq[:-1] + float(cfg.local_pred_aux_weight) * m_aux * (rms_task / rms_aux)

                    # Local E_dir update of layer predictive weights
                    grad_p = (z_prev.reshape(-1, h_layer.out_dim).T @ e_aux.reshape(-1, h_layer.in_dim)) / float(max(1, (T_len - 1) * B_cur))
                    if cfg.local_rms_norm and h_layer.v_pred_aux is not None:
                        beta = float(cfg.rms_beta)
                        h_layer.v_pred_aux = beta * h_layer.v_pred_aux + (1.0 - beta) * (grad_p * grad_p)
                        step_p = grad_p / (torch.sqrt(h_layer.v_pred_aux) + float(cfg.rms_eps))
                    else:
                        step_p = grad_p
                    h_layer.W_pred_aux = torch.clamp(
                        h_layer.W_pred_aux + float(cfg.eta_pred_aux) * lrs * (step_p - 0.002 * h_layer.W_pred_aux),
                        -10.0,
                        10.0,
                    )

                m_mag = h_layer.update_from_mod_seq(
                    h_out,
                    mod_seq,
                    lr_w=float(cfg.eta_post) * lrs,
                    wd=float(cfg.rh_decay),
                    lr_d=float(cfg.eta_delay) * lrs,
                    lr_rec=float(cfg.eta_rec) * lrs,
                )
                upstream_err = upstream_next
                down_layer = h_layer

        # Update Readout PAULA layer
        if self.n_ro_windows > 1 and ro_feat is not None:
            B = max(1, int(ro_feat.shape[0]))
            grad_ro = (ro_feat.T @ delta_ro) / float(B)
            if cfg.metaplastic_consolidation:
                if cfg.cil_mode:
                    imp_ro = (torch.abs(ro_feat).T @ y_oh) / float(B)
                else:
                    imp_ro = (torch.abs(ro_feat).T @ torch.relu(delta_ro)) / float(B)
            else:
                imp_ro = None
            self.readout_layer._apply_grad_update(
                grad_ro,
                lr_w=float(cfg.eta_ro) * lrs,
                wd=float(cfg.wd_ro),
                imp_w=imp_ro,
                clamp_nonneg=bool(cfg.use_dale_clamp_on_ro),
            )
            if cfg.retrograde_credit == "kolen_pollack_retro":
                kp_pending.append((self.readout_layer, grad_ro))
        else:
            ro_out = outs[-1]
            mod_ro_seq = delta_ro.unsqueeze(0).expand(T_len, delta_ro.shape[0], self.num_classes)
            self.readout_layer.update_from_mod_seq(
                ro_out,
                mod_ro_seq,
                lr_w=float(cfg.eta_ro) * lrs,
                wd=float(cfg.wd_ro),
                lr_d=float(cfg.eta_delay) * lrs,
                clamp_nonneg=bool(cfg.use_dale_clamp_on_ro),
            )
            if cfg.retrograde_credit == "kolen_pollack_retro" and self.readout_layer.last_grad_w is not None:
                kp_pending.append((self.readout_layer, self.readout_layer.last_grad_w))

        if cfg.retrograde_credit == "kolen_pollack_retro":
            for lyr in self.hidden_layers[1:]:
                if lyr.last_grad_w is not None:
                    kp_pending.append((lyr, lyr.last_grad_w))
            for lyr, gw in kp_pending:
                lyr.u_i_retro = torch.clamp(
                    lyr.u_i_retro + float(cfg.eta_kp) * lrs * (gw - float(cfg.wd_kp) * lyr.u_i_retro),
                    float(cfg.w_min),
                    float(cfg.w_max),
                )

        self.last_hidden_m_mag = m_mag
        acc = float((V_ro.argmax(dim=1) == yb).float().mean().item())
        return {"acc": acc, "spikes": sp, "hidden_m": m_mag}

    @torch.no_grad()
    def pretrain_predictive_unsupervised(
        self,
        X_np: np.ndarray,
        *,
        epochs: int = 4,
        batch_size: int = 32,
        lr_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> float:
        """Self-organize hidden PAULA layers purely via local E_dir next-tick prediction (0% labels)."""
        if not self.hidden_layers:
            return 0.0
        # Ensure auxiliary predictive heads exist on hidden layers
        for idx, lyr in enumerate(self.hidden_layers):
            if lyr.W_pred_aux is None or lyr.R_pred_aux is None:
                g_rng = torch.Generator(device="cpu").manual_seed(self.seed + 303 + idx)
                lyr.W_pred_aux = torch.zeros((lyr.out_dim, lyr.in_dim), dtype=torch.float32, device=self.device)
                lyr.v_pred_aux = torch.zeros((lyr.out_dim, lyr.in_dim), dtype=torch.float32, device=self.device)
                r_aux = torch.randn((lyr.out_dim, lyr.in_dim), generator=g_rng, dtype=torch.float32)
                r_aux = r_aux / (r_aux.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(lyr.in_dim) / max(1, lyr.out_dim)))
                lyr.R_pred_aux = r_aux.to(self.device)

        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        rng = np.random.default_rng(self.seed + 808 if seed is None else int(seed))
        saved_meta = [lyr.cfg.metaplastic_consolidation for lyr in self.hidden_layers]
        for lyr in self.hidden_layers:
            lyr.cfg.metaplastic_consolidation = False
        mse_last = 0.0
        n = len(x_t)
        try:
            for _ in range(epochs):
                perm = rng.permutation(n)
                mses = []
                for s0 in range(0, n, batch_size):
                    cur_in = x_t[perm[s0 : s0 + batch_size]].to(self.device)
                    B_cur, T_len, _ = cur_in.shape
                    if T_len < 2:
                        continue
                    for lyr in self.hidden_layers:
                        out = lyr.forward_sequence(cur_in, record_traces=True, update_homeo_f_avg=True, training=True)
                        o_h = out["O_seq"]
                        Z_aux = torch.zeros_like(o_h)
                        z_c = torch.zeros((B_cur, lyr.out_dim), dtype=torch.float32, device=self.device)
                        az = lyr._z_aux_decay
                        for tt in range(T_len):
                            z_c = az * z_c + (1.0 - az) * o_h[:, tt, :]
                            Z_aux[:, tt, :] = z_c
                        z_prev = Z_aux[:, :-1, :]
                        e_aux = cur_in[:, 1:, :] - (z_prev @ lyr.W_pred_aux)
                        mses.append(float((e_aux * e_aux).mean().item()))

                        mod_seq = torch.zeros((T_len, B_cur, lyr.out_dim), dtype=torch.float32, device=self.device)
                        mod_seq[:-1] = (e_aux @ lyr.R_pred_aux.T).permute(1, 0, 2)
                        lyr.update_from_mod_seq(
                            out,
                            mod_seq,
                            lr_w=float(self.cfg.eta_post) * float(lr_scale),
                            wd=float(self.cfg.rh_decay),
                            lr_d=float(self.cfg.eta_delay) * float(lr_scale),
                            lr_rec=float(self.cfg.eta_rec) * float(lr_scale),
                        )
                        grad_p = (z_prev.reshape(-1, lyr.out_dim).T @ e_aux.reshape(-1, lyr.in_dim)) / float(max(1, (T_len - 1) * B_cur))
                        if self.cfg.local_rms_norm and lyr.v_pred_aux is not None:
                            beta = float(self.cfg.rms_beta)
                            lyr.v_pred_aux = beta * lyr.v_pred_aux + (1.0 - beta) * (grad_p * grad_p)
                            step_p = grad_p / (torch.sqrt(lyr.v_pred_aux) + float(self.cfg.rms_eps))
                        else:
                            step_p = grad_p
                        lyr.W_pred_aux = torch.clamp(
                            lyr.W_pred_aux + float(self.cfg.eta_pred_aux) * float(lr_scale) * (step_p - 0.002 * lyr.W_pred_aux),
                            -10.0,
                            10.0,
                        )
                        cur_in = o_h
                if mses:
                    mse_last = float(np.mean(mses))
        finally:
            for lyr, sm in zip(self.hidden_layers, saved_meta):
                lyr.cfg.metaplastic_consolidation = sm
        return mse_last

    @torch.no_grad()
    def predict_scores(self, X_np: np.ndarray, batch_size: int = 32) -> np.ndarray:
        scores = []
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        for s0 in range(0, len(x_t), batch_size):
            V_ro, _, _, _ = self.forward_batch(
                x_t[s0 : s0 + batch_size], record_traces=False, update_homeostasis=False, training=False
            )
            scores.append(V_ro.cpu().numpy())
        return np.concatenate(scores, axis=0)

    @torch.no_grad()
    def extract_hidden_activity(
        self,
        X_np: np.ndarray,
        batch_size: int = 32,
        n_windows: int = 4,
    ) -> Tuple[np.ndarray, float]:
        """Extract temporally pooled final-hidden spike activity for Andrei's Hard Gate probe."""
        if not self.hidden_layers:
            x = np.asarray(X_np, dtype=np.float32)
            w_bins = np.array_split(x, n_windows, axis=1)
            feats = np.concatenate([wb.mean(axis=1) for wb in w_bins], axis=1)
            return feats, float(x.sum(axis=1).mean())

        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        outs = []
        sp_vals = []
        for s0 in range(0, len(x_t), batch_size):
            cur = x_t[s0 : s0 + batch_size].to(self.device)
            ms_pools = []
            sp_b = 0.0
            for layer in self.hidden_layers:
                res = layer.forward_sequence(cur, record_traces=False, update_homeo_f_avg=False, training=False)
                cur = res["O_seq"]
                sp_b += res["mean_spikes"]
                if self.multiscale_readout:
                    t_l = cur.shape[1]
                    ch_l = torch.chunk(cur, n_windows, dim=1) if t_l >= n_windows else [cur]
                    ms_pools.append(torch.cat([ch.mean(dim=1) for ch in ch_l], dim=1))
            if self.multiscale_readout:
                sp_vals.append(sp_b / float(len(self.hidden_layers)))
                outs.append(torch.cat(ms_pools, dim=1).cpu().numpy().astype(np.float32))
            else:
                sp_vals.append(res["mean_spikes"])
                t_len = cur.shape[1]
                chunks = torch.chunk(cur, n_windows, dim=1) if t_len >= n_windows else [cur]
                pooled = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
                outs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0), float(np.mean(sp_vals))


class PAULAPredictiveSubstrate:
    """Readout-free, label-free self-supervised PAULA predictive substrate (ALERM P/R/M).

    Learns purely from local directional next-tick prediction error:
      E_dir(t) = X(t) - X_hat(t),   X_hat(t) = Z_hid(t-1) @ W_pred
    and propagates E_dir(t) via RetrogradeSignalEvent (R_pred or W_pred^T) into the
    hidden PAULA neurons' M_vector, driving synaptic efficacies u_i.info, recurrent W_rec,
    and graph edge delays d(v, H) with ZERO labels and ZERO external classifier.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        cfg: Optional[PAULASpikingConfig] = None,
        *,
        eta_pred: float = 0.02,
        wd_pred: float = 0.002,
        z_pred_decay: float = 0.50,
        hid_init_scale: float = 4.0,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.cfg = cfg if cfg is not None else PAULASpikingConfig(
            homeostatic_r=True,
            ei_shunting=True,
            eligibility_traces=True,
            retrograde_credit="aligned_retro",
            plastic_delays=True,
            local_rms_norm=True,
            heterogeneous_lambda=True,
            recurrent_ei=True,
        )
        self.eta_pred = float(eta_pred)
        self.wd_pred = float(wd_pred)
        self.z_pred_decay = float(z_pred_decay)
        self.device = device if device is not None else torch.device("cpu")

        self.hidden = PAULASpikingLayer(
            self.in_dim,
            self.hidden_dim,
            self.cfg,
            init_scale=hid_init_scale,
            init_delay_mode="uniform",
            allow_negative_weights=True,
            learn_weights=True,
            seed=seed + 101,
            device=self.device,
        )

        g_rng = torch.Generator(device="cpu").manual_seed(seed + 505)
        self.W_pred = torch.zeros((self.hidden_dim, self.in_dim), dtype=torch.float32, device=self.device)
        self.v_pred = torch.zeros((self.hidden_dim, self.in_dim), dtype=torch.float32, device=self.device)
        r_fb = torch.randn((self.hidden_dim, self.in_dim), generator=g_rng, dtype=torch.float32)
        r_fb = r_fb / (r_fb.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.in_dim) / max(1, self.hidden_dim)))
        self.R_pred = r_fb.to(self.device)
        self.last_hidden_m_mag: float = 0.0

    @torch.no_grad()
    def _predictive_trace(self, O_seq: torch.Tensor) -> torch.Tensor:
        """Causal leaky predictive trace Z_hid[b, t, h] over hidden spikes."""
        B, T, H = O_seq.shape
        Z = torch.zeros((B, T, H), dtype=torch.float32, device=self.device)
        z_cur = torch.zeros((B, H), dtype=torch.float32, device=self.device)
        alpha = self.z_pred_decay
        for t in range(T):
            z_cur = alpha * z_cur + (1.0 - alpha) * O_seq[:, t, :]
            Z[:, t, :] = z_cur
        return Z

    @torch.no_grad()
    def train_step_self_supervised(
        self,
        X_batch: torch.Tensor,
        *,
        learn_pred: bool = True,
        learn_hidden: bool = True,
        lr_scale: float = 1.0,
    ) -> Dict[str, float]:
        """One label-free next-tick predictive PAULA update step."""
        cfg = self.cfg
        X = X_batch.to(device=self.device, dtype=torch.float32)
        B, T, _ = X.shape
        out = self.hidden.forward_sequence(
            X, record_traces=learn_hidden, update_homeo_f_avg=True, training=True
        )
        O_seq = out["O_seq"]
        Z_hid = self._predictive_trace(O_seq)

        # Strictly causal prediction: Z_hid[:, :-1, :] predicts X[:, 1:, :]
        Z_prev = Z_hid[:, :-1, :]
        X_tgt = X[:, 1:, :]
        X_hat = Z_prev @ self.W_pred
        E_dir = X_tgt - X_hat
        mse = float((E_dir * E_dir).mean().item())

        # Retrograde propagation to hidden layer BEFORE modifying W_pred
        m_mag = 0.0
        if learn_hidden and cfg.retrograde_credit != "none" and cfg.eligibility_traces:
            if cfg.retrograde_credit == "aligned_retro":
                fb = self.R_pred
            else:
                rms = float(torch.sqrt(torch.mean(self.W_pred * self.W_pred)).item()) + 1e-6
                target_rms = float(torch.sqrt(torch.mean(self.R_pred * self.R_pred)).item()) + 1e-6
                fb = self.W_pred * (target_rms / rms)
            retro = E_dir @ fb.T  # [B, T-1, H]
            mod_seq = torch.zeros((T, B, self.hidden_dim), dtype=torch.float32, device=self.device)
            mod_seq[:-1] = retro.permute(1, 0, 2)
            m_mag = self.hidden.update_from_mod_seq(
                out,
                mod_seq,
                lr_w=float(cfg.eta_post) * float(lr_scale),
                wd=float(cfg.rh_decay),
                lr_d=float(cfg.eta_delay) * float(lr_scale),
                lr_rec=float(cfg.eta_rec) * float(lr_scale),
            )

        if learn_pred:
            zf = Z_prev.reshape(-1, self.hidden_dim)
            ef = E_dir.reshape(-1, self.in_dim)
            grad_p = (zf.T @ ef) / float(max(1, (T - 1) * B))
            if cfg.local_rms_norm:
                beta = float(cfg.rms_beta)
                self.v_pred = beta * self.v_pred + (1.0 - beta) * (grad_p * grad_p)
                step_p = grad_p / (torch.sqrt(self.v_pred) + float(cfg.rms_eps))
            else:
                step_p = grad_p
            self.W_pred = torch.clamp(
                self.W_pred + float(self.eta_pred) * float(lr_scale) * (step_p - self.wd_pred * self.W_pred),
                -10.0,
                10.0,
            )

        self.last_hidden_m_mag = m_mag
        return {"pred_mse": mse, "spikes": out["mean_spikes"], "hidden_m": m_mag}

    @staticmethod
    def _mean_cos(a: torch.Tensor, b: torch.Tensor) -> float:
        an = a.reshape(-1, a.shape[-1])
        bn = b.reshape(-1, b.shape[-1])
        num = (an * bn).sum(dim=1)
        den = an.norm(dim=1) * bn.norm(dim=1) + 1e-8
        valid = bn.norm(dim=1) > 1e-6
        return float((num[valid] / den[valid]).mean().item()) if bool(valid.any()) else 0.0

    @torch.no_grad()
    def predict_stream(self, X_np: np.ndarray, batch_size: int = 32) -> Dict[str, float]:
        """Evaluate held-out next-tick spike prediction vs persistence and mean baselines."""
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        mse_p, mse_per, mse_mean, cos_p, cos_per, sp_list = [], [], [], [], [], []
        for s0 in range(0, len(x_t), batch_size):
            xb = x_t[s0 : s0 + batch_size].to(self.device)
            out = self.hidden.forward_sequence(xb, record_traces=False, update_homeo_f_avg=False, training=False)
            Z_hid = self._predictive_trace(out["O_seq"])
            X_hat = Z_hid[:, :-1, :] @ self.W_pred
            X_tgt = xb[:, 1:, :]
            X_per = xb[:, :-1, :]
            X_mu = X_tgt.mean(dim=(0, 1), keepdim=True).expand_as(X_tgt)

            mse_p.append(float(((X_tgt - X_hat) ** 2).mean().item()))
            mse_per.append(float(((X_tgt - X_per) ** 2).mean().item()))
            mse_mean.append(float(((X_tgt - X_mu) ** 2).mean().item()))
            cos_p.append(self._mean_cos(X_hat, X_tgt))
            cos_per.append(self._mean_cos(X_per, X_tgt))
            sp_list.append(out["mean_spikes"])

        pm, perm = float(np.mean(mse_p)), float(np.mean(mse_per))
        return {
            "pred_mse": pm,
            "persist_mse": perm,
            "mean_mse": float(np.mean(mse_mean)),
            "pred_cos": float(np.mean(cos_p)),
            "persist_cos": float(np.mean(cos_per)),
            "surprise_drop_vs_persist_pct": float((perm - pm) / max(1e-8, perm) * 100.0),
            "mean_spikes": float(np.mean(sp_list)),
        }

    @torch.no_grad()
    def autonomous_complete(
        self,
        X_np: np.ndarray,
        *,
        cue_frac: float = 0.4,
        feedback_gain: float = 0.85,
        batch_size: int = 32,
        cue_override_np: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Feed only cue prefix [0..t_cue-1], then run closed-loop autonomous recall on [t_cue..T-1]."""
        cfg = self.cfg
        x_full = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        x_cue_src = x_full if cue_override_np is None else torch.from_numpy(np.asarray(cue_override_np, dtype=np.float32))
        T = int(x_full.shape[1])
        t_cue = max(2, min(T - 2, int(round(cue_frac * T))))

        if self.hidden._dirty_bins or self.hidden._w_bin is None:
            self.hidden._rebuild_delay_bins()
        w_bin = self.hidden._w_bin
        d_max = int(cfg.max_delay)

        r_vec = (
            float(cfg.r_base) + float(cfg.k_homeo) * (self.hidden.F_avg - float(cfg.f_target))
            if cfg.homeostatic_r
            else torch.full((self.hidden_dim,), float(cfg.r_base), dtype=torch.float32, device=self.device)
        )
        r_vec = torch.clamp(r_vec, min=0.02, max=5.0).unsqueeze(0)
        b_vec = r_vec + max(0.1, float(cfg.b_base - cfg.r_base))
        inv_lam = self.hidden.inv_lambda_vec.unsqueeze(0)
        alpha_z = self.z_pred_decay

        sens_cos_vals, traj_cos_vals, active_ratios = [], [], []
        for s0 in range(0, len(x_full), batch_size):
            xb_true = x_full[s0 : s0 + batch_size].to(self.device)
            xb_cue = x_cue_src[s0 : s0 + batch_size].to(self.device)
            B = xb_true.shape[0]

            # Full-stimulus hidden trajectory reference
            out_full = self.hidden.forward_sequence(xb_true, record_traces=False, update_homeo_f_avg=False, training=False)
            O_full = out_full["O_seq"]

            # Autonomous rollout: true cue on [0..t_cue-1], then internal W_rec + predicted feedback loop
            X_sim = torch.zeros_like(xb_true)
            X_sim[:, :t_cue, :] = xb_cue[:, :t_cue, :]

            S = torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=self.device)
            O_prev = torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=self.device)
            t_last_fire = torch.full((B, self.hidden_dim), -1e9, dtype=torch.float32, device=self.device)
            I_inh = torch.zeros((B,), dtype=torch.float32, device=self.device)
            z_cur = torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=self.device)

            O_auto = torch.zeros((B, T, self.hidden_dim), dtype=torch.float32, device=self.device)
            X_pred_auto = torch.zeros((B, T, self.in_dim), dtype=torch.float32, device=self.device)

            for t in range(T):
                I_t = torch.zeros((B, self.hidden_dim), dtype=torch.float32, device=self.device)
                for k in range(min(d_max + 1, t + 1)):
                    I_t += X_sim[:, t - k, :] @ w_bin[k]
                if self.hidden.W_rec is not None:
                    I_t = I_t + (O_prev @ self.hidden.W_rec)

                if cfg.ei_shunting:
                    I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                    leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                    inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                    S = torch.clamp(S + inv_lam * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
                else:
                    S = torch.clamp(S + inv_lam * (-S + I_t), -1000.0, 1000.0)

                dt_fire = float(t) - t_last_fire
                thresh = torch.where(dt_fire <= float(cfg.c), b_vec, r_vec)
                thresh = torch.where(torch.abs(S) < 0.005, r_vec, thresh)
                fired = (S >= thresh) & (dt_fire >= float(cfg.c))
                O_cur = torch.where(fired, torch.full_like(S, float(cfg.p)), torch.zeros_like(S))
                S = torch.where(fired, torch.zeros_like(S), S)
                t_last_fire = torch.where(fired, torch.full_like(t_last_fire, float(t)), t_last_fire)
                O_auto[:, t, :] = O_cur
                O_prev = O_cur

                z_cur = alpha_z * z_cur + (1.0 - alpha_z) * O_cur
                x_next = torch.clamp(z_cur @ self.W_pred, min=0.0)
                if t + 1 < T:
                    X_pred_auto[:, t + 1, :] = x_next
                    if t + 1 >= t_cue:
                        X_sim[:, t + 1, :] = float(feedback_gain) * x_next

            # Evaluate purely on the UNSEEN autonomous suffix [t_cue..T-1]
            suf_pred = X_pred_auto[:, t_cue:, :]
            suf_true = xb_true[:, t_cue:, :]
            sens_cos_vals.append(self._mean_cos(suf_pred, suf_true))

            f_auto = O_auto[:, t_cue:, :].mean(dim=1)
            f_full = O_full[:, t_cue:, :].mean(dim=1)
            traj_cos_vals.append(self._mean_cos(f_auto, f_full))
            active_ratios.append(float((O_auto[:, t_cue:, :].sum(dim=(1, 2)) > 0).float().mean().item()))

        return {
            "sensory_completion_cos": float(np.mean(sens_cos_vals)),
            "hidden_traj_cos": float(np.mean(traj_cos_vals)),
            "active_completion_frac": float(np.mean(active_ratios)),
        }

    @torch.no_grad()
    def extract_hidden_activity(self, X_np: np.ndarray, batch_size: int = 32, n_windows: int = 4) -> Tuple[np.ndarray, float]:
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        outs, sps = [], []
        for s0 in range(0, len(x_t), batch_size):
            res = self.hidden.forward_sequence(x_t[s0 : s0 + batch_size].to(self.device), record_traces=False, training=False)
            sps.append(res["mean_spikes"])
            chunks = torch.chunk(res["O_seq"], n_windows, dim=1)
            outs.append(torch.cat([c.mean(dim=1) for c in chunks], dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0), float(np.mean(sps))


class DeepPAULAPredictiveSubstrate:
    """2-Layer Hierarchical Readout-Free PAULA Predictive Substrate (ALERM World Model).

    Couples a fast sensory PAULA sheet (L1: heterogeneous delta_decay in [0.75, 0.92],
    max_delay=16) with a slow associative PAULA sheet (L2: heterogeneous delta_decay
    in [0.90, 0.98], max_delay=28) and optional top-down apical feedback W_td_21 -> L1.
    Trained 100% label-free from local E_dir errors across multiple temporal horizons.
    """

    def __init__(
        self,
        in_dim: int,
        h1_dim: int = 256,
        h2_dim: int = 192,
        *,
        horizons: Sequence[int] = (1, 3, 5),
        eta_pred: float = 0.02,
        wd_pred: float = 0.002,
        z1_decay: float = 0.45,
        z2_decay: float = 0.80,
        top_down_enabled: bool = True,
        td_feedback_gain: float = 0.35,
        use_hierarchy: bool = True,
        metaplastic_consolidation: bool = False,
        dendritic_kwta_frac: float = 0.0,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.in_dim = int(in_dim)
        self.h1_dim = int(h1_dim)
        self.h2_dim = int(h2_dim) if use_hierarchy else 0
        self.horizons = tuple(sorted(set(int(h) for h in horizons)))
        self.eta_pred = float(eta_pred)
        self.wd_pred = float(wd_pred)
        self.z1_decay = float(z1_decay)
        self.z2_decay = float(z2_decay)
        self.top_down_enabled = bool(top_down_enabled and use_hierarchy)
        self.td_feedback_gain = float(td_feedback_gain)
        self.use_hierarchy = bool(use_hierarchy)
        self.device = device if device is not None else torch.device("cpu")
        self.seed = int(seed)

        self.cfg1 = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.75,
            decay_max=0.92,
            max_delay=16,
            heterogeneous_lambda=True,
            lambda_param=7.0,
            r_base=0.25,
            b_base=0.65,
            c=3,
            homeostatic_r=True,
            f_target=0.10,
            k_homeo=1.8,
            ei_shunting=True,
            g_shunt=1.4,
            beta_inh=0.55,
            w_lat_inh=0.15,
            sfa_enabled=True,
            sfa_inc=0.20,
            sfa_decay=0.88,
            eligibility_traces=True,
            delay_elig_mode="centered_diff",
            retrograde_credit="aligned_retro",
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.02,
            eta_delay=0.05,
            eta_rec=0.01,
            metaplastic_consolidation=metaplastic_consolidation,
            cil_mode=metaplastic_consolidation,
            alpha_consol=0.5,
            beta_consol=4.0,
            dendritic_kwta_frac=dendritic_kwta_frac,
        )
        self.layer1 = PAULASpikingLayer(
            self.in_dim,
            self.h1_dim,
            self.cfg1,
            init_scale=4.0,
            init_delay_mode="uniform",
            seed=seed + 101,
            device=self.device,
        )

        if self.use_hierarchy:
            self.cfg2 = PAULASpikingConfig(
                heterogeneous_decay=True,
                decay_min=0.90,
                decay_max=0.98,
                max_delay=28,
                heterogeneous_lambda=True,
                lambda_param=12.0,
                r_base=0.25,
                b_base=0.65,
                c=3,
                homeostatic_r=True,
                f_target=0.08,
                k_homeo=1.8,
                ei_shunting=True,
                g_shunt=1.4,
                beta_inh=0.55,
                w_lat_inh=0.15,
                sfa_enabled=True,
                sfa_inc=0.20,
                sfa_decay=0.92,
                eligibility_traces=True,
                delay_elig_mode="centered_diff",
                retrograde_credit="aligned_retro",
                plastic_delays=True,
                local_rms_norm=True,
                recurrent_ei=True,
                eta_post=0.015,
                eta_delay=0.05,
                eta_rec=0.01,
                metaplastic_consolidation=metaplastic_consolidation,
                cil_mode=metaplastic_consolidation,
                alpha_consol=0.5,
                beta_consol=4.0,
                dendritic_kwta_frac=dendritic_kwta_frac,
            )
            self.layer2: Optional[PAULASpikingLayer] = PAULASpikingLayer(
                self.h1_dim,
                self.h2_dim,
                self.cfg2,
                init_scale=4.5,
                init_delay_mode="uniform",
                seed=seed + 202,
                device=self.device,
            )
        else:
            self.cfg2 = None
            self.layer2 = None

        feat_dim = self.h1_dim + self.h2_dim
        g_rng = torch.Generator(device="cpu").manual_seed(seed + 505)
        self.W_pred_h: Dict[int, torch.Tensor] = {}
        self.v_pred_h: Dict[int, torch.Tensor] = {}
        self.R_pred_h: Dict[int, torch.Tensor] = {}
        for h in self.horizons:
            self.W_pred_h[h] = torch.zeros((feat_dim, self.in_dim), dtype=torch.float32, device=self.device)
            self.v_pred_h[h] = torch.zeros((feat_dim, self.in_dim), dtype=torch.float32, device=self.device)
            rfb = torch.randn((feat_dim, self.in_dim), generator=g_rng, dtype=torch.float32)
            rfb = rfb / (rfb.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.in_dim) / max(1, feat_dim)))
            self.R_pred_h[h] = rfb.to(self.device)

        if self.use_hierarchy:
            self.W_td_21 = torch.zeros((self.h2_dim, self.h1_dim), dtype=torch.float32, device=self.device)
            self.v_td_21 = torch.zeros((self.h2_dim, self.h1_dim), dtype=torch.float32, device=self.device)
            rtd = torch.randn((self.h2_dim, self.h1_dim), generator=g_rng, dtype=torch.float32)
            rtd = rtd / (rtd.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.h1_dim) / max(1, self.h2_dim)))
            self.R_td_21 = rtd.to(self.device)
        else:
            self.W_td_21 = None
            self.v_td_21 = None
            self.R_td_21 = None
        self.last_hidden_m_mag: float = 0.0

    @staticmethod
    def _causal_trace(O_seq: torch.Tensor, decay: float) -> torch.Tensor:
        B, T, D = O_seq.shape
        Z = torch.zeros((B, T, D), dtype=torch.float32, device=O_seq.device)
        zc = torch.zeros((B, D), dtype=torch.float32, device=O_seq.device)
        for t in range(T):
            zc = decay * zc + (1.0 - decay) * O_seq[:, t, :]
            Z[:, t, :] = zc
        return Z

    @torch.no_grad()
    def _forward_hierarchical(
        self,
        X: torch.Tensor,
        *,
        record_traces: bool,
        update_homeostasis: bool,
        training: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Optional[Dict[str, Any]], torch.Tensor, Optional[torch.Tensor]]:
        out1 = self.layer1.forward_sequence(
            X,
            record_traces=record_traces if not self.top_down_enabled else False,
            update_homeo_f_avg=update_homeostasis and (not self.top_down_enabled),
            training=training,
        )
        Z1 = self._causal_trace(out1["O_seq"], self.z1_decay)
        if not self.use_hierarchy or self.layer2 is None:
            return Z1, out1, None, Z1, None

        out2_p1 = self.layer2.forward_sequence(
            out1["O_seq"],
            record_traces=False if self.top_down_enabled else record_traces,
            update_homeo_f_avg=update_homeostasis and (not self.top_down_enabled),
            training=training,
        )
        Z2 = self._causal_trace(out2_p1["O_seq"], self.z2_decay)

        if not self.top_down_enabled or self.W_td_21 is None:
            return torch.cat([Z1, Z2], dim=2), out1, out2_p1, Z1, Z2

        # Top-down apical causal feedback from Layer 2 expectation into Layer 1 drive
        B, T, _ = X.shape
        if self.layer1._dirty_bins or self.layer1._w_bin is None:
            self.layer1._rebuild_delay_bins()
        w_bin1 = self.layer1._w_bin
        I_arr1 = rust_sparse_drive(X, w_bin1) if (self.cfg1.use_rust_kernel and rust_available() and self.device.type == "cpu") else torch.zeros((B, T, self.h1_dim), dtype=torch.float32, device=self.device)
        if I_arr1.shape[0] != B or not (self.cfg1.use_rust_kernel and rust_available() and self.device.type == "cpu"):
            for k in range(int(self.cfg1.max_delay) + 1):
                if k >= T:
                    break
                I_arr1[:, k:, :] += X[:, : T - k, :] @ w_bin1[k]

        if T > 1:
            td_pred = torch.tanh(Z2[:, :-1, :] @ self.W_td_21)
            I_arr1[:, 1:, :] += self.td_feedback_gain * td_pred

        r_vec1 = (
            float(self.cfg1.r_base) + float(self.cfg1.k_homeo) * (self.layer1.F_avg - float(self.cfg1.f_target))
            if self.cfg1.homeostatic_r
            else torch.full((self.h1_dim,), float(self.cfg1.r_base), dtype=torch.float32, device=self.device)
        )
        r_vec1 = torch.clamp(r_vec1, 0.02, 5.0)
        b_vec1 = r_vec1 + max(0.1, float(self.cfg1.b_base - self.cfg1.r_base))

        if rust_available() and self.cfg1.use_rust_kernel and self.device.type == "cpu":
            O1_td, psi1, op1, vs1 = rust_forward_sequence(
                I_arr1,
                r_vec1.unsqueeze(0),
                b_vec1.unsqueeze(0),
                self.layer1.inv_lambda_vec,
                self.layer1.W_rec,
                c_ref=float(self.cfg1.c),
                p_spike=float(self.cfg1.p),
                ei_shunting=bool(self.cfg1.ei_shunting),
                g_shunt=float(self.cfg1.g_shunt),
                beta_inh=float(self.cfg1.beta_inh),
                w_lat_inh=float(self.cfg1.w_lat_inh),
                sfa_enabled=bool(self.cfg1.sfa_enabled),
                sfa_inc=float(self.cfg1.sfa_inc),
                sfa_decay=float(self.cfg1.sfa_decay),
                kwta_k=int(self.layer1.kwta_k),
                psi_mode=str(self.cfg1.psi_mode),
                psi_width=float(self.cfg1.psi_width),
                psi_spike_boost=float(self.cfg1.psi_spike_boost),
                record_psi=record_traces,
            )
            out1_td: Dict[str, Any] = {
                "O_seq": O1_td,
                "V_mean": vs1 / float(max(1, T)),
                "mean_spikes": float(O1_td.sum(dim=1).mean().item()),
            }
            if record_traces:
                z0 = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device)
                z0_hist = torch.zeros((T, B, self.in_dim), dtype=torch.float32, device=self.device)
                ge = float(self.cfg1.gamma_e)
                for t in range(T):
                    z0 = ge * z0 + X[:, t, :]
                    z0_hist[t] = z0
                out1_td["z0_hist"] = z0_hist
                out1_td["d0_hist"] = None
                out1_td["psi_hist"] = psi1
                out1_td["o_prev_hist"] = op1
            if update_homeostasis and self.cfg1.homeostatic_r:
                pop_rate = O1_td.mean(dim=(0, 1))
                rate_step = min(0.25, max(1.0 - float(self.cfg1.beta_avg), 0.05))
                self.layer1.F_avg = (1.0 - rate_step) * self.layer1.F_avg + rate_step * pop_rate
        else:
            # Non-Rust fallback still gains Layer 2 hierarchical prediction on Z2
            out1_td = self.layer1.forward_sequence(X, record_traces=record_traces, update_homeo_f_avg=update_homeostasis, training=training)

        Z1_td = self._causal_trace(out1_td["O_seq"], self.z1_decay)
        out2_td = self.layer2.forward_sequence(
            out1_td["O_seq"], record_traces=record_traces, update_homeo_f_avg=update_homeostasis, training=training
        )
        Z2_td = self._causal_trace(out2_td["O_seq"], self.z2_decay)
        return torch.cat([Z1_td, Z2_td], dim=2), out1_td, out2_td, Z1_td, Z2_td

    @torch.no_grad()
    def train_step_predictive(
        self,
        X_batch: torch.Tensor,
        *,
        learn_pred: bool = True,
        learn_hidden: bool = True,
        lr_scale: float = 1.0,
    ) -> Dict[str, float]:
        X = X_batch.to(device=self.device, dtype=torch.float32)
        B, T, _ = X.shape
        Z_cat, out1, out2, Z1, Z2 = self._forward_hierarchical(
            X, record_traces=learn_hidden, update_homeostasis=True, training=True
        )
        feat_dim = Z_cat.shape[2]

        mod1 = torch.zeros((T, B, self.h1_dim), dtype=torch.float32, device=self.device)
        mod2 = torch.zeros((T, B, self.h2_dim), dtype=torch.float32, device=self.device) if self.use_hierarchy else None
        mse_h1 = 0.0
        mse_vals = []
        pending_pred = []

        for h in self.horizons:
            if h >= T:
                continue
            Zp = Z_cat[:, :-h, :]
            Xt = X[:, h:, :]
            Xh = Zp @ self.W_pred_h[h]
            E_dir = Xt - Xh
            m_val = float((E_dir * E_dir).mean().item())
            mse_vals.append(m_val)
            if h == self.horizons[0]:
                mse_h1 = m_val

            if learn_hidden:
                w_h = 1.0 / float(h)
                retro_f = E_dir @ self.R_pred_h[h].T  # [B, T-h, h1+h2]
                mod1[:-h] += w_h * retro_f[:, :, : self.h1_dim].permute(1, 0, 2)
                if mod2 is not None and self.use_hierarchy:
                    mod2[:-h] += w_h * retro_f[:, :, self.h1_dim :].permute(1, 0, 2)

            if learn_pred:
                pending_pred.append((h, Zp, E_dir))

        td_mse = 0.0
        if self.use_hierarchy and self.W_td_21 is not None and Z2 is not None and T > 1:
            z2_p = Z2[:, :-1, :]
            z1_t = Z1[:, 1:, :]
            z1_hat = z2_p @ self.W_td_21
            e_td = z1_t - z1_hat
            td_mse = float((e_td * e_td).mean().item())
            if learn_hidden and mod2 is not None and self.R_td_21 is not None:
                mod2[:-1] += 0.5 * (e_td @ self.R_td_21.T).permute(1, 0, 2)
            if learn_pred:
                gp_td = (z2_p.reshape(-1, self.h2_dim).T @ e_td.reshape(-1, self.h1_dim)) / float(max(1, (T - 1) * B))
                self.v_td_21 = 0.90 * self.v_td_21 + 0.10 * (gp_td * gp_td)
                sp_td = gp_td / (torch.sqrt(self.v_td_21) + 1e-3)
                self.W_td_21 = torch.clamp(
                    self.W_td_21 + float(self.eta_pred) * float(lr_scale) * (sp_td - self.wd_pred * self.W_td_21),
                    -10.0,
                    10.0,
                )

        m_mag = 0.0
        if learn_hidden:
            m1 = self.layer1.update_from_mod_seq(
                out1,
                mod1,
                lr_w=float(self.cfg1.eta_post) * float(lr_scale),
                wd=float(self.cfg1.rh_decay),
                lr_d=float(self.cfg1.eta_delay) * float(lr_scale),
                lr_rec=float(self.cfg1.eta_rec) * float(lr_scale),
            )
            m_mag = m1
            if self.use_hierarchy and self.layer2 is not None and out2 is not None and mod2 is not None and self.cfg2 is not None:
                m2 = self.layer2.update_from_mod_seq(
                    out2,
                    mod2,
                    lr_w=float(self.cfg2.eta_post) * float(lr_scale),
                    wd=float(self.cfg2.rh_decay),
                    lr_d=float(self.cfg2.eta_delay) * float(lr_scale),
                    lr_rec=float(self.cfg2.eta_rec) * float(lr_scale),
                )
                m_mag = 0.5 * (m1 + m2)

        for h, Zp, E_dir in pending_pred:
            zf = Zp.reshape(-1, feat_dim)
            ef = E_dir.reshape(-1, self.in_dim)
            gp = (zf.T @ ef) / float(max(1, (T - h) * B))
            self.v_pred_h[h] = 0.90 * self.v_pred_h[h] + 0.10 * (gp * gp)
            sp = gp / (torch.sqrt(self.v_pred_h[h]) + 1e-3)
            self.W_pred_h[h] = torch.clamp(
                self.W_pred_h[h] + float(self.eta_pred) * float(lr_scale) * (sp - self.wd_pred * self.W_pred_h[h]),
                -10.0,
                10.0,
            )

        self.last_hidden_m_mag = m_mag
        sp_tot = out1["mean_spikes"] + (out2["mean_spikes"] if out2 is not None else 0.0)
        return {
            "pred_mse_h1": mse_h1,
            "pred_mse": float(np.mean(mse_vals)) if mse_vals else 0.0,
            "td_mse": td_mse,
            "spikes": sp_tot / (2.0 if out2 is not None else 1.0),
            "hidden_m": m_mag,
        }

    @torch.no_grad()
    def evaluate_multi_horizon(
        self,
        X_np: np.ndarray,
        horizons: Optional[Sequence[int]] = None,
        batch_size: int = 32,
    ) -> Dict[int, Dict[str, float]]:
        hs = tuple(self.horizons if horizons is None else horizons)
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        acc: Dict[int, Dict[str, List[float]]] = {
            int(h): {"pm": [], "per": [], "cp": [], "cper": []} for h in hs if int(h) in self.W_pred_h
        }
        sp_vals = []
        for s0 in range(0, len(x_t), batch_size):
            xb = x_t[s0 : s0 + batch_size].to(self.device)
            Z_cat, out1, out2, _, _ = self._forward_hierarchical(
                xb, record_traces=False, update_homeostasis=False, training=False
            )
            sp_vals.append(out1["mean_spikes"] + (out2["mean_spikes"] if out2 is not None else 0.0))
            for h, rec in acc.items():
                if h >= xb.shape[1]:
                    continue
                X_hat = Z_cat[:, :-h, :] @ self.W_pred_h[h]
                X_tgt = xb[:, h:, :]
                X_per = xb[:, :-h, :]
                rec["pm"].append(float(((X_tgt - X_hat) ** 2).mean().item()))
                rec["per"].append(float(((X_tgt - X_per) ** 2).mean().item()))
                rec["cp"].append(PAULAPredictiveSubstrate._mean_cos(X_hat, X_tgt))
                rec["cper"].append(PAULAPredictiveSubstrate._mean_cos(X_per, X_tgt))

        out_res: Dict[int, Dict[str, float]] = {}
        sp_mean = float(np.mean(sp_vals)) / (2.0 if self.use_hierarchy else 1.0)
        for h, rec in acc.items():
            pm = float(np.mean(rec["pm"]))
            perm = float(np.mean(rec["per"]))
            out_res[h] = {
                "pred_mse": pm,
                "persist_mse": perm,
                "surprise_drop_vs_persist_pct": float((perm - pm) / max(1e-8, perm) * 100.0),
                "pred_cos": float(np.mean(rec["cp"])),
                "persist_cos": float(np.mean(rec["cper"])),
                "mean_spikes": sp_mean,
            }
        return out_res

    @torch.no_grad()
    def autonomous_complete(
        self,
        X_np: np.ndarray,
        *,
        cue_frac: float = 0.4,
        feedback_gain: float = 0.85,
        batch_size: int = 32,
        cue_override_np: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        x_full = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        x_cue = x_full if cue_override_np is None else torch.from_numpy(np.asarray(cue_override_np, dtype=np.float32))
        T = int(x_full.shape[1])
        t_cue = max(2, min(T - 2, int(round(cue_frac * T))))

        if self.layer1._dirty_bins or self.layer1._w_bin is None:
            self.layer1._rebuild_delay_bins()
        w_bin1 = self.layer1._w_bin
        d_max1 = int(self.cfg1.max_delay)

        r1 = torch.clamp(
            float(self.cfg1.r_base) + float(self.cfg1.k_homeo) * (self.layer1.F_avg - float(self.cfg1.f_target)),
            0.02, 5.0
        ).unsqueeze(0)
        b1 = r1 + max(0.1, float(self.cfg1.b_base - self.cfg1.r_base))

        if self.use_hierarchy and self.layer2 is not None and self.cfg2 is not None:
            if self.layer2._dirty_bins or self.layer2._w_bin is None:
                self.layer2._rebuild_delay_bins()
            w_bin2 = self.layer2._w_bin
            d_max2 = int(self.cfg2.max_delay)
            r2 = torch.clamp(
                float(self.cfg2.r_base) + float(self.cfg2.k_homeo) * (self.layer2.F_avg - float(self.cfg2.f_target)),
                0.02, 5.0
            ).unsqueeze(0)
            b2 = r2 + max(0.1, float(self.cfg2.b_base - self.cfg2.r_base))
        else:
            w_bin2, d_max2, r2, b2 = None, 0, None, None

        w_h1 = self.W_pred_h[self.horizons[0]]
        sens_cos, traj_cos, active_r = [], [], []
        for s0 in range(0, len(x_full), batch_size):
            xb_true = x_full[s0 : s0 + batch_size].to(self.device)
            xb_c = x_cue[s0 : s0 + batch_size].to(self.device)
            B = xb_true.shape[0]
            _, out1_ref, _, _, _ = self._forward_hierarchical(xb_true, record_traces=False, update_homeostasis=False, training=False)
            O1_ref = out1_ref["O_seq"]

            X_sim = torch.zeros_like(xb_true)
            X_sim[:, :t_cue, :] = xb_c[:, :t_cue, :]
            O1_auto = torch.zeros((B, T, self.h1_dim), dtype=torch.float32, device=self.device)
            X_pred_auto = torch.zeros((B, T, self.in_dim), dtype=torch.float32, device=self.device)

            S1 = torch.zeros((B, self.h1_dim), dtype=torch.float32, device=self.device)
            O1_p = torch.zeros((B, self.h1_dim), dtype=torch.float32, device=self.device)
            tl1 = torch.full((B, self.h1_dim), -1e9, dtype=torch.float32, device=self.device)
            a1 = torch.zeros((B, self.h1_dim), dtype=torch.float32, device=self.device)
            Ih1 = torch.zeros((B,), dtype=torch.float32, device=self.device)
            z1 = torch.zeros((B, self.h1_dim), dtype=torch.float32, device=self.device)

            if self.use_hierarchy and self.layer2 is not None:
                S2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
                O2_p = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
                tl2 = torch.full((B, self.h2_dim), -1e9, dtype=torch.float32, device=self.device)
                a2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
                Ih2 = torch.zeros((B,), dtype=torch.float32, device=self.device)
                z2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)

            for t in range(T):
                I1 = torch.zeros((B, self.h1_dim), dtype=torch.float32, device=self.device)
                for k in range(min(d_max1 + 1, t + 1)):
                    I1 += X_sim[:, t - k, :] @ w_bin1[k]
                if self.layer1.W_rec is not None:
                    I1 = I1 + (O1_p @ self.layer1.W_rec)
                if self.top_down_enabled and self.W_td_21 is not None and t > 0:
                    I1 = I1 + self.td_feedback_gain * torch.tanh(z2 @ self.W_td_21)

                a1 = float(self.cfg1.sfa_decay) * a1 + float(self.cfg1.sfa_inc) * O1_p
                Ih1 = float(self.cfg1.beta_inh) * Ih1 + (1.0 - float(self.cfg1.beta_inh)) * O1_p.mean(dim=1)
                leak1 = (1.0 + float(self.cfg1.g_shunt) * Ih1).unsqueeze(1)
                S1 = torch.clamp(
                    S1 + self.layer1.inv_lambda_vec.unsqueeze(0) * (-leak1 * S1 + I1) - float(self.cfg1.w_lat_inh) * Ih1.unsqueeze(1),
                    -1000.0,
                    1000.0,
                )
                dt1 = float(t) - tl1
                th1 = torch.where(dt1 <= float(self.cfg1.c), b1 + a1, r1 + a1)
                th1 = torch.where(torch.abs(S1) < 0.005, r1 + a1, th1)
                f1 = (S1 >= th1) & (dt1 >= float(self.cfg1.c))
                O1_c = torch.where(f1, torch.full_like(S1, float(self.cfg1.p)), torch.zeros_like(S1))
                S1 = torch.where(f1, torch.zeros_like(S1), S1)
                tl1 = torch.where(f1, torch.full_like(tl1, float(t)), tl1)
                O1_auto[:, t, :] = O1_c
                O1_p = O1_c
                z1 = self.z1_decay * z1 + (1.0 - self.z1_decay) * O1_c

                if self.use_hierarchy and self.layer2 is not None and self.cfg2 is not None and w_bin2 is not None and r2 is not None and b2 is not None:
                    I2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
                    for k in range(min(d_max2 + 1, t + 1)):
                        I2 += O1_auto[:, t - k, :] @ w_bin2[k]
                    if self.layer2.W_rec is not None:
                        I2 = I2 + (O2_p @ self.layer2.W_rec)
                    a2 = float(self.cfg2.sfa_decay) * a2 + float(self.cfg2.sfa_inc) * O2_p
                    Ih2 = float(self.cfg2.beta_inh) * Ih2 + (1.0 - float(self.cfg2.beta_inh)) * O2_p.mean(dim=1)
                    leak2 = (1.0 + float(self.cfg2.g_shunt) * Ih2).unsqueeze(1)
                    S2 = torch.clamp(
                        S2 + self.layer2.inv_lambda_vec.unsqueeze(0) * (-leak2 * S2 + I2) - float(self.cfg2.w_lat_inh) * Ih2.unsqueeze(1),
                        -1000.0,
                        1000.0,
                    )
                    dt2 = float(t) - tl2
                    th2 = torch.where(dt2 <= float(self.cfg2.c), b2 + a2, r2 + a2)
                    th2 = torch.where(torch.abs(S2) < 0.005, r2 + a2, th2)
                    f2 = (S2 >= th2) & (dt2 >= float(self.cfg2.c))
                    O2_c = torch.where(f2, torch.full_like(S2, float(self.cfg2.p)), torch.zeros_like(S2))
                    S2 = torch.where(f2, torch.zeros_like(S2), S2)
                    tl2 = torch.where(f2, torch.full_like(tl2, float(t)), tl2)
                    O2_p = O2_c
                    z2 = self.z2_decay * z2 + (1.0 - self.z2_decay) * O2_c
                    z_cat = torch.cat([z1, z2], dim=1)
                else:
                    z_cat = z1

                x_next = torch.clamp(z_cat @ w_h1, min=0.0)
                if t + 1 < T:
                    X_pred_auto[:, t + 1, :] = x_next
                    if t + 1 >= t_cue:
                        X_sim[:, t + 1, :] = float(feedback_gain) * x_next

            sens_cos.append(PAULAPredictiveSubstrate._mean_cos(X_pred_auto[:, t_cue:, :], xb_true[:, t_cue:, :]))
            traj_cos.append(PAULAPredictiveSubstrate._mean_cos(O1_auto[:, t_cue:, :].mean(dim=1), O1_ref[:, t_cue:, :].mean(dim=1)))
            active_r.append(float((O1_auto[:, t_cue:, :].sum(dim=(1, 2)) > 0).float().mean().item()))

        return {
            "sensory_completion_cos": float(np.mean(sens_cos)),
            "hidden_traj_cos": float(np.mean(traj_cos)),
            "active_completion_frac": float(np.mean(active_r)),
        }

    @torch.no_grad()
    def compute_surprise_trace(self, X_np: np.ndarray, batch_size: int = 32) -> Dict[str, np.ndarray]:
        """Return label-free per-sample and per-tick local E_dir surprise MSE traces."""
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        h1 = self.horizons[0]
        w_h1 = self.W_pred_h[h1]
        per_tick_list, per_td_list = [], []
        for s0 in range(0, len(x_t), batch_size):
            xb = x_t[s0 : s0 + batch_size].to(self.device)
            Z_cat, _, _, Z1, Z2 = self._forward_hierarchical(xb, record_traces=False, update_homeostasis=False, training=False)
            E_dir = xb[:, h1:, :] - (Z_cat[:, :-h1, :] @ w_h1)
            per_tick_list.append((E_dir * E_dir).mean(dim=2).cpu().numpy())
            if self.use_hierarchy and self.W_td_21 is not None and Z2 is not None:
                E_td = Z1[:, 1:, :] - (Z2[:, :-1, :] @ self.W_td_21)
                per_td_list.append((E_td * E_td).mean(dim=2).cpu().numpy())
        per_tick = np.concatenate(per_tick_list, axis=0)
        res = {"per_tick_mse": per_tick, "per_sample_mse": per_tick.mean(axis=1)}
        if per_td_list:
            ptd = np.concatenate(per_td_list, axis=0)
            res["per_tick_td_mse"] = ptd
            res["per_sample_td_mse"] = ptd.mean(axis=1)
        return res


class CrossModalPAULASubstrate:
    """Readout-free, label-free Audio-Visual Binding PAULA Hub (ALERM Cross-Modal).

    Encodes auditory spikes and visual DVS/saccade spikes in separate PAULA sheets, binds them
    in an associative PAULA hub with plastic delays & recurrent E-I dynamics, and learns purely
    from local cross-modal E_dir prediction errors under stochastic modality dropout.
    """

    def __init__(
        self,
        aud_dim: int = 140,
        vis_dim: int = 392,
        enc_dim: int = 256,
        hub_dim: int = 384,
        *,
        eta_pred: float = 0.02,
        wd_pred: float = 0.002,
        z_decay: float = 0.50,
        p_drop_mod: float = 0.35,
        use_hub: bool = True,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.aud_dim = int(aud_dim)
        self.vis_dim = int(vis_dim)
        self.enc_dim = int(enc_dim)
        self.hub_dim = int(hub_dim)
        self.eta_pred = float(eta_pred)
        self.wd_pred = float(wd_pred)
        self.z_decay = float(z_decay)
        self.p_drop_mod = float(p_drop_mod)
        self.use_hub = bool(use_hub)
        self.device = device if device is not None else torch.device("cpu")
        self.rng = np.random.default_rng(seed + 42)

        self.cfg_enc = PAULASpikingConfig(
            heterogeneous_decay=True,
            decay_min=0.78,
            decay_max=0.94,
            max_delay=14,
            heterogeneous_lambda=True,
            lambda_param=7.0,
            r_base=0.22,
            b_base=0.60,
            c=3,
            homeostatic_r=True,
            f_target=0.10,
            k_homeo=1.8,
            ei_shunting=True,
            g_shunt=1.4,
            beta_inh=0.55,
            w_lat_inh=0.15,
            input_shunt_norm=True,
            input_shunt_eps=0.04,
            eligibility_traces=True,
            delay_elig_mode="centered_diff",
            retrograde_credit="aligned_retro",
            plastic_delays=True,
            local_rms_norm=True,
            recurrent_ei=True,
            eta_post=0.02,
            eta_delay=0.05,
            eta_rec=0.01,
        )
        self.aud_enc = PAULASpikingLayer(
            self.aud_dim, self.enc_dim, self.cfg_enc, init_scale=3.5, init_delay_mode="uniform", seed=seed + 101, device=self.device
        )
        self.vis_enc = PAULASpikingLayer(
            self.vis_dim, self.enc_dim, self.cfg_enc, init_scale=3.5, init_delay_mode="uniform", seed=seed + 202, device=self.device
        )

        self.cfg_hub = PAULASpikingConfig(**vars(self.cfg_enc))
        self.cfg_hub.decay_min = 0.84
        self.cfg_hub.decay_max = 0.97
        self.cfg_hub.max_delay = 16
        self.cfg_hub.f_target = 0.09
        self.cfg_hub.input_shunt_norm = True
        self.cfg_hub.input_shunt_eps = 0.04
        if self.use_hub:
            self.hub: Optional[PAULASpikingLayer] = PAULASpikingLayer(
                2 * self.enc_dim,
                self.hub_dim,
                self.cfg_hub,
                init_scale=4.5,
                init_delay_mode="uniform",
                seed=seed + 303,
                device=self.device,
            )
            pred_in_a = self.hub_dim
            pred_in_v = self.hub_dim
        else:
            self.hub = None
            pred_in_a = self.enc_dim
            pred_in_v = self.enc_dim

        g_rng = torch.Generator(device="cpu").manual_seed(seed + 606)
        self.W_pred_A = torch.zeros((pred_in_a, self.aud_dim), dtype=torch.float32, device=self.device)
        self.v_pred_A = torch.zeros((pred_in_a, self.aud_dim), dtype=torch.float32, device=self.device)
        ra = torch.randn((pred_in_a, self.aud_dim), generator=g_rng, dtype=torch.float32)
        self.R_pred_A = (ra / (ra.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.aud_dim) / max(1, pred_in_a)))).to(self.device)

        self.W_pred_V = torch.zeros((pred_in_v, self.vis_dim), dtype=torch.float32, device=self.device)
        self.v_pred_V = torch.zeros((pred_in_v, self.vis_dim), dtype=torch.float32, device=self.device)
        rv = torch.randn((pred_in_v, self.vis_dim), generator=g_rng, dtype=torch.float32)
        self.R_pred_V = (rv / (rv.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.vis_dim) / max(1, pred_in_v)))).to(self.device)

    @torch.no_grad()
    def _trace(self, O_seq: torch.Tensor) -> torch.Tensor:
        return DeepPAULAPredictiveSubstrate._causal_trace(O_seq, self.z_decay)

    @torch.no_grad()
    def train_step_crossmodal(
        self,
        Xa_batch: torch.Tensor,
        Xv_batch: torch.Tensor,
        *,
        learn_pred: bool = True,
        learn_hidden: bool = True,
        lr_scale: float = 1.0,
    ) -> Dict[str, float]:
        Xa = Xa_batch.to(device=self.device, dtype=torch.float32)
        Xv = Xv_batch.to(device=self.device, dtype=torch.float32)
        B, T, _ = Xa.shape

        # Stochastic modality dropout forces true cross-modal prediction
        mask_a = torch.ones((B, 1, 1), dtype=torch.float32, device=self.device)
        mask_v = torch.ones((B, 1, 1), dtype=torch.float32, device=self.device)
        has_drop = False
        drop_any = torch.zeros((B, 1, 1), dtype=torch.float32, device=self.device)
        if self.use_hub and self.p_drop_mod > 0.0:
            r_m = torch.from_numpy(self.rng.random(B)).to(self.device)
            drop_a = r_m < (0.5 * self.p_drop_mod)
            drop_v = (r_m >= 0.5 * self.p_drop_mod) & (r_m < self.p_drop_mod)
            mask_a[drop_a] = 0.0
            mask_v[drop_v] = 0.0
            drop_any = (drop_a | drop_v).to(torch.float32).view(B, 1, 1)
            has_drop = bool((drop_a | drop_v).any().item())

        Z_both: Optional[torch.Tensor] = None
        if self.use_hub and self.hub is not None and learn_hidden and has_drop:
            oa_f = self.aud_enc.forward_sequence(Xa, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            ov_f = self.vis_enc.forward_sequence(Xv, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            oh_f = self.hub.forward_sequence(torch.cat([oa_f, ov_f], dim=2), record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            Z_both = self._trace(oh_f)

        out_a = self.aud_enc.forward_sequence(Xa * mask_a, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)
        out_v = self.vis_enc.forward_sequence(Xv * mask_v, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)

        if self.use_hub and self.hub is not None:
            enc_cat = torch.cat([out_a["O_seq"], out_v["O_seq"]], dim=2)
            out_h = self.hub.forward_sequence(enc_cat, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)
            Zh = self._trace(out_h["O_seq"])
            zp = Zh[:, :-1, :]
            E_a = Xa[:, 1:, :] - (zp @ self.W_pred_A)
            E_v = Xv[:, 1:, :] - (zp @ self.W_pred_V)
            mse_a = float((E_a * E_a).mean().item())
            mse_v = float((E_v * E_v).mean().item())

            if learn_hidden and T > 1:
                mod_h = torch.zeros((T, B, self.hub_dim), dtype=torch.float32, device=self.device)
                retro_h = (E_a @ self.R_pred_A.T) + (E_v @ self.R_pred_V.T)
                if Z_both is not None:
                    e_bind = (Z_both[:, :-1, :] - zp) * drop_any
                    retro_h = retro_h + 0.15 * e_bind
                mod_h[:-1] = retro_h.permute(1, 0, 2)

                retro_enc = retro_h @ self.hub.u_i_retro.T  # [B, T-1, 2*enc_dim]
                mod_a = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mod_v = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mod_a[:-1] = retro_enc[:, :, : self.enc_dim].permute(1, 0, 2)
                mod_v[:-1] = retro_enc[:, :, self.enc_dim :].permute(1, 0, 2)

                self.hub.update_from_mod_seq(out_h, mod_h, lr_w=float(self.cfg_hub.eta_post) * float(lr_scale), wd=float(self.cfg_hub.rh_decay), lr_d=float(self.cfg_hub.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_hub.eta_rec) * float(lr_scale))
                self.aud_enc.update_from_mod_seq(out_a, mod_a, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
                self.vis_enc.update_from_mod_seq(out_v, mod_v, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))

            if learn_pred and T > 1:
                zf = zp.reshape(-1, self.hub_dim)
                denom = float(max(1, (T - 1) * B))
                ga = (zf.T @ E_a.reshape(-1, self.aud_dim)) / denom
                gv = (zf.T @ E_v.reshape(-1, self.vis_dim)) / denom
                self.v_pred_A = 0.90 * self.v_pred_A + 0.10 * (ga * ga)
                self.v_pred_V = 0.90 * self.v_pred_V + 0.10 * (gv * gv)
                self.W_pred_A = torch.clamp(self.W_pred_A + float(self.eta_pred) * float(lr_scale) * (ga / (torch.sqrt(self.v_pred_A) + 1e-3) - self.wd_pred * self.W_pred_A), -10.0, 10.0)
                self.W_pred_V = torch.clamp(self.W_pred_V + float(self.eta_pred) * float(lr_scale) * (gv / (torch.sqrt(self.v_pred_V) + 1e-3) - self.wd_pred * self.W_pred_V), -10.0, 10.0)
            sp = (out_a["mean_spikes"] + out_v["mean_spikes"] + out_h["mean_spikes"]) / 3.0
        else:
            Za = self._trace(out_a["O_seq"])[:, :-1, :]
            Zv = self._trace(out_v["O_seq"])[:, :-1, :]
            E_a = Xa[:, 1:, :] - (Za @ self.W_pred_A)
            E_v = Xv[:, 1:, :] - (Zv @ self.W_pred_V)
            mse_a = float((E_a * E_a).mean().item())
            mse_v = float((E_v * E_v).mean().item())
            if learn_hidden and T > 1:
                ma = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mv = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                ma[:-1] = (E_a @ self.R_pred_A.T).permute(1, 0, 2)
                mv[:-1] = (E_v @ self.R_pred_V.T).permute(1, 0, 2)
                self.aud_enc.update_from_mod_seq(out_a, ma, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
                self.vis_enc.update_from_mod_seq(out_v, mv, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
            if learn_pred and T > 1:
                denom = float(max(1, (T - 1) * B))
                ga = (Za.reshape(-1, self.enc_dim).T @ E_a.reshape(-1, self.aud_dim)) / denom
                gv = (Zv.reshape(-1, self.enc_dim).T @ E_v.reshape(-1, self.vis_dim)) / denom
                self.v_pred_A = 0.90 * self.v_pred_A + 0.10 * (ga * ga)
                self.v_pred_V = 0.90 * self.v_pred_V + 0.10 * (gv * gv)
                self.W_pred_A = torch.clamp(self.W_pred_A + float(self.eta_pred) * float(lr_scale) * (ga / (torch.sqrt(self.v_pred_A) + 1e-3) - self.wd_pred * self.W_pred_A), -10.0, 10.0)
                self.W_pred_V = torch.clamp(self.W_pred_V + float(self.eta_pred) * float(lr_scale) * (gv / (torch.sqrt(self.v_pred_V) + 1e-3) - self.wd_pred * self.W_pred_V), -10.0, 10.0)
            sp = 0.5 * (out_a["mean_spikes"] + out_v["mean_spikes"])

        return {"mse_a": mse_a, "mse_v": mse_v, "spikes": sp}

    @torch.no_grad()
    def _hub_from_single_or_both(self, Xa_b: Optional[torch.Tensor], Xv_b: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = Xa_b.shape[0] if Xa_b is not None else Xv_b.shape[0]
        T = Xa_b.shape[1] if Xa_b is not None else Xv_b.shape[1]
        oa = self.aud_enc.forward_sequence(Xa_b, record_traces=False, training=False)["O_seq"] if Xa_b is not None else torch.zeros((B, T, self.enc_dim), dtype=torch.float32, device=self.device)
        ov = self.vis_enc.forward_sequence(Xv_b, record_traces=False, training=False)["O_seq"] if Xv_b is not None else torch.zeros((B, T, self.enc_dim), dtype=torch.float32, device=self.device)
        if self.use_hub and self.hub is not None:
            oh = self.hub.forward_sequence(torch.cat([oa, ov], dim=2), record_traces=False, training=False)["O_seq"]
            return self._trace(oh), oa, ov
        return (self._trace(oa) if Xa_b is not None else self._trace(ov)), oa, ov

    @torch.no_grad()
    def hallucinate_crossmodal(self, Xa_np: np.ndarray, Xv_np: np.ndarray, batch_size: int = 32, seed: int = 99) -> Dict[str, float]:
        """Test Audio-only -> Visual and Visual-only -> Audio reconstruction vs zero baseline & shuffled wrong pairs."""
        xa = torch.from_numpy(np.asarray(Xa_np, dtype=np.float32))
        xv = torch.from_numpy(np.asarray(Xv_np, dtype=np.float32))
        rng = np.random.default_rng(seed)
        shuf_idx = rng.permutation(len(xa))
        xv_shuf = xv[shuf_idx]
        xa_shuf = xa[shuf_idx]

        a2v_mse, a2v_zero, a2v_cos, a2v_shuf_cos = [], [], [], []
        v2a_mse, v2a_zero, v2a_cos, v2a_shuf_cos = [], [], [], []

        for s0 in range(0, len(xa), batch_size):
            xab = xa[s0 : s0 + batch_size].to(self.device)
            xvb = xv[s0 : s0 + batch_size].to(self.device)
            xvs = xv_shuf[s0 : s0 + batch_size].to(self.device)
            xas = xa_shuf[s0 : s0 + batch_size].to(self.device)

            zh_a, oa_only, _ = self._hub_from_single_or_both(xab, None)
            if self.use_hub:
                v_hat = zh_a[:, :-1, :] @ self.W_pred_V
            else:
                v_hat = torch.zeros_like(xvb[:, 1:, :])
            v_tgt = xvb[:, 1:, :]
            a2v_mse.append(float(((v_tgt - v_hat) ** 2).mean().item()))
            a2v_zero.append(float((v_tgt ** 2).mean().item()))
            a2v_cos.append(PAULAPredictiveSubstrate._mean_cos(v_hat, v_tgt))
            a2v_shuf_cos.append(PAULAPredictiveSubstrate._mean_cos(v_hat, xvs[:, 1:, :]))

            zh_v, _, ov_only = self._hub_from_single_or_both(None, xvb)
            if self.use_hub:
                a_hat = zh_v[:, :-1, :] @ self.W_pred_A
            else:
                a_hat = torch.zeros_like(xab[:, 1:, :])
            a_tgt = xab[:, 1:, :]
            v2a_mse.append(float(((a_tgt - a_hat) ** 2).mean().item()))
            v2a_zero.append(float((a_tgt ** 2).mean().item()))
            v2a_cos.append(PAULAPredictiveSubstrate._mean_cos(a_hat, a_tgt))
            v2a_shuf_cos.append(PAULAPredictiveSubstrate._mean_cos(a_hat, xas[:, 1:, :]))

        m_a2v, z_a2v = float(np.mean(a2v_mse)), float(np.mean(a2v_zero))
        m_v2a, z_v2a = float(np.mean(v2a_mse)), float(np.mean(v2a_zero))
        return {
            "a2v_mse": m_a2v,
            "a2v_zero_mse": z_a2v,
            "a2v_mse_drop_pct": float((z_a2v - m_a2v) / max(1e-8, z_a2v) * 100.0),
            "a2v_cos": float(np.mean(a2v_cos)),
            "a2v_shuffled_cos": float(np.mean(a2v_shuf_cos)),
            "v2a_mse": m_v2a,
            "v2a_zero_mse": z_v2a,
            "v2a_mse_drop_pct": float((z_v2a - m_v2a) / max(1e-8, z_v2a) * 100.0),
            "v2a_cos": float(np.mean(v2a_cos)),
            "v2a_shuffled_cos": float(np.mean(v2a_shuf_cos)),
        }

    @torch.no_grad()
    def compute_congruence_surprise(self, Xa_np: np.ndarray, Xv_np: np.ndarray, batch_size: int = 32) -> Dict[str, np.ndarray]:
        """Compute label-free Audio-Visual incongruence score (higher = mismatched pair)."""
        xa = torch.from_numpy(np.asarray(Xa_np, dtype=np.float32))
        xv = torch.from_numpy(np.asarray(Xv_np, dtype=np.float32))
        cross_err_all, dis_all = [], []
        for s0 in range(0, len(xa), batch_size):
            xab = xa[s0 : s0 + batch_size].to(self.device)
            xvb = xv[s0 : s0 + batch_size].to(self.device)
            if self.use_hub:
                zh_a, _, _ = self._hub_from_single_or_both(xab, None)
                zh_v, _, _ = self._hub_from_single_or_both(None, xvb)
                ev = xvb[:, 1:, :] - (zh_a[:, :-1, :] @ self.W_pred_V)
                ea = xab[:, 1:, :] - (zh_v[:, :-1, :] @ self.W_pred_A)
                cross_err = ((ev * ev).mean(dim=(1, 2)) + (ea * ea).mean(dim=(1, 2))).cpu().numpy()
                ma = zh_a.mean(dim=1)
                mv = zh_v.mean(dim=1)
                ma = ma - ma.mean(dim=1, keepdim=True)
                mv = mv - mv.mean(dim=1, keepdim=True)
                cos = (ma * mv).sum(dim=1) / (ma.norm(dim=1) * mv.norm(dim=1) + 1e-8)
                dis = (1.0 - cos).cpu().numpy()
            else:
                # Unimodal baseline cannot cross-compare modalities
                cross_err = np.zeros(len(xab), dtype=np.float32)
                dis = np.zeros(len(xab), dtype=np.float32)
            cross_err_all.append(cross_err)
            dis_all.append(dis)
        ce = np.concatenate(cross_err_all, axis=0)
        ds = np.concatenate(dis_all, axis=0)
        return {
            "cross_pred_mse": ce,
            "hub_disagreement": ds,
            "combined_surprise": ce + 0.25 * ds,
        }

    @torch.no_grad()
    def extract_hub_embeddings(self, Xa_np: np.ndarray, Xv_np: np.ndarray, batch_size: int = 32, n_windows: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """Extract unimodal-fed hub embeddings for zero-label cross-modal retrieval."""
        xa = torch.from_numpy(np.asarray(Xa_np, dtype=np.float32))
        xv = torch.from_numpy(np.asarray(Xv_np, dtype=np.float32))
        ea_list, ev_list = [], []
        for s0 in range(0, len(xa), batch_size):
            xab = xa[s0 : s0 + batch_size].to(self.device)
            xvb = xv[s0 : s0 + batch_size].to(self.device)
            zh_a, _, _ = self._hub_from_single_or_both(xab, None)
            zh_v, _, _ = self._hub_from_single_or_both(None, xvb)
            ca = torch.chunk(zh_a, n_windows, dim=1)
            cv = torch.chunk(zh_v, n_windows, dim=1)
            va = torch.cat([c.mean(dim=1) for c in ca], dim=1)
            vv = torch.cat([c.mean(dim=1) for c in cv], dim=1)
            va = va - va.mean(dim=1, keepdim=True)
            vv = vv - vv.mean(dim=1, keepdim=True)
            ea_list.append(va.cpu().numpy().astype(np.float32))
            ev_list.append(vv.cpu().numpy().astype(np.float32))
        return np.concatenate(ea_list, axis=0), np.concatenate(ev_list, axis=0)


