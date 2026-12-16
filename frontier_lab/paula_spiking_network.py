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
import torch.nn.functional as F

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
    lr_error: float = 0.05
    weight_decay_tau: float = 0.0
    weight_baseline: float = 1.0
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

    # --- Round 8 Active Dendritic Compartments & Continual Decorrelation (opt-in, default off) ---
    n_branches: int = 1
    dendritic_nonlin: str = "none"  # "none" | "nmda_plateau" | "gated_relu"
    dendritic_decay: float = 0.0
    nmda_leak: float = 0.20
    nmda_beta: float = 2.5
    nmda_theta: float = 0.35
    nmda_sat: float = 2.0
    branch_kwta_k: int = 0
    dendritic_surprise_gating: bool = False
    alpha_branch_consol: float = 1.5
    beta_branch_consol: float = 8.0
    branch_alloc_temp: float = 3.0

    online_ei_decorr: bool = False
    eta_decorr: float = 0.02
    alpha_decorr: float = 0.45
    cil_drift_free: bool = False
    beta_col_shield: float = 25.0

    # --- Round 9 Multi-Timescale BAC Dendrites, Local-SSL (LPL), & Live-Hidden Recruitment (opt-in) ---
    dendritic_decay_vec: Optional[Tuple[float, ...]] = None
    nmda_bipolar_kappa: float = 0.65
    bac_gain: float = 0.0
    lpl_aux_weight: float = 0.0
    lpl_decorr_weight: float = 0.15
    neuron_consolidation: bool = False
    alpha_neuron_consol: float = 0.25
    beta_neuron_consol: float = 20.0
    novelty_recruit_bonus: float = 0.0

    # --- Round 10 Macro-Symbolic, Homeostatic-LPL/CSDP, Disjoint-CIL, & Centered-BAC (opt-in) ---
    lpl_mode: str = "legacy"  # "legacy" | "homeostatic_decorr"
    lpl_unsup_only: bool = False
    input_time_jitter: int = 0
    input_chan_drop: float = 0.0
    neuron_alloc_temp: float = 0.0
    cil_ro_hid_shield: bool = False

    # --- Round 11 Scale-Invariant Retrograde, Resonant Sub-Threshold PAULA & Sleep Replay (opt-in) ---
    retro_rms_norm: bool = False
    retro_target_rms: float = 0.08
    ro_scale_norm: bool = False
    sfa_resonant: bool = False
    sfa_res_a: float = 0.35
    sfa_decay_min: float = 0.85
    sfa_decay_max: float = 0.96
    wake_pred_observer: bool = False

    # --- Round 12 RMS-Matched Kolen-Pollack & HLOP Orthogonal Subspace Projection (opt-in) ---
    kp_rms_matched: bool = False
    hlop_subspace_dim: int = 0
    hlop_eta: float = 0.02
    hlop_proj_strength: float = 0.85

    # --- Round 13 Cosine-Homeostatic Readout & Boundary-Free Autonomous HLOP/Sleep (opt-in) ---
    ro_cosine_homeo: bool = False
    ro_cosine_gain: float = 12.0
    ro_label_smooth: float = 0.0
    hlop_online_streaming: bool = False
    hlop_work_dim: int = 5
    auto_sleep_enabled: bool = False
    auto_sleep_mode: str = "generative_src"
    auto_sleep_steps: int = 25
    auto_sleep_lr_ro: float = 0.006
    auto_sleep_lr_hid: float = 0.0012
    auto_sleep_noise_std: float = 0.18
    surprise_trigger_delta: float = 0.12
    surprise_min_steps: int = 30
    surprise_warmup_steps: int = 25

    # --- Round 14 Local Synaptic Scaling Rate Homeostasis (opt-in) ---
    synaptic_scaling_homeo: bool = False
    syn_scale_eta: float = 0.03


class OnlineEIDecorrelator:
    """Strictly online causal anti-Hebbian E-I lateral decorrelator (0% labels, 0% backprop, 0% SVD).

    Tracks running feature mean causally and adapts lateral inhibitory weights W_inh
    via local Földiák anti-Hebbian correlation suppression on centered features.
    """

    def __init__(
        self,
        dim: int,
        *,
        eta: float = 0.15,
        alpha: float = 1.0,
        decay: float = 0.01,
        device: Optional[torch.device] = None,
    ):
        self.dim = int(dim)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.decay = float(decay)
        self.device = device if device is not None else torch.device("cpu")
        self.mu = torch.zeros(self.dim, dtype=torch.float32, device=self.device)
        self.W_inh = torch.zeros((self.dim, self.dim), dtype=torch.float32, device=self.device)
        eye = torch.eye(self.dim, dtype=torch.float32, device=self.device)
        self.off_diag_mask = 1.0 - eye
        self.initialized = False

    @torch.no_grad()
    def transform(self, z: torch.Tensor, *, update: bool = False) -> torch.Tensor:
        if update:
            b_mean = z.mean(dim=0)
            if not self.initialized:
                self.mu.copy_(b_mean)
                self.initialized = True
            else:
                self.mu.mul_(0.96).add_(0.04 * b_mean)
        fc = z - self.mu.unsqueeze(0)
        y = fc - self.alpha * (fc @ self.W_inh)
        if update and z.shape[0] > 1:
            cov_off = ((y.T @ y) / float(z.shape[0])) * self.off_diag_mask
            self.W_inh = (
                torch.clamp(self.W_inh + self.eta * cov_off - self.decay * self.W_inh, -0.5, 0.5)
                * self.off_diag_mask
            )
        return y

    @torch.no_grad()
    def fit_online_epochs(self, feats_raw: torch.Tensor, *, steps: int = 100, batch_size: int = 256) -> None:
        """Settle causal Földiák anti-Hebbian E-I weights over raw Stage-1 features (0% SVD, 0% labels)."""
        n = int(feats_raw.shape[0])
        if n <= 1:
            return
        self.mu.zero_()
        self.initialized = False
        self.W_inh.zero_()
        bs = max(2, min(int(batch_size), n))
        for st in range(max(1, int(steps))):
            if bs >= n:
                fb = feats_raw
            else:
                s0 = (st * bs) % n
                e0 = s0 + bs
                fb = feats_raw[s0:e0] if e0 <= n else torch.cat([feats_raw[s0:], feats_raw[: e0 - n]], dim=0)
            self.transform(fb, update=True)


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

        self.n_branches = max(1, int(self.cfg.n_branches))
        self.n_comp = self.out_dim * self.n_branches

        scale = float(init_scale) / max(1.0, float(np.sqrt(float(self.in_dim))))
        if allow_negative_weights:
            w_init = torch.randn((self.in_dim, self.n_comp), generator=g_rng, dtype=torch.float32) * scale
        else:
            w_init = torch.rand((self.in_dim, self.n_comp), generator=g_rng, dtype=torch.float32) * scale
        self.u_i_info = w_init.to(self.device)
        self.u_i_plast = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
        self.u_i_adapt = torch.full((self.in_dim, self.out_dim, 2), 0.5, dtype=torch.float32, device=self.device)
        self.u_branch_plast = torch.zeros((self.out_dim, self.n_branches), dtype=torch.float32, device=self.device)
        self.u_neuron_plast = torch.zeros((self.out_dim,), dtype=torch.float32, device=self.device)
        self.lpl_mu = torch.zeros((self.out_dim,), dtype=torch.float32, device=self.device)
        self.lpl_var = torch.ones((self.out_dim,), dtype=torch.float32, device=self.device)
        self._lpl_init = False

        # Strictly local O(1) per-synapse RMS metaplastic accumulators
        self.v_w = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
        self.v_d = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)

        # Axonal/dendritic graph distance d(v, H) in [0, max_delay]
        if init_delay_mode == "zero":
            d_init = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32)
        elif init_delay_mode == "half":
            d_init = torch.full((self.in_dim, self.n_comp), 0.5 * float(self.cfg.max_delay), dtype=torch.float32)
        else:
            d_init = torch.rand((self.in_dim, self.n_comp), generator=g_rng, dtype=torch.float32) * float(self.cfg.max_delay)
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
        self.delta_comp = self.delta_vec.repeat_interleave(self.n_branches) if self.n_branches > 1 else self.delta_vec

        if self.cfg.sfa_resonant:
            a_hi = max(0.06, float(self.cfg.sfa_res_a))
            self.sfa_res_a_vec: Optional[torch.Tensor] = (
                torch.empty((self.out_dim,), dtype=torch.float32)
                .uniform_(0.05, a_hi, generator=g_rng)
                .to(self.device)
            )
            d_min = max(0.50, min(0.99, float(self.cfg.sfa_decay_min)))
            d_max = max(d_min + 1e-4, min(0.99, float(self.cfg.sfa_decay_max)))
            if self.out_dim > 1:
                self.sfa_decay_vec: Optional[torch.Tensor] = torch.linspace(
                    d_min, d_max, self.out_dim, dtype=torch.float32
                ).to(self.device)
            else:
                self.sfa_decay_vec = torch.tensor([0.5 * (d_min + d_max)], dtype=torch.float32, device=self.device)
        else:
            self.sfa_res_a_vec = None
            self.sfa_decay_vec = None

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
        self.last_step_w: Optional[torch.Tensor] = None
        if int(self.cfg.hlop_subspace_dim) > 0:
            m_sub = min(int(self.cfg.hlop_subspace_dim), self.in_dim)
            h_init = torch.randn((m_sub, self.in_dim), generator=g_rng, dtype=torch.float32)
            for r_i in range(m_sub):
                hr = h_init[r_i].clone()
                if r_i > 0:
                    hr = hr - (hr @ h_init[:r_i].T) @ h_init[:r_i]
                h_init[r_i] = F.normalize(hr, dim=0, eps=1e-6)
            self.H_sub: Optional[torch.Tensor] = h_init.to(self.device)
            self.H_tag: Optional[torch.Tensor] = torch.zeros((m_sub,), dtype=torch.float32, device=self.device)
            self.H_elig: Optional[torch.Tensor] = torch.zeros((m_sub,), dtype=torch.float32, device=self.device)
        else:
            self.H_sub = None
            self.H_tag = None
            self.H_elig = None
        self._hlop_active: bool = False
        self._hlop_used: int = 0
        if self.cfg.hlop_online_streaming and self.H_sub is not None:
            k_w = min(max(1, int(self.cfg.hlop_work_dim)), self.in_dim)
            hw = torch.randn((k_w, self.in_dim), generator=g_rng, dtype=torch.float32)
            self.H_work: Optional[torch.Tensor] = F.normalize(hw, dim=1, eps=1e-6).to(self.device)
        else:
            self.H_work = None
        self._hlop_work_steps: int = 0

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
        """Build [D_max+1, in_dim, n_comp] attenuated synaptic tensor for O(T) arrival lookup."""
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
        d_pows = torch.pow(self.delta_comp.unsqueeze(0), k_arange)  # [D_max+1, n_comp]

        w_bin = torch.zeros((d_max + 1, self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
        w_bin.scatter_add_(0, k0.unsqueeze(0), ((1.0 - frac) * w_eff).unsqueeze(0))
        w_bin.scatter_add_(0, k1.unsqueeze(0), (frac * w_eff).unsqueeze(0))
        self._w_bin = w_bin * d_pows[:, None, :]
        self._dirty_bins = False

    def _branch_decays(self) -> Optional[torch.Tensor]:
        """Return per-branch causal decay rates [n_branches] if active, else None."""
        cfg = self.cfg
        if cfg.dendritic_decay_vec is not None and len(cfg.dendritic_decay_vec) == self.n_branches:
            vals = torch.tensor(
                [max(0.0, min(0.95, float(v))) for v in cfg.dendritic_decay_vec],
                dtype=torch.float32,
                device=self.device,
            )
            return vals if bool((vals > 0.0).any()) else None
        gd = max(0.0, min(0.95, float(cfg.dendritic_decay)))
        if gd > 0.0:
            return torch.full((self.n_branches,), gd, dtype=torch.float32, device=self.device)
        return None

    @torch.no_grad()
    def _activate_dendritic_tensor(
        self,
        V_br: torch.Tensor,
        *,
        nonlin_override: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute branch outputs, local derivative gain, and soma current from V_br [..., out_dim, K]."""
        cfg = self.cfg
        mode = str(cfg.dendritic_nonlin if nonlin_override is None else nonlin_override)
        a0 = float(cfg.nmda_leak)
        beta = max(0.1, float(cfg.nmda_beta))
        theta = float(cfg.nmda_theta)
        sat = max(0.2, float(cfg.nmda_sat))

        if mode == "nmda_plateau":
            u = beta * (V_br - theta)
            sp = F.softplus(u) / beta
            th = torch.tanh(sp / sat)
            A_br = a0 * V_br + (1.0 - a0) * sat * th
            G_br = a0 + (1.0 - a0) * (1.0 - th * th) * torch.sigmoid(u)
        elif mode == "gated_relu":
            A_br = a0 * V_br + (1.0 - a0) * torch.relu(V_br - theta)
            G_br = torch.where(V_br > theta, torch.ones_like(V_br), torch.full_like(V_br, a0))
        elif mode in ("bipolar_nmda", "bac_coincidence"):
            kappa = max(0.0, float(cfg.nmda_bipolar_kappa))
            v_abs = V_br.abs()
            s = torch.sigmoid(beta * (v_abs - theta))
            A_br = V_br * (1.0 + kappa * s)
            G_br = 1.0 + kappa * s + kappa * v_abs * beta * s * (1.0 - s)
        else:
            A_br = V_br
            G_br = torch.ones_like(V_br)

        bk = int(cfg.branch_kwta_k)
        if 0 < bk < self.n_branches:
            top_idx = torch.topk(A_br, k=bk, dim=-1, largest=True).indices
            mask_br = torch.zeros_like(A_br)
            mask_br.scatter_(-1, top_idx, 1.0)
            A_br = A_br * mask_br
            G_br = G_br * mask_br

        if mode == "centered_bac" and self.n_branches >= 2 and (self.n_branches % 2 == 0) and float(cfg.bac_gain) != 0.0:
            bg = float(cfg.bac_gain)
            A_br = V_br
            G_br = torch.ones_like(V_br)
            a0 = V_br[..., 0::2]
            a1 = V_br[..., 1::2]
            gate = torch.tanh(a1)
            bac = bg * a0 * gate
            g_mult = bg * float(np.sqrt(2.0))
            G_br[..., 0::2] = torch.clamp(1.0 + g_mult * gate, min=0.1, max=3.0)
            G_br[..., 1::2] = torch.clamp(1.0 + g_mult * a0 * (1.0 - gate * gate), min=0.1, max=3.0)
            I_soma = V_br.sum(dim=-1) / float(np.sqrt(float(self.n_branches))) + bac.sum(dim=-1) / float(
                np.sqrt(float(self.n_branches // 2))
            )
            return I_soma, G_br, A_br

        if mode == "bac_coincidence" and self.n_branches >= 2 and (self.n_branches % 2 == 0) and float(cfg.bac_gain) != 0.0:
            bg = float(cfg.bac_gain)
            a0_p = A_br[..., 0::2]
            a1_p = A_br[..., 1::2]
            t0 = torch.tanh(a0_p)
            sp1 = F.softplus(a1_p)
            sig1 = torch.sigmoid(a1_p)
            bac = bg * t0 * sp1
            # Multiply pair-level gain so G_br / sqrt(n_branches) reproduces exact dI_soma/dV_br
            g_mult = bg * float(np.sqrt(2.0))
            G_br = G_br.clone()
            G_br[..., 0::2] = G_br[..., 0::2] * torch.clamp(1.0 + g_mult * (1.0 - t0 * t0) * sp1, min=0.1, max=4.0)
            G_br[..., 1::2] = G_br[..., 1::2] * torch.clamp(1.0 + g_mult * t0 * sig1, min=0.1, max=4.0)
            I_soma = A_br.sum(dim=-1) / float(np.sqrt(float(self.n_branches))) + bac.sum(dim=-1) / float(
                np.sqrt(float(self.n_branches // 2))
            )
            return I_soma, G_br, A_br

        I_soma = A_br.sum(dim=-1) / float(np.sqrt(float(self.n_branches)))
        return I_soma, G_br, A_br

    @torch.no_grad()
    def _apply_dendritic_branches(
        self,
        I_comp: torch.Tensor,
        *,
        record_traces: bool = False,
        nonlin_override: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Apply active dendritic branch dynamics, nonlinearity, and branch k-WTA to [B, T, n_comp]."""
        if self.n_branches <= 1:
            return I_comp, None, None
        B, T, _ = I_comp.shape
        D_br = I_comp.view(B, T, self.out_dim, self.n_branches)

        gd_t = self._branch_decays()
        if gd_t is not None:
            gd_v = gd_t.view(1, 1, self.n_branches)
            one_m = 1.0 - gd_v
            V_br = torch.empty_like(D_br)
            vb = torch.zeros((B, self.out_dim, self.n_branches), dtype=torch.float32, device=I_comp.device)
            for t in range(T):
                vb = gd_v * vb + one_m * D_br[:, t, :, :]
                V_br[:, t, :, :] = vb
        else:
            V_br = D_br

        I_soma, G_br, A_br = self._activate_dendritic_tensor(V_br, nonlin_override=nonlin_override)
        if record_traces:
            return I_soma, G_br.permute(1, 0, 2, 3).contiguous(), A_br.permute(1, 0, 2, 3).contiguous()
        return I_soma, None, None

    @torch.no_grad()
    def _compute_feedforward_current(
        self,
        X: torch.Tensor,
        *,
        use_rust: bool,
        record_traces: bool = False,
        nonlin_override: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute delayed compartment arrivals and reduce active dendritic branches -> [B, T, out_dim]."""
        if self._dirty_bins or self._w_bin is None:
            self._rebuild_delay_bins()
        w_bin = self._w_bin
        B, T, _ = X.shape
        d_max = int(self.cfg.max_delay)

        if use_rust and X.device.type == "cpu" and rust_available():
            if d_max == 0:
                I_comp = X @ w_bin[0]
            else:
                I_comp = rust_sparse_drive(X, w_bin)
        else:
            I_comp = torch.zeros((B, T, self.n_comp), dtype=torch.float32, device=self.device)
            for k in range(d_max + 1):
                if k >= T:
                    break
                I_comp[:, k:, :] += X[:, : T - k, :] @ w_bin[k]

        return self._apply_dendritic_branches(I_comp, record_traces=record_traces, nonlin_override=nonlin_override)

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
            if mod_t.shape == (self.in_dim, 2):
                total_adapt = torch.einsum("ik,ijk->jk", mod_t, self.u_i_adapt)
            elif mod_t.shape == (self.out_dim, 2):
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
        w_eff = self.u_i_info + self.u_i_plast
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

        # --- Passive Per-Tick Weight Decay (forgetting) ---
        if self.learn_weights and float(cfg.weight_decay_tau) > 0.0:
            rate_wd = 1.0 / float(cfg.weight_decay_tau)
            self.u_i_info = torch.clamp(
                self.u_i_info - rate_wd * (self.u_i_info - float(cfg.weight_baseline)),
                float(cfg.w_min),
                float(cfg.w_max),
            )
            self._dirty_bins = True

        # --- 5.E: Dendritic Plasticity ---
        has_lr = (float(cfg.eta_post) > 0.0) or (cfg.plasticity_mode == "error_correcting" and float(cfg.lr_error) > 0.0)
        if self.learn_weights and has_lr and active_mask.any():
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
                du = float(cfg.lr_error) * nm[None, :] * direction[None, :] * (info_in[:, None] - self.u_i_info)
            else:
                e_info = info_in[:, None] - self.u_i_info
                e_plast = -self.u_i_plast
                mod_sq: Union[float, torch.Tensor] = 0.0
                if mod_in is not None:
                    mod_t2 = mod_in.to(device=self.device, dtype=torch.float32)
                    if mod_t2.ndim == 2 and mod_t2.shape[0] == self.in_dim:
                        mod_sq = (mod_t2 * mod_t2).sum(dim=1, keepdim=True)
                E_mag = torch.sqrt(e_info * e_info + e_plast * e_plast + mod_sq)
                raw_du = float(cfg.eta_post) * direction[None, :] * E_mag * self.u_i_info
                ltp_bound = torch.clamp(1.0 - self.u_i_info / 10.0, min=0.0)
                du = torch.where(raw_du > 0.0, raw_du * ltp_bound, raw_du) - float(cfg.eta_post) * 0.02 * self.u_i_info

            du = torch.where(active_mask[:, None], du, torch.zeros_like(du))
            self.u_i_info = torch.clamp(self.u_i_info + du, float(cfg.w_min), float(cfg.w_max))
            self._dirty_bins = True

        return self.S.clone(), self.O.clone()

    @torch.no_grad()
    def init_tick_state(self, batch_size: int) -> Dict[str, Any]:
        """Allocate batched Model-H PAULA state for tick-by-tick microcircuit simulation."""
        B = int(batch_size)
        d_slots = int(self.cfg.max_delay) + 1
        return {
            "S": torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device),
            "O": torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device),
            "t_last_fire": torch.full((B, self.out_dim), -1e9, dtype=torch.float32, device=self.device),
            "a_sfa": torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device),
            "z_rec": torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device),
            "I_inh": torch.zeros((B,), dtype=torch.float32, device=self.device),
            "prop_ring": (
                torch.zeros((d_slots, B, self.n_comp), dtype=torch.float32, device=self.device)
                if int(self.cfg.max_delay) > 0
                else None
            ),
        }

    @torch.no_grad()
    def step_tick(
        self,
        state: Dict[str, Any],
        x_in: Optional[torch.Tensor],
        current_tick: int,
        *,
        I_ext: Optional[torch.Tensor] = None,
        I_inh_ext: Optional[torch.Tensor] = None,
        apical_gain: Optional[torch.Tensor] = None,
        rec_trace_decay: float = 0.0,
        center_rec_f_avg: bool = False,
        k_est: Optional[float] = None,
        g_rec: float = 1.0,
        W_rec_override: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        clamp_min_s: float = 0.0,
        clamp_max_s: float = 1000.0,
        thresh_offset: Optional[torch.Tensor] = None,
        sfa_scale: Optional[Union[float, torch.Tensor]] = None,
        update_homeo_f_avg: bool = False,
        disable_rec: bool = False,
    ) -> torch.Tensor:
        """Advance batched PAULA Model-H layer by one discrete tick using native PAULA dynamics."""
        cfg = self.cfg
        B = int(state["S"].shape[0])
        if self._dirty_bins or self._w_bin is None:
            self._rebuild_delay_bins()
        assert self._w_bin is not None

        I_t = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device)
        if x_in is not None:
            xin = x_in.to(device=self.device, dtype=torch.float32)
            d_max = int(cfg.max_delay)
            if d_max == 0 or state["prop_ring"] is None:
                I_comp = xin @ self._w_bin[0]
            else:
                d_slots = d_max + 1
                ring = state["prop_ring"]
                for k_d in range(d_slots):
                    slot = (int(current_tick) + k_d) % d_slots
                    ring[slot] = ring[slot] + (xin @ self._w_bin[k_d])
                cur_slot = int(current_tick) % d_slots
                I_comp = ring[cur_slot].clone()
                ring[cur_slot].zero_()
            if self.n_branches > 1:
                I_ff, _, _ = self._activate_dendritic_tensor(I_comp.view(B, self.out_dim, self.n_branches))
            else:
                I_ff = I_comp
            I_t = I_t + I_ff

        w_rec = None if disable_rec else (W_rec_override if W_rec_override is not None else self.W_rec)
        if w_rec is not None:
            if float(rec_trace_decay) > 0.0:
                state["z_rec"] = float(rec_trace_decay) * state["z_rec"] + state["O"]
                z_src = state["z_rec"]
            else:
                z_src = state["O"]
            if center_rec_f_avg:
                denom_k = max(1.0, float(k_est) if k_est is not None else float(torch.clamp(self.F_avg.sum(), min=1.0).item()))
                z_src = z_src - self.F_avg.unsqueeze(0) * (z_src.sum(dim=1, keepdim=True) / denom_k)
            I_rec = (z_src @ w_rec) * float(g_rec)
            if apical_gain is not None:
                I_rec = torch.relu(I_rec) * (1.0 + apical_gain) - torch.relu(-I_rec)
            I_t = I_t + I_rec

        if I_ext is not None:
            I_t = I_t + I_ext
        if I_inh_ext is not None:
            I_t = I_t - I_inh_ext

        if cfg.sfa_enabled:
            state["a_sfa"] = float(cfg.sfa_decay) * state["a_sfa"] + float(cfg.sfa_inc) * state["O"]

        if reset_mask is not None:
            state["S"] = state["S"] * (1.0 - reset_mask)

        inv_lam = self.inv_lambda_vec.unsqueeze(0)
        if cfg.ei_shunting:
            if k_est is not None:
                inh_sig = state["O"].sum(dim=1) / max(1.0, float(k_est))
            else:
                inh_sig = state["O"].mean(dim=1)
            state["I_inh"] = float(cfg.beta_inh) * state["I_inh"] + (1.0 - float(cfg.beta_inh)) * inh_sig
            leak = (1.0 + float(cfg.g_shunt) * state["I_inh"]).unsqueeze(1)
            inh_sub = float(cfg.w_lat_inh) * state["I_inh"].unsqueeze(1)
            S_next = state["S"] + inv_lam * (-leak * state["S"] + I_t) - inh_sub
        else:
            S_next = state["S"] + inv_lam * (-state["S"] + I_t)
        state["S"] = torch.clamp(S_next, float(clamp_min_s), float(clamp_max_s))

        r_vec = (
            float(cfg.r_base) + float(cfg.k_homeo) * (self.F_avg - float(cfg.f_target))
            if cfg.homeostatic_r
            else torch.full((self.out_dim,), float(cfg.r_base), dtype=torch.float32, device=self.device)
        )
        r_vec = torch.clamp(r_vec, min=0.02, max=5.0).unsqueeze(0)
        b_vec = r_vec + max(0.0, float(cfg.b_base - cfg.r_base))

        if cfg.sfa_enabled:
            a_eff = state["a_sfa"] * sfa_scale if sfa_scale is not None else state["a_sfa"]
            r_tick = r_vec + a_eff
            b_tick = b_vec + a_eff
        else:
            r_tick = r_vec
            b_tick = b_vec
        if thresh_offset is not None:
            r_tick = r_tick + thresh_offset
            b_tick = b_tick + thresh_offset

        dt_fire = float(current_tick) - state["t_last_fire"]
        thresh = torch.where(dt_fire <= float(cfg.c), b_tick, r_tick)
        fired = (state["S"] >= thresh) & (dt_fire >= float(cfg.c))
        if self.kwta_k == 1 and bool((fired.sum(dim=1) > 1).any().item()):
            s_win = state["S"].masked_fill(~fired, -1e9)
            top1 = s_win.argmax(dim=1, keepdim=True)
            fired = fired & torch.zeros_like(fired).scatter_(1, top1, True)
        elif self.kwta_k > 0 and bool((fired.sum(dim=1) > self.kwta_k).any().item()):
            for bi in range(B):
                if int(fired[bi].sum().item()) > self.kwta_k:
                    idx_f = torch.nonzero(fired[bi], as_tuple=False).squeeze(1)
                    keep = torch.topk(state["S"][bi, idx_f] - thresh[bi, idx_f], k=self.kwta_k, largest=True).indices
                    fired[bi].zero_()
                    fired[bi, idx_f[keep]] = True

        O_cur = torch.where(fired, torch.full_like(state["S"], float(cfg.p)), torch.zeros_like(state["S"]))
        state["S"] = torch.where(fired, torch.zeros_like(state["S"]), state["S"])
        state["t_last_fire"] = torch.where(fired, torch.full_like(state["t_last_fire"], float(current_tick)), state["t_last_fire"])
        state["O"] = O_cur
        if update_homeo_f_avg:
            self.F_avg = float(cfg.beta_avg) * self.F_avg + (1.0 - float(cfg.beta_avg)) * O_cur.mean(dim=0)
        return O_cur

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
        disable_rec: bool = False,
        nonlin_override: Optional[str] = None,
        novelty_signal: Optional[torch.Tensor] = None,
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

        if training and int(cfg.input_time_jitter) > 0 and X.shape[1] > 4:
            j_lim = int(cfg.input_time_jitter)
            B_j, T_j, _ = X.shape
            shifts = torch.randint(-j_lim, j_lim + 1, (B_j,), device=X.device)
            X_jit = torch.zeros_like(X)
            for sv in range(-j_lim, j_lim + 1):
                m_s = shifts == sv
                if not m_s.any():
                    continue
                if sv == 0:
                    X_jit[m_s] = X[m_s]
                elif 0 < sv < T_j:
                    X_jit[m_s, sv:, :] = X[m_s, : T_j - sv, :]
                elif sv < 0 and (-sv) < T_j:
                    X_jit[m_s, : T_j + sv, :] = X[m_s, -sv:, :]
            X = X_jit

        if training and 0.0 < float(cfg.input_chan_drop) < 1.0:
            p_cd = float(cfg.input_chan_drop)
            keep_c = (torch.rand((X.shape[0], 1, self.in_dim), device=X.device) >= p_cd).to(torch.float32)
            X = X * (keep_c / max(0.1, 1.0 - p_cd))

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

        if training and float(cfg.novelty_recruit_bonus) > 0.0 and novelty_signal is not None:
            uncomm = 1.0 / (1.0 + 2.0 * torch.clamp(self.u_neuron_plast, min=0.0))
            nov = novelty_signal.to(device=self.device, dtype=torch.float32)
            nov = nov.view(-1, 1) if nov.ndim >= 1 else nov.view(1, 1)
            drop_th = float(cfg.novelty_recruit_bonus) * nov * uncomm.unsqueeze(0)
            r_eff = torch.clamp(r_eff - drop_th, min=0.04)
            b_eff = torch.clamp(b_eff - drop_th, min=0.08)

        need_elig = bool((record_eligibility or record_traces) and cfg.eligibility_traces)
        need_delay_elig = bool(need_elig and cfg.plastic_delays)
        need_spike_age_d = bool(need_delay_elig and cfg.delay_elig_mode != "centered_diff")
        run_vanilla_online = bool(vanilla_step_y is not None and not cfg.eligibility_traces and self.learn_weights)
        use_rust_drive = bool(cfg.use_rust_kernel and rust_available() and (not run_vanilla_online) and self.device.type == "cpu")
        use_rust_soma = bool(use_rust_drive and not cfg.sfa_resonant)

        I_arr, G_br_TB, A_br_TB = self._compute_feedforward_current(
            X, use_rust=use_rust_drive, record_traces=need_elig, nonlin_override=nonlin_override
        )
        w_rec_eff = None if disable_rec else self.W_rec

        if use_rust_soma:
            O_seq, psi_hist, o_prev_hist, S_raw_sum = rust_forward_sequence(
                I_arr,
                r_eff,
                b_eff,
                self.inv_lambda_vec,
                w_rec_eff,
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
            w_res = torch.zeros((B, self.out_dim), dtype=torch.float32, device=self.device) if cfg.sfa_resonant else None
            res_a = self.sfa_res_a_vec.unsqueeze(0) if (cfg.sfa_resonant and self.sfa_res_a_vec is not None) else None
            res_dec = self.sfa_decay_vec.unsqueeze(0) if (cfg.sfa_resonant and self.sfa_decay_vec is not None) else None
            I_inh = torch.zeros((B,), dtype=torch.float32, device=self.device)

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
                if w_rec_eff is not None:
                    I_t = I_t + (O_prev @ w_rec_eff)

                if need_elig and o_prev_hist is not None:
                    o_prev_hist[t] = O_prev

                if cfg.sfa_enabled and not cfg.sfa_resonant:
                    a_sfa = float(cfg.sfa_decay) * a_sfa + float(cfg.sfa_inc) * O_prev

                if cfg.sfa_resonant and w_res is not None:
                    if cfg.ei_shunting:
                        I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                        leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                        inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                        S = torch.clamp(S + inv_lam * (-leak * S + I_t - w_res) - inh_sub, -1000.0, 1000.0)
                    else:
                        S = torch.clamp(S + inv_lam * (-S + I_t - w_res), -1000.0, 1000.0)
                elif cfg.ei_shunting:
                    I_inh = float(cfg.beta_inh) * I_inh + (1.0 - float(cfg.beta_inh)) * O_prev.mean(dim=1)
                    leak = (1.0 + float(cfg.g_shunt) * I_inh).unsqueeze(1)
                    inh_sub = float(cfg.w_lat_inh) * I_inh.unsqueeze(1)
                    S = torch.clamp(S + inv_lam * (-leak * S + I_t) - inh_sub, -1000.0, 1000.0)
                else:
                    S = torch.clamp(S + inv_lam * (-S + I_t), -1000.0, 1000.0)

                S_raw_sum += S
                dt_fire = float(t) - t_last_fire
                r_tick = (r_eff + a_sfa) if (cfg.sfa_enabled and not cfg.sfa_resonant) else r_eff
                b_tick = (b_eff + a_sfa) if (cfg.sfa_enabled and not cfg.sfa_resonant) else b_eff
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
                if cfg.sfa_resonant and w_res is not None and res_a is not None and res_dec is not None:
                    w_res = torch.clamp(
                        res_dec * w_res + (1.0 - res_dec) * (res_a * S) + float(cfg.sfa_inc) * O_cur,
                        -5.0,
                        5.0,
                    )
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
            rate_step = alpha_f if B == 1 else min(0.25, max(alpha_f, 0.05))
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
            out["G_br_TB"] = G_br_TB
            out["A_br_TB"] = A_br_TB

        if record_eligibility and need_elig:
            d_clamped = self.delays.clamp(0.0, float(d_max))
            k0 = torch.floor(d_clamped).to(torch.long)
            frac = d_clamped - k0.to(torch.float32)
            k1 = torch.clamp(k0 + 1, max=d_max)
            w_eff = self.u_i_info if cfg.metaplastic_consolidation else (self.u_i_info + self.u_i_plast)

            if self.n_branches > 1 and G_br_TB is not None:
                psi_comp = (psi_hist.unsqueeze(3) * G_br_TB / float(np.sqrt(float(self.n_branches)))).reshape(T, B, self.n_comp)
            else:
                psi_comp = psi_hist

            e_w = torch.zeros((B, self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
            e_d = torch.zeros((B, self.in_dim, self.n_comp), dtype=torch.float32, device=self.device) if need_delay_elig else None

            inv_t = 1.0 / float(max(1, T))
            zero_pad = torch.zeros((1, B, self.in_dim), dtype=torch.float32, device=self.device)
            for k in range(d_max + 1):
                if k >= T:
                    break
                zk = z0_hist[: T - k].permute(1, 2, 0)
                psik = psi_comp[k:].permute(1, 0, 2)
                d_pow_k = torch.pow(self.delta_comp, float(k)).view(1, 1, self.n_comp)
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
        wd_neuron_mult: Optional[torch.Tensor] = None,
    ) -> None:
        cfg = self.cfg
        if self.H_sub is not None and float(cfg.hlop_proj_strength) > 0.0:
            if self.H_tag is not None and bool((self.H_tag > 1e-4).any().item()):
                h_w = self.H_sub * self.H_tag.unsqueeze(1)
                grad_w = grad_w - float(cfg.hlop_proj_strength) * (self.H_sub.T @ (h_w @ grad_w))
            elif self._hlop_active and self._hlop_used > 0:
                h_act = self.H_sub[: self._hlop_used]
                grad_w = grad_w - float(cfg.hlop_proj_strength) * (h_act.T @ (h_act @ grad_w))
        rms_eps = float(cfg.rms_eps)
        if cfg.local_rms_norm:
            beta = float(cfg.rms_beta)
            self.v_w = beta * self.v_w + (1.0 - beta) * (grad_w * grad_w)
            step_w = grad_w / (torch.sqrt(self.v_w) + rms_eps)
        else:
            step_w = grad_w
        self.last_step_w = step_w

        wd_eff = float(wd) if wd_neuron_mult is None else (float(wd) * wd_neuron_mult)
        self.last_grad_w = grad_w
        if cfg.metaplastic_consolidation:
            gate = 1.0 / (1.0 + float(cfg.beta_consol) * torch.clamp(self.u_i_plast, min=0.0))
            if cfg.cil_drift_free:
                g2 = gate * gate
                dw = float(lr_w) * (gate * step_w - (g2 * g2) * wd_eff * self.u_i_info)
            elif cfg.cil_mode:
                dw = float(lr_w) * (gate * step_w - (gate * gate) * wd_eff * self.u_i_info)
            else:
                dw = float(lr_w) * gate * (step_w - wd_eff * self.u_i_info)
            if imp_w is not None:
                self.u_i_plast = torch.clamp(self.u_i_plast + float(cfg.alpha_consol) * imp_w, min=0.0, max=50.0)
        else:
            dw = float(lr_w) * (step_w - wd_eff * self.u_i_info)

        w_min = 0.0 if clamp_nonneg else float(cfg.w_min)
        self.u_i_info = torch.clamp(self.u_i_info + dw, w_min, float(cfg.w_max))
        if cfg.synaptic_scaling_homeo and cfg.homeostatic_r and self.learn_weights:
            f_tgt = max(1e-3, float(cfg.f_target))
            scale_n = torch.clamp(
                1.0 + float(cfg.syn_scale_eta) * (f_tgt - self.F_avg) / f_tgt,
                0.96,
                1.04,
            )
            scale_c = scale_n.repeat_interleave(self.n_branches) if self.n_branches > 1 else scale_n
            self.u_i_info = torch.clamp(self.u_i_info * scale_c.unsqueeze(0), w_min, float(cfg.w_max))
            if self.W_rec is not None and self.rec_mask is not None:
                self.W_rec = torch.clamp(self.W_rec * scale_n.unsqueeze(0), -2.0, 2.0) * self.rec_mask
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

        nm_comp = nm_signal.repeat_interleave(self.n_branches, dim=1) if (self.n_branches > 1 and e_w.shape[2] == self.n_comp) else nm_signal
        mr_comp = m_r.repeat_interleave(self.n_branches, dim=1) if (self.n_branches > 1 and e_w.shape[2] == self.n_comp) else m_r
        grad_w = torch.einsum("bij,bj->ij", e_w, nm_comp) / float(B)
        grad_d = torch.einsum("bij,bj->ij", e_d, nm_comp) / float(B) if (e_d is not None and lr_d > 0.0) else None
        imp_w = (torch.einsum("bij,bj->ij", torch.abs(e_w), mr_comp) / float(B)) if self.cfg.metaplastic_consolidation else None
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
        is_unsupervised: bool = False,
    ) -> float:
        """Fast O(D_max) flat-matmul time-resolved PAULA plasticity (zero [B, in_dim, out_dim] alloc).

        Args:
            trace_dict: output of `forward_sequence(..., record_traces=True)`.
            mod_seq: [T, B, out_dim] time-resolved signed neuromodulator (M_reward - M_stress).
        """
        cfg = self.cfg
        T, B, _ = mod_seq.shape

        # Local Self-Supervised Slowness + Anti-Hebbian Variance/Decorrelation (Halvagal & Zenke LPL)
        o_seq = trace_dict.get("O_seq")
        run_lpl = float(cfg.lpl_aux_weight) > 0.0 and o_seq is not None and T > 1 and (not cfg.lpl_unsup_only or is_unsupervised)
        if run_lpl:
            z_slow = DeepPAULAPredictiveSubstrate._causal_trace(o_seq, 0.85)
            r_b = o_seq.mean(dim=1)
            b_mu = r_b.mean(dim=0)
            b_var = r_b.var(dim=0, unbiased=False) + 1e-4 if B > 1 else torch.ones_like(b_mu)
            if not self._lpl_init:
                self.lpl_mu.copy_(b_mu)
                self.lpl_var.copy_(b_var)
                self._lpl_init = True
            else:
                self.lpl_mu.mul_(0.96).add_(0.04 * b_mu)
                self.lpl_var.mul_(0.96).add_(0.04 * b_var)

            if cfg.lpl_mode == "homeostatic_decorr":
                z_c = z_slow - r_b.unsqueeze(1)
                o_c = o_seq - r_b.unsqueeze(1)
                e_slow = (z_c[:, :-1, :] - o_c[:, 1:, :]).permute(1, 0, 2)
                r_tgt = min(float(cfg.f_target), 4.5 / float(max(10, T)))
                m_rate = r_tgt - r_b
                if B > 1:
                    zc = (r_b - self.lpl_mu.unsqueeze(0)) / (torch.sqrt(self.lpl_var.unsqueeze(0)) + 0.05)
                    eye_d = torch.eye(self.out_dim, dtype=torch.float32, device=self.device)
                    cov_off = ((zc.T @ zc) / float(B)) * (1.0 - eye_d)
                    m_dec = torch.clamp(-(zc @ cov_off), -3.0, 3.0)
                    m_lpl = e_slow + (1.2 * m_rate + 1.5 * float(cfg.lpl_decorr_weight) * m_dec).unsqueeze(0)
                else:
                    m_lpl = e_slow + (1.2 * m_rate).unsqueeze(0)
                rms_lpl = torch.sqrt(torch.mean(m_lpl * m_lpl)) + 1e-8
                rms_task = float(torch.sqrt(torch.mean(mod_seq * mod_seq)).item())
                tgt_rms = min(rms_task if rms_task > 1e-6 else 0.25, 0.35)
            else:
                e_slow = (z_slow[:, :-1, :] - o_seq[:, 1:, :]).permute(1, 0, 2)
                if B > 1:
                    zc = r_b - self.lpl_mu.unsqueeze(0)
                    eye_d = torch.eye(self.out_dim, dtype=torch.float32, device=self.device)
                    cov_off = ((zc.T @ zc) / float(B)) * (1.0 - eye_d)
                    m_dec = -(zc @ cov_off)
                    m_var = (r_b - r_b.mean(dim=0, keepdim=True)) * (0.04 / (self.lpl_var.unsqueeze(0) + 0.01))
                    m_lpl = e_slow + (0.35 * m_var + float(cfg.lpl_decorr_weight) * m_dec).unsqueeze(0)
                else:
                    m_lpl = e_slow
                rms_lpl = torch.sqrt(torch.mean(m_lpl * m_lpl)) + 1e-8
                rms_task = float(torch.sqrt(torch.mean(mod_seq * mod_seq)).item())
                tgt_rms = rms_task if rms_task > 1e-6 else 0.25

            mod_seq = mod_seq.clone()
            mod_seq[:-1] = mod_seq[:-1] + float(cfg.lpl_aux_weight) * m_lpl * (tgt_rms / rms_lpl)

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
        G_br_TB: Optional[torch.Tensor] = trace_dict.get("G_br_TB")
        A_br_TB: Optional[torch.Tensor] = trace_dict.get("A_br_TB")

        mod_psi = mod_seq * psi_hist  # [T, B, out_dim]
        wd_neuron_mult: Optional[torch.Tensor] = None
        if cfg.neuron_consolidation:
            n_shield = 1.0 / torch.pow(1.0 + float(cfg.beta_neuron_consol) * torch.clamp(self.u_neuron_plast, min=0.0), 2)
            if float(cfg.neuron_alloc_temp) > 0.0:
                alloc_n = torch.clamp(
                    torch.softmax(-float(cfg.neuron_alloc_temp) * torch.clamp(self.u_neuron_plast, min=0.0), dim=0)
                    * float(self.out_dim),
                    min=0.05,
                    max=4.0,
                )
                mod_psi = mod_psi * (n_shield * alloc_n).view(1, 1, self.out_dim)
            else:
                mod_psi = mod_psi * n_shield.view(1, 1, self.out_dim)
            wd_n = (n_shield * n_shield).repeat_interleave(self.n_branches) if self.n_branches > 1 else (n_shield * n_shield)
            wd_neuron_mult = wd_n.unsqueeze(0)
            if o_seq is not None:
                o_b = o_seq.mean(dim=1)
                k_top = max(1, int(round(0.20 * self.out_dim)))
                top_i = torch.topk(o_b, k=min(k_top, self.out_dim), dim=1, largest=True).indices
                win_n = torch.zeros_like(o_b).scatter_(1, top_i, 1.0)
                o_norm = o_b / torch.clamp(o_b.mean(), min=1e-6)
                mr_b = m_r_seq.mean(dim=0)
                mr_norm = mr_b / torch.clamp(mr_b.mean(), min=1e-6)
                imp_n = (win_n * o_norm * mr_norm).mean(dim=0)
                self.u_neuron_plast = torch.clamp(
                    self.u_neuron_plast + float(cfg.alpha_neuron_consol) * imp_n, 0.0, 50.0
                )

        need_consol = bool(cfg.metaplastic_consolidation)
        pos_mod_psi = (m_r_seq * psi_hist) if need_consol else None
        if self.n_branches > 1:
            g_br = (
                G_br_TB
                if G_br_TB is not None
                else torch.ones((T, B, self.out_dim, self.n_branches), dtype=torch.float32, device=self.device)
            )
            br_scale = 1.0 / float(np.sqrt(float(self.n_branches)))
            if cfg.dendritic_surprise_gating:
                shield_b = torch.clamp(
                    1.0 / torch.pow(1.0 + float(cfg.beta_branch_consol) * self.u_branch_plast, 2),
                    min=0.05,
                )
                alloc_b = torch.softmax(-float(cfg.branch_alloc_temp) * self.u_branch_plast, dim=1) * float(self.n_branches)
                b_gate = (shield_b * alloc_b).view(1, 1, self.out_dim, self.n_branches)
                if A_br_TB is not None:
                    br_act = (m_r_seq.unsqueeze(3) * psi_hist.unsqueeze(3) * A_br_TB.abs()).mean(dim=(0, 1))
                    win_idx = br_act.argmax(dim=1, keepdim=True)
                    win_mask = torch.zeros_like(br_act).scatter_(1, win_idx, 1.0)
                    imp_br = win_mask * br_act * 10.0
                    self.u_branch_plast = torch.clamp(
                        self.u_branch_plast + float(cfg.alpha_branch_consol) * imp_br, 0.0, 50.0
                    )
            else:
                b_gate = 1.0
            mod_comp = (mod_psi.unsqueeze(3) * g_br * b_gate * br_scale).reshape(T, B, self.n_comp)
            pos_comp = (m_r_seq.unsqueeze(3) * psi_hist.unsqueeze(3) * g_br * br_scale).reshape(T, B, self.n_comp) if need_consol else None
        else:
            mod_comp = mod_psi
            pos_comp = pos_mod_psi

        d_max = int(cfg.max_delay)
        d_clamped = self.delays.clamp(0.0, float(d_max))
        k0 = torch.floor(d_clamped).to(torch.long)
        frac = d_clamped - k0.to(torch.float32)
        k1 = torch.clamp(k0 + 1, max=d_max)
        w_eff = self.u_i_info if need_consol else (self.u_i_info + self.u_i_plast)

        grad_w = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
        need_gd = bool(lr_d > 0.0 and cfg.plastic_delays and (cfg.delay_elig_mode == "centered_diff" or d0_hist is not None))
        grad_d = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device) if need_gd else None
        imp_w = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device) if need_consol else None

        inv_bt = 1.0 / float(max(1, B * T))
        zero_pad = torch.zeros((1, B, self.in_dim), dtype=torch.float32, device=self.device)

        gd_t = self._branch_decays() if self.n_branches > 1 else None
        if gd_t is not None:
            gd_unique = [float(v) for v in torch.unique(gd_t).tolist()]
            z_by_gd: Dict[float, torch.Tensor] = {}
            for gdv in gd_unique:
                if gdv <= 0.0:
                    z_by_gd[gdv] = z0_hist
                else:
                    zb = torch.zeros((B, self.in_dim), dtype=torch.float32, device=self.device)
                    z_seq = torch.empty_like(z0_hist)
                    one_m = 1.0 - gdv
                    for tt in range(T):
                        zb = gdv * zb + one_m * z0_hist[tt]
                        z_seq[tt] = zb
                    z_by_gd[gdv] = z_seq
            gd_cols = gd_t.repeat(self.out_dim)
            gd_groups = [(gdv, torch.nonzero(gd_cols == gdv, as_tuple=False).squeeze(1)) for gdv in gd_unique]
        else:
            gd_groups = None

        for k in range(d_max + 1):
            if k >= T:
                break
            d_pow_k = torch.pow(self.delta_comp, float(k)).unsqueeze(0)  # [1, n_comp]
            scale_k = inv_bt * d_pow_k
            mp_T = mod_comp[k:].reshape(-1, self.n_comp)
            if gd_groups is None:
                zk_f = z0_hist[: T - k].reshape(-1, self.in_dim)
                ck = (zk_f.T @ mp_T) * scale_k
            elif len(gd_groups) == 1:
                zk_f = z_by_gd[gd_groups[0][0]][: T - k].reshape(-1, self.in_dim)
                ck = (zk_f.T @ mp_T) * scale_k
            else:
                ck = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
                for gdv, cols in gd_groups:
                    zk_g = z_by_gd[gdv][: T - k].reshape(-1, self.in_dim)
                    ck[:, cols] = (zk_g.T @ mp_T[:, cols]) * scale_k[:, cols]

            if grad_d is not None:
                if cfg.delay_elig_mode == "centered_diff":
                    L = T - k
                    if gd_groups is None or len(gd_groups) == 1:
                        z_src = z0_hist if gd_groups is None else z_by_gd[gd_groups[0][0]]
                        z_prev = torch.cat([zero_pad, z_src[: L - 1]], dim=0) if L > 1 else zero_pad
                        z_next = torch.cat([z_src[1:], zero_pad], dim=0) if k == 0 else z_src[1 : L + 1]
                        slope_k = (0.5 * (z_prev - z_next)).reshape(-1, self.in_dim)
                        edk = (slope_k.T @ mp_T) * scale_k
                    else:
                        edk = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
                        for gdv, cols in gd_groups:
                            z_src = z_by_gd[gdv]
                            z_prev = torch.cat([zero_pad, z_src[: L - 1]], dim=0) if L > 1 else zero_pad
                            z_next = torch.cat([z_src[1:], zero_pad], dim=0) if k == 0 else z_src[1 : L + 1]
                            slope_k = (0.5 * (z_prev - z_next)).reshape(-1, self.in_dim)
                            edk[:, cols] = (slope_k.T @ mp_T[:, cols]) * scale_k[:, cols]
                elif d0_hist is not None:
                    dk_f = d0_hist[: T - k].reshape(-1, self.in_dim)
                    edk = (dk_f.T @ mp_T) * scale_k
            if imp_w is not None and pos_comp is not None:
                pc_T = pos_comp[k:].reshape(-1, self.n_comp)
                if gd_groups is None or len(gd_groups) == 1:
                    z_src = z0_hist if gd_groups is None else z_by_gd[gd_groups[0][0]]
                    ik = (torch.abs(z_src[: T - k].reshape(-1, self.in_dim)).T @ pc_T) * scale_k
                else:
                    ik = torch.zeros((self.in_dim, self.n_comp), dtype=torch.float32, device=self.device)
                    for gdv, cols in gd_groups:
                        z_src = z_by_gd[gdv]
                        ik[:, cols] = (torch.abs(z_src[: T - k].reshape(-1, self.in_dim)).T @ pc_T[:, cols]) * scale_k[:, cols]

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
            wd_neuron_mult=wd_neuron_mult,
        )
        return m_mag

    @torch.no_grad()
    def consolidate_hlop_subspace(
        self,
        X_seq: torch.Tensor,
        *,
        n_new: int = 6,
        steps: int = 25,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """Extract orthogonal presynaptic principal subspace via local Sanger plasticity (0% SVD, 0% raw data)."""
        if self.H_sub is None:
            return {"active_dims": 0.0, "capture_ratio": 0.0}
        x_bar = X_seq.to(device=self.device, dtype=torch.float32).mean(dim=1)
        x_bar = x_bar / torch.clamp(x_bar.norm(dim=1, keepdim=True), min=1e-4)
        s0 = int(self._hlop_used)
        s1 = min(int(self.H_sub.shape[0]), s0 + max(1, int(n_new)))
        H_prev = self.H_sub[:s0].clone() if s0 > 0 else None
        x_res = x_bar - (x_bar @ H_prev.T) @ H_prev if H_prev is not None else x_bar

        if s1 > s0:
            k = s1 - s0
            H_cur = F.normalize(self.H_sub[s0:s1], dim=1, eps=1e-6)
            eta_h = float(self.cfg.hlop_eta)
            n = max(1, int(x_res.shape[0]))
            for _ in range(max(1, int(steps))):
                perm = torch.randperm(n, device=self.device)
                for b0 in range(0, n, max(1, int(batch_size))):
                    xb = x_res[perm[b0 : b0 + max(1, int(batch_size))]]
                    if xb.shape[0] == 0:
                        continue
                    y = xb @ H_cur.T
                    dH = eta_h * ((y.T @ xb) - torch.tril(y.T @ y) @ H_cur) / float(xb.shape[0])
                    H_cur = H_cur + dH
                    if H_prev is not None:
                        H_cur = H_cur - (H_cur @ H_prev.T) @ H_prev
                    H_cur = F.normalize(H_cur, dim=1, eps=1e-6)
            # Local lateral anti-Hebbian row normalization (pairwise orthonormal, 0% SVD)
            for r in range(k):
                hr = H_cur[r].clone()
                if H_prev is not None:
                    hr = hr - (hr @ H_prev.T) @ H_prev
                if r > 0:
                    hr = hr - (hr @ H_cur[:r].T) @ H_cur[:r]
                if float(hr.norm().item()) < 1e-6:
                    hr = torch.randn_like(hr)
                    if H_prev is not None:
                        hr = hr - (hr @ H_prev.T) @ H_prev
                    if r > 0:
                        hr = hr - (hr @ H_cur[:r].T) @ H_cur[:r]
                H_cur[r] = F.normalize(hr, dim=0, eps=1e-6)
            self.H_sub[s0:s1] = H_cur
            self._hlop_used = s1
            self._hlop_active = True

        h_act = self.H_sub[: self._hlop_used]
        proj = (x_bar @ h_act.T) @ h_act
        cap = float((proj.norm() ** 2 / (x_bar.norm() ** 2 + 1e-8)).item())
        return {"active_dims": float(self._hlop_used), "capture_ratio": cap}

    @torch.no_grad()
    def step_hlop_working_online(self, X_seq: torch.Tensor) -> None:
        """Advance local Sanger/GHA working subspace by one online step (0% SVD, 0% task hooks)."""
        if self.H_sub is None or self.H_work is None:
            return
        x_bar = X_seq.to(device=self.device, dtype=torch.float32).mean(dim=1)
        x_bar = x_bar / torch.clamp(x_bar.norm(dim=1, keepdim=True), min=1e-4)
        h_prev = self.H_sub[: self._hlop_used] if self._hlop_used > 0 else None
        x_res = x_bar - (x_bar @ h_prev.T) @ h_prev if h_prev is not None else x_bar
        b = max(1, int(x_res.shape[0]))
        y = x_res @ self.H_work.T
        dH = float(self.cfg.hlop_eta) * ((y.T @ x_res) - torch.tril(y.T @ y) @ self.H_work) / float(b)
        self.H_work = self.H_work + dH
        if h_prev is not None:
            self.H_work = self.H_work - (self.H_work @ h_prev.T) @ h_prev
        self.H_work = F.normalize(self.H_work, dim=1, eps=1e-6)
        self._hlop_work_steps += 1

    @torch.no_grad()
    def commit_hlop_working(self) -> Dict[str, float]:
        """Orthonormalize and commit working Sanger basis into consolidated H_sub (0% SVD)."""
        if self.H_sub is None or self.H_work is None:
            return {"active_dims": 0.0, "committed": 0.0}
        s0 = int(self._hlop_used)
        k_want = int(self.H_work.shape[0])
        s1 = min(int(self.H_sub.shape[0]), s0 + k_want)
        H_prev = self.H_sub[:s0].clone() if s0 > 0 else None
        if s1 > s0:
            k = s1 - s0
            H_cur = self.H_work[:k].clone()
            for r in range(k):
                hr = H_cur[r].clone()
                if H_prev is not None:
                    hr = hr - (hr @ H_prev.T) @ H_prev
                if r > 0:
                    hr = hr - (hr @ H_cur[:r].T) @ H_cur[:r]
                if float(hr.norm().item()) < 1e-6:
                    g_fb = torch.Generator(device="cpu").manual_seed(self.seed + 7101 + s0 + r)
                    hr = torch.randn(hr.shape, generator=g_fb, dtype=torch.float32).to(self.device)
                    if H_prev is not None:
                        hr = hr - (hr @ H_prev.T) @ H_prev
                    if r > 0:
                        hr = hr - (hr @ H_cur[:r].T) @ H_cur[:r]
                H_cur[r] = F.normalize(hr, dim=0, eps=1e-6)
            self.H_sub[s0:s1] = H_cur
            self._hlop_used = s1
            self._hlop_active = True

        g_re = torch.Generator(device="cpu").manual_seed(self.seed + 5003 + self._hlop_used + self._hlop_work_steps)
        hw = torch.randn((k_want, self.in_dim), generator=g_re, dtype=torch.float32).to(self.device)
        if self._hlop_used > 0:
            h_all = self.H_sub[: self._hlop_used]
            hw = hw - (hw @ h_all.T) @ h_all
        self.H_work = F.normalize(hw, dim=1, eps=1e-6)
        self._hlop_work_steps = 0
        return {"active_dims": float(self._hlop_used), "committed": float(max(0, s1 - s0))}

    @torch.no_grad()
    def step_hlop_stc_neuromod(self, X_seq: torch.Tensor, m_ne_burst: float) -> None:
        """Continuous neuromodulated Frey-Morris Synaptic Tagging & Capture HLOP (zero if-triggers)."""
        if self.H_sub is None or self.H_tag is None or self.H_elig is None:
            return
        x_bar = X_seq.to(device=self.device, dtype=torch.float32).mean(dim=1)
        x_bar = x_bar / torch.clamp(x_bar.norm(dim=1, keepdim=True), min=1e-4)
        # Capture previously tagged plastic subspace rows proportional to LC-NE neuromodulatory spike burst
        ne_val = max(0.0, float(m_ne_burst) - 0.02)
        if ne_val > 0.0:
            self.H_tag = torch.clamp(self.H_tag + 5.5 * ne_val * self.H_elig * (1.0 - self.H_tag), 0.0, 1.0)
        # Plastic rows (1 - H_tag) track current inputs online via local Sanger plasticity
        y_h = x_bar @ self.H_sub.T
        b = max(1, int(x_bar.shape[0]))
        plastic_scale = (1.0 - self.H_tag).unsqueeze(1)
        dH = float(self.cfg.hlop_eta) * plastic_scale * (
            ((y_h.T @ x_bar) - torch.tril(y_h.T @ y_h) @ self.H_sub) / float(b)
        )
        H_new = self.H_sub + dH
        # Local lateral anti-Hebbian row orthonormalization (0% SVD)
        m_sub = int(H_new.shape[0])
        for r_i in range(m_sub):
            hr = H_new[r_i].clone()
            if r_i > 0:
                hr = hr - (hr @ H_new[:r_i].T) @ H_new[:r_i]
            if float(hr.norm().item()) < 1e-6:
                g_fb = torch.Generator(device="cpu").manual_seed(self.seed + 7201 + r_i)
                hr = torch.randn(hr.shape, generator=g_fb, dtype=torch.float32).to(self.device)
                if r_i > 0:
                    hr = hr - (hr @ H_new[:r_i].T) @ H_new[:r_i]
            H_new[r_i] = F.normalize(hr, dim=0, eps=1e-6)
        self.H_sub.copy_(H_new)
        # Update Frey-Morris synaptic eligibility tag during familiar low-NE activity
        y_after = x_bar @ self.H_sub.T
        row_e = (y_after * y_after).mean(dim=0) * (1.0 - self.H_tag)
        row_e = row_e / torch.clamp(row_e.max(), min=1e-6)
        fam_gate = max(0.0, 1.0 - 6.0 * ne_val)
        self.H_elig = 0.85 * self.H_elig + 0.15 * fam_gate * torch.relu(row_e - 0.20)
        # Update passive consolidation mask for downstream gradient shielding
        self._hlop_used = int((self.H_tag >= 0.35).sum().item())
        self._hlop_active = self._hlop_used > 0


class PAULAConnectome:
    """Single Unified N-Neuron PAULA Connectome on ONE Global Clock.

    Every brain region ("sensory", "hidden", "readout", "acc_err", "lcne",
    "sym", "obs_gaba", "ca3_rev", "ca3_fwd", "ca3_auto", "goal_det",
    "phase", "wm", "coinc", "rel", "acc_pos", "acc_neg", "pfc") is an
    anatomical index slice `self.slices[name]` inside ONE flat vector state
    and ONE connectivity graph advancing synchronously on one discrete clock.

    Supports:
      1. Vanilla event dynamics (step_tick_vanilla). The port conformance
         suite checks specific trajectories with fixed terminal modulation
         and retrograde updates disabled. See formal/README.md for scope.
      2. Batched Unified Connectome Simulation (`init_state`, `step_tick`) with
         anatomical slice routing via `(W_exc, W_inh, W_apical, W_mod)`, PV
         shunting inhibition per region, SFA, Larkum BAC apical gating, and
         neuromodulatory `M_vector` coupling without inter-layer Python glue.
    """

    _PLASTICITY_ID = {
        "legacy_multiplicative": 0,
        "error_correcting": 1,
        "reward_hebb": 2,
    }

    def __init__(
        self,
        regions: Sequence[Tuple[str, int, PAULASpikingConfig]],
        *,
        max_syns: int = 0,
        wheel_size: int = 64,
        nm_internal: float = 1.0,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.device = device if device is not None else torch.device("cpu")
        self.seed = int(seed)
        self.wheel_size = max(8, int(wheel_size))
        self.max_syns = max(0, int(max_syns))
        self.slices: Dict[str, slice] = {}
        self.region_names: List[str] = []
        self.region_cfgs: Dict[str, PAULASpikingConfig] = {}
        self.kwta_regions: Dict[str, int] = {}

        n_tot = 0
        for rname, rsize, _ in regions:
            rs = int(rsize)
            self.slices[rname] = slice(n_tot, n_tot + rs)
            self.region_names.append(rname)
            n_tot += rs
        self.N = int(n_tot)
        self.R = len(regions)

        def _f(val: float) -> torch.Tensor:
            return torch.full((self.N,), float(val), dtype=torch.float32, device=self.device)

        # Flat per-neuron PAULA Model-H & plasticity parameters across 0..N-1
        self.lambda_param = _f(5.0)
        self.inv_lambda = _f(0.2)
        self.r_base = _f(0.5)
        self.b_base = _f(1.2)
        self.c = torch.full((self.N,), 3, dtype=torch.long, device=self.device)
        self.p = _f(1.0)
        self.delta_decay = _f(0.95)
        self.beta_avg = _f(0.99)
        self.gamma = torch.full((self.N, 2), 0.90, dtype=torch.float32, device=self.device)
        self.w_r = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.w_b = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.w_tref = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.eta_post = _f(0.01)
        self.eta_retro = _f(0.0)
        self.lr_error = _f(0.05)
        self.rh_decay = _f(0.05)
        self.nm_plasticity_kappa = _f(1.0)
        self.nm_internal = _f(nm_internal)
        self.nm_reward_index = torch.ones((self.N,), dtype=torch.long, device=self.device)
        self.nm_stress_index = torch.zeros((self.N,), dtype=torch.long, device=self.device)
        self.weight_decay_tau = _f(0.0)
        self.weight_baseline = _f(1.0)
        self.w_min = _f(-100.0)
        self.w_max = _f(100.0)
        self.plasticity_mode_id = torch.full((self.N,), 2, dtype=torch.long, device=self.device)
        self.lower_t_ref_bound = _f(5.0)
        self.upper_t_ref_bound = _f(15.0)

        # Opt-in unified connectome biophysical parameters per neuron
        self.homeostatic_r = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        self.f_target = _f(0.10)
        self.k_homeo = _f(1.5)
        self.sfa_enabled = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        self.sfa_inc = _f(0.0)
        self.sfa_decay = _f(0.90)
        self.sfa_base_scale = _f(1.0)
        self.sfa_mod_gain = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.ei_shunting = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        self.g_shunt = _f(0.0)
        self.beta_inh = _f(0.0)
        self.w_lat_inh = _f(0.0)

        self.z_decay = _f(0.0)
        self.use_z_trace = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        self.center_f_avg = torch.zeros((self.N,), dtype=torch.bool, device=self.device)
        self.apical_decay = _f(0.96)
        self.apical_mod_gain = _f(0.0)
        self.clamp_min_s = _f(0.0)
        self.clamp_max_s = _f(1000.0)

        self.region_ids = torch.zeros((self.N,), dtype=torch.long, device=self.device)
        self._region_onehot = torch.zeros((self.N, max(1, self.R)), dtype=torch.float32, device=self.device)
        self._region_sizes = torch.ones((max(1, self.R),), dtype=torch.float32, device=self.device)
        self._region_beta_inh = torch.zeros((max(1, self.R),), dtype=torch.float32, device=self.device)

        for r_idx, (rname, rsize, cfg) in enumerate(regions):
            sl = self.slices[rname]
            self.region_cfgs[rname] = cfg
            self.region_ids[sl] = r_idx
            self._region_onehot[sl, r_idx] = 1.0
            self._region_sizes[r_idx] = float(max(1, int(rsize)))
            self._region_beta_inh[r_idx] = float(cfg.beta_inh)

            self.lambda_param[sl] = float(cfg.lambda_param)
            self.inv_lambda[sl] = 1.0 / max(1e-6, float(cfg.lambda_param))
            self.r_base[sl] = float(cfg.r_base)
            self.b_base[sl] = float(cfg.b_base)
            self.c[sl] = int(cfg.c)
            self.p[sl] = float(cfg.p)
            self.delta_decay[sl] = float(cfg.delta_decay)
            self.beta_avg[sl] = float(cfg.beta_avg)
            self.gamma[sl] = torch.tensor(cfg.gamma, dtype=torch.float32, device=self.device)
            self.w_r[sl] = torch.tensor(cfg.w_r, dtype=torch.float32, device=self.device)
            self.w_b[sl] = torch.tensor(cfg.w_b, dtype=torch.float32, device=self.device)
            self.w_tref[sl] = torch.tensor(cfg.w_tref, dtype=torch.float32, device=self.device)
            self.eta_post[sl] = float(cfg.eta_post)
            self.eta_retro[sl] = float(cfg.eta_retro)
            self.lr_error[sl] = float(cfg.lr_error)
            self.rh_decay[sl] = float(cfg.rh_decay)
            self.nm_plasticity_kappa[sl] = float(cfg.nm_plasticity_kappa)
            self.nm_reward_index[sl] = int(cfg.nm_reward_index)
            self.nm_stress_index[sl] = int(cfg.nm_stress_index)
            self.weight_decay_tau[sl] = float(cfg.weight_decay_tau)
            self.weight_baseline[sl] = float(cfg.weight_baseline)
            self.w_min[sl] = float(cfg.w_min)
            self.w_max[sl] = float(cfg.w_max)
            self.plasticity_mode_id[sl] = self._PLASTICITY_ID.get(cfg.plasticity_mode, 2)
            self.lower_t_ref_bound[sl] = float(2 * int(cfg.c))
            self.upper_t_ref_bound[sl] = float(3 * int(cfg.c))

            self.homeostatic_r[sl] = bool(cfg.homeostatic_r)
            self.f_target[sl] = float(cfg.f_target)
            self.k_homeo[sl] = float(cfg.k_homeo)
            self.sfa_enabled[sl] = bool(cfg.sfa_enabled)
            self.sfa_inc[sl] = float(cfg.sfa_inc)
            self.sfa_decay[sl] = float(cfg.sfa_decay)
            self.ei_shunting[sl] = bool(cfg.ei_shunting)
            self.g_shunt[sl] = float(cfg.g_shunt)
            self.beta_inh[sl] = float(cfg.beta_inh)
            self.w_lat_inh[sl] = float(cfg.w_lat_inh)

        # Unified synaptic graph for batched regional simulation [N, N]
        self._intra_region_mask = (self.region_ids.unsqueeze(1) == self.region_ids.unsqueeze(0)).to(torch.float32)
        self._inter_region_mask = 1.0 - self._intra_region_mask
        self.W_exc = torch.zeros((self.N, self.N), dtype=torch.float32, device=self.device)
        self.W_inh = torch.zeros((self.N, self.N), dtype=torch.float32, device=self.device)
        self.W_apical = torch.zeros((self.N, self.N), dtype=torch.float32, device=self.device)
        self.W_mod = torch.zeros((self.N, self.N, 2), dtype=torch.float32, device=self.device)

        # Per-neuron persistent firing rate baseline across ticks/batches
        self.F_avg = torch.zeros((self.N,), dtype=torch.float32, device=self.device)

        # Mode A (exact multi-neuron closed-loop vanilla PAULA) connectivity & state
        smax = max(1, self.max_syns)
        self.syn_present = torch.zeros((self.N, smax), dtype=torch.bool, device=self.device)
        self.u_i_info = torch.zeros((self.N, smax), dtype=torch.float32, device=self.device)
        self.u_i_plast = torch.zeros((self.N, smax), dtype=torch.float32, device=self.device)
        self.u_i_adapt = torch.zeros((self.N, smax, 2), dtype=torch.float32, device=self.device)
        self.syn_distance = torch.zeros((self.N, smax), dtype=torch.long, device=self.device)
        self.syn_decay_pow = torch.ones((self.N, smax), dtype=torch.float32, device=self.device)
        self.syn_src_term = torch.full((self.N, smax), -1, dtype=torch.long, device=self.device)

        self.buf_info = torch.zeros((self.N, smax), dtype=torch.float32, device=self.device)
        self.buf_plast = torch.zeros((self.N, smax), dtype=torch.float32, device=self.device)
        self.buf_mod = torch.zeros((self.N, smax, 2), dtype=torch.float32, device=self.device)
        self.ext_mod_flag = torch.zeros((self.N, smax), dtype=torch.bool, device=self.device)

        self.term_owner: List[int] = []
        self.u_o_info: List[float] = []
        self.u_o_mod: List[List[float]] = []
        self.term_distance: List[int] = []
        self._term_map: Dict[Tuple[int, int], int] = {}
        self.edges_by_src: List[List[Tuple[int, int, int, int]]] = [[] for _ in range(self.N)]

        self._ring_len = 64
        self._cog_spec: Optional[Dict[str, Any]] = None
        self.reset_vanilla_state()

    def set_tref_bounds(self, lower: float, upper: float, region: Optional[str] = None) -> None:
        idx = slice(None) if region is None else self.slices[region]
        self.lower_t_ref_bound[idx] = float(lower)
        self.upper_t_ref_bound[idx] = float(upper)
        self.t_ref[idx] = float(upper)

    def reset_vanilla_state(self) -> None:
        self.S = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.O = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.t_last_fire = torch.full((self.N,), -1_000_000.0, dtype=torch.float32, device=self.device)
        self.F_avg = torch.zeros((self.N,), dtype=torch.float32, device=self.device)
        self.M_vector = torch.zeros((self.N, 2), dtype=torch.float32, device=self.device)
        self.r = self.r_base.clone()
        self.b = self.b_base.clone()
        self.t_ref = self.upper_t_ref_bound.clone()
        self.hillock_ring = torch.zeros((self.N, self._ring_len), dtype=torch.float32, device=self.device)
        self.pre_wheel: List[List[Tuple[int, int, float, int, int]]] = [[] for _ in range(self.wheel_size)]
        self.retro_wheel: List[List[Tuple[int, float, float, float]]] = [[] for _ in range(self.wheel_size)]

    def add_synapse(
        self,
        nid: int,
        sid: int,
        *,
        distance_to_hillock: int = 1,
        u_info: float = 1.0,
        u_plast: float = 0.0,
        u_adapt: Tuple[float, float] = (0.2, 0.3),
    ) -> None:
        ni, si = int(nid), int(sid)
        d_int = int(distance_to_hillock)
        if d_int != distance_to_hillock or not 0 <= d_int < self._ring_len:
            raise ValueError(f"dendritic delay must be an integer in [0, {self._ring_len})")
        self.syn_present[ni, si] = True
        self.u_i_info[ni, si] = float(u_info)
        self.u_i_plast[ni, si] = float(u_plast)
        self.u_i_adapt[ni, si, 0] = float(u_adapt[0])
        self.u_i_adapt[ni, si, 1] = float(u_adapt[1])
        self.syn_distance[ni, si] = d_int
        self.syn_decay_pow[ni, si] = float(self.delta_decay[ni].item()) ** float(d_int)

    def add_terminal(
        self,
        src_nid: int,
        term_id: int = 0,
        *,
        u_o_info: float = 1.0,
        u_o_mod: Tuple[float, float] = (0.0, 0.0),
        distance_from_hillock: int = 1,
    ) -> int:
        tf = len(self.term_owner)
        self.term_owner.append(int(src_nid))
        self.u_o_info.append(float(u_o_info))
        self.u_o_mod.append([float(u_o_mod[0]), float(u_o_mod[1])])
        self.term_distance.append(max(1, int(distance_from_hillock)))
        self._term_map[(int(src_nid), int(term_id))] = tf
        return tf

    def add_edge(
        self,
        src_nid: int,
        term_id: int,
        dst_nid: int,
        dst_syn: int,
        *,
        delay: int = 1,
    ) -> None:
        tf = self._term_map[(int(src_nid), int(term_id))]
        d_val = int(delay)
        if d_val != delay or not 1 <= d_val < self.wheel_size:
            raise ValueError(f"axonal delay must be an integer in [1, {self.wheel_size})")
        self.syn_src_term[int(dst_nid), int(dst_syn)] = tf
        # Tuple stored per source neuron: (term_flat, dst_nid, dst_syn, delay)
        self.edges_by_src[int(src_nid)].append((tf, int(dst_nid), int(dst_syn), d_val))

    @torch.no_grad()
    def step_tick_vanilla(
        self,
        current_tick: int,
        ext_spikes: Optional[Sequence[Tuple[Any, ...]]] = None,
        *,
        dt: float = 1.0,
        enable_retrograde: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Advance entire N-neuron closed-loop PAULA connectome on ONE global clock.

        Match the reference clock order. Arriving spikes use the terminal
        modulation available before retrograde events on this tick.
        """
        tick = int(current_tick)
        slot = tick % self.wheel_size
        arr_pre = self.pre_wheel[slot]
        arr_retro = self.retro_wheel[slot]
        self.pre_wheel[slot] = []
        self.retro_wheel[slot] = []

        # 1. Gather external sensory inputs and arrived axonal presynaptic spikes into synapse buffers
        self.buf_info.zero_()
        self.buf_plast.zero_()
        self.buf_mod.zero_()
        self.ext_mod_flag.zero_()

        if ext_spikes is not None:
            for item in ext_spikes:
                ni, si = int(item[0]), int(item[1])
                self.buf_info[ni, si] = float(item[2])
                if len(item) >= 5:
                    m0, m1 = float(item[3]), float(item[4])
                    if abs(m0) > 0.0 or abs(m1) > 0.0:
                        self.buf_mod[ni, si, 0] = m0
                        self.buf_mod[ni, si, 1] = m1
                        self.ext_mod_flag[ni, si] = True

        for tf, ev_info, dst_n, dst_s in arr_pre:
            if self.syn_present[dst_n, dst_s]:
                self.buf_info[dst_n, dst_s] += float(ev_info)
                um = self.u_o_mod[tf]
                self.buf_mod[dst_n, dst_s, 0] += float(um[0])
                self.buf_mod[dst_n, dst_s, 1] += float(um[1])

        # 2. Process arrived retrograde events on presynaptic terminals
        for tf, err_info, err_m0, err_m1 in arr_retro:
            owner = self.term_owner[tf]
            eta_r = float(self.eta_retro[owner].item())
            if eta_r > 0.0:
                self.u_o_info[tf] = float(max(-100.0, min(100.0, self.u_o_info[tf] + eta_r * err_info)))
                self.u_o_mod[tf][0] = float(max(-2.0, min(2.0, self.u_o_mod[tf][0] + eta_r * err_m0)))
                self.u_o_mod[tf][1] = float(max(-2.0, min(2.0, self.u_o_mod[tf][1] + eta_r * err_m1)))

        # 3. Section 5.A: Neuromodulation, F_avg, dynamic r / b / t_ref across all N neurons
        mod_scale = torch.where(
            self.ext_mod_flag,
            torch.ones_like(self.buf_info),
            self.nm_internal.unsqueeze(1),
        )
        total_adapt = (
            self.buf_mod * mod_scale.unsqueeze(2) * self.u_i_adapt * self.syn_present.unsqueeze(2).to(torch.float32)
        ).sum(dim=1)
        self.M_vector = self.gamma * self.M_vector + (1.0 - self.gamma) * total_adapt
        self.F_avg = self.beta_avg * self.F_avg + (1.0 - self.beta_avg) * self.O

        self.r = self.r_base + (self.M_vector * self.w_r).sum(dim=1)
        self.b = self.b_base + (self.M_vector * self.w_b).sum(dim=1)
        norm_f = torch.clamp(self.F_avg * self.c.to(torch.float32), 0.0, 1.0)
        t_ref_homeo = self.upper_t_ref_bound - (self.upper_t_ref_bound - self.lower_t_ref_bound) * norm_f
        self.t_ref = torch.clamp(
            t_ref_homeo + (self.M_vector * self.w_tref).sum(dim=1),
            self.lower_t_ref_bound,
            self.upper_t_ref_bound,
        )

        # 4. Section 5.B & 5.C: Dendritic delay propagation & hillock integration
        active_syn = (self.buf_info > 0.0) & self.syn_present
        V_local = torch.where(
            active_syn,
            self.buf_info * (self.u_i_info + self.u_i_plast),
            torch.zeros_like(self.buf_info),
        )
        if bool(active_syn.any().item()):
            arr_slots = (tick + self.syn_distance) % self._ring_len
            self.hillock_ring.scatter_add_(1, arr_slots, V_local * self.syn_decay_pow)

        cur_rslot = tick % self._ring_len
        I_t = self.hillock_ring[:, cur_rslot].clone()
        self.hillock_ring[:, cur_rslot].zero_()

        # 5. Section 5.D: Somatic Model-H update & firing
        step = float(dt) * self.inv_lambda
        # At unit step the previous potential cancels exactly. Computing
        # S + (I - S) in binary32 can round a subthreshold I up to a spike.
        integrated = torch.where(step == 1., I_t, self.S + step * (I_t - self.S))
        S_pre = torch.clamp(integrated, -1000.0, 1000.0)
        dt_fire = float(tick) - self.t_last_fire
        c_f = self.c.to(torch.float32)
        active_th = torch.where(dt_fire <= c_f, self.b, self.r)
        active_th = torch.where(torch.abs(S_pre) < 0.005, self.r, active_th)
        will_fire = (S_pre >= active_th) & (dt_fire >= c_f)

        self.O = torch.where(will_fire, self.p, torch.zeros_like(S_pre))
        self.S = torch.where(will_fire, torch.zeros_like(S_pre), S_pre)
        self.t_last_fire = torch.where(will_fire, torch.full_like(self.t_last_fire, float(tick)), self.t_last_fire)

        # 6. Passive weight decay & Section 5.E postsynaptic + retrograde plasticity
        wd_mask = self.weight_decay_tau > 0.0
        if bool(wd_mask.any().item()):
            rate_wd = torch.where(wd_mask, 1.0 / torch.clamp(self.weight_decay_tau, min=1e-6), torch.zeros_like(self.S))
            upd_wd = -rate_wd.unsqueeze(1) * (self.u_i_info - self.weight_baseline.unsqueeze(1))
            self.u_i_info = torch.where(self.syn_present, self.u_i_info + upd_wd, self.u_i_info)

        if bool(active_syn.any().item()):
            delta_t = float(tick) - self.t_last_fire
            direction = torch.where(delta_t <= self.t_ref, torch.ones_like(delta_t), -torch.ones_like(delta_t))

            mr = self.M_vector.gather(1, self.nm_reward_index.unsqueeze(1)).squeeze(1)
            ms = self.M_vector.gather(1, self.nm_stress_index.unsqueeze(1)).squeeze(1)
            nm = torch.where(
                self.nm_plasticity_kappa != 0.0,
                torch.clamp(1.0 + self.nm_plasticity_kappa * (mr - ms), min=0.0),
                torch.ones_like(self.S),
            )

            e_info = self.buf_info - self.u_i_info
            e_plast = self.buf_plast - self.u_i_plast
            e_mag = torch.sqrt(e_info * e_info + e_plast * e_plast + (self.buf_mod * self.buf_mod).sum(dim=2))

            du_ec = self.lr_error.unsqueeze(1) * (nm * direction).unsqueeze(1) * e_info
            du_rh = self.eta_post.unsqueeze(1) * (
                (nm * direction).unsqueeze(1) * self.buf_info - self.rh_decay.unsqueeze(1) * self.u_i_info
            )
            raw_leg = self.eta_post.unsqueeze(1) * direction.unsqueeze(1) * e_mag * self.u_i_info
            ltp_b = torch.clamp(1.0 - self.u_i_info / 10.0, min=0.0)
            du_leg = torch.where(raw_leg > 0.0, raw_leg * ltp_b, raw_leg) - (self.eta_post * 0.02).unsqueeze(1) * self.u_i_info

            pm = self.plasticity_mode_id.unsqueeze(1)
            du = torch.where(pm == 1, du_ec, torch.where(pm == 2, du_rh, du_leg))
            has_lr = ((self.eta_post > 0.0) | ((self.plasticity_mode_id == 1) & (self.lr_error > 0.0))).unsqueeze(1)
            new_w = torch.clamp(self.u_i_info + du, self.w_min.unsqueeze(1), self.w_max.unsqueeze(1))
            self.u_i_info = torch.where(active_syn & has_lr, new_w, self.u_i_info)

            if enable_retrograde:
                nz_retro = torch.nonzero(active_syn & (self.syn_src_term >= 0), as_tuple=False)
                if nz_retro.numel() > 0:
                    for ni_t, si_t in nz_retro.tolist():
                        tf = int(self.syn_src_term[ni_t, si_t].item())
                        d_val = float(direction[ni_t].item())
                        ei = float(e_info[ni_t, si_t].item()) * d_val
                        em0 = float(self.buf_mod[ni_t, si_t, 0].item()) * d_val
                        em1 = float(self.buf_mod[ni_t, si_t, 1].item()) * d_val
                        tslot = (tick + 1) % self.wheel_size
                        self.retro_wheel[tslot].append((tf, ei, em0, em1))

        # 7. Emit axonal spike events along outgoing graph edges for neurons that fired at `tick`
        fired_idx = torch.nonzero(will_fire, as_tuple=False).squeeze(1).tolist()
        for src_n in fired_idx:
            for tf, dst_n, dst_s, d_val in self.edges_by_src[src_n]:
                tslot = (tick + d_val) % self.wheel_size
                self.pre_wheel[tslot].append((tf, self.u_o_info[tf], dst_n, dst_s))

        return self.S.clone(), self.O.clone()

    # =========================================================================
    # Mode B: Unified Batched Single-Clock Brain Graph Simulation
    # =========================================================================
    def connect_regions(
        self,
        src: str,
        dst: str,
        weight: torch.Tensor,
        *,
        kind: str = "exc",
        mod_channel: int = 0,
    ) -> None:
        """Install directed synaptic projection W[src, dst] into the unified connectome."""
        s0, s1 = self.slices[src], self.slices[dst]
        w_d = weight.to(device=self.device, dtype=torch.float32)
        if kind == "exc":
            self.W_exc[s0, s1] = w_d
        elif kind == "inh":
            self.W_inh[s0, s1] = w_d
        elif kind == "apical":
            self.W_apical[s0, s1] = w_d
        elif kind == "mod":
            self.W_mod[s0, s1, int(mod_channel)] = w_d
        else:
            raise ValueError(f"Unknown projection kind: {kind}")

    def set_region_k_wta(self, region: str, k: int) -> None:
        if int(k) > 0:
            self.kwta_regions[region] = int(k)
        else:
            self.kwta_regions.pop(region, None)

    @torch.no_grad()
    def init_state(self, batch_size: int) -> Dict[str, Any]:
        """Allocate ONE flat batched connectome state dict spanning all 0..N-1 neurons."""
        B = int(batch_size)
        st: Dict[str, Any] = {
            "S": torch.zeros((B, self.N), dtype=torch.float32, device=self.device),
            "O": torch.zeros((B, self.N), dtype=torch.float32, device=self.device),
            "t_last_fire": torch.full((B, self.N), -1e9, dtype=torch.float32, device=self.device),
            "a_sfa": torch.zeros((B, self.N), dtype=torch.float32, device=self.device),
            "z_syn": torch.zeros((B, self.N), dtype=torch.float32, device=self.device),
            "V_apical": torch.zeros((B, self.N), dtype=torch.float32, device=self.device),
            "M_vector": torch.zeros((B, self.N, 2), dtype=torch.float32, device=self.device),
            "I_inh_region": torch.zeros((B, max(1, self.R)), dtype=torch.float32, device=self.device),
        }
        if self._cog_spec is not None:
            K = int(self._cog_spec["K"])
            A = int(self._cog_spec["A"])
            sl_ph = self.slices["phase"]
            st["z_syn"][:, sl_ph].view(B, 4)[:, 3] = 1.0
            st["u_stp"] = torch.full((B, K, A), 0.10, dtype=torch.float32, device=self.device)
            st["x_stp"] = torch.ones((B, K, A), dtype=torch.float32, device=self.device)
            st["V_prox"] = torch.zeros((B, 1, A), dtype=torch.float32, device=self.device)
            st["V_dist"] = torch.zeros((B, K, A), dtype=torch.float32, device=self.device)
            st["d_ph_3"] = torch.zeros((B, 3), dtype=torch.float32, device=self.device)
            st["ph_acc_3"] = torch.zeros((B, 3), dtype=torch.float32, device=self.device)
            st["d_ph_6"] = torch.zeros((B, 6), dtype=torch.float32, device=self.device)
            st["ph_acc_6"] = torch.zeros((B, 6), dtype=torch.float32, device=self.device)
        return st

    def configure_cognitive_microcircuit(
        self,
        *,
        n_assemblies: int,
        n_wm_slots: int,
        k_pfc_pools: int,
        pfc_pool_size: int,
        calibrated_spiking: bool,
        nmda_noise_floor: float,
        rel_lat_inh: float,
        scale_d: float,
        p_cap: float,
    ) -> None:
        """Install cognitive regional projections & Stage-3 compartmental wiring directly inside PAULAConnectome."""
        A = int(n_assemblies)
        K = int(n_wm_slots)
        K_p = int(k_pfc_pools)
        P_sz = int(pfc_pool_size)

        w_sh = torch.zeros((4, 4), dtype=torch.float32, device=self.device)
        for p in range(4):
            w_sh[p, (p + 1) % 4] = 1.0
        rel_p3 = (
            torch.tensor([1, 2, 2], dtype=torch.long, device=self.device),
            torch.tensor([0, 0, 1], dtype=torch.long, device=self.device),
        )
        rel_p6 = (
            torch.tensor([1, 2, 2, 3, 3, 3], dtype=torch.long, device=self.device),
            torch.tensor([0, 0, 1, 0, 1, 2], dtype=torch.long, device=self.device),
        )

        # Wire PFC mutual attractor pools & ACC -> PFC neuromodulation inside connectome graph
        w_pfc_exc = torch.zeros((K_p * P_sz, K_p * P_sz), dtype=torch.float32, device=self.device)
        w_pfc_inh = torch.zeros((K_p * P_sz, K_p * P_sz), dtype=torch.float32, device=self.device)
        for p1 in range(K_p):
            for p2 in range(K_p):
                s1 = slice(p1 * P_sz, (p1 + 1) * P_sz)
                s2 = slice(p2 * P_sz, (p2 + 1) * P_sz)
                if p1 == p2:
                    w_pfc_exc[s1, s2] = 0.65 / float(max(1, P_sz))
                else:
                    w_pfc_inh[s1, s2] = 0.90 / float(max(1, P_sz))
        self.connect_regions("pfc", "pfc", w_pfc_exc, kind="exc")
        self.connect_regions("pfc", "pfc", w_pfc_inh, kind="inh")

        # Continuous ACC -> PFC stress neuromodulation via W_mod[:, :, 0]
        w_acc_mod = 2.60 if calibrated_spiking else 2.20
        for r_acc, n_acc in (("acc_pos_3", 3), ("acc_neg_3", 3), ("acc_pos_6", 6), ("acc_neg_6", 6)):
            if r_acc in self.slices:
                self.connect_regions(
                    r_acc,
                    "pfc",
                    torch.full((n_acc, K_p * P_sz), w_acc_mod, dtype=torch.float32, device=self.device),
                    kind="mod",
                    mod_channel=0,
                )

        # Wire intra-relational lateral inhibition inside rel_3 / rel_6
        for r_rel, n_r in (("rel_3", 3), ("rel_6", 6)):
            if r_rel in self.slices and bool(calibrated_spiking):
                w_ri = float(rel_lat_inh) * (1.0 - torch.eye(n_r, dtype=torch.float32, device=self.device))
                self.connect_regions(r_rel, r_rel, w_ri, kind="inh")

        # Configure PFC neuromodulatory SFA sensitivity & threshold gain
        sl_pfc = self.slices["pfc"]
        self.gamma[sl_pfc] = torch.tensor([0.94, 0.94], dtype=torch.float32, device=self.device)
        self.sfa_base_scale[sl_pfc] = 0.20
        self.sfa_mod_gain[sl_pfc, 0] = 2.40
        self.w_r[sl_pfc, 0] = -0.12
        self.w_b[sl_pfc, 0] = -0.12
        self.clamp_max_s[sl_pfc] = 4.0

        self._cog_spec = {
            "A": A,
            "K": K,
            "K_p": K_p,
            "P_sz": P_sz,
            "W_phase_shift": w_sh,
            "rel_p3": rel_p3,
            "rel_p6": rel_p6,
            "calibrated_spiking": bool(calibrated_spiking),
            "nmda_noise_floor": float(nmda_noise_floor),
            "rel_lat_inh": float(rel_lat_inh),
            "scale_d": float(scale_d),
            "p_cap": float(p_cap),
        }

    @torch.no_grad()
    def step_cognitive_tick(
        self,
        st: Dict[str, Any],
        current_tick: int,
        sym_t: torch.Tensor,
        on_t: torch.Tensor,
        *,
        n_rel: int,
        pred_base: torch.Tensor,
        wm_slot_mask: torch.Tensor,
        lesion_mode: Optional[str] = None,
        pfc_tonic: float = 0.0,
    ) -> torch.Tensor:
        """Advance unified Stage-3 + PFC PAULAConnectome by one global tick from external sensory inputs."""
        spec = self._cog_spec
        assert spec is not None
        B = int(st["S"].shape[0])
        K = int(spec["K"])
        A = int(spec["A"])
        nr = int(n_rel)
        cal = bool(spec["calibrated_spiking"])

        sl_ph = self.slices["phase"]
        sl_wm = self.slices["wm"]
        sl_co = self.slices["coinc"]
        sl_rel = self.slices[f"rel_{nr}"]
        sl_ap = self.slices[f"acc_pos_{nr}"]
        sl_an = self.slices[f"acc_neg_{nr}"]
        sl_pfc = self.slices["pfc"]

        # Read previous connectome compartment states for internal circuit coupling
        z_ph_prev = st["z_syn"][:, sl_ph]
        z_wm = st["z_syn"][:, sl_wm].view(B, K, A)
        z_rel = st["z_syn"][:, sl_rel]
        O_wm_prev = st["O"][:, sl_wm].view(B, K, A)
        O_D_prev = st["O"][:, sl_co].view(B, K, A)
        ph_idx, sl_idx = spec["rel_p3"] if nr == 3 else spec["rel_p6"]

        I_ext = torch.zeros((B, self.N), dtype=torch.float32, device=self.device)
        reset_mask = torch.zeros((B, self.N), dtype=torch.float32, device=self.device)

        # 1. PhaseRing drive
        I_shift = 3.2 * on_t * (z_ph_prev @ spec["W_phase_shift"])
        I_self = (1.0 - on_t) * 1.15 * z_ph_prev
        I_ext[:, sl_ph] = (I_shift + I_self) / 0.30
        reset_mask[:, sl_ph] = 0.90 * on_t

        # 2. Working Memory drive + Mongillo STP
        z_slot = z_ph_prev[:, :K].unsqueeze(-1)
        theta_t = 0.5 * (1.0 + float(np.sin(2.0 * np.pi * float(current_tick) / 4.0)))
        u_stp, x_stp = st["u_stp"], st["x_stp"]
        I_write = 1.85 * z_slot * sym_t.unsqueeze(1)
        I_maint = 1.75 * u_stp * x_stp * z_wm + 0.95 * theta_t * torch.relu(u_stp - 0.15)
        I_inh_wm = 0.60 * I_maint.mean(dim=-1, keepdim=True)
        I_ext[:, sl_wm] = (I_write + torch.clamp(I_maint - I_inh_wm, min=0.0)).reshape(B, K * A)

        # 3. 2-Compartment Dendritic NMDA Coincidence
        if cal:
            on_3d = on_t.unsqueeze(-1)
            V_prox = 0.72 * (1.0 - 0.95 * on_3d) * st["V_prox"] + 0.28 * 1.65 * sym_t.unsqueeze(1)
            reset_mask[:, sl_co] = 0.95 * on_t
        else:
            V_prox = 0.72 * st["V_prox"] + 0.28 * 1.65 * sym_t.unsqueeze(1)
        V_dist = 0.80 * st["V_dist"] + 0.20 * 2.50 * O_wm_prev
        st["V_prox"] = V_prox
        st["V_dist"] = V_dist
        non_write = torch.clamp(1.0 - 2.5 * z_slot, min=0.0)
        if lesion_mode in ("no_nmda_coinc", "no_rel", "no_trans_plasticity"):
            I_nmda = torch.zeros_like(V_dist)
        else:
            I_nmda = 2.2 * torch.sigmoid(14.0 * (V_prox - 0.20)) * torch.sigmoid(14.0 * (V_dist - 0.14)) * non_write
        I_ext[:, sl_co] = (I_nmda - 0.24).reshape(B, K * A)

        # 4. Relational pool R_pool
        ph_gate = z_ph_prev[:, ph_idx]
        d_sum = O_D_prev.sum(dim=2)[:, sl_idx]
        d_ph_k = f"d_ph_{nr}"
        ph_acc_k = f"ph_acc_{nr}"
        if cal:
            d_eff = torch.relu(d_sum - float(spec["nmda_noise_floor"])) * float(spec["scale_d"])
            i_raw = 1.60 * ph_gate * d_eff
            i_lat = float(spec["rel_lat_inh"]) * (i_raw.sum(dim=1, keepdim=True) - i_raw)
            I_ext[:, sl_rel] = torch.clamp(i_raw - i_lat, min=0.0) - 0.12
            reset_mask[:, sl_rel] = 0.90 * on_t
            d_ph = 0.76 * (1.0 - 0.90 * on_t) * st[d_ph_k] + 0.24 * ph_gate
            ph_acc = torch.clamp(0.75 * (1.0 - 0.90 * on_t) * st[ph_acc_k] + 0.85 * torch.relu(d_ph - 0.34), 0.0, 1.0)
            st[d_ph_k] = d_ph
            st[ph_acc_k] = ph_acc
        else:
            I_ext[:, sl_rel] = 0.55 * ph_gate * d_sum
            st[ph_acc_k] = 0.80 * st[ph_acc_k] + 0.20 * (1.25 * ph_gate)

        # 5. ACC_err mismatch neurons
        ph_acc_cur = st[ph_acc_k]
        if lesion_mode == "no_rel":
            I_pos = torch.zeros_like(z_rel)
            I_neg = torch.zeros_like(z_rel)
        elif cal:
            pred_dyn = pred_base * ph_acc_cur
            err = z_rel - pred_dyn
            I_pos = 3.2 * ph_acc_cur * torch.relu(err - 0.06)
            I_neg = 3.2 * ph_acc_cur * torch.relu(-err - 0.06)
        else:
            I_pos = 1.8 * ph_gate * torch.relu(z_rel - pred_base)
            I_neg = 1.8 * ph_gate * torch.relu(pred_base - z_rel)
        if cal:
            I_ext[:, sl_ap] = I_pos - 0.90 * I_neg - 0.04
            I_ext[:, sl_an] = I_neg - 0.90 * I_pos - 0.04
            reset_mask[:, sl_ap] = 0.90 * on_t
            reset_mask[:, sl_an] = 0.90 * on_t
        else:
            I_ext[:, sl_ap] = I_pos - 0.08
            I_ext[:, sl_an] = I_neg - 0.08

        # 6. PFC tonic bias (recurrent excitation, mutual pool inhibition, and W_mod stress handled by connectome)
        if pfc_tonic > 0.0:
            I_ext[:, sl_pfc] = float(pfc_tonic)

        # Suppress z_trace overwrite for cognitive slices (we use tailored cognitive compartment trace decays below)
        saved_z = st["z_syn"].clone()
        O_all = self.step_tick(
            st,
            current_tick,
            I_ext=I_ext,
            reset_mask=reset_mask,
            disable_apical=True,
            disable_mod=(lesion_mode == "no_acc_m_stress"),
        )

        # Apply exact cognitive slot masks & trace filters back onto unified state
        O_ph = O_all[:, sl_ph]
        st["z_syn"][:, sl_ph] = 0.76 * (1.0 - 0.90 * on_t) * saved_z[:, sl_ph] + 0.55 * O_ph

        O_wm = O_all[:, sl_wm].view(B, K, A) * wm_slot_mask
        st["O"][:, sl_wm] = O_wm.reshape(B, K * A)
        st["u_stp"] = torch.clamp(0.985 * u_stp + 0.015 * 0.10 + 0.35 * (1.0 - u_stp) * O_wm, 0.05, 0.98)
        st["x_stp"] = torch.clamp(0.88 * x_stp + 0.12 * 1.0 - 0.14 * u_stp * x_stp * O_wm, 0.10, 1.0)
        st["z_syn"][:, sl_wm] = (0.72 * saved_z[:, sl_wm].view(B, K, A) + 0.45 * O_wm).reshape(B, K * A)

        O_rel = O_all[:, sl_rel]
        if cal:
            st["z_syn"][:, sl_rel] = torch.clamp(0.94 * (1.0 - 0.90 * on_t) * saved_z[:, sl_rel] + 0.85 * O_rel, 0.0, 0.85)
        else:
            st["z_syn"][:, sl_rel] = 0.80 * saved_z[:, sl_rel] + 0.20 * (2.0 * O_rel)

        return O_all

    @torch.no_grad()
    def step_tick(
        self,
        state: Dict[str, Any],
        current_tick: int,
        *,
        I_ext: Optional[torch.Tensor] = None,
        I_inh_ext: Optional[torch.Tensor] = None,
        reset_mask: Optional[torch.Tensor] = None,
        rec_scale: Optional[torch.Tensor] = None,
        W_exc_override: Optional[torch.Tensor] = None,
        disable_apical: bool = False,
        disable_mod: bool = False,
        k_est_by_region: Optional[torch.Tensor] = None,
        update_homeo_f_avg: bool = False,
    ) -> torch.Tensor:
        """Advance ALL N neurons across ALL regions simultaneously on ONE global clock."""
        B = int(state["S"].shape[0])

        # 1. Axonal synaptic trace & centering (per neuron on unified graph)
        z_prev = state["z_syn"]
        z_new = self.z_decay.unsqueeze(0) * z_prev + state["O"]
        state["z_syn"] = z_new
        src_act = torch.where(self.use_z_trace.unsqueeze(0), z_new, state["O"])

        if bool(self.center_f_avg.any().item()):
            k_reg = k_est_by_region if k_est_by_region is not None else torch.clamp(
                (self.F_avg.unsqueeze(1) * self._region_onehot).sum(dim=0), min=1.0
            )
            reg_src_sum = src_act @ self._region_onehot  # [B, R]
            norm_src_sum = reg_src_sum / torch.clamp(k_reg.unsqueeze(0), min=1.0)
            src_shift = self.F_avg.unsqueeze(0) * (norm_src_sum @ self._region_onehot.T)
            src_act = torch.where(self.center_f_avg.unsqueeze(0), src_act - src_shift, src_act)

        # 2. Apical NMDA compartment & Neuromodulatory M_vector updated directly via W_apical & W_mod
        if disable_apical:
            v_ap = torch.zeros_like(state["V_apical"])
        else:
            v_ap = torch.clamp(
                self.apical_decay.unsqueeze(0) * state["V_apical"] + (state["O"] @ self.W_apical),
                0.0,
                1.0,
            )
            state["V_apical"] = v_ap

        if disable_mod:
            state["M_vector"].zero_()
        else:
            for k in (0, 1):
                m_drv = state["O"] @ self.W_mod[:, :, k]
                gk = self.gamma[:, k].unsqueeze(0)
                state["M_vector"][:, :, k] = gk * state["M_vector"][:, :, k] + (1.0 - gk) * m_drv

        # 3. Excitatory & inhibitory connectome synaptic currents (local recurrent trace intra-region; axonal O inter-region)
        w_ex = W_exc_override if W_exc_override is not None else self.W_exc
        I_exc = (src_act @ (w_ex * self._intra_region_mask)) + (state["O"] @ (w_ex * self._inter_region_mask))
        if rec_scale is not None:
            I_exc = I_exc * rec_scale
        if bool((self.apical_mod_gain != 0.0).any().item()):
            ap_g = self.apical_mod_gain.unsqueeze(0) * v_ap
            I_exc = torch.relu(I_exc) * (1.0 + ap_g) - torch.relu(-I_exc)

        src_inh = torch.where(self.use_z_trace.unsqueeze(0), z_new, state["O"])
        I_inh_syn = src_inh @ self.W_inh
        I_t = I_exc - I_inh_syn
        if I_ext is not None:
            I_t = I_t + I_ext
        if I_inh_ext is not None:
            I_t = I_t - I_inh_ext

        # 4. SFA & neuromodulatory SFA gain (M_vector -> SFA destabilization)
        if bool(self.sfa_enabled.any().item()):
            state["a_sfa"] = self.sfa_decay.unsqueeze(0) * state["a_sfa"] + self.sfa_inc.unsqueeze(0) * state["O"]

        if reset_mask is not None:
            state["S"] = state["S"] * (1.0 - reset_mask)

        # 5. Regional PV Basket E-I shunting + Model-H integration
        if bool(self.ei_shunting.any().item()):
            denom_reg = k_est_by_region if k_est_by_region is not None else self._region_sizes
            inh_sig_r = (state["O"] @ self._region_onehot) / torch.clamp(denom_reg.unsqueeze(0), min=1.0)
            beta_r = self._region_beta_inh.unsqueeze(0)
            state["I_inh_region"] = beta_r * state["I_inh_region"] + (1.0 - beta_r) * inh_sig_r
            neuron_inh = state["I_inh_region"] @ self._region_onehot.T
            leak = torch.where(self.ei_shunting.unsqueeze(0), 1.0 + self.g_shunt.unsqueeze(0) * neuron_inh, torch.ones_like(neuron_inh))
            inh_sub = torch.where(self.ei_shunting.unsqueeze(0), self.w_lat_inh.unsqueeze(0) * neuron_inh, torch.zeros_like(neuron_inh))
            S_next = state["S"] + self.inv_lambda.unsqueeze(0) * (-leak * state["S"] + I_t) - inh_sub
        else:
            S_next = state["S"] + self.inv_lambda.unsqueeze(0) * (-state["S"] + I_t)
        state["S"] = torch.clamp(S_next, self.clamp_min_s.unsqueeze(0), self.clamp_max_s.unsqueeze(0))

        # 6. Dynamic thresholds + Homeostasis + Neuromodulated SFA + Firing
        r_vec = torch.where(
            self.homeostatic_r,
            torch.clamp(self.r_base + self.k_homeo * (self.F_avg - self.f_target), min=0.02, max=5.0),
            self.r_base,
        )
        r_vec = (r_vec.unsqueeze(0) + (state["M_vector"] * self.w_r.unsqueeze(0)).sum(dim=2))
        b_vec = r_vec + torch.clamp(self.b_base - self.r_base, min=0.0).unsqueeze(0)
        b_vec = b_vec + (state["M_vector"] * self.w_b.unsqueeze(0)).sum(dim=2)

        if bool(self.sfa_enabled.any().item()):
            sfa_g = self.sfa_base_scale.unsqueeze(0) + (state["M_vector"] * self.sfa_mod_gain.unsqueeze(0)).sum(dim=2)
            a_eff = torch.where(self.sfa_enabled.unsqueeze(0), state["a_sfa"] * sfa_g, torch.zeros_like(state["a_sfa"]))
            r_tick = r_vec + a_eff
            b_tick = b_vec + a_eff
        else:
            r_tick = r_vec
            b_tick = b_vec

        dt_fire = float(current_tick) - state["t_last_fire"]
        c_f = self.c.to(torch.float32).unsqueeze(0)
        thresh = torch.where(dt_fire <= c_f, b_tick, r_tick)
        fired = (state["S"] >= thresh) & (dt_fire >= c_f)

        if self.kwta_regions:
            for rname, kw in self.kwta_regions.items():
                sl = self.slices[rname]
                f_reg = fired[:, sl]
                if kw == 1 and bool((f_reg.sum(dim=1) > 1).any().item()):
                    s_win = state["S"][:, sl].masked_fill(~f_reg, -1e9)
                    top1 = s_win.argmax(dim=1, keepdim=True)
                    f_reg.copy_(f_reg & torch.zeros_like(f_reg).scatter_(1, top1, True))
                elif kw > 1 and bool((f_reg.sum(dim=1) > kw).any().item()):
                    for bi in range(B):
                        if int(f_reg[bi].sum().item()) > kw:
                            idx_f = torch.nonzero(f_reg[bi], as_tuple=False).squeeze(1)
                            keep = torch.topk(state["S"][bi, sl][idx_f] - thresh[bi, sl][idx_f], k=kw, largest=True).indices
                            f_reg[bi].zero_()
                            f_reg[bi, idx_f[keep]] = True

        O_cur = torch.where(fired, self.p.unsqueeze(0), torch.zeros_like(state["S"]))
        state["S"] = torch.where(fired, torch.zeros_like(state["S"]), state["S"])
        state["t_last_fire"] = torch.where(fired, torch.full_like(state["t_last_fire"], float(current_tick)), state["t_last_fire"])
        state["O"] = O_cur
        if update_homeo_f_avg:
            self.F_avg = self.beta_avg * self.F_avg + (1.0 - self.beta_avg) * O_cur.mean(dim=0)
        return O_cur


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
        ro_cfg.sfa_resonant = False
        ro_cfg.retro_rms_norm = False
        ro_cfg.ro_scale_norm = False
        ro_cfg.dendritic_kwta_frac = 0.0
        ro_cfg.local_pred_aux_weight = 0.0
        ro_cfg.wake_pred_observer = False
        ro_cfg.kp_rms_matched = self.cfg.kp_rms_matched
        ro_cfg.hlop_subspace_dim = 0
        ro_cfg.hlop_online_streaming = False
        ro_cfg.ro_cosine_homeo = self.cfg.ro_cosine_homeo
        ro_cfg.recurrent_ei = False
        ro_cfg.n_branches = 1
        ro_cfg.dendritic_nonlin = "none"
        ro_cfg.dendritic_decay = 0.0
        ro_cfg.dendritic_decay_vec = None
        ro_cfg.branch_kwta_k = 0
        ro_cfg.dendritic_surprise_gating = False
        ro_cfg.neuron_consolidation = False
        ro_cfg.novelty_recruit_bonus = 0.0
        ro_cfg.lpl_aux_weight = 0.0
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
        self.decorrelator: Optional[OnlineEIDecorrelator] = (
            OnlineEIDecorrelator(
                ro_in_dim,
                eta=float(self.cfg.eta_decorr),
                alpha=float(self.cfg.alpha_decorr),
                device=self.device,
            )
            if self.cfg.online_ei_decorr
            else None
        )
        self.last_hidden_m_mag: float = 0.0
        self._ema_batch_novelty: float = 0.0
        self._stream_step: int = 0
        self.auto_trigger_steps: List[int] = []
        self._lcne_prev_burst: bool = True
        self._acc_err_drive: Optional[torch.Tensor] = None

        conn_regions: List[Tuple[str, int, PAULASpikingConfig]] = []
        for idx, h_lyr in enumerate(self.hidden_layers):
            h_conn_cfg = PAULASpikingConfig(**vars(h_lyr.cfg))
            h_conn_cfg.gamma = (0.85, 0.85)
            h_conn_cfg.use_rust_kernel = False
            conn_regions.append((f"hidden_{idx}", h_lyr.out_dim, h_conn_cfg))
        ro_conn_cfg = PAULASpikingConfig(**vars(self.readout_layer.cfg))
        ro_conn_cfg.use_rust_kernel = False
        conn_regions.append(("readout", self.num_classes, ro_conn_cfg))

        self._has_lcne_slice = bool(self.cfg.hlop_online_streaming or self.cfg.auto_sleep_enabled)
        if self._has_lcne_slice:
            acc_err_cfg = PAULASpikingConfig(
                lambda_param=1.0,
                r_base=0.52,
                b_base=0.52,
                c=1,
                max_delay=0,
                homeostatic_r=False,
                ei_shunting=False,
                sfa_enabled=False,
                n_branches=1,
                use_rust_kernel=False,
            )
            lcne_cfg = PAULASpikingConfig(
                lambda_param=3.5,
                r_base=0.58,
                b_base=0.72,
                c=2,
                max_delay=0,
                homeostatic_r=False,
                ei_shunting=False,
                sfa_enabled=True,
                sfa_inc=0.22,
                sfa_decay=0.88,
                n_branches=1,
                use_rust_kernel=False,
            )
            conn_regions.append(("acc_err", self.num_classes, acc_err_cfg))
            conn_regions.append(("lcne", 8, lcne_cfg))

        self.connectome = PAULAConnectome(
            conn_regions,
            seed=self.seed + 991,
            device=self.device,
        )
        if self._has_lcne_slice:
            self.connectome.connect_regions(
                "acc_err",
                "lcne",
                torch.ones((self.num_classes, 8), dtype=torch.float32, device=self.device),
                kind="exc",
            )
            for idx, h_lyr in enumerate(self.hidden_layers):
                self.connectome.connect_regions(
                    "lcne",
                    f"hidden_{idx}",
                    torch.full((8, h_lyr.out_dim), 1.0 / 8.0, dtype=torch.float32, device=self.device),
                    kind="mod",
                    mod_channel=0,
                )
            self._acc_err_drive = torch.zeros((1, self.num_classes), dtype=torch.float32, device=self.device)
            self._acc_err_drive[:, 0] = 1.0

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
        nov_sig = (
            torch.tensor(self._ema_batch_novelty, dtype=torch.float32, device=self.device)
            if (training and float(self.cfg.novelty_recruit_bonus) > 0.0)
            else None
        )
        for layer in self.hidden_layers:
            out = layer.forward_sequence(
                cur,
                record_traces=record_traces,
                update_homeo_f_avg=update_homeostasis,
                training=training,
                novelty_signal=nov_sig,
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
            if self.decorrelator is not None:
                ro_feat = self.decorrelator.transform(ro_feat, update=training)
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
            elif self.cfg.ro_cosine_homeo:
                ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                w_ro_u = w_ro / torch.clamp(w_ro.norm(dim=0, keepdim=True), min=1e-6)
                V_ro = float(self.cfg.ro_cosine_gain) * (ro_feat @ w_ro_u)
            else:
                if self.cfg.ro_scale_norm:
                    ro_feat = ro_feat * float(np.sqrt(1536.0 / float(max(1, ro_feat.shape[1]))))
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
            if float(cfg.novelty_recruit_bonus) > 0.0:
                nov_now = float(torch.clamp(1.0 - V_ro.max(dim=1).values, 0.0, 1.0).mean().item())
                self._ema_batch_novelty = 0.70 * self._ema_batch_novelty + 0.30 * nov_now
            delta_ro = torch.where(
                y_oh > 0.5,
                torch.relu(1.0 - V_ro),
                -float(cfg.cil_neg_scale) * torch.relu(V_ro - float(cfg.cil_comp_thresh)),
            )
            if cfg.metaplastic_consolidation:
                col_plast = self.readout_layer.u_i_plast.mean(dim=0, keepdim=True)
                beta_c = float(cfg.beta_col_shield) if cfg.cil_drift_free else float(cfg.beta_consol)
                col_shield = 1.0 / (1.0 + beta_c * col_plast)
                if cfg.cil_drift_free:
                    col_shield = col_shield * col_shield
                delta_ro = torch.where(delta_ro < 0.0, delta_ro * col_shield, delta_ro)
        else:
            probs = torch.softmax(V_ro / max(1e-4, float(cfg.ro_temp)), dim=1)
            if float(cfg.ro_label_smooth) > 0.0:
                eps_ls = min(0.5, max(0.0, float(cfg.ro_label_smooth)))
                y_tgt = (1.0 - eps_ls) * y_oh + eps_ls / float(max(1, self.num_classes))
                delta_ro = y_tgt - probs
            else:
                delta_ro = y_oh - probs  # [B, C] -> M_reward = relu(delta), M_stress = relu(-delta)

        # Boundary-free single-clock PAULAConnectome ACC -> LC-NE -> M_vector -> continuous STC HLOP
        if self._has_lcne_slice and self._acc_err_drive is not None:
            B_cur = int(X_batch.shape[0])
            if int(self._acc_err_drive.shape[0]) != B_cur:
                acc_in = self._acc_err_drive.mean(dim=0, keepdim=True).expand(B_cur, -1)
            else:
                acc_in = self._acc_err_drive
            sl_acc = self.connectome.slices["acc_err"]
            st_conn = self.connectome.init_state(B_cur)
            I_ext_c = torch.zeros((B_cur, self.connectome.N), dtype=torch.float32, device=self.device)
            I_ext_c[:, sl_acc] = acc_in
            # Step entire connectome on the exact same T-tick clock (acc_err -> lcne -> W_mod -> hidden M_vector)
            for t_c in range(T_len):
                self.connectome.step_tick(st_conn, t_c, I_ext=I_ext_c)

            if self.hidden_layers:
                sl_h0 = self.connectome.slices["hidden_0"]
                m_ne_burst = float(st_conn["M_vector"][:, sl_h0, 0].mean().item())
            else:
                sl_lc = self.connectome.slices["lcne"]
                m_ne_burst = float(st_conn["O"][:, sl_lc].mean().item())

            # Feed continuous neuromodulatory burst directly from hidden M_vector into STC HLOP (zero if-triggers)
            if cfg.hlop_online_streaming:
                cur_in_hlop = X_batch.to(device=self.device, dtype=torch.float32)
                for h_idx, h_lyr in enumerate(self.hidden_layers):
                    h_seq_in = cur_in_hlop if h_idx == 0 else outs[h_idx - 1]["O_seq"]
                    h_lyr.step_hlop_stc_neuromod(h_seq_in, m_ne_burst)

            # Update causal ACC error trace for next trial & log burst-onset telemetry
            self._acc_err_drive = torch.where(y_oh > 0.5, torch.relu(delta_ro), torch.zeros_like(delta_ro))
            is_burst = m_ne_burst > 0.05
            if is_burst and (not self._lcne_prev_burst):
                self.auto_trigger_steps.append(int(self._stream_step))
            self._lcne_prev_burst = is_burst
            self._stream_step += 1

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

                if cfg.retro_rms_norm:
                    rms_m = torch.sqrt(torch.mean(mod_seq * mod_seq)) + 1e-8
                    mod_seq = mod_seq * (float(cfg.retro_target_rms) / rms_m)

                # Local dendritic predictive coding auxiliary E_dir on hidden layer idx (RMS-matched)
                if (float(cfg.local_pred_aux_weight) > 0.0 or cfg.wake_pred_observer) and h_layer.W_pred_aux is not None and T_len > 1:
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
                    if float(cfg.local_pred_aux_weight) > 0.0 and h_layer.R_pred_aux is not None:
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
                    if cfg.cil_ro_hid_shield and self.hidden_layers:
                        u_hid = torch.clamp(self.hidden_layers[-1].u_neuron_plast, min=0.0)
                        if u_hid.numel() * max(1, self.n_ro_windows) == ro_feat.shape[1]:
                            u_tiled = u_hid.repeat(max(1, self.n_ro_windows))
                            u_norm = torch.clamp(u_tiled / 10.0, max=1.0)
                            seen_c = (self.readout_layer.u_i_plast.mean(dim=0) > 0.05).to(torch.float32)
                            old_seen_c = seen_c * torch.clamp(1.0 - y_oh.mean(dim=0), min=0.0, max=1.0)
                            imp_ro = imp_ro + 0.25 * (torch.abs(ro_feat).mean(dim=0) * u_norm).unsqueeze(1) * old_seen_c.unsqueeze(0)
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
                if cfg.kp_rms_matched:
                    sw = lyr.last_step_w if lyr.last_step_w is not None else gw
                    if sw.shape[1] != lyr.out_dim and lyr.n_branches > 1 and sw.shape[1] == lyr.n_comp:
                        sw = sw.view(lyr.in_dim, lyr.out_dim, lyr.n_branches).mean(dim=2)
                    lr_kp = (float(cfg.eta_ro) if lyr is self.readout_layer else float(cfg.eta_post)) * lrs
                    wd_kp = float(cfg.wd_ro) if lyr is self.readout_layer else float(cfg.rh_decay)
                    lyr.u_i_retro = torch.clamp(
                        lyr.u_i_retro + lr_kp * (sw - wd_kp * lyr.u_i_retro),
                        float(cfg.w_min),
                        float(cfg.w_max),
                    )
                else:
                    lyr.u_i_retro = torch.clamp(
                        lyr.u_i_retro + float(cfg.eta_kp) * lrs * (gw - float(cfg.wd_kp) * lyr.u_i_retro),
                        float(cfg.w_min),
                        float(cfg.w_max),
                    )

        if cfg.ro_cosine_homeo and (not cfg.cil_mode) and self.n_ro_windows > 1:
            tgt_norm = 0.5 * float(np.sqrt(float(max(1, self.readout_layer.in_dim))))
            cn = self.readout_layer.u_i_info.norm(dim=0, keepdim=True)
            self.readout_layer.u_i_info = torch.where(
                cn > 1e-6,
                self.readout_layer.u_i_info * (tgt_norm / torch.clamp(cn, min=1e-6)),
                self.readout_layer.u_i_info,
            )
            if cfg.retrograde_credit == "kolen_pollack_retro" and cfg.kp_rms_matched:
                rn = self.readout_layer.u_i_retro.norm(dim=0, keepdim=True)
                self.readout_layer.u_i_retro = torch.where(
                    rn > 1e-6,
                    self.readout_layer.u_i_retro * (tgt_norm / torch.clamp(rn, min=1e-6)),
                    self.readout_layer.u_i_retro,
                )

        if cfg.hlop_online_streaming and self.hidden_layers:
            x_in_hl = X_batch.to(device=self.device, dtype=torch.float32)
            for idx_hl, h_lyr in enumerate(self.hidden_layers):
                cur_hl = x_in_hl if idx_hl == 0 else outs[idx_hl - 1]["O_seq"]
                h_lyr.step_hlop_working_online(cur_hl)

        self.last_hidden_m_mag = m_mag
        acc = float((V_ro.argmax(dim=1) == yb).float().mean().item())
        return {"acc": acc, "spikes": sp, "hidden_m": m_mag}

    @torch.no_grad()
    def sleep_replay_consolidation(
        self,
        *,
        mode: str = "readout_src",
        n_steps: int = 40,
        batch_size: int = 32,
        noise_std: float = 0.25,
        lr_sleep_ro: float = 0.008,
        lr_sleep_hid: float = 0.002,
        T_dream: int = 50,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Offline zero-raw-data Sleep-Replay Consolidation (SRC) over consolidated attractors."""
        cfg = self.cfg
        seen_mask = self.readout_layer.u_i_plast.mean(dim=0) > 0.05
        seen_ids = torch.nonzero(seen_mask, as_tuple=False).squeeze(1)
        if seen_ids.numel() < 2:
            return {"replayed_classes": float(int(seen_ids.numel())), "mean_margin": 0.0}

        eff_mode = str(mode)
        if eff_mode == "generative_src" and (
            not self.hidden_layers
            or self.hidden_layers[0].W_pred_aux is None
            or self.multiscale_readout
        ):
            eff_mode = "readout_src"

        g_sl = torch.Generator(device="cpu").manual_seed(self.seed + 1111 if seed is None else int(seed))
        seen_f = seen_mask.to(torch.float32).unsqueeze(0)
        unseen_f = (~seen_mask).unsqueeze(0)
        has_unseen = bool((~seen_mask).any().item())
        w_unseen_saved = self.readout_layer.u_i_info[:, ~seen_mask].clone() if has_unseen else None
        margins: List[float] = []

        # Preserve metaplastic tags intact during sleep (shield active, zero tag inflation)
        saved_meta = []
        for lyr in self.hidden_layers:
            saved_meta.append((lyr.cfg.alpha_consol, lyr.cfg.alpha_neuron_consol, lyr.cfg.alpha_branch_consol))
            lyr.cfg.alpha_consol = 0.0
            lyr.cfg.alpha_neuron_consol = 0.0
            lyr.cfg.alpha_branch_consol = 0.0
        saved_ro_alpha = self.readout_layer.cfg.alpha_consol
        self.readout_layer.cfg.alpha_consol = 0.0

        try:
            for _ in range(int(n_steps)):
                w_ro_live = self.readout_layer.u_i_info.detach() / torch.clamp(
                    self.readout_layer.u_i_info.detach().norm(dim=0, keepdim=True), min=1e-6
                )
                pick = torch.randint(0, int(seen_ids.numel()), (int(batch_size),), generator=g_sl)
                yb = seen_ids[pick]
                B = int(yb.numel())
                y_oh = torch.zeros((B, self.num_classes), dtype=torch.float32, device=self.device)
                y_oh.scatter_(1, yb.view(-1, 1), 1.0)
                proto = w_ro_live[:, yb].T  # [B, ro_in_dim]

                outs_sl: List[Dict[str, Any]] = []
                if eff_mode == "generative_src":
                    h_dim0 = int(self.hidden_layers[0].out_dim)
                    if proto.shape[1] != self.n_ro_windows * h_dim0:
                        eff_mode = "readout_src"
                    else:
                        h_win = torch.relu(proto.view(B, self.n_ro_windows, h_dim0))
                        x_win = torch.relu(h_win @ self.hidden_layers[0].W_pred_aux)
                        chunks_t = torch.tensor_split(torch.arange(int(T_dream), device=self.device), self.n_ro_windows)
                        x_rate = torch.zeros((B, int(T_dream), self.in_dim), dtype=torch.float32, device=self.device)
                        for wi, tids in enumerate(chunks_t):
                            if tids.numel() > 0:
                                x_rate[:, tids, :] = x_win[:, wi, :].unsqueeze(1)
                        cur_mean = torch.clamp(x_rate.mean(), min=1e-6)
                        rnd_rate = torch.rand(x_rate.shape, generator=g_sl).to(self.device)
                        x_rate = torch.clamp(x_rate * (0.06 / cur_mean) + float(noise_std) * 0.02 * rnd_rate, 0.0, 0.8)
                        X_dream = (torch.rand(x_rate.shape, generator=g_sl).to(self.device) < x_rate).to(torch.float32)
                        V_ro, ro_feat, outs_sl, _ = self.forward_batch(
                            X_dream, record_traces=True, update_homeostasis=False, training=False
                        )
                        if ro_feat is None:
                            ro_feat = self._multiwindow_dendritic_pool(outs_sl[-1]["O_seq"])
                            ro_feat = ro_feat - ro_feat.mean(dim=1, keepdim=True)
                            ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)

                if eff_mode == "readout_src":
                    rnd_n = torch.randn(proto.shape, generator=g_sl).to(self.device)
                    z_raw = proto + float(noise_std) * rnd_n / float(np.sqrt(max(1, proto.shape[1])))
                    ro_feat = z_raw - z_raw.mean(dim=1, keepdim=True)
                    ro_feat = ro_feat / torch.clamp(ro_feat.norm(dim=1, keepdim=True), min=1e-6)
                    w_ro = self.readout_layer.u_i_info / torch.clamp(self.readout_layer.u_i_info.norm(dim=0, keepdim=True), min=1e-6)
                    V_ro = ro_feat @ w_ro

                # Pure positive Hebbian reactivation (Bazhenov SRC + Tononi-Cirelli SHY via ro_norm_homeostasis)
                delta_ro = torch.where(
                    y_oh > 0.5,
                    0.50 * torch.relu(1.0 - V_ro),
                    torch.zeros_like(V_ro),
                ) * seen_f

                if (
                    eff_mode == "generative_src"
                    and self.hidden_layers
                    and self.learn_hidden
                    and float(lr_sleep_hid) > 0.0
                    and outs_sl
                ):
                    upstream_err = delta_ro
                    down_layer = self.readout_layer
                    for idx in range(len(self.hidden_layers) - 1, -1, -1):
                        h_layer = self.hidden_layers[idx]
                        h_out = outs_sl[idx]
                        if cfg.retrograde_credit in ("aligned_retro", "kolen_pollack_retro"):
                            fb = down_layer.u_i_retro
                        elif cfg.retrograde_credit == "direct_retro":
                            fb = self.readout_layer.u_i_retro if idx == len(self.hidden_layers) - 1 else self.direct_retro_mats[idx]
                        else:
                            fb = down_layer.u_i_info
                        retro_flat = upstream_err @ fb.T
                        if idx == len(self.hidden_layers) - 1 and self.n_ro_windows > 1:
                            mod_seq = self._expand_window_retro(retro_flat, int(T_dream), h_layer.out_dim)
                            upstream_next = retro_flat.view(B, self.n_ro_windows, h_layer.out_dim).mean(dim=1)
                        else:
                            mod_seq = retro_flat.unsqueeze(0).expand(int(T_dream), B, h_layer.out_dim)
                            upstream_next = retro_flat
                        h_layer.update_from_mod_seq(
                            h_out,
                            mod_seq,
                            lr_w=float(lr_sleep_hid),
                            wd=0.0,
                            lr_d=0.0,
                            lr_rec=0.0,
                            is_unsupervised=False,
                        )
                        upstream_err = upstream_next
                        down_layer = h_layer

                grad_ro = (ro_feat.T @ delta_ro) / float(max(1, B)) * seen_f
                self.readout_layer._apply_grad_update(
                    grad_ro,
                    lr_w=float(lr_sleep_ro),
                    wd=0.0,
                    imp_w=None,
                    clamp_nonneg=bool(cfg.use_dale_clamp_on_ro),
                )
                if w_unseen_saved is not None:
                    self.readout_layer.u_i_info[:, ~seen_mask] = w_unseen_saved
                self.readout_layer._dirty_bins = True

                pos_s = V_ro[torch.arange(B, device=self.device), yb]
                neg_scores = V_ro.masked_fill((y_oh > 0.5) | unseen_f, -1e9)
                margins.append(float((pos_s - neg_scores.max(dim=1).values).mean().item()))
        finally:
            for lyr, (ac, anc, abc) in zip(self.hidden_layers, saved_meta):
                lyr.cfg.alpha_consol = ac
                lyr.cfg.alpha_neuron_consol = anc
                lyr.cfg.alpha_branch_consol = abc
            self.readout_layer.cfg.alpha_consol = saved_ro_alpha

        return {
            "replayed_classes": float(int(seen_ids.numel())),
            "mean_margin": float(np.mean(margins)) if margins else 0.0,
        }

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
                            is_unsupervised=True,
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
    def pretrain_csdp_unsupervised(
        self,
        X_np: np.ndarray,
        *,
        epochs: int = 6,
        batch_size: int = 64,
        lr_scale: float = 1.0,
        jitter: int = 3,
        chan_drop: float = 0.15,
        kwta_frac: float = 0.25,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Pure 0%-label EchoSpike/CSDP local temporal-view contrastive + slowness + decorr pretraining."""
        if not self.hidden_layers:
            return {"mean_spikes": 0.0, "view_cos": 0.0}
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        rng = np.random.default_rng(self.seed + 909 if seed is None else int(seed))
        saved_meta = [lyr.cfg.metaplastic_consolidation for lyr in self.hidden_layers]
        for lyr in self.hidden_layers:
            lyr.cfg.metaplastic_consolidation = False

        def _perturb_view(xb: torch.Tensor) -> torch.Tensor:
            Bv, Tv, Cv = xb.shape
            out_v = xb
            if jitter > 0 and Tv > 4:
                sh = torch.from_numpy(rng.integers(-jitter, jitter + 1, size=Bv)).to(xb.device)
                xj = torch.zeros_like(out_v)
                for sv in range(-jitter, jitter + 1):
                    ms = sh == sv
                    if not ms.any():
                        continue
                    if sv == 0:
                        xj[ms] = out_v[ms]
                    elif 0 < sv < Tv:
                        xj[ms, sv:, :] = out_v[ms, : Tv - sv, :]
                    elif sv < 0 and (-sv) < Tv:
                        xj[ms, : Tv + sv, :] = out_v[ms, -sv:, :]
                out_v = xj
            if 0.0 < chan_drop < 1.0:
                km = (torch.from_numpy(rng.random((Bv, 1, Cv))).to(xb.device) >= float(chan_drop)).to(torch.float32)
                out_v = out_v * (km / max(0.1, 1.0 - float(chan_drop)))
            return out_v

        sp_hist, vcos_hist = [], []
        n = len(x_t)
        try:
            for ep in range(epochs):
                lrs = float(lr_scale) * (0.35 + 0.65 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs)))))
                perm = rng.permutation(n)
                for s0 in range(0, n, batch_size):
                    xb_cpu = x_t[perm[s0 : s0 + batch_size]]
                    B_cur, T_len, _ = xb_cpu.shape
                    if T_len < 2:
                        continue
                    cur1 = _perturb_view(xb_cpu.to(self.device))
                    cur2 = _perturb_view(xb_cpu.to(self.device))
                    for lyr in self.hidden_layers:
                        out1 = lyr.forward_sequence(cur1, record_traces=True, update_homeo_f_avg=True, training=True)
                        out2 = lyr.forward_sequence(cur2, record_traces=False, update_homeo_f_avg=False, training=True)
                        o1, o2 = out1["O_seq"], out2["O_seq"]
                        sp_hist.append(float(out1["mean_spikes"]))
                        r1 = o1.mean(dim=1)
                        r2 = o2.mean(dim=1)
                        r1_n = F.normalize(r1, dim=1, eps=1e-6)
                        r2_n = F.normalize(r2, dim=1, eps=1e-6)
                        vcos_hist.append(float((r1_n * r2_n).sum(dim=1).mean().item()))

                        r_tgt = min(float(lyr.cfg.f_target), 4.5 / float(max(10, T_len)))
                        m_pos = (r2 - r1) - (r2 - r1).mean(dim=0, keepdim=True)
                        m_rate = r_tgt - r1

                        b_mu = r1.mean(dim=0)
                        b_var = r1.var(dim=0, unbiased=False) + 1e-4 if B_cur > 1 else torch.ones_like(b_mu)
                        if not lyr._lpl_init:
                            lyr.lpl_mu.copy_(b_mu)
                            lyr.lpl_var.copy_(b_var)
                            lyr._lpl_init = True
                        else:
                            lyr.lpl_mu.mul_(0.95).add_(0.05 * b_mu)
                            lyr.lpl_var.mul_(0.95).add_(0.05 * b_var)
                        if B_cur > 1:
                            zc = (r1 - lyr.lpl_mu.unsqueeze(0)) / (torch.sqrt(lyr.lpl_var.unsqueeze(0)) + 0.05)
                            eye_d = torch.eye(lyr.out_dim, dtype=torch.float32, device=self.device)
                            cov_off = ((zc.T @ zc) / float(B_cur)) * (1.0 - eye_d)
                            m_dec = torch.clamp(-(zc @ cov_off), -3.0, 3.0)
                        else:
                            m_dec = 0.0

                        z_slow = DeepPAULAPredictiveSubstrate._causal_trace(o1, 0.85)
                        e_slow = ((z_slow - r1.unsqueeze(1))[:, :-1, :] - (o1 - r1.unsqueeze(1))[:, 1:, :]).permute(1, 0, 2)
                        m_batch = 1.0 * m_pos + 1.5 * m_rate + 0.45 * m_dec
                        mod_seq = torch.zeros((T_len, B_cur, lyr.out_dim), dtype=torch.float32, device=self.device)
                        mod_seq += m_batch.unsqueeze(0)
                        mod_seq[:-1] += 0.35 * e_slow
                        rms_m = torch.sqrt(torch.mean(mod_seq * mod_seq)) + 1e-8
                        mod_seq = mod_seq * (0.18 / rms_m)
                        lyr.update_from_mod_seq(
                            out1,
                            mod_seq,
                            lr_w=float(self.cfg.eta_post) * lrs,
                            wd=float(self.cfg.rh_decay),
                            lr_d=float(self.cfg.eta_delay) * lrs,
                            lr_rec=float(self.cfg.eta_rec) * lrs,
                            is_unsupervised=False,
                        )
                        cur1, cur2 = o1, o2
        finally:
            for lyr, sm in zip(self.hidden_layers, saved_meta):
                lyr.cfg.metaplastic_consolidation = sm
        return {
            "mean_spikes": float(np.mean(sp_hist)) if sp_hist else 0.0,
            "view_cos": float(np.mean(vcos_hist)) if vcos_hist else 0.0,
        }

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

    @torch.no_grad()
    def consolidate_hlop_subspace(
        self,
        X_np: np.ndarray,
        *,
        n_new: int = 6,
        steps: int = 25,
        batch_size: int = 64,
    ) -> Dict[str, float]:
        """Consolidate orthogonal presynaptic subspaces across hidden PAULA layers (0% SVD, 0% raw data)."""
        if not self.hidden_layers:
            return {"active_dims": 0.0, "capture_ratio": 0.0}
        cur = torch.from_numpy(np.asarray(X_np, dtype=np.float32)).to(self.device)
        if self.cfg.input_shunt_norm:
            g_aff = cur.mean(dim=(1, 2), keepdim=True) + 1e-8
            cur = cur / g_aff * float(self.cfg.input_shunt_eps * 4.0)
        stats: Dict[str, float] = {"active_dims": 0.0, "capture_ratio": 0.0}
        for lyr in self.hidden_layers:
            stats = lyr.consolidate_hlop_subspace(cur, n_new=n_new, steps=steps, batch_size=batch_size)
            out_l = lyr.forward_sequence(cur, record_traces=False, update_homeo_f_avg=False, training=False)
            cur = out_l["O_seq"]
        return stats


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
        n_branches: int = 1,
        dendritic_nonlin: str = "none",
        dendritic_decay: float = 0.0,
        dendritic_surprise_gating: bool = False,
        alpha_branch_consol: float = 1.5,
        beta_branch_consol: float = 8.0,
        apical_pc_mode: bool = False,
        gram_lag: int = 30,
        apical_burst_gain: float = 0.25,
        td_imag_gain: float = 0.45,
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
        self.apical_pc_mode = bool(apical_pc_mode and use_hierarchy)
        self.gram_lag = int(gram_lag)
        self.apical_burst_gain = float(apical_burst_gain)
        self.td_imag_gain = float(td_imag_gain)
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
            n_branches=n_branches,
            dendritic_nonlin=dendritic_nonlin,
            dendritic_decay=dendritic_decay,
            dendritic_surprise_gating=dendritic_surprise_gating,
            alpha_branch_consol=alpha_branch_consol,
            beta_branch_consol=beta_branch_consol,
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
                n_branches=n_branches,
                dendritic_nonlin=dendritic_nonlin,
                dendritic_decay=dendritic_decay,
                dendritic_surprise_gating=dendritic_surprise_gating,
                alpha_branch_consol=alpha_branch_consol,
                beta_branch_consol=beta_branch_consol,
                lpl_aux_weight=0.25 if self.apical_pc_mode else 0.0,
                lpl_decorr_weight=0.18,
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
            if self.apical_pc_mode:
                self.W_apical_ctx = torch.zeros((self.h2_dim, self.h1_dim), dtype=torch.float32, device=self.device)
                self.v_apical_ctx = torch.zeros((self.h2_dim, self.h1_dim), dtype=torch.float32, device=self.device)
                rac = torch.randn((self.h2_dim, self.h1_dim), generator=g_rng, dtype=torch.float32)
                self.R_apical_ctx = (rac / (rac.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.h1_dim) / max(1, self.h2_dim)))).to(self.device)
                self.W_gram_22 = torch.zeros((self.h2_dim, self.h2_dim), dtype=torch.float32, device=self.device)
                self.v_gram_22 = torch.zeros((self.h2_dim, self.h2_dim), dtype=torch.float32, device=self.device)
                self.mu_z1 = torch.zeros((self.h1_dim,), dtype=torch.float32, device=self.device)
                self.mu_z2 = torch.zeros((self.h2_dim,), dtype=torch.float32, device=self.device)
                self._mu_init = False
            else:
                self.W_apical_ctx = None
                self.v_apical_ctx = None
                self.R_apical_ctx = None
                self.W_gram_22 = None
                self.v_gram_22 = None
                self.mu_z1 = torch.zeros((self.h1_dim,), dtype=torch.float32, device=self.device)
                self.mu_z2 = torch.zeros((max(1, self.h2_dim),), dtype=torch.float32, device=self.device)
                self._mu_init = False
        else:
            self.W_td_21 = None
            self.v_td_21 = None
            self.R_td_21 = None
            self.W_apical_ctx = None
            self.v_apical_ctx = None
            self.R_apical_ctx = None
            self.W_gram_22 = None
            self.v_gram_22 = None
            self.mu_z1 = torch.zeros((self.h1_dim,), dtype=torch.float32, device=self.device)
            self.mu_z2 = torch.zeros((1,), dtype=torch.float32, device=self.device)
            self._mu_init = False
        self.last_hidden_m_mag: float = 0.0

    @staticmethod
    def _context_lags(T: int, gram_lag: int) -> List[int]:
        lags = [lg for lg in (gram_lag - 6, gram_lag, gram_lag + 6) if 0 < lg < T]
        if not lags and T > 2:
            lags = [max(1, T // 3)]
        return lags

    @staticmethod
    def _causal_context_trace(Z2: torch.Tensor, gram_lag: int) -> Tuple[torch.Tensor, int]:
        """Pool strictly causal multi-lag L2 context C2[t] from Z2[t - lag]."""
        B, T, H2 = Z2.shape
        lags = DeepPAULAPredictiveSubstrate._context_lags(T, gram_lag)
        C2 = torch.zeros_like(Z2)
        if not lags:
            return C2, T
        cnt = torch.zeros((1, T, 1), dtype=torch.float32, device=Z2.device)
        for lg in lags:
            C2[:, lg:, :] += Z2[:, : T - lg, :]
            cnt[:, lg:, :] += 1.0
        C2 = C2 / torch.clamp(cnt, min=1.0)
        return C2, min(lags)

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
        lesion_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any], Optional[Dict[str, Any]], torch.Tensor, Optional[torch.Tensor]]:
        dis_rec = lesion_mode == "no_rec"
        nl_ov = "none" if lesion_mode == "linear_dendrites" else None
        td_active = bool(self.top_down_enabled and lesion_mode != "no_topdown")

        out1 = self.layer1.forward_sequence(
            X,
            record_traces=record_traces if (not td_active or self.apical_pc_mode) else False,
            update_homeo_f_avg=update_homeostasis and ((not td_active) or self.apical_pc_mode),
            training=training,
            disable_rec=dis_rec,
            nonlin_override=nl_ov,
        )
        Z1 = self._causal_trace(out1["O_seq"], self.z1_decay)
        if not self.use_hierarchy or self.layer2 is None:
            return Z1, out1, None, Z1, None

        out2_p1 = self.layer2.forward_sequence(
            out1["O_seq"],
            record_traces=record_traces if (not td_active or self.apical_pc_mode) else False,
            update_homeo_f_avg=update_homeostasis and ((not td_active) or self.apical_pc_mode),
            training=training,
            disable_rec=dis_rec,
            nonlin_override=nl_ov,
        )
        Z2 = self._causal_trace(out2_p1["O_seq"], self.z2_decay)

        if (not td_active) or self.W_td_21 is None or self.apical_pc_mode:
            return torch.cat([Z1, Z2], dim=2), out1, out2_p1, Z1, Z2

        # Top-down apical causal feedback from Layer 2 expectation into Layer 1 soma drive
        B, T, _ = X.shape
        use_rust = bool(self.cfg1.use_rust_kernel and rust_available() and self.device.type == "cpu")
        I_arr1, G_br1, A_br1 = self.layer1._compute_feedforward_current(
            X, use_rust=use_rust, record_traces=record_traces, nonlin_override=nl_ov
        )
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

        if use_rust:
            O1_td, psi1, op1, vs1 = rust_forward_sequence(
                I_arr1,
                r_vec1.unsqueeze(0),
                b_vec1.unsqueeze(0),
                self.layer1.inv_lambda_vec,
                None if dis_rec else self.layer1.W_rec,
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
                out1_td["G_br_TB"] = G_br1
                out1_td["A_br_TB"] = A_br1
            if update_homeostasis and self.cfg1.homeostatic_r:
                pop_rate = O1_td.mean(dim=(0, 1))
                rate_step = min(0.25, max(1.0 - float(self.cfg1.beta_avg), 0.05))
                self.layer1.F_avg = (1.0 - rate_step) * self.layer1.F_avg + rate_step * pop_rate
        else:
            out1_td = self.layer1.forward_sequence(
                X,
                record_traces=record_traces,
                update_homeo_f_avg=update_homeostasis,
                training=training,
                disable_rec=dis_rec,
                nonlin_override=nl_ov,
            )

        Z1_td = self._causal_trace(out1_td["O_seq"], self.z1_decay)
        out2_td = self.layer2.forward_sequence(
            out1_td["O_seq"],
            record_traces=record_traces,
            update_homeo_f_avg=update_homeostasis,
            training=training,
            disable_rec=dis_rec,
            nonlin_override=nl_ov,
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

        if self.apical_pc_mode and self.W_apical_ctx is not None and self.W_gram_22 is not None and Z2 is not None and T > 3:
            m1_b = Z1.mean(dim=(0, 1))
            m2_b = Z2.mean(dim=(0, 1))
            if not self._mu_init:
                self.mu_z1.copy_(m1_b)
                self.mu_z2.copy_(m2_b)
                self._mu_init = True
            else:
                self.mu_z1.mul_(0.95).add_(0.05 * m1_b)
                self.mu_z2.mul_(0.95).add_(0.05 * m2_b)
            Z1_c = Z1 - self.mu_z1.view(1, 1, self.h1_dim)
            Z2_c = Z2 - self.mu_z2.view(1, 1, self.h2_dim)
            C2_c, t_s = self._causal_context_trace(Z2_c, self.gram_lag)
            if t_s < T:
                c2_act = C2_c[:, t_s:, :]
                a_1 = Z1_c[:, t_s:, :] - (c2_act @ self.W_apical_ctx)
                e_gram = Z2_c[:, t_s:, :] - (c2_act @ self.W_gram_22)
                n_act = float(max(1, (T - t_s) * B))
                if learn_hidden:
                    if mod2 is not None and self.R_apical_ctx is not None:
                        mod2[t_s:] += (0.8 * e_gram + 0.8 * (a_1 @ self.R_apical_ctx.T)).permute(1, 0, 2)
                    if self.apical_burst_gain > 0.0:
                        burst_g = 1.0 + self.apical_burst_gain * torch.tanh(
                            a_1.norm(dim=2, keepdim=True) / float(np.sqrt(float(max(1, self.h1_dim))))
                        )
                        mod1[t_s:] = mod1[t_s:] * burst_g.permute(1, 0, 2)
                if learn_pred:
                    cf = c2_act.reshape(-1, self.h2_dim)
                    ga = (cf.T @ a_1.reshape(-1, self.h1_dim)) / n_act
                    self.v_apical_ctx = 0.90 * self.v_apical_ctx + 0.10 * (ga * ga)
                    sa = ga / (torch.sqrt(self.v_apical_ctx) + 1e-3)
                    self.W_apical_ctx = torch.clamp(
                        self.W_apical_ctx + float(self.eta_pred) * 1.5 * float(lr_scale) * (sa - self.wd_pred * self.W_apical_ctx),
                        -10.0,
                        10.0,
                    )
                    gg = (cf.T @ e_gram.reshape(-1, self.h2_dim)) / n_act
                    self.v_gram_22 = 0.90 * self.v_gram_22 + 0.10 * (gg * gg)
                    sg = gg / (torch.sqrt(self.v_gram_22) + 1e-3)
                    self.W_gram_22 = torch.clamp(
                        self.W_gram_22 + float(self.eta_pred) * 1.5 * float(lr_scale) * (sg - self.wd_pred * self.W_gram_22),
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
        lesion_mode: Optional[str] = None,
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
                xb, record_traces=False, update_homeostasis=False, training=False, lesion_mode=lesion_mode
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
    def _run_closed_loop_batch(
        self,
        xb_true: torch.Tensor,
        xb_c: torch.Tensor,
        t_cue: int,
        feedback_gain: float,
        lesion_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = xb_true.shape
        dis_rec = lesion_mode == "no_rec"
        nl_ov = "none" if lesion_mode == "linear_dendrites" else None
        td_active = bool(self.top_down_enabled and lesion_mode != "no_topdown")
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
        gd1_t = self.layer1._branch_decays() if self.layer1.n_branches > 1 else None
        gd1_v = gd1_t.view(1, 1, self.layer1.n_branches) if gd1_t is not None else None
        v_br1 = torch.zeros((B, self.h1_dim, self.layer1.n_branches), dtype=torch.float32, device=self.device) if self.layer1.n_branches > 1 else None

        ctx_lags = self._context_lags(T, self.gram_lag) if self.apical_pc_mode else []
        if self.use_hierarchy and self.layer2 is not None:
            S2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
            O2_p = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
            tl2 = torch.full((B, self.h2_dim), -1e9, dtype=torch.float32, device=self.device)
            a2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
            Ih2 = torch.zeros((B,), dtype=torch.float32, device=self.device)
            z2 = torch.zeros((B, self.h2_dim), dtype=torch.float32, device=self.device)
            Z2_hist = torch.zeros((B, T, self.h2_dim), dtype=torch.float32, device=self.device) if self.apical_pc_mode else None
            gd2_t = self.layer2._branch_decays() if self.layer2.n_branches > 1 else None
            gd2_v = gd2_t.view(1, 1, self.layer2.n_branches) if gd2_t is not None else None
            v_br2 = torch.zeros((B, self.h2_dim, self.layer2.n_branches), dtype=torch.float32, device=self.device) if self.layer2.n_branches > 1 else None

        for t in range(T):
            I1_c = torch.zeros((B, self.layer1.n_comp), dtype=torch.float32, device=self.device)
            for k in range(min(d_max1 + 1, t + 1)):
                I1_c += X_sim[:, t - k, :] @ w_bin1[k]
            if self.layer1.n_branches > 1 and v_br1 is not None:
                d_br1 = I1_c.view(B, self.h1_dim, self.layer1.n_branches)
                v_br1 = gd1_v * v_br1 + (1.0 - gd1_v) * d_br1 if gd1_v is not None else d_br1
                I1, _, _ = self.layer1._activate_dendritic_tensor(v_br1, nonlin_override=nl_ov)
            else:
                I1 = I1_c
            if (not dis_rec) and self.layer1.W_rec is not None:
                I1 = I1 + (O1_p @ self.layer1.W_rec)
            if td_active and t > 0:
                if self.apical_pc_mode and self.W_apical_ctx is not None and Z2_hist is not None and t >= t_cue and ctx_lags:
                    avail = [Z2_hist[:, t - lg, :] for lg in ctx_lags if (t - lg) >= 0]
                    if avail:
                        c2_t = torch.stack(avail, dim=0).mean(dim=0) - self.mu_z2.view(1, self.h2_dim)
                        I1 = I1 + self.td_imag_gain * torch.tanh(c2_t @ self.W_apical_ctx)
                elif (not self.apical_pc_mode) and self.W_td_21 is not None:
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
                I2_c = torch.zeros((B, self.layer2.n_comp), dtype=torch.float32, device=self.device)
                for k in range(min(d_max2 + 1, t + 1)):
                    I2_c += O1_auto[:, t - k, :] @ w_bin2[k]
                if self.layer2.n_branches > 1 and v_br2 is not None:
                    d_br2 = I2_c.view(B, self.h2_dim, self.layer2.n_branches)
                    v_br2 = gd2_v * v_br2 + (1.0 - gd2_v) * d_br2 if gd2_v is not None else d_br2
                    I2, _, _ = self.layer2._activate_dendritic_tensor(v_br2, nonlin_override=nl_ov)
                else:
                    I2 = I2_c
                if (not dis_rec) and self.layer2.W_rec is not None:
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
                if Z2_hist is not None:
                    Z2_hist[:, t, :] = z2
                z_cat = torch.cat([z1, z2], dim=1)
            else:
                z_cat = z1

            x_next = torch.clamp(z_cat @ w_h1, min=0.0)
            if t + 1 < T:
                X_pred_auto[:, t + 1, :] = x_next
                if t + 1 >= t_cue:
                    X_sim[:, t + 1, :] = float(feedback_gain) * x_next
        return X_pred_auto, O1_auto, X_sim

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

        sens_cos, traj_cos, active_r = [], [], []
        for s0 in range(0, len(x_full), batch_size):
            xb_true = x_full[s0 : s0 + batch_size].to(self.device)
            xb_c = x_cue[s0 : s0 + batch_size].to(self.device)
            _, out1_ref, _, _, _ = self._forward_hierarchical(xb_true, record_traces=False, update_homeostasis=False, training=False)
            O1_ref = out1_ref["O_seq"]
            X_pred_auto, O1_auto, _ = self._run_closed_loop_batch(xb_true, xb_c, t_cue, feedback_gain)

            sens_cos.append(PAULAPredictiveSubstrate._mean_cos(X_pred_auto[:, t_cue:, :], xb_true[:, t_cue:, :]))
            traj_cos.append(PAULAPredictiveSubstrate._mean_cos(O1_auto[:, t_cue:, :].mean(dim=1), O1_ref[:, t_cue:, :].mean(dim=1)))
            active_r.append(float((O1_auto[:, t_cue:, :].sum(dim=(1, 2)) > 0).float().mean().item()))

        return {
            "sensory_completion_cos": float(np.mean(sens_cos)),
            "hidden_traj_cos": float(np.mean(traj_cos)),
            "active_completion_frac": float(np.mean(active_r)),
        }

    @torch.no_grad()
    def autonomous_imagination_rollout(
        self,
        X_np: np.ndarray,
        *,
        cue_ticks: int,
        rollout_steps: Sequence[int] = (10, 20, 30),
        feedback_gain: float = 0.85,
        batch_size: int = 32,
        cue_override_np: Optional[np.ndarray] = None,
        oddball_future_np: Optional[np.ndarray] = None,
        lesion_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate closed-loop multi-step autonomous imagination after t = cue_ticks (0% labels)."""
        x_full = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        x_cue = x_full if cue_override_np is None else torch.from_numpy(np.asarray(cue_override_np, dtype=np.float32))
        x_odd = None if oddball_future_np is None else torch.from_numpy(np.asarray(oddball_future_np, dtype=np.float32))
        T = int(x_full.shape[1])
        t_cue = max(2, min(T - 2, int(cue_ticks)))

        preds, trues, odds = [], [], []
        rates = []
        for s0 in range(0, len(x_full), batch_size):
            xb_true = x_full[s0 : s0 + batch_size].to(self.device)
            xb_c = x_cue[s0 : s0 + batch_size].to(self.device)
            X_pred_auto, O1_auto, _ = self._run_closed_loop_batch(
                xb_true, xb_c, t_cue, feedback_gain, lesion_mode=lesion_mode
            )
            preds.append(X_pred_auto[:, t_cue:, :].cpu())
            trues.append(xb_true[:, t_cue:, :].cpu())
            rates.append(float(O1_auto[:, t_cue:, :].mean().item()))
            if x_odd is not None:
                odds.append(x_odd[s0 : s0 + batch_size, t_cue:, :])

        P = torch.cat(preds, dim=0)
        Y = torch.cat(trues, dim=0)
        Y_odd = torch.cat(odds, dim=0) if odds else None

        res: Dict[str, Any] = {"mean_spike_rate": float(np.mean(rates)), "horizons": {}}
        for K in rollout_steps:
            k_eff = min(int(K), P.shape[1])
            pk = P[:, :k_eff, :].reshape(P.shape[0], -1)
            yk = Y[:, :k_eff, :].reshape(Y.shape[0], -1)
            cos_true = F.cosine_similarity(pk, yk, dim=1, eps=1e-8)
            entry: Dict[str, float] = {
                "cos_true": float(cos_true.mean().item()),
                "norm_ratio": float((pk.norm(dim=1) / (yk.norm(dim=1) + 1e-8)).mean().item()),
            }
            if Y_odd is not None:
                ok = Y_odd[:, :k_eff, :].reshape(Y_odd.shape[0], -1)
                cos_odd = F.cosine_similarity(pk, ok, dim=1, eps=1e-8)
                entry["cos_oddball"] = float(cos_odd.mean().item())
                entry["associative_recall_acc_pct"] = float((cos_true > cos_odd).float().mean().item() * 100.0)
            res["horizons"][int(K)] = entry
        return res

    @torch.no_grad()
    def compute_surprise_trace(
        self,
        X_np: np.ndarray,
        batch_size: int = 32,
        lesion_mode: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Return label-free per-sample and per-tick local E_dir and apical/L2 surprise MSE traces."""
        x_t = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
        h1 = self.horizons[0]
        w_h1 = self.W_pred_h[h1]
        per_tick_list, per_td_list, per_ap_list, per_gr_list = [], [], [], []
        per_ap_cos_list, per_gr_cos_list = [], []
        td_active = lesion_mode != "no_topdown"
        for s0 in range(0, len(x_t), batch_size):
            xb = x_t[s0 : s0 + batch_size].to(self.device)
            Z_cat, _, _, Z1, Z2 = self._forward_hierarchical(
                xb, record_traces=False, update_homeostasis=False, training=False, lesion_mode=lesion_mode
            )
            E_dir = xb[:, h1:, :] - (Z_cat[:, :-h1, :] @ w_h1)
            per_tick_list.append((E_dir * E_dir).mean(dim=2).cpu().numpy())
            if self.use_hierarchy and self.W_td_21 is not None and Z2 is not None and td_active:
                E_td = Z1[:, 1:, :] - (Z2[:, :-1, :] @ self.W_td_21)
                per_td_list.append((E_td * E_td).mean(dim=2).cpu().numpy())
            if self.apical_pc_mode and self.W_apical_ctx is not None and self.W_gram_22 is not None and Z2 is not None:
                T_b = int(xb.shape[1])
                ap_m = torch.zeros((len(xb), T_b), dtype=torch.float32, device=self.device)
                gr_m = torch.zeros((len(xb), T_b), dtype=torch.float32, device=self.device)
                ap_c = torch.zeros((len(xb), T_b), dtype=torch.float32, device=self.device)
                gr_c = torch.zeros((len(xb), T_b), dtype=torch.float32, device=self.device)
                if td_active and T_b > 3:
                    Z1_c = Z1 - self.mu_z1.view(1, 1, self.h1_dim)
                    Z2_c = Z2 - self.mu_z2.view(1, 1, self.h2_dim)
                    C2_c, t_s = self._causal_context_trace(Z2_c, self.gram_lag)
                    if t_s < T_b:
                        z1h = C2_c[:, t_s:, :] @ self.W_apical_ctx
                        z2h = C2_c[:, t_s:, :] @ self.W_gram_22
                        a_1 = Z1_c[:, t_s:, :] - z1h
                        e_gr = Z2_c[:, t_s:, :] - z2h
                        ap_m[:, t_s:] = (a_1 * a_1).mean(dim=2)
                        gr_m[:, t_s:] = (e_gr * e_gr).mean(dim=2)
                        ap_c[:, t_s:] = 1.0 - F.cosine_similarity(Z1_c[:, t_s:, :], z1h, dim=2, eps=1e-6)
                        gr_c[:, t_s:] = 1.0 - F.cosine_similarity(Z2_c[:, t_s:, :], z2h, dim=2, eps=1e-6)
                per_ap_list.append(ap_m[:, 1:].cpu().numpy())
                per_gr_list.append(gr_m[:, 1:].cpu().numpy())
                per_ap_cos_list.append(ap_c[:, 1:].cpu().numpy())
                per_gr_cos_list.append(gr_c[:, 1:].cpu().numpy())
        per_tick = np.concatenate(per_tick_list, axis=0)
        res = {"per_tick_mse": per_tick, "per_sample_mse": per_tick.mean(axis=1)}
        if per_td_list:
            ptd = np.concatenate(per_td_list, axis=0)
            res["per_tick_td_mse"] = ptd
            res["per_sample_td_mse"] = ptd.mean(axis=1)
        if per_ap_list:
            pap = np.concatenate(per_ap_list, axis=0)
            pgr = np.concatenate(per_gr_list, axis=0)
            pap_c = np.concatenate(per_ap_cos_list, axis=0)
            pgr_c = np.concatenate(per_gr_cos_list, axis=0)
            res["apical_mmn_mse"] = pap
            res["l2_gram_mmn_mse"] = pgr
            res["apical_mmn_cos"] = pap_c
            res["l2_gram_mmn_cos"] = pgr_c
            res["combined_hier_mmn"] = pap + pgr
            res["combined_hier_cos_mmn"] = pap_c + pgr_c
        return res

    @torch.no_grad()
    def with_shuffled_delays_copy(self, seed: int = 999) -> "DeepPAULAPredictiveSubstrate":
        """Return a deep-cloned substrate whose graph edge delays d(v, H) are randomly permuted."""
        import copy
        cloned = copy.deepcopy(self)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        for lyr in (cloned.layer1, cloned.layer2):
            if lyr is not None:
                flat = lyr.delays.detach().cpu().reshape(-1)
                perm = torch.randperm(flat.numel(), generator=rng)
                lyr.delays.copy_(flat[perm].view_as(lyr.delays).to(lyr.device))
                lyr._dirty_bins = True
        return cloned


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
        balanced_v2: bool = False,
        contrastive_lpl_v3: bool = False,
        z_fast_decay: float = 0.35,
        z_slow_decay: float = 0.85,
        cl_temp: float = 0.20,
        cl_weight: float = 0.25,
        lpl_hub_decorr: float = 0.25,
        n_branches: Optional[int] = None,
        dendritic_nonlin: Optional[str] = None,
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
        self.contrastive_lpl_v3 = bool(contrastive_lpl_v3 and use_hub)
        self.balanced_v2 = bool(balanced_v2 or self.contrastive_lpl_v3)
        self.z_fast_decay = float(z_fast_decay)
        self.z_slow_decay = float(z_slow_decay)
        self.cl_temp = max(0.05, float(cl_temp))
        self.cl_weight = float(cl_weight)
        self.lpl_hub_decorr = float(lpl_hub_decorr)
        n_br = int(n_branches) if n_branches is not None else (2 if self.balanced_v2 else 1)
        self.device = device if device is not None else torch.device("cpu")
        self.rng = np.random.default_rng(seed + 42)
        self.rms_a: float = 1.0
        self.rms_v: float = 1.0
        self._rms_init: bool = False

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
        self.cfg_hub.n_branches = n_br
        self.cfg_hub.dendritic_nonlin = (
            str(dendritic_nonlin)
            if dendritic_nonlin is not None
            else ("bipolar_nmda" if (self.contrastive_lpl_v3 and n_br > 1) else ("nmda_plateau" if (self.balanced_v2 and n_br > 1) else "none"))
        )
        self.cfg_hub.dendritic_decay = 0.30 if (self.balanced_v2 and n_br > 1) else 0.0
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
        self.b_pred_A = torch.zeros((self.aud_dim,), dtype=torch.float32, device=self.device)
        self.v_b_A = torch.zeros((self.aud_dim,), dtype=torch.float32, device=self.device)
        self.b_pred_V = torch.zeros((self.vis_dim,), dtype=torch.float32, device=self.device)
        self.v_b_V = torch.zeros((self.vis_dim,), dtype=torch.float32, device=self.device)
        rv = torch.randn((pred_in_v, self.vis_dim), generator=g_rng, dtype=torch.float32)
        self.R_pred_V = (rv / (rv.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.vis_dim) / max(1, pred_in_v)))).to(self.device)

    @torch.no_grad()
    def _predict_a(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_pred_A

    @torch.no_grad()
    def _predict_v(self, z: torch.Tensor) -> torch.Tensor:
        out = z @ self.W_pred_V
        return torch.relu(out + self.b_pred_V) if self.balanced_v2 else out

    @torch.no_grad()
    def _trace(self, O_seq: torch.Tensor) -> torch.Tensor:
        return DeepPAULAPredictiveSubstrate._causal_trace(O_seq, self.z_decay)

    @torch.no_grad()
    def _hub_slow(self, zh: torch.Tensor) -> torch.Tensor:
        return zh

    @torch.no_grad()
    def _update_pred_head(
        self,
        W: torch.Tensor,
        v_W: torch.Tensor,
        b: torch.Tensor,
        v_b: torch.Tensor,
        zf: torch.Tensor,
        err: torch.Tensor,
        rms: float,
        lr_scale: float,
        *,
        use_v2_head: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B_T = float(max(1, zf.shape[0]))
        err_ef = err.reshape(-1, W.shape[1])
        if use_v2_head:
            scale = min(1.0, max(1e-4, rms))
            err_n = err_ef / max(1e-4, rms)
            gw = (zf.T @ err_n) / B_T
            gb = err_n.mean(dim=0)
            v_W.mul_(0.90).add_(0.10 * (gw * gw))
            v_b.mul_(0.90).add_(0.10 * (gb * gb))
            step_w = gw / (torch.sqrt(v_W) + 1e-3) * scale
            step_b = gb / (torch.sqrt(v_b) + 1e-3) * scale
            W_new = torch.clamp(W + float(self.eta_pred) * float(lr_scale) * (step_w - self.wd_pred * W), -10.0, 10.0)
            b_new = torch.clamp(b + float(self.eta_pred) * float(lr_scale) * (step_b - self.wd_pred * b), -10.0, 10.0)
            return W_new, b_new
        gw = (zf.T @ err_ef) / B_T
        v_W.mul_(0.90).add_(0.10 * (gw * gw))
        W_new = torch.clamp(W + float(self.eta_pred) * float(lr_scale) * (gw / (torch.sqrt(v_W) + 1e-3) - self.wd_pred * W), -10.0, 10.0)
        return W_new, b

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

        if self.balanced_v2:
            ba_rms = float(torch.sqrt(torch.mean(Xa * Xa)).item()) + 1e-4
            bv_rms = float(torch.sqrt(torch.mean(Xv * Xv)).item()) + 1e-4
            if not self._rms_init:
                self.rms_a, self.rms_v, self._rms_init = ba_rms, bv_rms, True
            else:
                self.rms_a = 0.90 * self.rms_a + 0.10 * ba_rms
                self.rms_v = 0.90 * self.rms_v + 0.10 * bv_rms

        # Stochastic modality dropout forces true cross-modal prediction
        mask_a = torch.ones((B, 1, 1), dtype=torch.float32, device=self.device)
        mask_v = torch.ones((B, 1, 1), dtype=torch.float32, device=self.device)
        has_drop = False
        drop_any = torch.zeros((B, 1, 1), dtype=torch.float32, device=self.device)
        drop_a = torch.zeros((B,), dtype=torch.bool, device=self.device)
        drop_v = torch.zeros((B,), dtype=torch.bool, device=self.device)
        if self.use_hub and self.p_drop_mod > 0.0:
            r_m = torch.from_numpy(self.rng.random(B)).to(self.device)
            drop_a = r_m < (0.5 * self.p_drop_mod)
            drop_v = (r_m >= 0.5 * self.p_drop_mod) & (r_m < self.p_drop_mod)
            mask_a[drop_a] = 0.0
            mask_v[drop_v] = 0.0
            drop_any = (drop_a | drop_v).to(torch.float32).view(B, 1, 1)
            has_drop = bool((drop_a | drop_v).any().item())

        Z_both: Optional[torch.Tensor] = None
        Z_opp: Optional[torch.Tensor] = None
        if self.use_hub and self.hub is not None and learn_hidden and has_drop:
            oa_f = self.aud_enc.forward_sequence(Xa, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            ov_f = self.vis_enc.forward_sequence(Xv, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            oh_f = self.hub.forward_sequence(torch.cat([oa_f, ov_f], dim=2), record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
            Z_both = self._trace(oh_f)
            if self.balanced_v2:
                opp_cat = torch.zeros((B, T, 2 * self.enc_dim), dtype=torch.float32, device=self.device)
                if drop_v.any():
                    opp_cat[drop_v, :, self.enc_dim :] = ov_f[drop_v]
                if drop_a.any():
                    opp_cat[drop_a, :, : self.enc_dim] = oa_f[drop_a]
                oh_opp = self.hub.forward_sequence(opp_cat, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
                Z_opp = self._trace(oh_opp)

        out_a = self.aud_enc.forward_sequence(Xa * mask_a, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)
        out_v = self.vis_enc.forward_sequence(Xv * mask_v, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)

        if self.use_hub and self.hub is not None:
            enc_cat = torch.cat([out_a["O_seq"], out_v["O_seq"]], dim=2)
            out_h = self.hub.forward_sequence(enc_cat, record_traces=learn_hidden, update_homeo_f_avg=True, training=True)
            Zh = self._trace(out_h["O_seq"])
            zp = Zh[:, :-1, :]
            E_a = Xa[:, 1:, :] - self._predict_a(zp)
            E_v = Xv[:, 1:, :] - self._predict_v(zp)
            mse_a = float((E_a * E_a).mean().item())
            mse_v = float((E_v * E_v).mean().item())

            if learn_hidden and T > 1:
                mod_h = torch.zeros((T, B, self.hub_dim), dtype=torch.float32, device=self.device)
                if self.balanced_v2:
                    Ea_drv = E_a
                    Ev_drv = E_v * min(20.0, 0.5 * self.rms_a / max(1e-4, self.rms_v))
                else:
                    Ea_drv, Ev_drv = E_a, E_v
                retro_h = (Ea_drv @ self.R_pred_A.T) + (Ev_drv @ self.R_pred_V.T)
                if Z_both is not None:
                    e_bind = (Z_both[:, :-1, :] - zp) * drop_any
                    retro_h = retro_h + 0.15 * e_bind
                if Z_opp is not None:
                    z_opp_c = Z_opp[:, :-1, :] - Z_opp[:, :-1, :].mean(dim=0, keepdim=True)
                    zp_c = zp - zp.mean(dim=0, keepdim=True)
                    e_rec_align = (z_opp_c - zp_c) * drop_any
                    retro_h = retro_h + 0.15 * e_rec_align

                retro_h_enc = retro_h
                if self.contrastive_lpl_v3 and B > 1 and (self.cl_weight > 0.0 or self.lpl_hub_decorr > 0.0):
                    oa_full = out_a["O_seq"].clone()
                    ov_full = out_v["O_seq"].clone()
                    if drop_a.any():
                        oa_full[drop_a] = oa_f[drop_a] if has_drop else self.aud_enc.forward_sequence(Xa[drop_a], record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
                    if drop_v.any():
                        ov_full[drop_v] = ov_f[drop_v] if has_drop else self.vis_enc.forward_sequence(Xv[drop_v], record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
                    cat_a_only = torch.cat([oa_full, torch.zeros_like(ov_full)], dim=2)
                    cat_v_only = torch.cat([torch.zeros_like(oa_full), ov_full], dim=2)
                    oh_a = self.hub.forward_sequence(cat_a_only, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
                    oh_v = self.hub.forward_sequence(cat_v_only, record_traces=False, update_homeo_f_avg=False, training=False)["O_seq"]
                    za = self._trace(oh_a).mean(dim=1)
                    zv = self._trace(oh_v).mean(dim=1)
                    zh = zp.mean(dim=1)
                    std_a = torch.sqrt(za.var(dim=0, unbiased=False) + 1e-2)
                    std_v = torch.sqrt(zv.var(dim=0, unbiased=False) + 1e-2)
                    std_h = torch.sqrt(zh.var(dim=0, unbiased=False) + 1e-2)
                    za_s = torch.clamp((za - za.mean(dim=0, keepdim=True)) / std_a.unsqueeze(0), -4.0, 4.0)
                    zv_s = torch.clamp((zv - zv.mean(dim=0, keepdim=True)) / std_v.unsqueeze(0), -4.0, 4.0)
                    zh_s = torch.clamp((zh - zh.mean(dim=0, keepdim=True)) / std_h.unsqueeze(0), -4.0, 4.0)

                    m_inv_a = zv_s - za_s
                    m_inv_v = za_s - zv_s
                    m_inv_b = 0.5 * (za_s + zv_s) - zh_s
                    m_var_a = F.relu(1.0 - std_a).unsqueeze(0) * za_s
                    m_var_v = F.relu(1.0 - std_v).unsqueeze(0) * zv_s
                    eye_h = torch.eye(self.hub_dim, dtype=torch.float32, device=self.device)
                    C_aa = ((za_s.T @ za_s) / float(B)) * (1.0 - eye_h)
                    C_vv = ((zv_s.T @ zv_s) / float(B)) * (1.0 - eye_h)
                    C_av = ((za_s.T @ zv_s) / float(B)) * (1.0 - eye_h)
                    m_dec_a = -0.5 * ((za_s @ C_aa) + (zv_s @ C_av.T))
                    m_dec_v = -0.5 * ((zv_s @ C_vv) + (za_s @ C_av))

                    m_lpl_a = m_inv_a + 0.25 * m_var_a + self.lpl_hub_decorr * m_dec_a
                    m_lpl_v = m_inv_v + 0.25 * m_var_v + self.lpl_hub_decorr * m_dec_v
                    m_lpl_b = m_inv_b + 0.125 * (m_var_a + m_var_v) + 0.5 * self.lpl_hub_decorr * (m_dec_a + m_dec_v)
                    m_ssl_raw = torch.where(
                        drop_v.unsqueeze(1),
                        m_lpl_a,
                        torch.where(drop_a.unsqueeze(1), m_lpl_v, m_lpl_b),
                    )
                    rms_r = torch.sqrt(torch.mean(retro_h * retro_h)) + 1e-6
                    m_ssl_b = (m_ssl_raw / (torch.sqrt(torch.mean(m_ssl_raw * m_ssl_raw)) + 1e-6)) * (
                        self.cl_weight * rms_r
                    )
                    retro_h_enc = retro_h + 0.35 * m_ssl_b.unsqueeze(1).expand_as(retro_h)
                    retro_h = retro_h + m_ssl_b.unsqueeze(1).expand_as(retro_h)

                mod_h[:-1] = retro_h.permute(1, 0, 2)

                retro_enc = retro_h_enc @ self.hub.u_i_retro.T  # [B, T-1, 2*enc_dim]
                mod_a = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mod_v = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mod_a[:-1] = retro_enc[:, :, : self.enc_dim].permute(1, 0, 2)
                mod_v[:-1] = retro_enc[:, :, self.enc_dim :].permute(1, 0, 2)

                self.hub.update_from_mod_seq(out_h, mod_h, lr_w=float(self.cfg_hub.eta_post) * float(lr_scale), wd=float(self.cfg_hub.rh_decay), lr_d=float(self.cfg_hub.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_hub.eta_rec) * float(lr_scale))
                self.aud_enc.update_from_mod_seq(out_a, mod_a, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
                self.vis_enc.update_from_mod_seq(out_v, mod_v, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))

            if learn_pred and T > 1:
                zf = zp.reshape(-1, zp.shape[2])
                self.W_pred_A, self.b_pred_A = self._update_pred_head(self.W_pred_A, self.v_pred_A, self.b_pred_A, self.v_b_A, zf, E_a, self.rms_a, lr_scale, use_v2_head=False)
                self.W_pred_V, self.b_pred_V = self._update_pred_head(self.W_pred_V, self.v_pred_V, self.b_pred_V, self.v_b_V, zf, E_v, self.rms_v, lr_scale, use_v2_head=self.balanced_v2)
            sp = (out_a["mean_spikes"] + out_v["mean_spikes"] + out_h["mean_spikes"]) / 3.0
        else:
            Za = self._trace(out_a["O_seq"])[:, :-1, :]
            Zv = self._trace(out_v["O_seq"])[:, :-1, :]
            E_a = Xa[:, 1:, :] - self._predict_a(Za)
            E_v = Xv[:, 1:, :] - self._predict_v(Zv)
            mse_a = float((E_a * E_a).mean().item())
            mse_v = float((E_v * E_v).mean().item())
            if learn_hidden and T > 1:
                ma = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                mv = torch.zeros((T, B, self.enc_dim), dtype=torch.float32, device=self.device)
                ma[:-1] = (E_a @ self.R_pred_A.T).permute(1, 0, 2)
                mv[:-1] = ((E_v * min(20.0, 0.5 * self.rms_a / max(1e-4, self.rms_v)) if self.balanced_v2 else E_v) @ self.R_pred_V.T).permute(1, 0, 2)
                self.aud_enc.update_from_mod_seq(out_a, ma, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
                self.vis_enc.update_from_mod_seq(out_v, mv, lr_w=float(self.cfg_enc.eta_post) * float(lr_scale), wd=float(self.cfg_enc.rh_decay), lr_d=float(self.cfg_enc.eta_delay) * float(lr_scale), lr_rec=float(self.cfg_enc.eta_rec) * float(lr_scale))
            if learn_pred and T > 1:
                self.W_pred_A, self.b_pred_A = self._update_pred_head(self.W_pred_A, self.v_pred_A, self.b_pred_A, self.v_b_A, Za.reshape(-1, self.enc_dim), E_a, self.rms_a, lr_scale, use_v2_head=False)
                self.W_pred_V, self.b_pred_V = self._update_pred_head(self.W_pred_V, self.v_pred_V, self.b_pred_V, self.v_b_V, Zv.reshape(-1, self.enc_dim), E_v, self.rms_v, lr_scale, use_v2_head=self.balanced_v2)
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
                v_hat = self._predict_v(zh_a[:, :-1, :])
            else:
                v_hat = torch.zeros_like(xvb[:, 1:, :])
            v_tgt = xvb[:, 1:, :]
            a2v_mse.append(float(((v_tgt - v_hat) ** 2).mean().item()))
            a2v_zero.append(float((v_tgt ** 2).mean().item()))
            a2v_cos.append(PAULAPredictiveSubstrate._mean_cos(v_hat, v_tgt))
            a2v_shuf_cos.append(PAULAPredictiveSubstrate._mean_cos(v_hat, xvs[:, 1:, :]))

            zh_v, _, ov_only = self._hub_from_single_or_both(None, xvb)
            if self.use_hub:
                a_hat = self._predict_a(zh_v[:, :-1, :])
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
                v_hat_cross = self._predict_v(zh_a[:, :-1, :])
                ev = xvb[:, 1:, :] - v_hat_cross
                ea = xab[:, 1:, :] - self._predict_a(zh_v[:, :-1, :])
                if self.balanced_v2:
                    va = max(1e-6, self.rms_a * self.rms_a)
                    ea_term = (ea * ea).mean(dim=(1, 2)) / va
                    v_hat_f = v_hat_cross.reshape(len(xab), -1)
                    v_tgt_f = xvb[:, 1:, :].reshape(len(xab), -1)
                    v_cos_err = 1.0 - F.cosine_similarity(v_hat_f, v_tgt_f, dim=1, eps=1e-8)
                    cross_err = (ea_term + 0.35 * v_cos_err).cpu().numpy()
                else:
                    cross_err = ((ev * ev).mean(dim=(1, 2)) + (ea * ea).mean(dim=(1, 2))).cpu().numpy()
                ma = self._hub_slow(zh_a).mean(dim=1)
                mv = self._hub_slow(zh_v).mean(dim=1)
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
            "combined_surprise": ce + (0.30 if self.balanced_v2 else 0.25) * ds,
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
            ca = torch.chunk(self._hub_slow(zh_a), n_windows, dim=1)
            cv = torch.chunk(self._hub_slow(zh_v), n_windows, dim=1)
            va = torch.cat([c.mean(dim=1) for c in ca], dim=1)
            vv = torch.cat([c.mean(dim=1) for c in cv], dim=1)
            va = va - va.mean(dim=1, keepdim=True)
            vv = vv - vv.mean(dim=1, keepdim=True)
            ea_list.append(va.cpu().numpy().astype(np.float32))
            ev_list.append(vv.cpu().numpy().astype(np.float32))
        return np.concatenate(ea_list, axis=0), np.concatenate(ev_list, axis=0)

    @torch.no_grad()
    def embed_audio_only(self, Xa_np: np.ndarray, batch_size: int = 32, n_windows: int = 4) -> np.ndarray:
        """Extract unimodal audio-only slow hub representations (0% visual input at inference)."""
        xa = torch.from_numpy(np.asarray(Xa_np, dtype=np.float32))
        ea_list = []
        for s0 in range(0, len(xa), batch_size):
            xab = xa[s0 : s0 + batch_size].to(self.device)
            zh_a, _, _ = self._hub_from_single_or_both(xab, None)
            ca = torch.chunk(self._hub_slow(zh_a), n_windows, dim=1)
            va = torch.cat([c.mean(dim=1) for c in ca], dim=1)
            va = va - va.mean(dim=1, keepdim=True)
            ea_list.append(va.cpu().numpy().astype(np.float32))
        return np.concatenate(ea_list, axis=0)

    @torch.no_grad()
    def evaluate_cocktail_party_denoising(
        self,
        Xa_np: np.ndarray,
        Xv_np: np.ndarray,
        *,
        drop_fracs: Sequence[float] = (0.50, 0.75),
        batch_size: int = 32,
        seed: int = 99,
    ) -> Dict[float, Dict[str, float]]:
        """Label-free sensory rescue: test if congruent vision reconstructs masked audio channels."""
        xa = torch.from_numpy(np.asarray(Xa_np, dtype=np.float32))
        xv = torch.from_numpy(np.asarray(Xv_np, dtype=np.float32))
        rng = np.random.default_rng(seed)
        shuf_idx = rng.permutation(len(xa))
        xv_shuf = xv[shuf_idx]

        out: Dict[float, Dict[str, float]] = {}
        for df in drop_fracs:
            # Deterministic channel mask per sample
            keep_mask = (torch.from_numpy(rng.random((len(xa), 1, self.aud_dim))) >= float(df)).to(torch.float32)
            xa_corr = xa * keep_mask
            drop_mask = 1.0 - keep_mask[:, :, :]

            m_only, c_only = [], []
            m_cong, c_cong = [], []
            m_inco, c_inco = [], []
            for s0 in range(0, len(xa), batch_size):
                xab_clean = xa[s0 : s0 + batch_size].to(self.device)
                xab_corr = xa_corr[s0 : s0 + batch_size].to(self.device)
                xvb = xv[s0 : s0 + batch_size].to(self.device)
                xvs = xv_shuf[s0 : s0 + batch_size].to(self.device)
                dm = drop_mask[s0 : s0 + batch_size].to(self.device).expand_as(xab_clean)[:, 1:, :]
                tgt = xab_clean[:, 1:, :]

                zh_ao, _, _ = self._hub_from_single_or_both(xab_corr, None)
                zh_co, _, _ = self._hub_from_single_or_both(xab_corr, xvb)
                zh_in, _, _ = self._hub_from_single_or_both(xab_corr, xvs)

                for zh, m_lst, c_lst in ((zh_ao, m_only, c_only), (zh_co, m_cong, c_cong), (zh_in, m_inco, c_inco)):
                    a_hat = self._predict_a(zh[:, :-1, :]) if self.use_hub else torch.zeros_like(tgt)
                    a_masked_hat = a_hat * dm
                    a_masked_tgt = tgt * dm
                    denom = float(max(1.0, float(dm.sum().item())))
                    m_lst.append(float(((a_masked_tgt - a_masked_hat) ** 2).sum().item() / denom))
                    c_lst.append(PAULAPredictiveSubstrate._mean_cos(a_masked_hat, a_masked_tgt))

            m_o = float(np.mean(m_only))
            m_c = float(np.mean(m_cong))
            m_i = float(np.mean(m_inco))
            out[float(df)] = {
                "audio_only_masked_mse": m_o,
                "congruent_vis_masked_mse": m_c,
                "incongruent_vis_masked_mse": m_i,
                "congruent_rescue_pct_vs_audio_only": float((m_o - m_c) / max(1e-8, m_o) * 100.0),
                "congruent_rescue_pct_vs_incong": float((m_i - m_c) / max(1e-8, m_i) * 100.0),
                "audio_only_masked_cos": float(np.mean(c_only)),
                "congruent_vis_masked_cos": float(np.mean(c_cong)),
                "incongruent_vis_masked_cos": float(np.mean(c_inco)),
            }
        return out


class SymbolicAssemblyPAULASubstrate:
    """3-Stage Macro-Architectural PAULA+ALERM Circuit for Symbolic Grammar & Working Memory.

    100% PAULA+ALERM faithful (0% backprop, 0% autograd, 0% external classifiers):
      - Stage 1 (L_sens): Multi-branch spiking sensory cortex OR 0%-label audio-only
        CrossModalPAULASubstrate pathway + local E_dir sensory predictive head.
      - Stage 2 (L_sym): Competitive sparse k-WTA Cell-Assembly Discretization Layer (cap),
        collapsing continuous speaker-varying acoustics into discrete symbol attractors.
      - Stage 3 (L_wm + L_merge + L_gram): Dual-slot Working-Memory Attractor (WM_fast,
        persistent WM_ctx) + bilinear Conjunctive Merge Pool (M_bind) + local ALERM
        transition matrices predicting upcoming discrete symbol assemblies across word boundaries.
    """

    def __init__(
        self,
        in_dim: int,
        *,
        h_sens: int = 384,
        n_assemblies: int = 40,
        k_asm: int = 4,
        n_ro_windows: int = 4,
        crossmodal_hub: Optional[CrossModalPAULASubstrate] = None,
        merge_dim: int = 256,
        tau_asm: float = 0.20,
        eta_sens: float = 0.015,
        eta_sym: float = 0.04,
        eta_trans: float = 0.06,
        max_delay: int = 24,
        n_branches: int = 2,
        use_hdp_lpl: bool = False,
        use_resonant_sens: bool = False,
        use_ei_decorr: bool = False,
        spiking_ei_stage2: bool = False,
        flat_sdr: bool = False,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.in_dim = int(in_dim)
        self.h_sens = int(h_sens)
        self.n_assemblies = int(n_assemblies)
        self.k_asm = max(1, min(int(k_asm), int(n_assemblies)))
        self.n_ro_windows = max(1, int(n_ro_windows))
        self.crossmodal_hub = crossmodal_hub
        self.merge_dim = int(merge_dim)
        self.tau_asm = float(tau_asm)
        self.eta_sens = float(eta_sens)
        self.eta_sym = float(eta_sym)
        self.eta_trans = float(eta_trans)
        self.use_hdp_lpl = bool(use_hdp_lpl)
        self.spiking_ei_stage2 = bool(spiking_ei_stage2)
        self.flat_sdr = bool(flat_sdr)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cpu")
        self.rng = np.random.default_rng(self.seed)

        # Stage 1: Sensory Spiking Layer + local acoustic predictor (used when crossmodal_hub is None)
        if self.crossmodal_hub is None:
            dec_vec = (0.0, 0.45) if n_branches == 2 else None
            self.sens_cfg = PAULASpikingConfig(
                delta_decay=0.95,
                heterogeneous_decay=True,
                decay_min=0.80,
                decay_max=0.97,
                gamma_e=0.85,
                lambda_param=10.0,
                r_base=0.35,
                b_base=0.80,
                c=4,
                max_delay=int(max_delay),
                homeostatic_r=True,
                f_target=0.10,
                k_homeo=1.6,
                ei_shunting=True,
                g_shunt=1.6,
                beta_inh=0.55,
                w_lat_inh=0.15,
                sfa_enabled=True,
                sfa_inc=0.25,
                sfa_decay=0.90,
                sfa_resonant=bool(use_resonant_sens),
                sfa_res_a=0.35,
                psi_width=0.70,
                psi_spike_boost=1.0,
                eligibility_traces=True,
                delay_elig_mode="spike_age",
                retrograde_credit="aligned_retro",
                plastic_delays=True,
                local_rms_norm=True,
                rms_eps=1e-3,
                heterogeneous_lambda=True,
                recurrent_ei=True,
                rec_density=0.25,
                rec_radius=0.75,
                n_ro_windows=self.n_ro_windows,
                n_branches=int(n_branches),
                dendritic_nonlin="bipolar_nmda" if n_branches > 1 else "none",
                dendritic_decay=0.30 if n_branches > 1 else 0.0,
                dendritic_decay_vec=dec_vec,
                nmda_bipolar_kappa=0.60,
                eta_post=float(eta_sens),
                eta_delay=0.05,
                eta_rec=0.010,
                rh_decay=0.05,
                lpl_aux_weight=0.25 if self.use_hdp_lpl else 0.0,
                lpl_decorr_weight=0.20,
                lpl_mode="homeostatic_decorr",
                lpl_unsup_only=True,
                use_rust_kernel=True,
            )
            self.sens_layer: Optional[PAULASpikingLayer] = PAULASpikingLayer(
                self.in_dim,
                self.h_sens,
                cfg=self.sens_cfg,
                init_scale=4.0,
                seed=self.seed,
                device=self.device,
            )
            self.feat_sens_dim = self.h_sens * self.n_ro_windows
            g_sp = torch.Generator(device="cpu").manual_seed(self.seed + 101)
            self.W_sens_pred = torch.zeros((self.h_sens, self.in_dim), dtype=torch.float32, device=self.device)
            self.v_sens_pred = torch.zeros((self.h_sens, self.in_dim), dtype=torch.float32, device=self.device)
            r_sp = torch.randn((self.h_sens, self.in_dim), generator=g_sp, dtype=torch.float32)
            r_sp = r_sp / (r_sp.norm(dim=0, keepdim=True) + 1e-8) * float(np.sqrt(float(self.in_dim) / max(1, self.h_sens)))
            self.R_sens_pred = r_sp.to(self.device)
        else:
            self.sens_layer = None
            self.W_sens_pred = None
            self.v_sens_pred = None
            self.R_sens_pred = None
            self.feat_sens_dim = int(self.crossmodal_hub.hub_dim) * self.n_ro_windows

        # Stage 2: Competitive k-WTA Cell-Assembly Discretization Layer
        g_sym = torch.Generator(device="cpu").manual_seed(self.seed + 202)
        w_init = torch.randn((self.feat_sens_dim, self.n_assemblies), generator=g_sym, dtype=torch.float32)
        w_init = F.normalize(w_init, dim=0, eps=1e-6)
        self.W_sym = w_init.to(self.device)
        self.v_sym = torch.zeros((self.feat_sens_dim, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.r_sym = torch.zeros((self.n_assemblies,), dtype=torch.float32, device=self.device)
        self.F_sym = torch.full(
            (self.n_assemblies,),
            float(self.k_asm) / float(self.n_assemblies),
            dtype=torch.float32,
            device=self.device,
        )
        r_ss = torch.randn((self.feat_sens_dim, self.n_assemblies), generator=g_sym, dtype=torch.float32)
        r_ss = F.normalize(r_ss, dim=0, eps=1e-6) * float(np.sqrt(float(self.n_assemblies) / max(1, self.feat_sens_dim)))
        self.R_sym_sens = r_ss.to(self.device)
        self._sym_seeded: bool = False
        if self.spiking_ei_stage2:
            p_tgt_s2 = float(self.k_asm) / float(max(1, self.n_assemblies))
            sym_cfg = PAULASpikingConfig(
                lambda_param=3.0,
                r_base=0.20,
                b_base=0.90,
                c=12,
                max_delay=0,
                homeostatic_r=True,
                f_target=p_tgt_s2,
                k_homeo=3.0,
                beta_avg=0.90,
                ei_shunting=True,
                g_shunt=1.2,
                beta_inh=0.0,
                w_lat_inh=1.8,
                sfa_enabled=False,
                n_branches=1,
                use_rust_kernel=False,
            )
            self.connectome: Optional[PAULAConnectome] = PAULAConnectome(
                [("sym", self.n_assemblies, sym_cfg)],
                seed=self.seed + 202,
                device=self.device,
            )
            sl_sym = self.connectome.slices["sym"]
            self.connectome.F_avg[sl_sym].fill_(p_tgt_s2)
        else:
            self.connectome = None
        self.sens_decorr: Optional[OnlineEIDecorrelator] = (
            OnlineEIDecorrelator(self.feat_sens_dim, eta=0.15, alpha=1.0, decay=0.01, device=self.device)
            if use_ei_decorr
            else None
        )

        # Stage 3: Dual-Slot Working Memory + Conjunctive Merge Pool + Transition Matrix
        g_mrg = torch.Generator(device="cpu").manual_seed(self.seed + 303)
        p_ctx = torch.randn((self.n_assemblies, self.merge_dim), generator=g_mrg, dtype=torch.float32) / float(
            np.sqrt(max(1, self.n_assemblies))
        )
        p_fast = torch.randn((self.n_assemblies, self.merge_dim), generator=g_mrg, dtype=torch.float32) / float(
            np.sqrt(max(1, self.n_assemblies))
        )
        self.P_ctx = p_ctx.to(self.device)
        self.P_fast = p_fast.to(self.device)

        self.W_trans_adj = torch.zeros((self.n_assemblies, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.v_trans_adj = torch.zeros((self.n_assemblies, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.W_trans_ctx = torch.zeros((self.n_assemblies, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.v_trans_ctx = torch.zeros((self.n_assemblies, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.W_trans_merge = torch.zeros((self.merge_dim, self.n_assemblies), dtype=torch.float32, device=self.device)
        self.v_trans_merge = torch.zeros((self.merge_dim, self.n_assemblies), dtype=torch.float32, device=self.device)

        # Stage 3B: Content-Independent Relational / Variable-Binding Identity Comparator (L_rel)
        self.sens_feat_mu = torch.zeros((self.feat_sens_dim,), dtype=torch.float32, device=self.device)
        self._sens_mu_init: bool = False
        self.rel_proto = torch.zeros((3,), dtype=torch.float32, device=self.device)
        self.rel_var = torch.ones((3,), dtype=torch.float32, device=self.device)
        self._rel_init: bool = False
        self.rel_rules: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.rec4_rules: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _binary_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        p = np.asarray(pos_scores, dtype=np.float64).ravel()
        n = np.asarray(neg_scores, dtype=np.float64).ravel()
        if p.size == 0 or n.size == 0:
            return 0.5
        all_v = np.concatenate([p, n])
        order = np.argsort(all_v, kind="mergesort")
        ranks = np.empty_like(all_v, dtype=np.float64)
        sorted_v = all_v[order]
        i = 0
        total = len(all_v)
        while i < total:
            j = i + 1
            while j < total and sorted_v[j] == sorted_v[i]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg_rank
            i = j
        np_cnt = float(p.size)
        nn_cnt = float(n.size)
        auc = (ranks[: p.size].sum() - np_cnt * (np_cnt + 1.0) * 0.5) / max(1.0, np_cnt * nn_cnt)
        return float(auc)

    @staticmethod
    def segment_word_chunks(X_seq: np.ndarray, n_words: int, *, mode: str = "fixed") -> List[np.ndarray]:
        """Split [N, T, C] continuous phrase stream into `n_words` fixed-width chunks (0% oracle labels)."""
        x = np.asarray(X_seq, dtype=np.float32)
        N, T, C = x.shape
        if n_words <= 1:
            return [x]
        if mode == "fixed":
            t_w = T // n_words
            return [x[:, w * t_w : (w + 1) * t_w, :] for w in range(n_words)]
        if mode != "causal_energy":
            raise ValueError(f"Unknown boundary mode: {mode}")

        t_w = T // n_words
        chunks = [np.zeros((N, t_w, C), dtype=np.float32) for _ in range(n_words)]
        energy = x.sum(axis=2)  # [N, T]
        for i in range(N):
            # Causal smoothed acoustic envelope
            env = np.zeros(T, dtype=np.float32)
            s = 0.0
            for t in range(T):
                s = 0.70 * s + 0.30 * float(energy[i, t])
                env[t] = s
            cuts = [0]
            min_gap = max(8, t_w // 2)
            for w in range(n_words - 1):
                nom = int(round((w + 1) * T / float(n_words)))
                lo = max(cuts[-1] + min_gap, int(round((w + 0.65) * T / float(n_words))))
                hi = min(T - (n_words - 1 - w) * min_gap, int(round((w + 1.35) * T / float(n_words))))
                if lo >= hi:
                    c_pt = max(cuts[-1] + 1, min(T - 1, nom))
                else:
                    sub = env[lo : hi + 1]
                    # Bias gently toward valley and nominal boundary
                    pos = np.arange(lo, hi + 1, dtype=np.float32)
                    score = sub + 0.02 * np.abs(pos - float(nom)) * max(1e-3, float(sub.std()))
                    c_pt = int(lo + int(np.argmin(score)))
                cuts.append(c_pt)
            cuts.append(T)
            for w in range(n_words):
                seg = x[i, cuts[w] : cuts[w + 1], :]
                L_seg = min(t_w, len(seg))
                if L_seg > 0:
                    chunks[w][i, :L_seg, :] = seg[:L_seg]
        return chunks

    @torch.no_grad()
    def _extract_raw_sens_feat_tensor(
        self,
        X_chunk: torch.Tensor,
        *,
        training: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        xb = X_chunk.to(device=self.device, dtype=torch.float32)
        if self.crossmodal_hub is not None:
            zh_a, _, _ = self.crossmodal_hub._hub_from_single_or_both(xb, None)
            ca = torch.chunk(self.crossmodal_hub._hub_slow(zh_a), self.n_ro_windows, dim=1)
            va = torch.cat([c.mean(dim=1) for c in ca], dim=1)
            return va - va.mean(dim=1, keepdim=True), None

        assert self.sens_layer is not None
        out = self.sens_layer.forward_sequence(
            xb,
            record_traces=training,
            update_homeo_f_avg=training,
            training=training,
        )
        o_seq = out["O_seq"]
        chunks = torch.chunk(o_seq, self.n_ro_windows, dim=1) if o_seq.shape[1] >= self.n_ro_windows else [o_seq]
        feat_raw = torch.cat([ch.mean(dim=1) for ch in chunks], dim=1)
        if feat_raw.shape[1] != self.feat_sens_dim:
            pad = self.feat_sens_dim - feat_raw.shape[1]
            if pad > 0:
                feat_raw = F.pad(feat_raw, (0, pad))
            else:
                feat_raw = feat_raw[:, : self.feat_sens_dim]
        return feat_raw, out

    @torch.no_grad()
    def _extract_sens_feat_tensor(
        self,
        X_chunk: torch.Tensor,
        *,
        training: bool = False,
        update_mu: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
        feat_raw, out = self._extract_raw_sens_feat_tensor(X_chunk, training=training)
        if self.crossmodal_hub is not None:
            return F.normalize(feat_raw, dim=1, eps=1e-6), None
        if self.sens_decorr is not None:
            feat_dec = self.sens_decorr.transform(feat_raw, update=(training or update_mu))
            return F.normalize(feat_dec, dim=1, eps=1e-6), out
        if self.use_hdp_lpl:
            if (training or update_mu) and feat_raw.shape[0] > 1:
                b_mu = feat_raw.mean(dim=0)
                if not self._sens_mu_init:
                    self.sens_feat_mu.copy_(b_mu)
                    self._sens_mu_init = True
                else:
                    self.sens_feat_mu.mul_(0.95).add_(0.05 * b_mu)
            if self._sens_mu_init:
                feat_c = feat_raw - self.sens_feat_mu.unsqueeze(0)
            else:
                feat_c = feat_raw - feat_raw.mean(dim=1, keepdim=True)
            return F.normalize(feat_c, dim=1, eps=1e-6), out
        return F.normalize(feat_raw, dim=1, eps=1e-6), out

    @torch.no_grad()
    def train_sensory_unsupervised(
        self,
        X_words: np.ndarray,
        *,
        epochs: int = 6,
        batch_size: int = 32,
        lr_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> float:
        """Train Stage-1 sensory layer purely via local E_dir next-tick prediction (0% labels)."""
        if self.sens_layer is None or self.W_sens_pred is None or self.R_sens_pred is None:
            return 0.0
        x_t = torch.from_numpy(np.asarray(X_words, dtype=np.float32))
        rng = np.random.default_rng(self.seed + 41 if seed is None else int(seed))
        mse_last = 0.0
        for ep in range(epochs):
            lrs = float(lr_scale) * (0.35 + 0.65 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs)))))
            perm = rng.permutation(len(x_t))
            mses = []
            for s0 in range(0, len(x_t), batch_size):
                xb = x_t[perm[s0 : s0 + batch_size]].to(self.device)
                B_cur, T_len, _ = xb.shape
                if T_len < 2:
                    continue
                out = self.sens_layer.forward_sequence(xb, record_traces=True, update_homeo_f_avg=True, training=True)
                o_s = out["O_seq"]
                z_s = DeepPAULAPredictiveSubstrate._causal_trace(o_s, 0.50)
                zp = z_s[:, :-1, :]
                e_dir = xb[:, 1:, :] - (zp @ self.W_sens_pred)
                mses.append(float((e_dir * e_dir).mean().item()))

                mod_seq = torch.zeros((T_len, B_cur, self.h_sens), dtype=torch.float32, device=self.device)
                mod_seq[:-1] = (e_dir @ self.R_sens_pred.T).permute(1, 0, 2)
                eff_lrs = (0.6 * lrs) if float(self.sens_cfg.lpl_aux_weight) > 0.0 else lrs
                self.sens_layer.update_from_mod_seq(
                    out,
                    mod_seq,
                    lr_w=self.eta_sens * eff_lrs,
                    wd=float(self.sens_cfg.rh_decay),
                    lr_d=0.05 * eff_lrs,
                    lr_rec=0.010 * eff_lrs,
                    is_unsupervised=True,
                )
                gp = (zp.reshape(-1, self.h_sens).T @ e_dir.reshape(-1, self.in_dim)) / float(max(1, (T_len - 1) * B_cur))
                self.v_sens_pred = 0.90 * self.v_sens_pred + 0.10 * (gp * gp)
                self.W_sens_pred = torch.clamp(
                    self.W_sens_pred + 0.02 * lrs * (gp / (torch.sqrt(self.v_sens_pred) + 1e-3) - 0.002 * self.W_sens_pred),
                    -10.0,
                    10.0,
                )
            if mses:
                mse_last = float(np.mean(mses))
        return mse_last

    @torch.no_grad()
    def _spiking_ei_discretize(self, feats_n: torch.Tensor, *, update_homeo: bool = False) -> torch.Tensor:
        """Unified PAULAConnectome + PV basket lateral competition Stage-2 SDR (0% torch.topk, 0% inline LIF)."""
        assert self.connectome is not None
        sl_sym = self.connectome.slices["sym"]
        B = int(feats_n.shape[0])
        ramps = torch.linspace(0.95, 2.05, 12, dtype=torch.float32, device=self.device).view(1, 12, 1)
        I_seq = (feats_n @ self.W_sym).unsqueeze(1) * ramps
        st = self.connectome.init_state(B)
        I_ext = torch.zeros((B, self.connectome.N), dtype=torch.float32, device=self.device)
        O_ever = torch.zeros((B, self.n_assemblies), dtype=torch.float32, device=self.device)
        for t in range(12):
            I_ext[:, sl_sym] = I_seq[:, t, :]
            o_t = self.connectome.step_tick(st, t, I_ext=I_ext)
            O_ever = torch.maximum(O_ever, o_t[:, sl_sym])
        if update_homeo:
            self.connectome.F_avg[sl_sym].mul_(0.90).add_(0.10 * O_ever.mean(dim=0))
            self.F_sym.copy_(self.connectome.F_avg[sl_sym])
        if self.flat_sdr:
            return O_ever
        return F.normalize(O_ever, dim=1, eps=1e-6)

    @torch.no_grad()
    def discretize_feats(self, feats_n: torch.Tensor, *, lesion_mode: Optional[str] = None) -> torch.Tensor:
        """Stage-2 Assembly Calculus cap: collapse continuous features into discrete symbol attractors."""
        if lesion_mode == "no_discretize":
            return F.normalize(feats_n @ self.W_sym, dim=1, eps=1e-6)
        if self.spiking_ei_stage2:
            return self._spiking_ei_discretize(feats_n, update_homeo=False)
        logits = (feats_n @ self.W_sym) - self.r_sym.unsqueeze(0)
        vals, idx = torch.topk(logits, k=self.k_asm, dim=1, largest=True)
        S_asm = torch.zeros_like(logits)
        if self.flat_sdr:
            S_asm.scatter_(1, idx, 1.0)
        else:
            w_top = torch.softmax(vals / max(1e-3, self.tau_asm), dim=1)
            S_asm.scatter_(1, idx, w_top)
        return F.normalize(S_asm, dim=1, eps=1e-6)

    @torch.no_grad()
    def train_assemblies_unsupervised(
        self,
        X_words: np.ndarray,
        *,
        epochs: int = 8,
        batch_size: int = 64,
        jitter: int = 2,
        multiview_contrastive: bool = False,
        freq_shift: int = 4,
        chan_drop: float = 0.10,
        neg_repel: float = 0.20,
        seed: Optional[int] = None,
    ) -> None:
        """Pure 0%-label Stage-2 Oja-Hebbian competitive cell-assembly formation with view invariance."""
        x_t = torch.from_numpy(np.asarray(X_words, dtype=np.float32))
        rng = np.random.default_rng(self.seed + 505 if seed is None else int(seed))
        target_freq = float(self.k_asm) / float(self.n_assemblies)

        if self.spiking_ei_stage2:
            assert self.connectome is not None
            sl_sym = self.connectome.slices["sym"]
            n = len(x_t)
            if n == 0:
                return
            update_decorr = self.sens_decorr is not None
            update_mu_flag = self.sens_decorr is None
            seed_buf: List[torch.Tensor] = []
            seed_cnt = 0
            for ep in range(max(1, int(epochs))):
                lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, int(epochs)))))
                perm = rng.permutation(n)
                for s0 in range(0, n, batch_size):
                    xb = x_t[perm[s0 : s0 + batch_size]].to(self.device)
                    if xb.shape[0] == 0:
                        continue
                    f_b, _ = self._extract_sens_feat_tensor(xb, training=False, update_mu=(update_mu_flag or update_decorr))
                    if not self._sym_seeded:
                        seed_buf.append(f_b)
                        seed_cnt += int(f_b.shape[0])
                        if seed_cnt >= self.n_assemblies:
                            f_cat = torch.cat(seed_buf, dim=0)[: self.n_assemblies]
                            self.W_sym.copy_(F.normalize(f_cat.T, dim=0, eps=1e-6))
                            self.connectome.F_avg[sl_sym].fill_(target_freq)
                            self._sym_seeded = True
                            seed_buf.clear()
                        continue
                    O_sp = self._spiking_ei_discretize(f_b, update_homeo=True)
                    w_cur = self.W_sym
                    y_proj = f_b @ w_cur
                    dW = (
                        self.eta_sym
                        * lrs
                        * ((f_b.T @ O_sp) - w_cur * (O_sp * y_proj).sum(dim=0, keepdim=True))
                        / float(max(1, len(f_b)))
                    )
                    self.W_sym.copy_(F.normalize(w_cur + dW, dim=0, eps=1e-6))
            if not self._sym_seeded and seed_buf:
                f_cat = torch.cat(seed_buf, dim=0)
                k_have = int(f_cat.shape[0])
                if k_have > 0:
                    idx_rep = torch.arange(self.n_assemblies, device=self.device) % k_have
                    self.W_sym.copy_(F.normalize(f_cat[idx_rep].T, dim=0, eps=1e-6))
                    self.connectome.F_avg[sl_sym].fill_(target_freq)
                    self._sym_seeded = True
            return

        # Settle causal Földiák anti-Hebbian E-I lateral weights before seeding assembly prototypes
        if self.sens_decorr is not None and len(x_t) > 1:
            raw_parts = []
            for i0 in range(0, len(x_t), batch_size):
                fr, _ = self._extract_raw_sens_feat_tensor(x_t[i0 : i0 + batch_size], training=False)
                raw_parts.append(fr)
            raw_all = torch.cat(raw_parts, dim=0)
            self.sens_decorr.fit_online_epochs(raw_all, steps=100, batch_size=max(batch_size, 256))
        elif self.use_hdp_lpl and len(x_t) > 1:
            n_seed = min(512 if multiview_contrastive else 256, len(x_t))
            for i0 in range(0, n_seed, batch_size):
                self._extract_sens_feat_tensor(x_t[i0 : i0 + batch_size], training=False, update_mu=True)
        if not self._sym_seeded and len(x_t) >= self.n_assemblies:
            pick = rng.choice(len(x_t), size=self.n_assemblies, replace=False)
            f_init, _ = self._extract_sens_feat_tensor(x_t[pick], training=False, update_mu=False)
            self.W_sym.copy_(f_init.T)
            self._sym_seeded = True

        update_during_asm = self.sens_decorr is None

        n = len(x_t)
        off_eye_asm = 1.0 - torch.eye(self.n_assemblies, dtype=torch.float32, device=self.device)
        for ep in range(epochs):
            lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
            perm = rng.permutation(n)
            for s0 in range(0, n, batch_size):
                xb = x_t[perm[s0 : s0 + batch_size]].to(self.device)
                Bv, Tv, Cv = xb.shape
                if (jitter > 0 or (multiview_contrastive and freq_shift > 0)) and Tv > 4:
                    xv1 = torch.zeros_like(xb)
                    xv2 = torch.zeros_like(xb)
                    if jitter > 0:
                        sh1 = torch.from_numpy(rng.integers(-jitter, jitter + 1, size=Bv)).to(self.device)
                        sh2 = torch.from_numpy(rng.integers(-jitter, jitter + 1, size=Bv)).to(self.device)
                        for sv in range(-jitter, jitter + 1):
                            for sh, xout in ((sh1, xv1), (sh2, xv2)):
                                ms = sh == sv
                                if not ms.any():
                                    continue
                                if sv == 0:
                                    xout[ms] = xb[ms]
                                elif 0 < sv < Tv:
                                    xout[ms, sv:, :] = xb[ms, : Tv - sv, :]
                                elif sv < 0 and (-sv) < Tv:
                                    xout[ms, : Tv + sv, :] = xb[ms, -sv:, :]
                    else:
                        xv1.copy_(xb)
                        xv2.copy_(xb)
                    if multiview_contrastive:
                        if freq_shift > 0 and Cv > 2 * freq_shift:
                            fs1 = torch.from_numpy(rng.integers(-freq_shift, freq_shift + 1, size=Bv)).to(self.device)
                            fs2 = torch.from_numpy(rng.integers(-freq_shift, freq_shift + 1, size=Bv)).to(self.device)
                            src1, src2 = xv1.clone(), xv2.clone()
                            xv1.zero_()
                            xv2.zero_()
                            for cf in range(-freq_shift, freq_shift + 1):
                                for fsh, src, dst in ((fs1, src1, xv1), (fs2, src2, xv2)):
                                    mc = fsh == cf
                                    if not mc.any():
                                        continue
                                    if cf == 0:
                                        dst[mc] = src[mc]
                                    elif cf > 0:
                                        dst[mc, :, cf:] = src[mc, :, : Cv - cf]
                                    else:
                                        dst[mc, :, : Cv + cf] = src[mc, :, -cf:]
                        if 0.0 < float(chan_drop) < 1.0:
                            m1 = (torch.rand((Bv, 1, Cv), device=self.device) >= float(chan_drop)).to(torch.float32)
                            m2 = (torch.rand((Bv, 1, Cv), device=self.device) >= float(chan_drop)).to(torch.float32)
                            xv1 = xv1 * m1
                            xv2 = xv2 * m2

                    f1, _ = self._extract_sens_feat_tensor(xv1, training=False, update_mu=update_during_asm)
                    f2, _ = self._extract_sens_feat_tensor(xv2, training=False, update_mu=False)
                else:
                    f1, _ = self._extract_sens_feat_tensor(xb, training=False, update_mu=update_during_asm)
                    f2 = f1

                if multiview_contrastive:
                    logits1 = (f1 @ self.W_sym) - self.r_sym.unsqueeze(0)
                    v1, i1 = torch.topk(logits1, k=self.k_asm, dim=1, largest=True)
                    w1 = torch.softmax(v1 / max(1e-3, self.tau_asm), dim=1)
                    Y1 = torch.zeros_like(logits1).scatter_(1, i1, w1)

                    logits2 = (f2 @ self.W_sym) - self.r_sym.unsqueeze(0)
                    v2, i2 = torch.topk(logits2, k=self.k_asm, dim=1, largest=True)
                    w2 = torch.softmax(v2 / max(1e-3, self.tau_asm), dim=1)
                    Y2 = torch.zeros_like(logits2).scatter_(1, i2, w2)

                    Y_win = 0.5 * (Y1 + Y2)
                    bv_f = float(max(1, Bv))
                    pos_w = 0.5 * ((f1.T @ Y2) + (f2.T @ Y1)) / bv_f
                    s1 = f1 @ self.W_sym
                    s2 = f2 @ self.W_sym
                    oja_w = self.W_sym * (
                        0.5 * ((Y2 * s1).sum(dim=0, keepdim=True) + (Y1 * s2).sum(dim=0, keepdim=True)) / bv_f
                    )
                    y_bar = Y_win.mean(dim=0, keepdim=True)
                    f_bar = 0.5 * (f1.mean(dim=0) + f2.mean(dim=0))
                    g_off = torch.relu((self.W_sym.T @ self.W_sym) * off_eye_asm)
                    proto_rep = (self.W_sym @ g_off) * y_bar
                    neg_w = float(neg_repel) * (proto_rep + 0.5 * (f_bar.unsqueeze(1) * y_bar))
                    dW = self.eta_sym * lrs * (pos_w - oja_w - neg_w)
                else:
                    fc = F.normalize(0.5 * (f1 + f2), dim=1, eps=1e-6)
                    logits = (fc @ self.W_sym) - self.r_sym.unsqueeze(0)
                    vals, idx = torch.topk(logits, k=self.k_asm, dim=1, largest=True)
                    w_top = torch.softmax(vals / max(1e-3, self.tau_asm), dim=1)
                    Y_win = torch.zeros_like(logits).scatter_(1, idx, w_top)
                    dW = (
                        self.eta_sym
                        * lrs
                        * ((fc.T @ Y_win) - self.W_sym * (Y_win * logits).sum(dim=0, keepdim=True))
                        / float(max(1, Bv))
                    )
                self.W_sym = F.normalize(self.W_sym + dW, dim=0, eps=1e-6)

                win_freq = (Y_win > 0).to(torch.float32).mean(dim=0)
                self.F_sym = 0.90 * self.F_sym + 0.10 * win_freq
                self.r_sym = torch.clamp(self.r_sym + 0.15 * (self.F_sym - target_freq), -1.5, 1.5)
        # Clear firing-rate homeostatic bias after prototypes cover the manifold cleanly
        self.r_sym = 0.5 * self.r_sym

    @torch.no_grad()
    def train_assemblies_grounded(
        self,
        X_words: np.ndarray,
        y_words: np.ndarray,
        *,
        num_classes: int = 10,
        epochs: int = 12,
        batch_size: int = 64,
        seed: Optional[int] = None,
    ) -> None:
        """Train Stage-1 sensory cortex + Stage-2 assembly dictionary via online PAULA on isolated words (0% grammar labels)."""
        x_t = torch.from_numpy(np.asarray(X_words, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y_words, dtype=np.int64))
        blk = max(1, self.n_assemblies // max(1, int(num_classes)))
        T_cls = torch.zeros((int(num_classes), self.n_assemblies), dtype=torch.float32, device=self.device)
        for c_id in range(int(num_classes)):
            s_i = c_id * blk
            e_i = min(self.n_assemblies, (c_id + 1) * blk)
            if e_i > s_i:
                T_cls[c_id, s_i:e_i] = 1.0 / float(e_i - s_i)

        self.W_sym.zero_()
        self.r_sym.zero_()
        self._sym_seeded = True
        rng = np.random.default_rng(self.seed + 606 if seed is None else int(seed))
        n = len(x_t)
        for ep in range(epochs):
            lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
            perm = rng.permutation(n)
            for s0 in range(0, n, batch_size):
                idx_b = perm[s0 : s0 + batch_size]
                xb = x_t[idx_b].to(self.device)
                yb = y_t[idx_b].to(self.device)
                Bv, Tv, _ = xb.shape
                feats_n, out_s = self._extract_sens_feat_tensor(xb, training=(self.sens_layer is not None))
                logits = (feats_n @ self.W_sym) * 6.0
                probs = torch.softmax(logits, dim=1)
                delta_sym = T_cls[yb] - probs  # [B, n_assemblies]

                if self.sens_layer is not None and out_s is not None:
                    retro_feat = delta_sym @ self.R_sym_sens.T  # [B, n_win * h_sens]
                    rw = retro_feat.view(Bv, self.n_ro_windows, self.h_sens)
                    chunks = torch.tensor_split(torch.arange(Tv, device=self.device), self.n_ro_windows)
                    mod_seq = torch.empty((Tv, Bv, self.h_sens), dtype=torch.float32, device=self.device)
                    for wi, tids in enumerate(chunks):
                        if tids.numel() > 0:
                            mod_seq[tids] = rw[:, wi, :].unsqueeze(0)
                    self.sens_layer.update_from_mod_seq(
                        out_s,
                        mod_seq,
                        lr_w=self.eta_sens * lrs,
                        wd=float(self.sens_cfg.rh_decay),
                        lr_d=0.05 * lrs,
                        lr_rec=0.010 * lrs,
                        is_unsupervised=False,
                    )

                g_sym = (feats_n.T @ delta_sym) / float(max(1, Bv))
                self.v_sym = 0.90 * self.v_sym + 0.10 * (g_sym * g_sym)
                step_sym = g_sym / (torch.sqrt(self.v_sym) + 1e-3)
                self.W_sym = torch.clamp(self.W_sym + self.eta_sym * lrs * (step_sym - 0.01 * self.W_sym), -10.0, 10.0)
        self.W_sym = F.normalize(self.W_sym, dim=0, eps=1e-6)

    @torch.no_grad()
    def encode_sequence_assemblies(
        self,
        X_seq: np.ndarray,
        n_words: int,
        *,
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
    ) -> List[torch.Tensor]:
        """Run Stage 1 -> Stage 2 on continuous phrase stream and return list of [N, n_assemblies] vectors."""
        chunks = self.segment_word_chunks(X_seq, n_words, mode=boundary_mode)
        S_words: List[torch.Tensor] = []
        for ch in chunks:
            parts = []
            x_c = torch.from_numpy(ch)
            for s0 in range(0, len(x_c), batch_size):
                fn, _ = self._extract_sens_feat_tensor(x_c[s0 : s0 + batch_size], training=False)
                parts.append(self.discretize_feats(fn, lesion_mode=lesion_mode))
            S_words.append(torch.cat(parts, dim=0))
        return S_words

    @torch.no_grad()
    def _predict_step(
        self,
        wm_fast: torch.Tensor,
        wm_ctx: torch.Tensor,
        *,
        lesion_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if lesion_mode == "no_trans_plasticity":
            z = torch.zeros_like(wm_fast)
            return z, z, z
        wf = torch.zeros_like(wm_fast) if lesion_mode == "no_wm" else wm_fast
        wc = torch.zeros_like(wm_ctx) if lesion_mode in ("no_wm", "no_wm_ctx") else wm_ctx
        if lesion_mode == "no_merge":
            m_bind = torch.zeros((wf.shape[0], self.merge_dim), dtype=torch.float32, device=self.device)
        else:
            m_bind = F.normalize(torch.relu(wc @ self.P_ctx) * torch.relu(wf @ self.P_fast), dim=1, eps=1e-6)
        return wf @ self.W_trans_adj, wc @ self.W_trans_ctx, m_bind @ self.W_trans_merge

    @torch.no_grad()
    def train_grammar_sequence_unsupervised(
        self,
        X_seq: np.ndarray,
        n_words: int,
        *,
        epochs: int = 12,
        batch_size: int = 32,
        boundary_mode: str = "fixed",
        update_branches: Tuple[str, ...] = ("adj", "ctx", "merge"),
        seed: Optional[int] = None,
    ) -> float:
        """Pure 0%-label Stage-3 transition learning over Stage-2 discrete symbol assemblies."""
        S_words = self.encode_sequence_assemblies(X_seq, n_words, boundary_mode=boundary_mode, batch_size=batch_size)
        n = S_words[0].shape[0]
        rng = np.random.default_rng(self.seed + 707 if seed is None else int(seed))
        mse_last = 0.0
        for ep in range(epochs):
            lrs = 0.35 + 0.65 * 0.5 * (1.0 + float(np.cos(np.pi * ep / max(1, epochs))))
            perm = rng.permutation(n)
            mses = []
            for s0 in range(0, n, batch_size):
                idb = torch.from_numpy(perm[s0 : s0 + batch_size]).to(self.device)
                Bv = max(1, int(idb.numel()))
                wm_ctx = S_words[0][idb]
                for w in range(1, n_words):
                    wm_fast = S_words[w - 1][idb]
                    tgt = S_words[w][idb]
                    if "adj" in update_branches and (n_words == 2 or w == 1):
                        s_adj = wm_fast @ self.W_trans_adj
                        e_adj = tgt - s_adj
                        mses.append(float((e_adj * e_adj).mean().item()))
                        ga = (wm_fast.T @ e_adj) / float(Bv)
                        self.v_trans_adj = 0.90 * self.v_trans_adj + 0.10 * (ga * ga)
                        self.W_trans_adj = torch.clamp(
                            self.W_trans_adj + self.eta_trans * lrs * (ga / (torch.sqrt(self.v_trans_adj) + 1e-3) - 0.005 * self.W_trans_adj),
                            -10.0,
                            10.0,
                        )
                    if w >= 2 and "ctx" in update_branches:
                        s_ctx = wm_ctx @ self.W_trans_ctx
                        e_ctx = tgt - s_ctx
                        mses.append(float((e_ctx * e_ctx).mean().item()))
                        gc = (wm_ctx.T @ e_ctx) / float(Bv)
                        self.v_trans_ctx = 0.90 * self.v_trans_ctx + 0.10 * (gc * gc)
                        self.W_trans_ctx = torch.clamp(
                            self.W_trans_ctx + self.eta_trans * lrs * (gc / (torch.sqrt(self.v_trans_ctx) + 1e-3) - 0.005 * self.W_trans_ctx),
                            -10.0,
                            10.0,
                        )
                    if w >= 2 and "merge" in update_branches:
                        m_bind = F.normalize(torch.relu(wm_ctx @ self.P_ctx) * torch.relu(wm_fast @ self.P_fast), dim=1, eps=1e-6)
                        s_mrg = m_bind @ self.W_trans_merge
                        e_mrg = tgt - s_mrg
                        mses.append(float((e_mrg * e_mrg).mean().item()))
                        gm = (m_bind.T @ e_mrg) / float(Bv)
                        self.v_trans_merge = 0.90 * self.v_trans_merge + 0.10 * (gm * gm)
                        self.W_trans_merge = torch.clamp(
                            self.W_trans_merge + self.eta_trans * 1.25 * lrs * (gm / (torch.sqrt(self.v_trans_merge) + 1e-3) - 0.005 * self.W_trans_merge),
                            -10.0,
                            10.0,
                        )
            if mses:
                mse_last = float(np.mean(mses))
        return mse_last

    @torch.no_grad()
    def evaluate_grammar_mmn(
        self,
        X_gram: np.ndarray,
        X_odd: np.ndarray,
        n_words: int,
        *,
        task_type: str = "bigram",
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Evaluate grammatical vs oddball prediction surprise & assembly cosine match."""
        S_g = self.encode_sequence_assemblies(X_gram, n_words, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size)
        S_o = self.encode_sequence_assemblies(X_odd, n_words, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size)

        def _scores(S_list: List[torch.Tensor]) -> Tuple[np.ndarray, np.ndarray]:
            wm_ctx = S_list[0]
            wm_fast = S_list[-2]
            tgt = S_list[-1]
            s_adj, s_ctx, s_mrg = self._predict_step(wm_fast, wm_ctx, lesion_mode=lesion_mode)
            if task_type == "bigram":
                s_hat = s_adj
            elif task_type == "nonadj":
                s_hat = s_ctx + 0.10 * s_adj
            elif task_type == "merge":
                s_hat = s_mrg if lesion_mode != "no_merge" else (0.5 * s_adj + 0.5 * s_ctx)
            else:
                raise ValueError(f"Unknown task_type: {task_type}")
            norm_h = s_hat.norm(dim=1)
            cos = (F.normalize(s_hat, dim=1, eps=1e-8) * tgt).sum(dim=1)
            cos = torch.where(norm_h < 1e-7, torch.zeros_like(cos), cos)
            surp = (1.0 - cos).cpu().numpy()
            return surp, cos.cpu().numpy()

        sg, cg = _scores(S_g)
        so, co = _scores(S_o)
        return {
            "auroc": self._binary_auroc(so, sg),
            "mean_cos_gram": float(np.mean(cg)),
            "mean_cos_odd": float(np.mean(co)),
        }

    @torch.no_grad()
    def evaluate_sensory_deviant_mmn(
        self,
        X_std: np.ndarray,
        X_dev: np.ndarray,
        *,
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
        win_start: int = 21,
        win_end: int = 42,
    ) -> float:
        """Evaluate Stage-1 acoustic deviant MMN (survives Stage-3 WM lesions)."""
        def _seq_err(X_np: np.ndarray) -> np.ndarray:
            xt = torch.from_numpy(np.asarray(X_np, dtype=np.float32))
            errs = []
            for s0 in range(0, len(xt), batch_size):
                xb = xt[s0 : s0 + batch_size].to(self.device)
                if xb.shape[1] < 2:
                    errs.append(np.zeros((len(xb),), dtype=np.float32))
                    continue
                if self.crossmodal_hub is not None:
                    zh, _, _ = self.crossmodal_hub._hub_from_single_or_both(xb, None)
                    x_hat = self.crossmodal_hub._predict_a(zh[:, :-1, :])
                else:
                    assert self.sens_layer is not None and self.W_sens_pred is not None
                    out = self.sens_layer.forward_sequence(xb, record_traces=False, update_homeo_f_avg=False, training=False)
                    z_s = DeepPAULAPredictiveSubstrate._causal_trace(out["O_seq"], 0.50)
                    x_hat = z_s[:, :-1, :] @ self.W_sens_pred
                e = ((xb[:, 1:, :] - x_hat) ** 2).mean(dim=2)
                w0 = max(0, min(e.shape[1] - 1, int(win_start) - 1))
                w1 = max(w0 + 1, min(e.shape[1], int(win_end) - 1))
                errs.append(e[:, w0:w1].mean(dim=1).cpu().numpy())
            return np.concatenate(errs, axis=0)

        return self._binary_auroc(_seq_err(X_dev), _seq_err(X_std))

    @torch.no_grad()
    def _compute_rel_coincidence(
        self,
        wm_ctx: torch.Tensor,
        wm_fast: torch.Tensor,
        tgt: torch.Tensor,
        *,
        lesion_mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute local assembly-similarity coincidence [cos(ctx,tgt), cos(fast,tgt), cos(ctx,fast)]."""
        if lesion_mode in ("no_wm", "no_rel", "no_trans_plasticity"):
            return torch.zeros((tgt.shape[0], 3), dtype=torch.float32, device=self.device)
        wc = torch.zeros_like(wm_ctx) if lesion_mode == "no_wm_ctx" else wm_ctx
        wf = wm_fast

        def _safe_cos(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            nu = u.norm(dim=1)
            nv = v.norm(dim=1)
            c = (F.normalize(u, dim=1, eps=1e-8) * F.normalize(v, dim=1, eps=1e-8)).sum(dim=1)
            return torch.where((nu < 1e-7) | (nv < 1e-7), torch.zeros_like(c), c)

        return torch.stack([_safe_cos(wc, tgt), _safe_cos(wf, tgt), _safe_cos(wc, wf)], dim=1)

    @torch.no_grad()
    def train_relational_rule_unsupervised(
        self,
        X_seq: np.ndarray,
        n_words: int = 3,
        *,
        boundary_mode: str = "fixed",
        batch_size: int = 32,
        rule_name: str = "default",
    ) -> Dict[str, float]:
        """Learn content-independent abstract relational template (e.g., ABA or ABB) online (0% labels)."""
        S_words = self.encode_sequence_assemblies(X_seq, n_words, boundary_mode=boundary_mode, batch_size=batch_size)
        rel_all = self._compute_rel_coincidence(S_words[0], S_words[-2], S_words[-1])
        mu = torch.zeros((3,), dtype=torch.float32, device=self.device)
        var = torch.ones((3,), dtype=torch.float32, device=self.device)
        inited = False
        for s0 in range(0, rel_all.shape[0], batch_size):
            rb = rel_all[s0 : s0 + batch_size]
            if rb.shape[0] == 0:
                continue
            b_mu = rb.mean(dim=0)
            b_var = rb.var(dim=0, unbiased=False) + 1e-3 if rb.shape[0] > 1 else torch.full_like(b_mu, 0.05)
            if not inited:
                mu.copy_(b_mu)
                var.copy_(b_var)
                inited = True
            else:
                mu.mul_(0.90).add_(0.10 * b_mu)
                var.mul_(0.90).add_(0.10 * b_var)
        self.rel_proto.copy_(mu)
        self.rel_var.copy_(var)
        self._rel_init = inited
        self.rel_rules[rule_name] = (mu.clone(), var.clone())
        return {
            "rel_ctx": float(mu[0].item()),
            "rel_fast": float(mu[1].item()),
            "rel_prev": float(mu[2].item()),
        }

    @torch.no_grad()
    def evaluate_relational_rule_mmn(
        self,
        X_gram: np.ndarray,
        X_odd: np.ndarray,
        n_words: int = 3,
        *,
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
        rule_name: str = "default",
    ) -> Dict[str, float]:
        """Evaluate zero-shot relational surprise (AUROC) and causal WM/identity coincidence metrics."""
        S_g = self.encode_sequence_assemblies(
            X_gram, n_words, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size
        )
        S_o = self.encode_sequence_assemblies(
            X_odd, n_words, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size
        )
        rg = self._compute_rel_coincidence(S_g[0], S_g[-2], S_g[-1], lesion_mode=lesion_mode)
        ro = self._compute_rel_coincidence(S_o[0], S_o[-2], S_o[-1], lesion_mode=lesion_mode)

        if rule_name in self.rel_rules:
            proto, var = self.rel_rules[rule_name]
            has_rule = True
        else:
            proto, var = self.rel_proto, self.rel_var
            has_rule = self._rel_init

        if lesion_mode in ("no_wm", "no_rel", "no_trans_plasticity") or not has_rule:
            auroc = 0.5
        else:
            w_rel = proto - proto.mean()
            sg = -(rg @ w_rel).cpu().numpy()
            so = -(ro @ w_rel).cpu().numpy()
            auroc = self._binary_auroc(so, sg)

        return {
            "auroc": float(auroc),
            "mean_r_ctx_gram": float(rg[:, 0].mean().item()),
            "mean_r_ctx_odd": float(ro[:, 0].mean().item()),
            "mean_r_fast_gram": float(rg[:, 1].mean().item()),
            "mean_r_fast_odd": float(ro[:, 1].mean().item()),
        }

    @torch.no_grad()
    def _compute_recursive4_coincidence(
        self,
        s0: torch.Tensor,
        s1: torch.Tensor,
        s2: torch.Tensor,
        s3: torch.Tensor,
        *,
        lesion_mode: Optional[str] = None,
    ) -> torch.Tensor:
        """Compute 6-synapse 4-word pairwise relational coincidence vector [r03, r13, r23, r12, r02, r01]."""
        if lesion_mode in ("no_wm", "no_rel", "no_trans_plasticity"):
            return torch.zeros((s3.shape[0], 6), dtype=torch.float32, device=self.device)
        w0 = torch.zeros_like(s0) if lesion_mode == "no_wm_slot0" else s0
        w1 = torch.zeros_like(s1) if lesion_mode == "no_wm_slot1" else s1
        w2 = torch.zeros_like(s2) if lesion_mode == "no_wm_slot2" else s2

        def _safe_cos(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            nu = u.norm(dim=1)
            nv = v.norm(dim=1)
            c = (F.normalize(u, dim=1, eps=1e-8) * F.normalize(v, dim=1, eps=1e-8)).sum(dim=1)
            return torch.where((nu < 1e-7) | (nv < 1e-7), torch.zeros_like(c), c)

        return torch.stack(
            [
                _safe_cos(w0, s3),
                _safe_cos(w1, s3),
                _safe_cos(w2, s3),
                _safe_cos(w1, w2),
                _safe_cos(w0, w2),
                _safe_cos(w0, w1),
            ],
            dim=1,
        )

    @torch.no_grad()
    def train_recursive_rule_unsupervised(
        self,
        X_seq: np.ndarray,
        *,
        rule_name: str = "abba",
        boundary_mode: str = "fixed",
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Learn content-independent 4-word recursive syntax rule (ABBA or ABAB) online (0% labels)."""
        S_words = self.encode_sequence_assemblies(X_seq, 4, boundary_mode=boundary_mode, batch_size=batch_size)
        rel_all = self._compute_recursive4_coincidence(S_words[0], S_words[1], S_words[2], S_words[3])
        mu = torch.zeros((6,), dtype=torch.float32, device=self.device)
        inited = False
        for b0 in range(0, rel_all.shape[0], batch_size):
            rb = rel_all[b0 : b0 + batch_size]
            if rb.shape[0] == 0:
                continue
            b_mu = rb.mean(dim=0)
            if not inited:
                mu.copy_(b_mu)
                inited = True
            else:
                mu.mul_(0.90).add_(0.10 * b_mu)
        self.rec4_rules[rule_name] = mu.clone()
        return {
            "r03": float(mu[0].item()),
            "r13": float(mu[1].item()),
            "r23": float(mu[2].item()),
            "r12": float(mu[3].item()),
            "r02": float(mu[4].item()),
            "r01": float(mu[5].item()),
        }

    @torch.no_grad()
    def evaluate_recursive_rule_mmn(
        self,
        X_gram: np.ndarray,
        X_odd: np.ndarray,
        *,
        rule_name: str = "abba",
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Evaluate zero-shot 4-word recursive rule surprise (AUROC) & slot coincidences."""
        S_g = self.encode_sequence_assemblies(
            X_gram, 4, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size
        )
        S_o = self.encode_sequence_assemblies(
            X_odd, 4, boundary_mode=boundary_mode, lesion_mode=lesion_mode, batch_size=batch_size
        )
        rg = self._compute_recursive4_coincidence(S_g[0], S_g[1], S_g[2], S_g[3], lesion_mode=lesion_mode)
        ro = self._compute_recursive4_coincidence(S_o[0], S_o[1], S_o[2], S_o[3], lesion_mode=lesion_mode)

        if lesion_mode in ("no_wm", "no_rel", "no_trans_plasticity") or (rule_name not in self.rec4_rules):
            auroc = 0.5
        else:
            proto = self.rec4_rules[rule_name]
            w_rel = proto - proto.mean()
            sg = -(rg @ w_rel).cpu().numpy()
            so = -(ro @ w_rel).cpu().numpy()
            auroc = self._binary_auroc(so, sg)

        return {
            "auroc": float(auroc),
            "mean_r03_gram": float(rg[:, 0].mean().item()),
            "mean_r03_odd": float(ro[:, 0].mean().item()),
            "mean_r13_gram": float(rg[:, 1].mean().item()),
            "mean_r13_odd": float(ro[:, 1].mean().item()),
            "mean_r12_gram": float(rg[:, 3].mean().item()),
            "mean_r12_odd": float(ro[:, 3].mean().item()),
        }

    @torch.no_grad()
    def run_online_rule_switching_stream(
        self,
        X_stream: np.ndarray,
        X_probe_aba: np.ndarray,
        X_probe_abb: np.ndarray,
        block_rules: Sequence[str],
        block_len: int,
        *,
        surprise_gated: bool = True,
        alpha_slow: float = 0.03,
        alpha_fast: float = 0.40,
        stress_thresh: float = 0.22,
        boundary_mode: str = "fixed",
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """Cue-free trial-by-trial online PFC rule-switching over unlabeled 3-word assembly stream."""
        S_st = self.encode_sequence_assemblies(X_stream, 3, boundary_mode=boundary_mode, batch_size=batch_size)
        S_pa = self.encode_sequence_assemblies(X_probe_aba, 3, boundary_mode=boundary_mode, batch_size=batch_size)
        S_pb = self.encode_sequence_assemblies(X_probe_abb, 3, boundary_mode=boundary_mode, batch_size=batch_size)

        rel_stream = self._compute_rel_coincidence(S_st[0], S_st[1], S_st[2])
        rel_pa = self._compute_rel_coincidence(S_pa[0], S_pa[1], S_pa[2])
        rel_pb = self._compute_rel_coincidence(S_pb[0], S_pb[1], S_pb[2])

        N_tot = int(rel_stream.shape[0])
        rel_active = rel_stream[0].clone()
        m_stress = 0.0
        auroc_curve: List[float] = []
        err_curve: List[float] = []

        for t in range(N_tot):
            blk = min(len(block_rules) - 1, t // max(1, int(block_len)))
            cur_rule = block_rules[blk]
            r_t = rel_stream[t]
            err_t = float((r_t - rel_active).abs().mean().item())
            m_stress = 0.60 * m_stress + 0.40 * err_t

            w_cur = rel_active - rel_active.mean()
            s_pa = -(rel_pa @ w_cur).cpu().numpy()
            s_pb = -(rel_pb @ w_cur).cpu().numpy()
            if cur_rule == "aba":
                auc_t = self._binary_auroc(s_pb, s_pa)
            else:
                auc_t = self._binary_auroc(s_pa, s_pb)
            auroc_curve.append(float(auc_t))
            err_curve.append(err_t)

            alpha_t = float(alpha_fast) if (surprise_gated and m_stress > float(stress_thresh)) else float(alpha_slow)
            rel_active = (1.0 - alpha_t) * rel_active + alpha_t * r_t

        block_aurocs: List[float] = []
        switch_ttc: List[int] = []
        switch_bursts: List[float] = []
        bl = max(1, int(block_len))
        for b_idx in range(len(block_rules)):
            s0 = b_idx * bl
            e0 = min(N_tot, (b_idx + 1) * bl)
            if e0 <= s0:
                continue
            mid = s0 + max(1, (e0 - s0) // 2)
            block_aurocs.append(float(np.mean(auroc_curve[mid:e0])))
            if b_idx > 0:
                ttc = e0 - s0
                for off in range(e0 - s0):
                    if auroc_curve[s0 + off] >= 0.85:
                        ttc = off + 1
                        break
                switch_ttc.append(int(ttc))
                pre0 = max(0, s0 - 10)
                pre_m = float(np.mean(err_curve[pre0:s0])) if s0 > pre0 else 1e-6
                post_m = float(np.mean(err_curve[s0 : min(e0, s0 + 3)]))
                switch_bursts.append(float(post_m / max(1e-6, pre_m)))

        return {
            "block_aurocs": block_aurocs,
            "mean_post_switch_auroc": float(np.mean(block_aurocs[1:])) if len(block_aurocs) > 1 else (block_aurocs[0] if block_aurocs else 0.5),
            "switch_trials_to_criterion": switch_ttc,
            "mean_ttc": float(np.mean(switch_ttc)) if switch_ttc else float(bl),
            "switch_burst_ratios": switch_bursts,
            "mean_burst_ratio": float(np.mean(switch_bursts)) if switch_bursts else 1.0,
            "final_auroc": float(auroc_curve[-1]) if auroc_curve else 0.5,
        }


class SpikingCognitivePAULACircuit:
    """100% Spiking Stage-3 PAULA Cognitive Microcircuit (PhaseRing + STP WM + NMDA Coincidence + ACC/PFC).

    Replaces all analytical cosine comparators and threshold if-branches with stateful
    Model-H PAULA neurons firing binary {0, 1} spikes tick-by-tick:
      1. `PhaseRing` (4 Model-H neurons): advances on acoustic `O_onset` spikes.
      2. `WM_0..WM_{K-1}` (n_assemblies Model-H neurons each with Mongillo STP `u_stp, x_stp`).
      3. `D_0..D_{K-1}` (2-compartment proximal sensory x distal WM NMDA dendritic coincidence sheets).
      4. `R_pool` (n_rel Model-H relational integrator neurons gated by `PhaseRing` x `D_k`).
      5. `ACC_err` (2 * n_rel Model-H mismatch neurons comparing `z_rel` against spiking `PFC_rule`).
      6. `PFC_rule` (mutually-inhibitory Model-H pools with SFA driven continuously by `M_stress`).
    """

    def __init__(
        self,
        substrate: SymbolicAssemblyPAULASubstrate,
        *,
        n_wm_slots: int = 3,
        t_word: int = 14,
        k_pfc_pools: int = 2,
        pfc_pool_size: int = 12,
        calibrated_spiking: bool = False,
        nmda_noise_floor: float = 1.15,
        rel_lat_inh: float = 0.28,
        seed: int = 11,
        device: Optional[torch.device] = None,
    ):
        self.substrate = substrate
        self.n_assemblies = int(substrate.n_assemblies)
        self.n_wm_slots = int(n_wm_slots)
        self.t_word = max(8, int(t_word))
        self.k_pfc_pools = max(2, int(k_pfc_pools))
        self.pfc_pool_size = max(4, int(pfc_pool_size))
        self.calibrated_spiking = bool(calibrated_spiking)
        self.nmda_noise_floor = float(nmda_noise_floor)
        self.rel_lat_inh = float(rel_lat_inh)
        self.seed = int(seed)
        self.device = device if device is not None else substrate.device
        self.spiking_rules: Dict[str, torch.Tensor] = {}

        # Unified Stage-3 + PFC Connectome (ONE state, ONE connectivity graph, ONE global clock)
        def _mk_cfg(lam: float, r_b: float, c_r: int, *, sfa: bool = False, sfa_i: float = 0.16, sfa_d: float = 0.92) -> PAULASpikingConfig:
            return PAULASpikingConfig(
                lambda_param=float(lam),
                r_base=float(r_b),
                b_base=float(r_b),
                c=int(c_r),
                max_delay=0,
                homeostatic_r=False,
                ei_shunting=False,
                sfa_enabled=bool(sfa),
                sfa_inc=float(sfa_i),
                sfa_decay=float(sfa_d),
                n_branches=1,
                use_rust_kernel=False,
            )

        lam_rel = (1.0 / 0.28) if self.calibrated_spiking else (1.0 / 0.38)
        r_rel = 0.50 if self.calibrated_spiking else 0.48
        lam_acc = (1.0 / 0.30) if self.calibrated_spiking else (1.0 / 0.40)
        r_acc = 0.32 if self.calibrated_spiking else 0.30
        regions = [
            ("phase", 4, _mk_cfg(1.0 / 0.30, 0.75, 2)),
            ("wm", self.n_wm_slots * self.n_assemblies, _mk_cfg(1.0 / 0.36, 0.52, 2)),
            ("coinc", self.n_wm_slots * self.n_assemblies, _mk_cfg(1.0 / 0.40, 0.50, 2)),
            ("rel_3", 3, _mk_cfg(lam_rel, r_rel, 2)),
            ("acc_pos_3", 3, _mk_cfg(lam_acc, r_acc, 2)),
            ("acc_neg_3", 3, _mk_cfg(lam_acc, r_acc, 2)),
            ("rel_6", 6, _mk_cfg(lam_rel, r_rel, 2)),
            ("acc_pos_6", 6, _mk_cfg(lam_acc, r_acc, 2)),
            ("acc_neg_6", 6, _mk_cfg(lam_acc, r_acc, 2)),
            ("pfc", self.k_pfc_pools * self.pfc_pool_size, _mk_cfg(1.0 / 0.45, 0.35, 2, sfa=True, sfa_i=0.16, sfa_d=0.92)),
        ]
        self.connectome = PAULAConnectome(regions, seed=self.seed, device=self.device)
        self.connectome.set_region_k_wta("phase", 1)
        scale_d = (8.0 / float(max(4, self.substrate.k_asm))) if getattr(self.substrate, "flat_sdr", False) else 1.0
        p_cap = 0.90 if self.calibrated_spiking else 1.5
        self.connectome.configure_cognitive_microcircuit(
            n_assemblies=self.n_assemblies,
            n_wm_slots=self.n_wm_slots,
            k_pfc_pools=self.k_pfc_pools,
            pfc_pool_size=self.pfc_pool_size,
            calibrated_spiking=self.calibrated_spiking,
            nmda_noise_floor=self.nmda_noise_floor,
            rel_lat_inh=self.rel_lat_inh,
            scale_d=scale_d,
            p_cap=p_cap,
        )

    @torch.no_grad()
    def encode_continuous_spike_stream(
        self,
        X_seq: np.ndarray,
        n_words: int,
        *,
        boundary_mode: str = "fixed",
        batch_size: int = 32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Convert Stage 1-2 assembly patterns into continuous {0, 1} spike trains (no slot index passed)."""
        S_words = self.substrate.encode_sequence_assemblies(
            X_seq, n_words, boundary_mode=boundary_mode, batch_size=batch_size
        )
        N = int(S_words[0].shape[0])
        T_tot = int(n_words) * self.t_word
        O_sym = torch.zeros((N, T_tot, self.n_assemblies), dtype=torch.float32, device=self.device)
        O_onset = torch.zeros((N, T_tot), dtype=torch.float32, device=self.device)

        for w in range(int(n_words)):
            t0 = w * self.t_word
            O_onset[:, t0] = 1.0
            if getattr(self.substrate, "flat_sdr", False):
                rate = (S_words[w] > 1e-6).to(torch.float32) * 0.78
            else:
                rate = torch.clamp(S_words[w] * 1.55, 0.0, 0.98)
            acc = torch.zeros((N, self.n_assemblies), dtype=torch.float32, device=self.device)
            for dt in range(1, self.t_word - 1):
                acc = acc + rate
                sp = (acc >= 1.0).to(torch.float32)
                acc = acc - sp
                O_sym[:, t0 + dt, :] = sp
        return O_sym, O_onset

    @torch.no_grad()
    def run_spiking_trial(
        self,
        O_sym_stream: torch.Tensor,
        O_onset: torch.Tensor,
        *,
        n_rel: int = 6,
        active_pfc_rule: Optional[torch.Tensor] = None,
        w_pfc_to_rel: Optional[torch.Tensor] = None,
        lesion_mode: Optional[str] = None,
        conn_state: Optional[Dict[str, Any]] = None,
        tick_offset: int = 0,
        pfc_tonic: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """Run unified single-clock PAULAConnectome Stage-3 + PFC rollout strictly over continuous spike trains."""
        O_sym_d = O_sym_stream.to(device=self.device, dtype=torch.float32)
        O_on_d = O_onset.to(device=self.device, dtype=torch.float32)
        B, T_tot, A = O_sym_d.shape
        K = self.n_wm_slots
        nr = int(n_rel)

        st = conn_state if conn_state is not None else self.connectome.init_state(B)
        if conn_state is not None:
            # Reset only sensory/WM/relational/ACC trial slices while keeping persistent PFC attractor & M_vector
            sl_pfc = self.connectome.slices["pfc"]
            pfc_s = st["S"][:, sl_pfc].clone()
            pfc_o = st["O"][:, sl_pfc].clone()
            pfc_tl = st["t_last_fire"][:, sl_pfc].clone()
            pfc_sfa = st["a_sfa"][:, sl_pfc].clone()
            pfc_m = st["M_vector"][:, sl_pfc, :].clone()
            fresh = self.connectome.init_state(B)
            for k_s, v_s in fresh.items():
                if k_s in st and torch.is_tensor(st[k_s]):
                    st[k_s].copy_(v_s)
            st["S"][:, sl_pfc].copy_(pfc_s)
            st["O"][:, sl_pfc].copy_(pfc_o)
            st["t_last_fire"][:, sl_pfc].copy_(pfc_tl)
            st["a_sfa"][:, sl_pfc].copy_(pfc_sfa)
            st["M_vector"][:, sl_pfc, :].copy_(pfc_m)

        p_cap = 0.90 if self.calibrated_spiking else 1.5
        if active_pfc_rule is not None and w_pfc_to_rel is not None:
            pred_base = torch.clamp(active_pfc_rule @ w_pfc_to_rel, 0.0, p_cap)
        elif w_pfc_to_rel is not None:
            pred_base = torch.clamp(w_pfc_to_rel.view(1, nr), 0.0, p_cap)
        else:
            pred_base = torch.zeros((1, nr), dtype=torch.float32, device=self.device)

        sl_wm = self.connectome.slices["wm"]
        sl_co = self.connectome.slices["coinc"]
        sl_rel = self.connectome.slices[f"rel_{nr}"]
        sl_ap = self.connectome.slices[f"acc_pos_{nr}"]
        sl_an = self.connectome.slices[f"acc_neg_{nr}"]
        sl_pfc = self.connectome.slices["pfc"]

        O_wm_hist = torch.zeros((B, T_tot, K, A), dtype=torch.float32, device=self.device)
        O_D_hist = torch.zeros((B, T_tot, K, A), dtype=torch.float32, device=self.device)
        O_rel_hist = torch.zeros((B, T_tot, nr), dtype=torch.float32, device=self.device)
        O_pos_hist = torch.zeros((B, T_tot, nr), dtype=torch.float32, device=self.device)
        O_neg_hist = torch.zeros((B, T_tot, nr), dtype=torch.float32, device=self.device)
        O_pfc_hist = torch.zeros((B, T_tot, self.k_pfc_pools * self.pfc_pool_size), dtype=torch.float32, device=self.device)

        wm_slot_mask = torch.ones((1, K, 1), dtype=torch.float32, device=self.device)
        if lesion_mode == "no_wm":
            wm_slot_mask.zero_()
        elif lesion_mode == "no_wm_slot0":
            wm_slot_mask[:, 0, :] = 0.0
        elif lesion_mode == "no_wm_slot1" and K > 1:
            wm_slot_mask[:, 1, :] = 0.0
        elif lesion_mode == "no_wm_slot2" and K > 2:
            wm_slot_mask[:, 2, :] = 0.0

        for t in range(T_tot):
            O_all = self.connectome.step_cognitive_tick(
                st,
                int(tick_offset) + t,
                O_sym_d[:, t, :],
                O_on_d[:, t : t + 1],
                n_rel=nr,
                pred_base=pred_base,
                wm_slot_mask=wm_slot_mask,
                lesion_mode=lesion_mode,
                pfc_tonic=pfc_tonic,
            )
            O_wm_hist[:, t] = O_all[:, sl_wm].view(B, K, A)
            O_D_hist[:, t] = O_all[:, sl_co].view(B, K, A)
            O_rel_hist[:, t] = O_all[:, sl_rel]
            O_pos_hist[:, t] = O_all[:, sl_ap]
            O_neg_hist[:, t] = O_all[:, sl_an]
            O_pfc_hist[:, t] = O_all[:, sl_pfc]

        rel_counts = O_rel_hist.sum(dim=1)
        acc_tot = (O_pos_hist + O_neg_hist).sum(dim=(1, 2))
        return {
            "O_wm": O_wm_hist,
            "O_D": O_D_hist,
            "O_rel": O_rel_hist,
            "O_acc_pos": O_pos_hist,
            "O_acc_neg": O_neg_hist,
            "O_pfc": O_pfc_hist,
            "rel_spike_counts": rel_counts,
            "acc_spike_total": acc_tot,
            "pfc_m_stress": float(st["M_vector"][:, sl_pfc, 0].mean().item()),
        }

    @torch.no_grad()
    def train_spiking_rule_unsupervised(
        self,
        X_seq: np.ndarray,
        n_words: int = 3,
        *,
        rule_name: str = "default",
        boundary_mode: str = "fixed",
        epochs: int = 12,
        batch_size: int = 32,
        eta_rule: float = 0.90,
    ) -> Dict[str, float]:
        """Learn top-down PFC->R_pool expectation purely via spiking ACC_err prediction-error plasticity."""
        nr = 3 if int(n_words) <= 3 else 6
        O_sym, O_on = self.encode_continuous_spike_stream(
            X_seq, int(n_words), boundary_mode=boundary_mode, batch_size=batch_size
        )
        w_rule = torch.full(
            (1, nr),
            0.0 if self.calibrated_spiking else 0.10,
            dtype=torch.float32,
            device=self.device,
        )
        n_ep = max(24, int(epochs)) if self.calibrated_spiking else max(1, int(epochs))
        eta_r = 2.80 if (self.calibrated_spiking and abs(float(eta_rule) - 0.90) < 1e-6) else float(eta_rule)
        N = int(O_sym.shape[0])
        for _ in range(n_ep):
            for s0 in range(0, N, max(1, int(batch_size))):
                out = self.run_spiking_trial(
                    O_sym[s0 : s0 + batch_size],
                    O_on[s0 : s0 + batch_size],
                    n_rel=nr,
                    w_pfc_to_rel=w_rule,
                )
                if self.calibrated_spiking:
                    e_net = (out["O_acc_pos"].mean(dim=(0, 1)) - 0.45 * out["O_acc_neg"].mean(dim=(0, 1))).view(1, nr)
                    comp = 0.85 * e_net.mean(dim=1, keepdim=True) + 0.03 * w_rule.mean(dim=1, keepdim=True)
                    bistab = 1.6 * w_rule * (w_rule - 0.20) * (0.80 - w_rule)
                    w_rule = torch.clamp(w_rule + eta_r * (e_net - comp) + bistab, 0.0, 0.85)
                else:
                    e_vec = (out["O_acc_pos"].mean(dim=(0, 1)) - out["O_acc_neg"].mean(dim=(0, 1))).view(1, nr)
                    w_rule = torch.clamp(w_rule + eta_r * e_vec, 0.0, 1.2)
        self.spiking_rules[rule_name] = w_rule.detach().clone()
        return {"w_mean": float(w_rule.mean().item()), "w_max": float(w_rule.max().item())}

    @torch.no_grad()
    def evaluate_spiking_rule_mmn(
        self,
        X_gram: np.ndarray,
        X_odd: np.ndarray,
        n_words: int = 3,
        *,
        rule_name: str = "default",
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
    ) -> Dict[str, float]:
        """Evaluate zero-shot MMN AUROC strictly from real Model-H ACC_err spike counts."""
        nr = 3 if int(n_words) <= 3 else 6
        w_rule = self.spiking_rules.get(rule_name)
        if w_rule is None or lesion_mode in ("no_wm", "no_rel", "no_nmda_coinc", "no_trans_plasticity"):
            Og, on_g = self.encode_continuous_spike_stream(X_gram, int(n_words), boundary_mode=boundary_mode, batch_size=batch_size)
            Oo, on_o = self.encode_continuous_spike_stream(X_odd, int(n_words), boundary_mode=boundary_mode, batch_size=batch_size)
            res_g = self.run_spiking_trial(Og, on_g, n_rel=nr, w_pfc_to_rel=w_rule, lesion_mode=lesion_mode)
            res_o = self.run_spiking_trial(Oo, on_o, n_rel=nr, w_pfc_to_rel=w_rule, lesion_mode=lesion_mode)
            rg = res_g["rel_spike_counts"]
            ro = res_o["rel_spike_counts"]
            out_d: Dict[str, float] = {
                "auroc": 0.5,
                "mean_acc_spikes_gram": float(res_g["acc_spike_total"].mean().item()),
                "mean_acc_spikes_odd": float(res_o["acc_spike_total"].mean().item()),
                "r02_gram": float(rg[:, 1].mean().item()) if nr >= 2 else 0.0,
                "r02_odd": float(ro[:, 1].mean().item()) if nr >= 2 else 0.0,
                "r12_gram": float(rg[:, 2].mean().item()) if nr >= 3 else 0.0,
                "r12_odd": float(ro[:, 2].mean().item()) if nr >= 3 else 0.0,
            }
            if nr == 6:
                out_d.update(
                    {
                        "r03_gram": float(rg[:, 3].mean().item()),
                        "r03_odd": float(ro[:, 3].mean().item()),
                        "r13_gram": float(rg[:, 4].mean().item()),
                        "r13_odd": float(ro[:, 4].mean().item()),
                    }
                )
            return out_d

        Og, on_g = self.encode_continuous_spike_stream(X_gram, int(n_words), boundary_mode=boundary_mode, batch_size=batch_size)
        Oo, on_o = self.encode_continuous_spike_stream(X_odd, int(n_words), boundary_mode=boundary_mode, batch_size=batch_size)
        sg_list, so_list, rg_list, ro_list = [], [], [], []
        for s0 in range(0, len(Og), max(1, int(batch_size))):
            res_g = self.run_spiking_trial(Og[s0 : s0 + batch_size], on_g[s0 : s0 + batch_size], n_rel=nr, w_pfc_to_rel=w_rule, lesion_mode=lesion_mode)
            sg_list.append(res_g["acc_spike_total"])
            rg_list.append(res_g["rel_spike_counts"])
        for s0 in range(0, len(Oo), max(1, int(batch_size))):
            res_o = self.run_spiking_trial(Oo[s0 : s0 + batch_size], on_o[s0 : s0 + batch_size], n_rel=nr, w_pfc_to_rel=w_rule, lesion_mode=lesion_mode)
            so_list.append(res_o["acc_spike_total"])
            ro_list.append(res_o["rel_spike_counts"])
        sg = torch.cat(sg_list, dim=0).cpu().numpy()
        so = torch.cat(so_list, dim=0).cpu().numpy()
        rg = torch.cat(rg_list, dim=0)
        ro = torch.cat(ro_list, dim=0)
        auroc = SymbolicAssemblyPAULASubstrate._binary_auroc(so, sg)
        out_d = {
            "auroc": float(auroc),
            "mean_acc_spikes_gram": float(np.mean(sg)),
            "mean_acc_spikes_odd": float(np.mean(so)),
            "r02_gram": float(rg[:, 1].mean().item()) if nr >= 2 else 0.0,
            "r02_odd": float(ro[:, 1].mean().item()) if nr >= 2 else 0.0,
            "r12_gram": float(rg[:, 2].mean().item()) if nr >= 3 else 0.0,
            "r12_odd": float(ro[:, 2].mean().item()) if nr >= 3 else 0.0,
        }
        if nr == 6:
            out_d.update(
                {
                    "r03_gram": float(rg[:, 3].mean().item()),
                    "r03_odd": float(ro[:, 3].mean().item()),
                    "r13_gram": float(rg[:, 4].mean().item()),
                    "r13_odd": float(ro[:, 4].mean().item()),
                }
            )
        return out_d

    @torch.no_grad()
    def run_spiking_rule_switching_stream(
        self,
        X_stream: np.ndarray,
        X_probe_aba: np.ndarray,
        X_probe_abb: np.ndarray,
        block_rules: Sequence[str],
        block_len: int,
        *,
        boundary_mode: str = "fixed",
        lesion_mode: Optional[str] = None,
        batch_size: int = 32,
    ) -> Dict[str, Any]:
        """100% spiking PFC attractor + continuous PAULA M_stress rule switching (ZERO if-branches)."""
        O_st, on_st = self.encode_continuous_spike_stream(X_stream, 3, boundary_mode=boundary_mode, batch_size=batch_size)
        O_pa, on_pa = self.encode_continuous_spike_stream(X_probe_aba, 3, boundary_mode=boundary_mode, batch_size=batch_size)
        O_pb, on_pb = self.encode_continuous_spike_stream(X_probe_abb, 3, boundary_mode=boundary_mode, batch_size=batch_size)

        K_p = self.k_pfc_pools
        P_sz = self.pfc_pool_size
        N_tot = int(O_st.shape[0])

        # Spiking PFC mutually-inhibitory attractor pools hosted directly inside self.connectome
        st_stream = self.connectome.init_state(1)
        sl_pfc = self.connectome.slices["pfc"]
        st_stream["S"][:, sl_pfc].view(K_p, P_sz)[0, :] = 0.65
        pfc_rate = torch.zeros((K_p,), dtype=torch.float32, device=self.device)
        pfc_rate[0] = 1.0

        # Learned top-down expectation matrix [K_p, 3]
        W_pfc_to_rel = torch.full(
            (K_p, 3),
            0.05 if self.calibrated_spiking else 0.10,
            dtype=torch.float32,
            device=self.device,
        )

        auroc_curve: List[float] = []
        err_curve: List[float] = []
        stress_curve: List[float] = []
        T_trial = int(O_st.shape[1])

        for t in range(N_tot):
            blk = min(len(block_rules) - 1, t // max(1, int(block_len)))
            cur_rule = block_rules[blk]

            # 1. Probe AUROC using current spiking PFC rule distribution -> ACC_err spikes
            act_rule = pfc_rate.unsqueeze(0)
            res_pa = self.run_spiking_trial(O_pa, on_pa, n_rel=3, active_pfc_rule=act_rule, w_pfc_to_rel=W_pfc_to_rel)
            res_pb = self.run_spiking_trial(O_pb, on_pb, n_rel=3, active_pfc_rule=act_rule, w_pfc_to_rel=W_pfc_to_rel)
            s_pa = res_pa["acc_spike_total"].cpu().numpy()
            s_pb = res_pb["acc_spike_total"].cpu().numpy()
            auc_t = (
                SymbolicAssemblyPAULASubstrate._binary_auroc(s_pb, s_pa)
                if cur_rule == "aba"
                else SymbolicAssemblyPAULASubstrate._binary_auroc(s_pa, s_pb)
            )
            auroc_curve.append(float(auc_t))

            # 2. Single-clock unified connectome trial (WM + NMDA + R_pool + ACC -> W_mod -> PFC M_vector & attractor)
            res_t = self.run_spiking_trial(
                O_st[t : t + 1],
                on_st[t : t + 1],
                n_rel=3,
                active_pfc_rule=act_rule,
                w_pfc_to_rel=W_pfc_to_rel,
                lesion_mode=lesion_mode,
                conn_state=st_stream,
                tick_offset=t * T_trial,
                pfc_tonic=0.42,
            )
            acc_mag = float(res_t["acc_spike_total"].mean().item()) / (6.0 if self.calibrated_spiking else 12.0)
            err_curve.append(acc_mag)
            m_stress = 0.0 if lesion_mode == "no_acc_m_stress" else float(res_t["pfc_m_stress"])
            stress_curve.append(m_stress)

            pool_spk_sum = res_t["O_pfc"][:, -12:, :].view(1, 12, K_p, P_sz).sum(dim=(0, 1, 3))
            tot_pfc_spk = float(pool_spk_sum.sum().item())
            if tot_pfc_spk > 1e-6:
                pfc_rate = pool_spk_sum / tot_pfc_spk

            # 3. Continuous three-factor spiking ACC -> PFC weight update (smooth NM gain, ZERO if-branches)
            nm = 1.0 + 4.5 * m_stress
            err_dir = (res_t["O_acc_pos"].mean(dim=(0, 1)) - res_t["O_acc_neg"].mean(dim=(0, 1))).unsqueeze(0)
            if self.calibrated_spiking:
                err_c = err_dir - 0.35 * err_dir.mean(dim=1, keepdim=True)
                dw = 0.38 * nm * (pfc_rate.unsqueeze(1) @ err_c)
                W_pfc_to_rel = torch.clamp(W_pfc_to_rel + dw, 0.0, 0.85)
            else:
                dw = 0.08 * nm * (pfc_rate.unsqueeze(1) @ err_dir)
                W_pfc_to_rel = torch.clamp(W_pfc_to_rel + dw, 0.0, 1.2)

        block_aurocs: List[float] = []
        switch_ttc: List[int] = []
        switch_bursts: List[float] = []
        bl = max(1, int(block_len))
        for b_idx in range(len(block_rules)):
            s0 = b_idx * bl
            e0 = min(N_tot, (b_idx + 1) * bl)
            if e0 <= s0:
                continue
            mid = s0 + max(1, (e0 - s0) // 2)
            block_aurocs.append(float(np.mean(auroc_curve[mid:e0])))
            if b_idx > 0:
                ttc = e0 - s0
                for off in range(e0 - s0):
                    if auroc_curve[s0 + off] >= 0.85:
                        ttc = off + 1
                        break
                switch_ttc.append(int(ttc))
                pre0 = max(0, s0 - 10)
                pre_m = float(np.mean(err_curve[pre0:s0])) if s0 > pre0 else 1e-6
                post_m = float(np.mean(err_curve[s0 : min(e0, s0 + 3)]))
                switch_bursts.append(float(post_m / max(1e-6, pre_m)))

        return {
            "block_aurocs": block_aurocs,
            "mean_post_switch_auroc": float(np.mean(block_aurocs[1:])) if len(block_aurocs) > 1 else (block_aurocs[0] if block_aurocs else 0.5),
            "switch_trials_to_criterion": switch_ttc,
            "mean_ttc": float(np.mean(switch_ttc)) if switch_ttc else float(bl),
            "switch_burst_ratios": switch_bursts,
            "mean_burst_ratio": float(np.mean(switch_bursts)) if switch_bursts else 1.0,
            "final_auroc": float(auroc_curve[-1]) if auroc_curve else 0.5,
            "mean_m_stress": float(np.mean(stress_curve)) if stress_curve else 0.0,
        }


class SpikingHippocampalPAULAGraph:
    """100% PAULA+ALERM Spiking Hippocampal CA3 + Cortical SWR Shortcut Relational Engine.

    Pure local synaptic plasticity (0% backprop, 0% SVD, 0% graph search, 0% rank labels):
      1. Auto-associative CA3 attractor (`W_auto, b_auto`) with unsupervised peer/dropout cleanup.
      2. Asymmetric causal STDP transition (`W_fwd, b_fwd`) trained solely on adjacent `u -> v` pairs.
      3. GABAergic end-of-episode stop interneuron (`w_stop, b_stop`) distinguishing trial-end silence.
      4. Theta-paced spiking CA3 multi-hop algebraic replay (`O_ca3`, `O_stop`, SFA, Goal WM NMDA).
      5. Offline spontaneous Sharp-Wave Ripple (SWR) sleep consolidation (`0%` stored replay data)
         distilling multi-hop hippocampal trajectories into a 1-step cortical geometric shortcut (`W_sr`).
    """

    def __init__(
        self,
        substrate: SymbolicAssemblyPAULASubstrate,
        *,
        stop_thresh: float = 0.63,
        seed: int = 11,
    ):
        self.substrate = substrate
        self.A = int(substrate.n_assemblies)
        self.k_asm = int(substrate.k_asm)
        self.device = substrate.device
        self.stop_thresh = float(stop_thresh)
        self.seed = int(seed)
        self._off_eye = (1.0 - torch.eye(self.A, dtype=torch.float32, device=self.device))

        self.W_auto = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.b_auto = torch.full((1, self.A), -2.0, dtype=torch.float32, device=self.device)
        self.v_auto = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.vb_auto = torch.zeros((1, self.A), dtype=torch.float32, device=self.device)

        self.W_fwd = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.b_fwd = torch.full((1, self.A), -2.0, dtype=torch.float32, device=self.device)
        self.v_fwd = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.vb_fwd = torch.zeros((1, self.A), dtype=torch.float32, device=self.device)

        self.W_rev = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.b_rev = torch.full((1, self.A), -2.6, dtype=torch.float32, device=self.device)
        self.v_rev = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.vb_rev = torch.zeros((1, self.A), dtype=torch.float32, device=self.device)

        self.w_stop = torch.zeros((self.A, 1), dtype=torch.float32, device=self.device)
        self.b_stop = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
        self.v_stop = torch.zeros((self.A, 1), dtype=torch.float32, device=self.device)
        self.vb_stop = torch.zeros((1, 1), dtype=torch.float32, device=self.device)

        self.w_rstop = torch.zeros((self.A, 1), dtype=torch.float32, device=self.device)
        self.b_rstop = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
        self.v_rstop = torch.zeros((self.A, 1), dtype=torch.float32, device=self.device)
        self.vb_rstop = torch.zeros((1, 1), dtype=torch.float32, device=self.device)

        self.W_sr = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.b_sr = torch.full((1, self.A), -2.0, dtype=torch.float32, device=self.device)
        self.v_sr = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.vb_sr = torch.zeros((1, self.A), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def reset_synapses(self) -> None:
        """Reset all hippocampal CA3, stop interneuron, and cortical SR shortcut synapses."""
        for t_mat in (
            self.W_auto,
            self.v_auto,
            self.W_fwd,
            self.v_fwd,
            self.W_rev,
            self.v_rev,
            self.w_stop,
            self.v_stop,
            self.w_rstop,
            self.v_rstop,
            self.W_sr,
            self.v_sr,
        ):
            t_mat.zero_()
        for t_b in (self.vb_auto, self.vb_fwd, self.vb_rev, self.b_stop, self.vb_stop, self.b_rstop, self.vb_rstop, self.vb_sr):
            t_b.zero_()
        self.b_auto.fill_(-2.0)
        self.b_fwd.fill_(-2.0)
        self.b_rev.fill_(-2.6)
        self.b_sr.fill_(-2.0)

    @staticmethod
    def _kwta_spikes(S_mem: torch.Tensor, k: int) -> torch.Tensor:
        """Emit strictly binary {0, 1} k-WTA cortical/hippocampal population spikes."""
        _, idx = torch.topk(S_mem, k=min(int(k), int(S_mem.shape[1])), dim=1, largest=True)
        return torch.zeros_like(S_mem).scatter_(1, idx, 1.0)

    @staticmethod
    def _rms_edir_step(
        param: torch.Tensor,
        v_rms: torch.Tensor,
        grad: torch.Tensor,
        lr: float,
        *,
        decay: float = 0.0,
        clamp_lo: float = -3.5,
        clamp_hi: float = 3.5,
    ) -> None:
        """Local postsynaptic RMS-normalized PAULA E_dir synaptic update."""
        v_rms.mul_(0.90).add_(0.10 * (grad * grad))
        upd = grad / (torch.sqrt(v_rms) + 1e-3) - float(decay) * param
        param.add_(float(lr) * upd).clamp_(float(clamp_lo), float(clamp_hi))

    @torch.no_grad()
    def encode_words_binary_sdr(self, X_words: np.ndarray, *, batch_size: int = 64) -> torch.Tensor:
        """Convert isolated word spectrograms into strictly binary {0, 1} Stage-2 SDR spikes."""
        S = self.substrate.encode_sequence_assemblies(
            X_words, 1, boundary_mode="fixed", batch_size=batch_size
        )[0]
        return (S > 1e-6).to(torch.float32)

    @torch.no_grad()
    def _clean_ca3_cue(self, s_raw: torch.Tensor, *, use_auto: bool = True) -> torch.Tensor:
        O = s_raw.to(device=self.device, dtype=torch.float32).clone()
        if use_auto:
            for _ in range(2):
                O = self._kwta_spikes(O @ self.W_auto + self.b_auto + 1.4 * s_raw, self.k_asm)
        return O

    @torch.no_grad()
    def _step_ca3_hop(
        self,
        O_ca3: torch.Tensor,
        a_sfa: torch.Tensor,
        alive: torch.Tensor,
        *,
        no_stdp_fwd: bool = False,
        no_sfa: bool = False,
        no_auto: bool = False,
        no_stop: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one spiking theta replay cycle (4 LIF ticks) across CA3 & GABAergic O_stop."""
        if no_stop:
            O_stop = torch.zeros((O_ca3.shape[0], 1), dtype=torch.float32, device=self.device)
        else:
            p_stop = torch.sigmoid(O_ca3 @ self.w_stop + self.b_stop)
            O_stop = (p_stop >= self.stop_thresh).to(torch.float32)
            alive = alive * (1.0 - O_stop)

        if no_stdp_fwd:
            O_cur = torch.zeros_like(O_ca3)
            a_next = 0.72 * a_sfa + 0.65 * O_ca3
            return O_cur, a_next, alive, O_stop

        I_fwd = O_ca3 @ self.W_fwd + self.b_fwd
        S_mem = torch.zeros_like(O_ca3)
        O_cur = torch.zeros_like(O_ca3)
        for dt in range(4):
            if dt < 2:
                I_in = I_fwd - (0.75 * a_sfa + 0.45 * O_ca3 if not no_sfa else 0.0)
            else:
                I_auto = 0.0 if no_auto else 0.70 * (O_cur @ self.W_auto + self.b_auto)
                I_in = I_auto + 0.85 * I_fwd - (0.40 * a_sfa if not no_sfa else 0.0)
            S_mem = 0.35 * S_mem + 0.65 * I_in
            O_cur = self._kwta_spikes(S_mem, self.k_asm) * alive
        a_next = 0.72 * a_sfa + 0.65 * O_ca3
        return O_cur, a_next, alive, O_stop

    @torch.no_grad()
    def train_adjacent_pairs_online(
        self,
        S_u_list: Sequence[torch.Tensor],
        S_v_list: Sequence[torch.Tensor],
        *,
        epochs: int = 42,
        n_per_pair: int = 64,
        peer_cleanup: bool = True,
        update_stop: bool = True,
        reset: bool = True,
        train_reverse: bool = False,
        hyperpol_leak: bool = False,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Learn CA3 auto-attractor, asymmetric STDP edges, and stop interneuron from `u -> v` pairs only."""
        if not train_reverse and not hyperpol_leak:
            if reset:
                self.reset_synapses()
            rng = np.random.default_rng(self.seed + 101 if seed is None else int(seed))
            m_pairs = len(S_u_list)
            if m_pairs == 0:
                return {"w_fwd_rms": 0.0, "w_auto_rms": 0.0}

            for ep in range(int(epochs)):
                lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(max(1, epochs)))))
                su_parts, sv_parts = [], []
                for m in range(m_pairs):
                    um = S_u_list[m]
                    vm = S_v_list[m]
                    iu = rng.integers(0, len(um), size=n_per_pair)
                    iv = rng.integers(0, len(vm), size=n_per_pair)
                    su_parts.append(um[iu])
                    sv_parts.append(vm[iv])
                su = torch.cat(su_parts, dim=0).to(device=self.device, dtype=torch.float32)
                sv = torch.cat(sv_parts, dim=0).to(device=self.device, dtype=torch.float32)

                # 1. Local PAULA E_dir CA3 auto-associative attractor cleanup (masked-input local cleanup)
                sb = torch.cat([su, sv], dim=0)
                s_in = sb * (torch.rand_like(sb) >= 0.30).to(torch.float32)
                s_targ = sb
                ea = s_targ - torch.sigmoid(s_in @ self.W_auto + self.b_auto)
                ga = ((s_in.T @ ea) / float(len(sb))) * self._off_eye
                wd_inc = 0.015 if reset else 0.0
                blr_a = (0.045 * lrs) if reset else 0.0
                self._rms_edir_step(self.W_auto, self.v_auto, ga, 0.045 * lrs, decay=wd_inc, clamp_lo=-3.5, clamp_hi=3.5)
                self._rms_edir_step(self.b_auto, self.vb_auto, ea.mean(dim=0, keepdim=True), blr_a, clamp_lo=-4.5, clamp_hi=1.0)

                # Denoised CA3 representations for downstream causal transition & stop learning
                if (not reset) or (not peer_cleanup) or ep >= 6:
                    su_c = self._kwta_spikes(su @ self.W_auto + self.b_auto + 1.4 * su, self.k_asm)
                    sv_c = self._kwta_spikes(sv @ self.W_auto + self.b_auto + 1.4 * sv, self.k_asm)
                else:
                    su_c, sv_c = su, sv

                # 2. Asymmetric causal STDP transition: su_c -> sv_c (local PAULA E_dir)
                ef = sv_c - torch.sigmoid(su_c @ self.W_fwd + self.b_fwd)
                gf = ((su_c.T @ ef) / float(len(su_c))) * self._off_eye
                blr_f = (0.055 * lrs) if reset else 0.0
                self._rms_edir_step(self.W_fwd, self.v_fwd, gf, 0.055 * lrs, decay=wd_inc, clamp_lo=-3.5, clamp_hi=3.5)
                self._rms_edir_step(self.b_fwd, self.vb_fwd, ef.mean(dim=0, keepdim=True), blr_f, clamp_lo=-4.5, clamp_hi=1.0)

                # 3. GABAergic End-of-Episode Stop Interneuron (u -> 0, v -> 1 on initial episodes;
                # on incremental bridge updates reset=False, keep v -> 0 if top-k outgoing CA3 already drives a successor)
                if update_stop:
                    if reset:
                        x_st = torch.cat([su_c, sv_c], dim=0)
                        y_st = torch.cat(
                            [torch.zeros((len(su_c), 1), device=self.device), torch.ones((len(sv_c), 1), device=self.device)],
                            dim=0,
                        )
                    else:
                        has_succ = (
                            torch.topk(torch.sigmoid(sv_c @ self.W_fwd + self.b_fwd), k=self.k_asm, dim=1)
                            .values.mean(dim=1)
                            >= 0.35
                        )
                        keep_v = sv_c[~has_succ]
                        if len(keep_v) > 0:
                            x_st = torch.cat([su_c, keep_v], dim=0)
                            y_st = torch.cat(
                                [torch.zeros((len(su_c), 1), device=self.device), torch.ones((len(keep_v), 1), device=self.device)],
                                dim=0,
                            )
                        else:
                            x_st = su_c
                            y_st = torch.zeros((len(su_c), 1), device=self.device)
                    est = y_st - torch.sigmoid(x_st @ self.w_stop + self.b_stop)
                    gst = (x_st.T @ est) / float(len(x_st))
                    wd_st = 0.010 if reset else 0.0
                    self._rms_edir_step(self.w_stop, self.v_stop, gst, 0.060 * lrs, decay=wd_st, clamp_lo=-3.5, clamp_hi=3.5)
                    self._rms_edir_step(self.b_stop, self.vb_stop, est.mean(dim=0, keepdim=True), 0.060 * lrs if reset else 0.0, clamp_lo=-4.0, clamp_hi=2.0)

            return {
                "w_fwd_rms": float(torch.sqrt((self.W_fwd * self.W_fwd).mean()).item()),
                "w_auto_rms": float(torch.sqrt((self.W_auto * self.W_auto).mean()).item()),
            }

        # Bidirectional planning mode (Round 16): shuffled edge order + hyperpolarized resting leak
        if reset:
            self.reset_synapses()
            self.b_fwd.fill_(-2.6)
            self.b_rev.fill_(-2.6)
        rng = np.random.default_rng(self.seed + 101 if seed is None else int(seed))
        m_pairs = len(S_u_list)
        if m_pairs == 0:
            return {"w_fwd_rms": 0.0, "w_rev_rms": 0.0, "w_auto_rms": 0.0}

        wd_auto = 0.012 if reset else 0.0
        for ep in range(int(epochs)):
            lrs = 0.25 + 0.75 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(max(1, epochs)))))
            e_ord = rng.permutation(m_pairs)
            su_parts, sv_parts = [], []
            for m in e_ord:
                um = S_u_list[int(m)]
                vm = S_v_list[int(m)]
                iu = rng.integers(0, len(um), size=n_per_pair)
                iv = rng.integers(0, len(vm), size=n_per_pair)
                su_parts.append(um[iu])
                sv_parts.append(vm[iv])
            su = torch.cat(su_parts, dim=0).to(device=self.device, dtype=torch.float32)
            sv = torch.cat(sv_parts, dim=0).to(device=self.device, dtype=torch.float32)
            sb = torch.cat([su, sv], dim=0)

            # 1. Local PAULA E_dir CA3 auto-associative attractor cleanup (masked-input local cleanup)
            s_in = sb * (torch.rand_like(sb) >= 0.30).to(torch.float32)
            s_targ = sb
            ea = s_targ - torch.sigmoid(s_in @ self.W_auto + self.b_auto)
            ga = ((s_in.T @ ea) / float(len(sb))) * self._off_eye
            self._rms_edir_step(self.W_auto, self.v_auto, ga, 0.045 * lrs, decay=wd_auto, clamp_lo=-3.5, clamp_hi=3.5)
            self._rms_edir_step(
                self.b_auto,
                self.vb_auto,
                ea.mean(dim=0, keepdim=True),
                0.045 * lrs if reset else 0.0,
                clamp_lo=-4.5,
                clamp_hi=1.0,
            )

            # Use raw binary SDRs during bidirectional training to preserve cluster separation
            su_c, sv_c = su, sv

            # 2. Forward terminal-stop & Reverse root-stop GABAergic interneurons
            if update_stop:
                x_st = torch.cat([su_c, sv_c], dim=0)
                y_fst = torch.cat(
                    [torch.zeros((len(su_c), 1), device=self.device), torch.ones((len(sv_c), 1), device=self.device)],
                    dim=0,
                )
                efst = y_fst - torch.sigmoid(x_st @ self.w_stop + self.b_stop)
                self._rms_edir_step(self.w_stop, self.v_stop, (x_st.T @ efst) / float(len(x_st)), 0.065 * lrs, decay=0.008)
                self._rms_edir_step(
                    self.b_stop, self.vb_stop, efst.mean(dim=0, keepdim=True), 0.065 * lrs, clamp_lo=-4.0, clamp_hi=2.0
                )

                if train_reverse:
                    y_rst = 1.0 - y_fst
                    erst = y_rst - torch.sigmoid(x_st @ self.w_rstop + self.b_rstop)
                    self._rms_edir_step(
                        self.w_rstop, self.v_rstop, (x_st.T @ erst) / float(len(x_st)), 0.065 * lrs, decay=0.008
                    )
                    self._rms_edir_step(
                        self.b_rstop,
                        self.vb_rstop,
                        erst.mean(dim=0, keepdim=True),
                        0.065 * lrs,
                        clamp_lo=-4.0,
                        clamp_hi=2.0,
                    )

            # 3. True terminal/root detection (0.78 cleanly separates y=1.0 endpoints from 1-in-2-out y=0.67 nodes)
            if ep >= 10:
                is_term = torch.sigmoid(sv_c @ self.w_stop + self.b_stop).squeeze(1) >= 0.78
                is_root = (
                    torch.sigmoid(su_c @ self.w_rstop + self.b_rstop).squeeze(1) >= 0.78
                    if train_reverse
                    else torch.zeros(len(su_c), dtype=torch.bool, device=self.device)
                )
            else:
                is_term = torch.zeros(len(sv_c), dtype=torch.bool, device=self.device)
                is_root = torch.zeros(len(su_c), dtype=torch.bool, device=self.device)

            # 4. Forward causal STDP + terminal-silence inhibition with hyperpolarized resting leak
            x_f = torch.cat([su_c, sv_c[is_term]], dim=0) if is_term.any() else su_c
            y_f = torch.cat([sv_c, torch.zeros((int(is_term.sum()), self.A), device=self.device)], dim=0) if is_term.any() else sv_c
            ef = y_f - torch.sigmoid(x_f @ self.W_fwd + self.b_fwd)
            gf = ((x_f.T @ ef) / float(len(x_f))) * self._off_eye
            self._rms_edir_step(self.W_fwd, self.v_fwd, gf, 0.060 * lrs, decay=0.004, clamp_lo=-3.5, clamp_hi=3.5)
            self._rms_edir_step(
                self.b_fwd, self.vb_fwd, ef.mean(dim=0, keepdim=True), 0.045 * lrs, clamp_lo=-4.5, clamp_hi=-2.2
            )

            # 5. Reverse causal STDP + root-silence inhibition with hyperpolarized resting leak
            if train_reverse:
                x_r = torch.cat([sv_c, su_c[is_root]], dim=0) if is_root.any() else sv_c
                y_r = torch.cat([su_c, torch.zeros((int(is_root.sum()), self.A), device=self.device)], dim=0) if is_root.any() else su_c
                er = y_r - torch.sigmoid(x_r @ self.W_rev + self.b_rev)
                gr = ((x_r.T @ er) / float(len(x_r))) * self._off_eye
                self._rms_edir_step(self.W_rev, self.v_rev, gr, 0.060 * lrs, decay=0.004, clamp_lo=-3.5, clamp_hi=3.5)
                self._rms_edir_step(
                    self.b_rev, self.vb_rev, er.mean(dim=0, keepdim=True), 0.045 * lrs, clamp_lo=-4.5, clamp_hi=-2.2
                )

        return {
            "w_fwd_rms": float(torch.sqrt((self.W_fwd * self.W_fwd).mean()).item()),
            "w_rev_rms": float(torch.sqrt((self.W_rev * self.W_rev).mean()).item()),
            "w_auto_rms": float(torch.sqrt((self.W_auto * self.W_auto).mean()).item()),
        }

    @torch.no_grad()
    def measure_stop_probs(self, S_items_list: Sequence[torch.Tensor]) -> List[float]:
        """Measure GABAergic O_stop firing probability across items."""
        probs: List[float] = []
        for s_it in S_items_list:
            O_c = self._clean_ca3_cue(s_it.to(device=self.device, dtype=torch.float32), use_auto=True)
            probs.append(float(torch.sigmoid(O_c @ self.w_stop + self.b_stop).mean().item()))
        return probs

    @torch.no_grad()
    def run_algebraic_replay_batch(
        self,
        s_cue: torch.Tensor,
        s_goal: torch.Tensor,
        *,
        n_hops: int = 6,
        lesion_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run online multi-hop spiking CA3 replay + NMDA coincidence against held Goal WM."""
        no_auto = lesion_mode == "no_auto_attractor"
        no_sfa = lesion_mode == "no_sfa"
        no_stop = lesion_mode == "no_stop_gate"
        no_stdp = lesion_mode == "no_stdp_fwd"
        no_nmda = lesion_mode == "no_goal_nmda"

        O_ca3 = self._clean_ca3_cue(s_cue, use_auto=(not no_auto))
        V_dist = self._clean_ca3_cue(s_goal, use_auto=(not no_auto))
        B = int(O_ca3.shape[0])
        a_sfa = torch.zeros((B, self.A), dtype=torch.float32, device=self.device)
        alive = torch.ones((B, 1), dtype=torch.float32, device=self.device)

        O_ca3_hist = torch.zeros((B, int(n_hops), self.A), dtype=torch.float32, device=self.device)
        O_stop_hist = torch.zeros((B, int(n_hops), 1), dtype=torch.float32, device=self.device)
        hit_score = torch.zeros((B,), dtype=torch.float32, device=self.device)
        hit_lat = torch.full((B,), float(int(n_hops) + 1), dtype=torch.float32, device=self.device)

        coinc_floor = 0.25 * float(self.k_asm)
        coinc_lat_th = 0.45 * float(self.k_asm)
        gam = 1.0
        for h in range(int(n_hops)):
            O_ca3, a_sfa, alive, O_stop = self._step_ca3_hop(
                O_ca3,
                a_sfa,
                alive,
                no_stdp_fwd=no_stdp,
                no_sfa=no_sfa,
                no_auto=no_auto,
                no_stop=no_stop,
            )
            O_ca3_hist[:, h] = O_ca3
            O_stop_hist[:, h] = O_stop
            coinc = torch.zeros((B,), dtype=torch.float32, device=self.device) if no_nmda else (O_ca3 * V_dist).sum(dim=1)
            hit_score = torch.maximum(hit_score, torch.relu(coinc - coinc_floor) * gam)
            first_hit = (coinc >= coinc_lat_th) & (hit_lat > float(n_hops))
            hit_lat = torch.where(first_hit, torch.full_like(hit_lat, float(h + 1)), hit_lat)
            gam *= 0.90

        return {
            "O_ca3": O_ca3_hist,
            "O_stop": O_stop_hist,
            "hit_score": hit_score,
            "hit_lat": hit_lat,
        }

    @torch.no_grad()
    def consolidate_swr_sleep(
        self,
        *,
        epochs: int = 45,
        n_ripples: int = 192,
        n_hops: int = 6,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Spontaneous Sharp-Wave Ripple (SWR) offline sleep consolidation (0% stored replay data)."""
        self.W_sr.zero_()
        self.b_sr.fill_(-2.0)
        self.v_sr.zero_()
        self.vb_sr.zero_()
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 808 if seed is None else int(seed))
        B_rip = int(n_ripples)
        for ep in range(int(epochs)):
            lrs = 0.30 + 0.70 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(max(1, epochs)))))
            noise = torch.randn((B_rip, self.A), generator=gen, dtype=torch.float32).to(self.device)
            O0 = self._kwta_spikes(noise, self.k_asm)
            for _ in range(4):
                O0 = self._kwta_spikes(O0 @ self.W_auto + self.b_auto, self.k_asm)

            O_cur = O0.clone()
            a_sfa = torch.zeros((B_rip, self.A), dtype=torch.float32, device=self.device)
            alive = torch.ones((B_rip, 1), dtype=torch.float32, device=self.device)
            targ = torch.zeros((B_rip, self.A), dtype=torch.float32, device=self.device)
            gam = 1.0
            for _ in range(int(n_hops)):
                O_cur, a_sfa, alive, _ = self._step_ca3_hop(O_cur, a_sfa, alive)
                targ = torch.clamp(targ + gam * O_cur, 0.0, 1.0)
                gam *= 0.88

            esr = targ - torch.sigmoid(O0 @ self.W_sr + self.b_sr)
            gsr = ((O0.T @ esr) / float(B_rip)) * self._off_eye
            self._rms_edir_step(self.W_sr, self.v_sr, gsr, 0.055 * lrs, decay=0.015, clamp_lo=-3.5, clamp_hi=3.5)
            self._rms_edir_step(self.b_sr, self.vb_sr, esr.mean(dim=0, keepdim=True), 0.055 * lrs, clamp_lo=-4.5, clamp_hi=1.0)

        return {"w_sr_rms": float(torch.sqrt((self.W_sr * self.W_sr).mean()).item())}

    @torch.no_grad()
    def run_geometric_1step_batch(
        self,
        s_cue: torch.Tensor,
        s_goal: torch.Tensor,
        *,
        use_sr: bool = True,
        lesion_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """1-step Geometric shortcut inference via consolidated cortical `W_sr` + Goal WM NMDA."""
        no_auto = lesion_mode == "no_auto_attractor"
        no_stdp = lesion_mode == "no_stdp_fwd"
        no_nmda = lesion_mode == "no_goal_nmda"

        O_cue = self._clean_ca3_cue(s_cue, use_auto=(not no_auto))
        V_dist = self._clean_ca3_cue(s_goal, use_auto=(not no_auto))
        if no_stdp:
            O_sr = torch.zeros_like(O_cue)
        else:
            W_use, b_use = (self.W_sr, self.b_sr) if use_sr else (self.W_fwd, self.b_fwd)
            O_sr = ((O_cue @ W_use + b_use) >= -0.70).to(torch.float32)
        score = torch.zeros((O_cue.shape[0],), dtype=torch.float32, device=self.device) if no_nmda else (O_sr * V_dist).sum(dim=1)
        return {"O_sr": O_sr, "score": score}

    @torch.no_grad()
    def evaluate_transitive_chain(
        self,
        S_te: torch.Tensor,
        te_by_d: Sequence[np.ndarray],
        chain: Sequence[int],
        *,
        mode: str = "algebraic",
        n_hops: int = 6,
        n_q: int = 40,
        lesion_mode: Optional[str] = None,
        seed: int = 11,
    ) -> Dict[str, float]:
        """Evaluate zero-shot asymmetric transitive inference across all chain pairs (i < j)."""
        rng = np.random.default_rng(int(seed))
        L = len(chain)
        by_d_acc: Dict[int, List[float]] = {d: [] for d in range(1, L)}
        by_d_lat: Dict[int, List[float]] = {d: [] for d in range(1, L)}
        interior: List[float] = []

        for i in range(L):
            for j in range(i + 1, L):
                d = j - i
                ui = rng.choice(te_by_d[chain[i]], size=n_q, replace=True)
                vi = rng.choice(te_by_d[chain[j]], size=n_q, replace=True)
                su = S_te[ui].to(device=self.device, dtype=torch.float32)
                sv = S_te[vi].to(device=self.device, dtype=torch.float32)

                if mode == "algebraic":
                    rf = self.run_algebraic_replay_batch(su, sv, n_hops=n_hops, lesion_mode=lesion_mode)
                    rr = self.run_algebraic_replay_batch(sv, su, n_hops=n_hops, lesion_mode=lesion_mode)
                    sf, sr = rf["hit_score"], rr["hit_score"]
                    vl = rf["hit_lat"][rf["hit_lat"] <= float(n_hops)]
                    if len(vl) > 0:
                        by_d_lat[d].append(float(vl.mean().item()))
                elif mode in ("geometric", "control_1step"):
                    use_sr = mode == "geometric"
                    sf = self.run_geometric_1step_batch(su, sv, use_sr=use_sr, lesion_mode=lesion_mode)["score"]
                    sr = self.run_geometric_1step_batch(sv, su, use_sr=use_sr, lesion_mode=lesion_mode)["score"]
                    by_d_lat[d].append(1.0)
                else:
                    raise ValueError(f"Unknown transitive evaluation mode: {mode}")

                acc = float(((sf > sr).to(torch.float32) + 0.5 * (sf == sr).to(torch.float32)).mean().item()) * 100.0
                by_d_acc[d].append(acc)
                if 1 <= i and j <= L - 2 and d >= 2:
                    interior.append(acc)

        non_adj = [a for d in range(2, L) for a in by_d_acc[d]]
        out: Dict[str, float] = {
            "non_adj_acc": float(np.mean(non_adj)) if non_adj else 50.0,
            "interior_acc": float(np.mean(interior)) if interior else 50.0,
        }
        dists = list(range(1, L))
        d_accs = [float(np.mean(by_d_acc[d])) for d in dists]
        d_lats = [float(np.mean(by_d_lat[d])) if by_d_lat[d] else float(n_hops + 1) for d in dists]
        for d, ac, lt in zip(dists, d_accs, d_lats):
            out[f"d{d}_acc"] = ac
            out[f"d{d}_lat"] = lt

        # Linear SDE accuracy slope vs symbolic distance & latency-distance correlation
        dx = np.asarray(dists, dtype=np.float64)
        ya = np.asarray(d_accs, dtype=np.float64)
        var_x = float(np.var(dx))
        out["sde_slope"] = float(np.cov(dx, ya, ddof=0)[0, 1] / var_x) if var_x > 1e-9 else 0.0

        valid_pairs = [(float(d), float(np.mean(by_d_lat[d]))) for d in dists if len(by_d_lat[d]) > 0]
        if len(valid_pairs) >= 2 and np.std([p[1] for p in valid_pairs]) > 1e-6:
            vx = np.asarray([p[0] for p in valid_pairs], dtype=np.float64)
            vy = np.asarray([p[1] for p in valid_pairs], dtype=np.float64)
            out["latency_distance_corr"] = float(np.corrcoef(vx, vy)[0, 1])
        else:
            out["latency_distance_corr"] = 0.0
        return out

    @torch.no_grad()
    def relax_backward_desirability(
        self,
        s_goal: torch.Tensor,
        *,
        obs_list: Sequence[torch.Tensor] = (),
        n_sweeps: int = 3,
        n_hops: int = 5,
        gamma: float = 0.62,
        br_pen: float = 2.2,
        obs_gaba: float = 5.5,
        lesion_mode: Optional[str] = None,
        seed: int = 77,
    ) -> Dict[str, torch.Tensor]:
        """Run VTE alternating reverse theta sweeps from Goal to relax apical dendritic desirability `Z_des`."""
        no_rev = lesion_mode == "no_bwd_desirability"
        no_obs = lesion_mode == "no_obs_gaba"
        match_th = max(2.0, 0.35 * float(self.k_asm))

        O_g = (s_goal.to(device=self.device, dtype=torch.float32) > 1e-6).to(torch.float32)
        B = int(O_g.shape[0])
        obs_vecs = [(o.to(device=self.device, dtype=torch.float32) > 1e-6).to(torch.float32) for o in obs_list]

        if obs_vecs and not no_obs:
            for ov in obs_vecs:
                in_obs = ((O_g * ov).sum(dim=1, keepdim=True) >= match_th).to(torch.float32)
                O_g = O_g * (1.0 - in_obs)

        Z = O_g.clone()
        if no_rev:
            return {"Z_des": Z, "O_rev": O_g.unsqueeze(1)}

        obs_sum = torch.zeros_like(O_g)
        if obs_vecs and not no_obs:
            for ov in obs_vecs:
                obs_sum = torch.clamp(obs_sum + ov, 0.0, 1.0)

        a_branch = torch.zeros((B, self.A), dtype=torch.float32, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        all_spikes: List[torch.Tensor] = []

        for _ in range(int(n_sweeps)):
            O_cur = O_g.clone()
            a_sfa = torch.zeros((B, self.A), dtype=torch.float32, device=self.device)
            alive = (O_cur.sum(dim=1, keepdim=True) >= 1.0).to(torch.float32)
            gam = float(gamma)
            for h in range(int(n_hops)):
                p_rs = torch.sigmoid(O_cur @ self.w_rstop + self.b_rstop)
                alive = alive * (1.0 - (p_rs >= 0.78).to(torch.float32))

                branch_term = float(br_pen) * a_branch if h == 0 else 0.40 * float(br_pen) * a_branch
                I_eff = (O_cur @ self.W_rev + self.b_rev) - float(obs_gaba) * obs_sum - (0.85 * a_sfa + 0.65 * O_cur) - branch_term
                p_r = torch.sigmoid(I_eff)
                top_p = torch.topk(p_r, k=min(self.k_asm, self.A), dim=1).values.mean(dim=1, keepdim=True)
                p_med = p_r.median(dim=1, keepdim=True).values
                valid = ((top_p >= 0.12) & ((top_p - p_med) >= 0.06)).to(torch.float32) * alive

                jit = 0.15 * torch.randn((B, self.A), generator=gen, dtype=torch.float32).to(self.device)
                S_mem = torch.zeros_like(O_cur)
                O_next = torch.zeros_like(O_cur)
                for dt in range(4):
                    if dt < 2:
                        I_in = I_eff + (jit if dt == 0 else 0.0)
                    else:
                        I_in = 0.85 * (O_next @ self.W_auto + self.b_auto) + 0.75 * I_eff - float(obs_gaba) * obs_sum
                    S_mem = 0.35 * S_mem + 0.65 * I_in
                    O_next = self._kwta_spikes(S_mem, self.k_asm) * valid

                if obs_vecs and not no_obs:
                    for ov in obs_vecs:
                        in_obs = ((O_next * ov).sum(dim=1, keepdim=True) >= match_th).to(torch.float32)
                        O_next = O_next * (1.0 - in_obs)
                        valid = valid * (1.0 - in_obs)

                Z = torch.maximum(Z, gam * O_next)
                all_spikes.append(O_next)
                a_sfa = 0.72 * a_sfa + 0.65 * O_cur
                if h == 0:
                    a_branch = torch.clamp(a_branch + O_next, 0.0, 2.0)
                alive = valid
                O_cur = O_next
                gam *= float(gamma)

        O_rev = torch.stack(all_spikes, dim=1) if all_spikes else O_g.unsqueeze(1)
        return {"Z_des": Z, "O_rev": O_rev}

    @torch.no_grad()
    def plan_goal_directed_rollout(
        self,
        s_start: torch.Tensor,
        s_goal: torch.Tensor,
        Z_des: torch.Tensor,
        *,
        obs_list: Sequence[torch.Tensor] = (),
        max_hops: int = 5,
        alpha_shunt: float = 0.38,
        obs_gaba: float = 5.5,
        lesion_mode: Optional[str] = None,
        seed: int = 88,
    ) -> Dict[str, torch.Tensor]:
        """Plan shortest unblocked trajectory via proximal AMPA x apical NMDA coincidence + GABA obstacle veto."""
        no_fwd = lesion_mode == "no_stdp_fwd"
        no_obs = lesion_mode == "no_obs_gaba"
        no_nmda = lesion_mode == "no_nmda_gate"
        match_th = max(2.0, 0.35 * float(self.k_asm))

        O_cur = (s_start.to(device=self.device, dtype=torch.float32) > 1e-6).to(torch.float32)
        O_goal = (s_goal.to(device=self.device, dtype=torch.float32) > 1e-6).to(torch.float32)
        Z_d = torch.zeros_like(O_cur) if no_nmda else Z_des.to(device=self.device, dtype=torch.float32)
        B = int(O_cur.shape[0])

        obs_vecs = [(o.to(device=self.device, dtype=torch.float32) > 1e-6).to(torch.float32) for o in obs_list]
        obs_sum = torch.zeros_like(O_cur)
        if obs_vecs and not no_obs:
            for ov in obs_vecs:
                obs_sum = torch.clamp(obs_sum + ov, 0.0, 1.0)

        a_sfa = torch.zeros_like(O_cur)
        alive = torch.ones((B, 1), dtype=torch.float32, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        traj: List[torch.Tensor] = []
        hit_hop = torch.full((B,), float(int(max_hops) + 1), dtype=torch.float32, device=self.device)

        for h in range(int(max_hops)):
            if no_fwd:
                traj.append(torch.zeros_like(O_cur))
                continue

            p_st = torch.sigmoid(O_cur @ self.w_stop + self.b_stop)
            alive = alive * (1.0 - (p_st >= 0.78).to(torch.float32))

            I_fwd = O_cur @ self.W_fwd + self.b_fwd - float(obs_gaba) * obs_sum
            p_fwd = torch.sigmoid(I_fwd)
            top_pf = torch.topk(p_fwd, k=min(self.k_asm, self.A), dim=1).values.mean(dim=1, keepdim=True)
            p_med = p_fwd.median(dim=1, keepdim=True).values
            has_edge = ((top_pf >= 0.20) & ((top_pf - p_med) >= 0.06)).to(torch.float32)
            shunt_th = torch.clamp(float(alpha_shunt) * top_pf, min=0.14)
            p_prox = torch.relu(p_fwd - shunt_th)

            I_nmda = p_prox * (0.20 + 2.5 * Z_d)
            I_nmda = I_nmda + 0.025 * torch.randn((B, self.A), generator=gen, dtype=torch.float32).to(self.device)
            I_nmda = I_nmda - 0.15 * a_sfa - 0.22 * O_cur - (0.60 * obs_sum if (obs_vecs and not no_obs) else 0.0)

            top_v, top_i = torch.topk(I_nmda, k=min(self.k_asm, self.A), dim=1)
            valid = (top_v.mean(dim=1, keepdim=True) >= 0.020).to(torch.float32) * has_edge * alive
            O_raw = torch.zeros_like(O_cur).scatter_(1, top_i, 1.0) * valid
            O_next = self._kwta_spikes(0.65 * (O_raw @ self.W_auto + self.b_auto) + 2.0 * O_raw - float(obs_gaba) * obs_sum, self.k_asm) * valid

            if obs_vecs and not no_obs:
                for ov in obs_vecs:
                    in_obs = ((O_next * ov).sum(dim=1, keepdim=True) >= match_th).to(torch.float32)
                    O_next = O_next * (1.0 - in_obs)
                    valid = valid * (1.0 - in_obs)

            traj.append(O_next)
            a_sfa = 0.72 * a_sfa + 0.65 * O_cur
            coinc_g = (O_next * O_goal).sum(dim=1)
            arrived = (coinc_g >= match_th) & (hit_hop > float(max_hops))
            hit_hop = torch.where(arrived, torch.full_like(hit_hop, float(h + 1)), hit_hop)
            alive = alive * (1.0 - (coinc_g >= match_th).to(torch.float32).unsqueeze(1)) * valid
            O_cur = O_next

        return {"O_plan": torch.stack(traj, dim=1), "hit_hop": hit_hop}


class PurePAULAHippocampalCircuit:
    """100% Unified Single-Clock PAULAConnectome Hippocampal CA3 + 2-Compartment Larkum BAC Planning Circuit.

    Every spiking neuron population lives as an anatomical slice inside ONE `self.connectome: PAULAConnectome`
    stepping synchronously on ONE global clock (`step_tick`), with zero Python inter-layer glue:
      - `connectome.slices["obs_gaba"]`: Spiking GABAergic obstacle suppression interneuron sheet (`W_inh -> ca3_rev/ca3_fwd`)
      - `connectome.slices["ca3_rev"]`: Reverse theta goal-wave CA3 sheet (`W_apical -> ca3_fwd`)
      - `connectome.slices["ca3_fwd"]`: Forward 2-compartment Larkum BAC planning CA3 sheet (`W_exc -> goal_det`)
      - `connectome.slices["ca3_auto"]`: Auto-associative CA3 attractor sheet (`W_exc -> ca3_fwd` during SWR)
      - `connectome.slices["goal_det"]`: Physical PAULA goal-detector coincidence readout neuron
      - Optional `connectome.slices["sym"]`: Stage-2 Symbolic Assembly slice wired directly into CA3 (`attach_stage2_substrate`)
      - Zero sigmoid/RMSProp/autograd, zero topk/kwta/median/batch k-NN, zero inline LIF stand-ins
      - 0%-data spontaneous CA3 SWR sleep replay with Bi-Poo asymmetric STDP into neocortical W_ctx
    """

    def __init__(
        self,
        n_neurons: int,
        *,
        k_est: float = 6.0,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        self.A = int(n_neurons)
        self.k_est = float(k_est)
        self.seed = int(seed)
        self.device = device if device is not None else torch.device("cpu")
        self.off = 1.0 - torch.eye(self.A, dtype=torch.float32, device=self.device)
        self._eye = torch.eye(self.A, dtype=torch.float32, device=self.device)
        self.sym_dim: int = 0
        self.W_sym_proj: Optional[torch.Tensor] = None

        self._rev_cfg = PAULASpikingConfig(
            lambda_param=3.0,
            r_base=0.45,
            b_base=0.65,
            c=3,
            max_delay=0,
            homeostatic_r=False,
            ei_shunting=True,
            g_shunt=0.40,
            beta_inh=0.10,
            w_lat_inh=0.12,
            sfa_enabled=True,
            sfa_inc=0.16,
            sfa_decay=0.92,
            n_branches=1,
            use_rust_kernel=False,
        )
        self._fwd_cfg = PAULASpikingConfig(
            lambda_param=3.6,
            r_base=0.48,
            b_base=0.68,
            c=3,
            max_delay=0,
            homeostatic_r=False,
            ei_shunting=True,
            g_shunt=0.80,
            beta_inh=0.35,
            w_lat_inh=0.22,
            sfa_enabled=True,
            sfa_inc=0.34,
            sfa_decay=0.96,
            n_branches=1,
            use_rust_kernel=False,
        )
        self._auto_cfg = PAULASpikingConfig(
            lambda_param=3.0,
            r_base=0.42,
            b_base=0.65,
            c=3,
            max_delay=0,
            homeostatic_r=False,
            ei_shunting=True,
            g_shunt=0.45,
            beta_inh=0.0,
            w_lat_inh=0.20,
            sfa_enabled=False,
            n_branches=1,
            use_rust_kernel=False,
        )
        self._gdet_cfg = PAULASpikingConfig(
            lambda_param=3.5,
            r_base=0.36,
            b_base=0.50,
            c=1,
            max_delay=0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
            n_branches=1,
            use_rust_kernel=False,
        )
        self._obs_cfg = PAULASpikingConfig(
            lambda_param=2.5,
            r_base=0.35,
            b_base=0.55,
            c=1,
            max_delay=0,
            homeostatic_r=False,
            ei_shunting=False,
            sfa_enabled=False,
            n_branches=1,
            use_rust_kernel=False,
        )

        self._build_connectome(sym_dim=0)
        self.reset_synapses()

    def _build_connectome(self, *, sym_dim: int = 0, sym_cfg: Optional[PAULASpikingConfig] = None) -> None:
        regions: List[Tuple[str, int, PAULASpikingConfig]] = []
        if sym_dim > 0 and sym_cfg is not None:
            regions.append(("sym", int(sym_dim), sym_cfg))
        regions.extend([
            ("obs_gaba", self.A, self._obs_cfg),
            ("ca3_rev", self.A, self._rev_cfg),
            ("ca3_fwd", self.A, self._fwd_cfg),
            ("ca3_auto", self.A, self._auto_cfg),
            ("goal_det", 1, self._gdet_cfg),
        ])
        self.sym_dim = int(sym_dim)
        self.connectome = PAULAConnectome(regions, seed=self.seed, device=self.device)

        sl_obs = self.connectome.slices["obs_gaba"]
        sl_rev = self.connectome.slices["ca3_rev"]
        sl_fwd = self.connectome.slices["ca3_fwd"]
        sl_auto = self.connectome.slices["ca3_auto"]

        # Synaptic alpha/trace & centering configuration per hippocampal region
        for sl_r in (sl_rev, sl_fwd, sl_auto):
            self.connectome.use_z_trace[sl_r] = True
            self.connectome.z_decay[sl_r] = 0.80
            self.connectome.center_f_avg[sl_r] = True
        self.connectome.use_z_trace[sl_obs] = True
        self.connectome.z_decay[sl_obs] = 0.65
        self.connectome.center_f_avg[sl_obs] = True

        # Apical NMDA compartment on ca3_fwd fed by ca3_rev axonal spikes
        self.connectome.apical_decay[sl_fwd] = 0.96
        self.connectome.apical_mod_gain[sl_fwd] = 4.5

        # Direct anatomical inhibitory & apical projections inside unified connectome
        self.connectome.connect_regions("obs_gaba", "ca3_rev", 1.80 * self._eye, kind="inh")
        self.connectome.connect_regions("obs_gaba", "ca3_fwd", 1.80 * self._eye, kind="inh")
        self.connectome.connect_regions("ca3_rev", "ca3_fwd", 0.24 * self._eye, kind="apical")
        self.connectome.connect_regions("ca3_auto", "ca3_fwd", 1.50 * self._eye, kind="exc")

        if self.sym_dim > 0 and self.sym_dim == self.A:
            self.connectome.connect_regions("sym", "ca3_fwd", 1.35 * self._eye, kind="exc")

    def attach_stage2_substrate(self, substrate: "SymbolicAssemblyPAULASubstrate") -> None:
        """Fuse Stage-2 symbolic assembly population directly into the hippocampal PAULAConnectome."""
        sym_cfg = (
            substrate.connectome.region_cfgs["sym"]
            if substrate.connectome is not None
            else self._auto_cfg
        )
        self.W_sym_proj = substrate.W_sym.detach().clone()
        self._build_connectome(sym_dim=int(substrate.n_assemblies), sym_cfg=sym_cfg)
        if substrate.connectome is not None:
            sl_s_src = substrate.connectome.slices["sym"]
            sl_s_dst = self.connectome.slices["sym"]
            self.connectome.F_avg[sl_s_dst].copy_(substrate.connectome.F_avg[sl_s_src])
        self._sync_layer_synapses()

    def _sync_layer_synapses(self) -> None:
        sl_obs = self.connectome.slices["obs_gaba"]
        sl_rev = self.connectome.slices["ca3_rev"]
        sl_fwd = self.connectome.slices["ca3_fwd"]
        sl_auto = self.connectome.slices["ca3_auto"]

        for sl_r in (sl_obs, sl_rev, sl_fwd, sl_auto):
            self.connectome.F_avg[sl_r].copy_(self.F_avg)

        self.connectome.connect_regions("ca3_rev", "ca3_rev", (self.W_rev * 3.10 + self.W_auto * 0.25) * self.g_syn, kind="exc")
        self.connectome.connect_regions("ca3_fwd", "ca3_fwd", (self.W_fwd * 2.85 + self.W_auto * 0.40) * self.g_syn, kind="exc")
        self.connectome.connect_regions("ca3_auto", "ca3_auto", (self.W_auto * 4.20) * self.g_syn, kind="exc")
        self.connectome.connect_regions("obs_gaba", "obs_gaba", self.W_auto * (0.50 * self.g_syn), kind="exc")

    def reset_synapses(self) -> None:
        self.W_auto = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.W_fwd = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.W_rev = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.W_ctx = torch.zeros((self.A, self.A), dtype=torch.float32, device=self.device)
        self.F_avg = torch.full((self.A,), self.k_est / float(max(1, self.A)), dtype=torch.float32, device=self.device)
        self.g_syn: float = 1.0
        self.mu_exc: float = 0.65
        self._sync_layer_synapses()

    @torch.no_grad()
    def learn_transitions(
        self,
        S_u_list: List[torch.Tensor],
        S_v_list: List[torch.Tensor],
        *,
        epochs: int = 35,
        n_per_pair: int = 16,
        lr: float = 0.14,
        reset: bool = True,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Learn CA3 auto-association and asymmetric forward/reverse STDP edges from u -> v spike pairs."""
        if reset:
            self.reset_synapses()
        rng = np.random.default_rng(self.seed + 101 if seed is None else int(seed))
        m_pairs = len(S_u_list)
        if m_pairs == 0:
            return {"w_fwd_rms": 0.0, "w_rev_rms": 0.0, "w_auto_rms": 0.0, "g_syn": float(self.g_syn)}

        for ep in range(int(epochs)):
            lrs = 0.35 + 0.65 * 0.5 * (1.0 + float(np.cos(np.pi * ep / float(max(1, epochs)))))
            eta = float(lr) * lrs
            order = rng.permutation(m_pairs)
            dWa = torch.zeros_like(self.W_auto)
            dWf = torch.zeros_like(self.W_fwd)
            dWr = torch.zeros_like(self.W_rev)
            n_tot = 0
            for m in order:
                um = S_u_list[int(m)]
                vm = S_v_list[int(m)]
                iu = rng.integers(0, len(um), size=int(n_per_pair))
                iv = rng.integers(0, len(vm), size=int(n_per_pair))
                su = um[iu].to(device=self.device, dtype=torch.float32)
                sv = vm[iv].to(device=self.device, dtype=torch.float32)
                sb = torch.cat([su, sv], dim=0)
                f_alpha = 0.04 if reset else 0.005
                self.F_avg = (1.0 - f_alpha) * self.F_avg + f_alpha * sb.mean(dim=0)
                mask = (torch.rand_like(sb) >= 0.30).to(torch.float32)
                sb_c = (sb * mask) - self.F_avg.unsqueeze(0)
                ea = sb - torch.clamp(sb_c @ self.W_auto, 0.0, 1.2)
                dWa += (sb_c.T @ ea) * self.off
                su_c = su - self.F_avg.unsqueeze(0)
                sv_c = sv - self.F_avg.unsqueeze(0)
                ef = sv - torch.clamp(su_c @ self.W_fwd, 0.0, 1.2)
                er = su - torch.clamp(sv_c @ self.W_rev, 0.0, 1.2)
                dWf += (su_c.T @ ef) * self.off
                dWr += (sv_c.T @ er) * self.off
                n_tot += len(su)
                pred_f = torch.clamp(su_c @ self.W_fwd, 0.0, 1.2)
                act_mean = float((pred_f * sv).sum().item() / max(1.0, float(sv.sum().item())))
                self.mu_exc = 0.94 * self.mu_exc + 0.06 * act_mean
            inv_n = 1.0 / float(max(1, n_tot))
            wd = 0.008 if reset else 0.002
            self.W_auto = torch.clamp(self.W_auto + eta * (dWa * (0.5 * inv_n) - wd * self.W_auto), -1.5, 1.5) * self.off
            self.W_fwd = torch.clamp(self.W_fwd + eta * (dWf * inv_n - wd * self.W_fwd), -1.5, 1.5) * self.off
            self.W_rev = torch.clamp(self.W_rev + eta * (dWr * inv_n - wd * self.W_rev), -1.5, 1.5) * self.off
        self.g_syn = float(np.clip(0.65 / max(0.12, self.mu_exc), 0.9, 5.0))
        self._sync_layer_synapses()
        return {
            "w_fwd_rms": float(torch.sqrt((self.W_fwd * self.W_fwd).mean()).item()),
            "w_rev_rms": float(torch.sqrt((self.W_rev * self.W_rev).mean()).item()),
            "w_auto_rms": float(torch.sqrt((self.W_auto * self.W_auto).mean()).item()),
            "g_syn": float(self.g_syn),
        }

    @torch.no_grad()
    def run_spiking_plan(
        self,
        O_start: torch.Tensor,
        O_goal: torch.Tensor,
        *,
        O_obs: Optional[torch.Tensor] = None,
        T_rev: int = 32,
        T_plan: int = 72,
        lesion_mode: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single unified PAULAConnectome simulation: reverse theta -> apical NMDA -> forward BAC -> goal_det."""
        B, A = O_start.shape
        O_s = O_start.to(device=self.device, dtype=torch.float32)
        O_g = O_goal.to(device=self.device, dtype=torch.float32)
        k_act = float(torch.clamp(self.F_avg.sum(), min=2.0).item())
        k_reg = torch.full((self.connectome.R,), k_act, dtype=torch.float32, device=self.device)

        sl_obs = self.connectome.slices["obs_gaba"]
        sl_rev = self.connectome.slices["ca3_rev"]
        sl_fwd = self.connectome.slices["ca3_fwd"]
        sl_auto = self.connectome.slices["ca3_auto"]
        sl_gd = self.connectome.slices["goal_det"]

        g_mask = O_g * (1.0 - O_s)
        g_denom = torch.clamp(g_mask.sum(dim=1, keepdim=True), min=1.0)
        # Wire goal_det synapse directly into W_exc when batch goal is shared; preserve per-sample mask when goals vary
        g_uniform = bool((g_mask - g_mask[:1]).abs().max().item() < 1e-6)
        w_gd_col = (2.2 * g_mask[0] / g_denom[0]).unsqueeze(1) if g_uniform else torch.zeros((A, 1), dtype=torch.float32, device=self.device)
        self.connectome.connect_regions("ca3_fwd", "goal_det", w_gd_col, kind="exc")

        st = self.connectome.init_state(B)
        I_ext = torch.zeros((B, self.connectome.N), dtype=torch.float32, device=self.device)

        if O_obs is not None and lesion_mode != "no_obs_gaba":
            ov = O_obs.to(device=self.device, dtype=torch.float32)
            if ov.ndim == 1:
                ov = ov.unsqueeze(0)
            if ov.shape[0] == 1 and B > 1:
                ov = ov.expand(B, -1)
            I_ext[:, sl_obs] = 1.25 * ov

        tr_n = max(0, int(T_rev))
        tp_n = max(0, int(T_plan))
        no_rev = tr_n == 0 or lesion_mode in ("no_reverse", "no_nmda_gating")
        no_nmda = tr_n == 0 or lesion_mode in ("no_reverse", "no_nmda_gating")

        # Temporarily hold auto->fwd silent during planning (used during SWR sleep)
        w_auto_fwd_saved = self.connectome.W_exc[sl_auto, sl_fwd].clone()
        self.connectome.W_exc[sl_auto, sl_fwd].zero_()
        w_ov = None
        if lesion_mode == "no_fwd":
            w_ov = self.connectome.W_exc.clone()
            w_ov[sl_fwd, sl_fwd].zero_()

        O_rev_seq = torch.zeros((tr_n, B, A), dtype=torch.float32, device=self.device)
        O_plan_seq = torch.zeros((tp_n, B, A), dtype=torch.float32, device=self.device)
        O_gdet_seq = torch.zeros((tp_n, B), dtype=torch.float32, device=self.device)
        first_hit_t = torch.full((B,), -1.0, dtype=torch.float32, device=self.device)
        V_apical_peak = torch.zeros((B, A), dtype=torch.float32, device=self.device)

        rec_scale = torch.ones((1, self.connectome.N), dtype=torch.float32, device=self.device)
        if tr_n == 0:
            rec_scale[:, sl_fwd] = 1.12

        # Freeze apical NMDA peak during forward planning phase via apical_decay = 1.0 after theta wave ends
        saved_ap_decay = float(self.connectome.apical_decay[sl_fwd].mean().item())
        self.connectome.apical_decay[sl_fwd] = 0.96

        T_total = tr_n + tp_n
        for t_glob in range(T_total):
            if t_glob < tr_n:
                if not no_rev:
                    I_th = 0.12 * (float(t_glob) / float(max(1, tr_n)))
                    I_ext[:, sl_rev] = 1.60 * O_g - I_th
                else:
                    I_ext[:, sl_rev] = 0.0
                I_ext[:, sl_fwd] = 0.0
                I_ext[:, sl_gd] = 0.0
                O_all = self.connectome.step_tick(
                    st,
                    t_glob,
                    I_ext=I_ext,
                    W_exc_override=w_ov,
                    disable_apical=no_rev,
                    k_est_by_region=k_reg,
                )
                if not no_rev:
                    O_rev_seq[t_glob] = O_all[:, sl_rev]
                    V_apical_peak = st["V_apical"][:, sl_fwd].clone()
            else:
                tf = t_glob - tr_n
                if tf == 0:
                    I_ext[:, sl_rev] = 0.0
                    self.connectome.apical_decay[sl_fwd] = 1.0
                I_ext[:, sl_fwd] = (1.35 * O_s) if tf < 3 else 0.0
                if (not g_uniform) and tf >= 1:
                    I_ext[:, sl_gd] = ((st["O"][:, sl_fwd] * g_mask).sum(dim=1, keepdim=True) / g_denom) * 2.2
                else:
                    I_ext[:, sl_gd] = 0.0
                O_all = self.connectome.step_tick(
                    st,
                    t_glob,
                    I_ext=I_ext,
                    rec_scale=rec_scale,
                    W_exc_override=w_ov,
                    disable_apical=no_nmda,
                    k_est_by_region=k_reg,
                )
                if tf == 0:
                    st["S"][:, sl_rev] = 0.0
                    st["O"][:, sl_rev] = 0.0
                    st["z_syn"][:, sl_rev] = 0.0
                    V_apical_peak = st["V_apical"][:, sl_fwd].clone()
                O_plan_seq[tf] = O_all[:, sl_fwd]
                if tf >= 1:
                    o_gd = O_all[:, sl_gd].squeeze(1)
                    O_gdet_seq[tf] = o_gd
                    first_hit_t = torch.where(
                        (o_gd > 0.5) & (first_hit_t < 0.0),
                        torch.full_like(first_hit_t, float(tf)),
                        first_hit_t,
                    )

        # Restore connectome state cleanly
        self.connectome.apical_decay[sl_fwd] = saved_ap_decay
        self.connectome.W_exc[sl_auto, sl_fwd] = w_auto_fwd_saved

        return {
            "O_rev_seq": O_rev_seq,
            "O_plan_seq": O_plan_seq,
            "V_apical": V_apical_peak,
            "O_gdet_seq": O_gdet_seq,
            "first_hit_t": first_hit_t,
            "goal_spikes": O_gdet_seq.sum(dim=0),
        }

    @torch.no_grad()
    def sleep_swr_replay(
        self,
        *,
        n_episodes: int = 400,
        T_swr: int = 40,
        lr_swr: float = 0.45,
        seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """0%-data spontaneous SWR sleep replay on unified PAULAConnectome + Bi-Poo STDP into W_ctx."""
        rng = torch.Generator(device="cpu").manual_seed(self.seed + 777 if seed is None else int(seed))
        B, A = int(n_episodes), self.A
        k_act = float(torch.clamp(self.F_avg.sum(), min=2.0).item())
        k_reg = torch.full((self.connectome.R,), k_act, dtype=torch.float32, device=self.device)
        noise_seed = (torch.rand((B, A), generator=rng) < (4.0 / float(max(1, A)))).to(device=self.device, dtype=torch.float32)

        sl_auto = self.connectome.slices["ca3_auto"]
        sl_fwd = self.connectome.slices["ca3_fwd"]
        st = self.connectome.init_state(B)
        st["O"][:, sl_auto] = noise_seed

        # Single continuous clock: ticks 0..13 ca3_auto attractor settling, ticks 14..14+T_swr-1 ca3_auto->ca3_fwd SWR
        w_auto_fwd_saved = self.connectome.W_exc[sl_auto, sl_fwd].clone()
        self.connectome.W_exc[sl_auto, sl_fwd].zero_()
        O_start = torch.zeros((B, A), dtype=torch.float32, device=self.device)
        for t in range(14):
            O_all = self.connectome.step_tick(st, t, k_est_by_region=k_reg, disable_apical=True)
            if t >= 9:
                O_start = torch.clamp(O_start + O_all[:, sl_auto], 0.0, 1.0)

        self.connectome.W_exc[sl_auto, sl_fwd] = w_auto_fwd_saved
        st["O"][:, sl_auto].zero_()
        st["S"][:, sl_auto].zero_()
        st["z_syn"][:, sl_auto].zero_()
        st["O"][:, sl_fwd] = O_start.clone()
        st["z_syn"][:, sl_fwd] = O_start.clone()
        hist: List[torch.Tensor] = [O_start.clone()]
        e_pre = torch.zeros((B, A), dtype=torch.float32, device=self.device)
        dW_tc = torch.zeros_like(self.W_ctx)
        n_act = 0
        rec_scale = torch.ones((1, self.connectome.N), dtype=torch.float32, device=self.device)
        rec_scale[:, sl_fwd] = 1.10

        for t_s in range(int(T_swr)):
            O_all = self.connectome.step_tick(
                st, 14 + t_s, rec_scale=rec_scale, k_est_by_region=k_reg, disable_apical=True
            )
            O_cur = O_all[:, sl_fwd]
            if len(hist) >= 3:
                e_pre = 0.94 * e_pre + hist[-3]
                active = (e_pre.sum(dim=1) >= 2.0) & (O_cur.sum(dim=1) >= 2.0)
                if active.any():
                    ec = e_pre[active]
                    oc = O_cur[active]
                    dW_tc += ((ec.T @ oc) - (oc.T @ ec)) * self.off
                    n_act += int(active.sum().item())
            hist.append(O_cur)
        if n_act > 0:
            upd = dW_tc / float(n_act)
            u_rms = float(torch.sqrt((upd * upd).mean()).item()) + 1e-8
            w_rms = float(torch.sqrt((self.W_fwd * self.W_fwd).mean()).item()) + 1e-6
            self.W_ctx = torch.clamp(self.W_ctx + float(lr_swr) * (w_rms / u_rms) * upd, -1.5, 1.5) * self.off
        return {
            "swr_active_steps": float(n_act),
            "mean_start_k": float(O_start.sum(dim=1).mean().item()),
        }

    @torch.no_grad()
    def evaluate_swr_one_step_ti(self, P_nodes: torch.Tensor) -> float:
        """Evaluate 1-step cortical TI transitive readout on binary node prototypes (j >= i + 2)."""
        P = P_nodes.to(device=self.device, dtype=torch.float32)
        n = int(P.shape[0])
        ok: List[float] = []
        for i in range(n):
            for j in range(i + 2, n):
                sf = float(((P[i] @ self.W_ctx) * P[j]).sum().item())
                sb = float(((P[j] @ self.W_ctx) * P[i]).sum().item())
                ok.append(1.0 if sf > sb else (0.5 if sf == sb else 0.0))
        return float(np.mean(ok) * 100.0) if ok else 0.0

    @torch.no_grad()
    def evaluate_swr_one_step_ti_samples(self, S_nodes: Sequence[torch.Tensor]) -> float:
        """Evaluate 1-step cortical TI readout directly over unseen-speaker binary sample sets (j >= i + 2)."""
        n = len(S_nodes)
        ok: List[float] = []
        for i in range(n):
            si = S_nodes[i].to(device=self.device, dtype=torch.float32)
            mi = si @ self.W_ctx
            for j in range(i + 2, n):
                sj = S_nodes[j].to(device=self.device, dtype=torch.float32)
                sf = float((mi.mean(dim=0) * sj.mean(dim=0)).sum().item())
                sb = float(((sj.mean(dim=0) @ self.W_ctx) * si.mean(dim=0)).sum().item())
                ok.append(1.0 if sf > sb else (0.5 if sf == sb else 0.0))
        return float(np.mean(ok) * 100.0) if ok else 0.0






