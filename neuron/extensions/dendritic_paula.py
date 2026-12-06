"""Active Dendritic-Delay Homeostatic PAULA extension (PAULA-D) and rank-order fusion.

Opt-in per neuron via ``metadata={"dendritic_paula": True, ...}``.
When ``dendritic_paula`` is omitted or False, ``DendriticPAULANeuron`` delegates
directly to ``Neuron.tick`` with bit-identical behavior.

Core local mechanisms (zero backpropagation, O(1) memory per synapse):
1. Multi-branch active dendrites: K compartments per neuron, each holding synaptic
   weights w_k, continuous dendritic delays d_k in [0, max_delay], a consolidation
   visit counter kappa_k, an active recruitment mask a_k, and optional apical/
   interoceptive context weights c_k.
2. Exact O(1) local spike-age delay plasticity via an alpha/exponential trace pair:
       z_i(t) = beta_z * z_i(t-1) + s_i(t)
       u_i(t) = beta_z * (u_i(t-1) + z_i(t-1))
   For an isolated impulse at t_0, u_i(t) / z_i(t) == t - t_0 exactly. On positive
   teaching modulation (M_1 > 0), the winning branch shifts each synapse's dendritic
   delay toward coinciding at the branch activation peak.
3. Divisive shunting dendritic normalization:
       D_k(t) = g_k(M_ctx) * <w_k, x_k(t)> / (eps + alpha * ||w_k||_2 * ||x_k(t)||_2
                                             + (1 - alpha) * 0.5 * (||w_k||_2^2 + ||x_k(t)||_2^2))
   where x_k(t) uses linearly interpolated delayed presynaptic taps from a finite
   history ring buffer. Bounded and scale-invariant under large gain shifts.
4. Dual-neuromodulator (M_0 / M_1) local structural & synaptic plasticity:
   - M_1 > 0: winner-only signed target-pull + local delay alignment + kappa_k increment
   - M_1 < 0: consolidation-attenuated false-positive depression on offending branch
   - M_0 surprise / novelty / consolidated-branch conflict: recruits dormant branch
     without overwriting existing consolidated branches.
5. Scale-free rank-order inter-module fusion (rank_order_fuse).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.signal import lfilter

from ..neuron import Neuron, NeuronEvent


def rank_order_fuse(
    score_dicts: Sequence[Mapping[Any, float]],
    top_m: int = 5,
    weights: Optional[Sequence[float]] = None,
) -> Dict[Any, float]:
    """Scale-free rank-order fusion across heterogeneous neural populations.

    Each module's scores are converted purely via rank order (highest score ->
    rank 0 -> vote 1.0; rank r -> max(0.0, 1.0 - r / m)), making fusion invariant
    to arbitrary gain/rate differences between modalities or need drives.

    Args:
        score_dicts: Sequence of mappings {candidate_id: scalar_score}.
        top_m: Number of top ranks receiving positive vote weight (>0).
        weights: Optional non-negative module salience weights (defaults to 1.0).

    Returns:
        Dictionary {candidate_id: fused_vote_score} summed across modules.
    """
    if not score_dicts:
        return {}
    if top_m <= 0:
        raise ValueError("top_m must be positive")
    if weights is None:
        mod_weights = [1.0] * len(score_dicts)
    else:
        if len(weights) != len(score_dicts):
            raise ValueError("weights length must match score_dicts length")
        mod_weights = [float(w) for w in weights]

    fused: Dict[Any, float] = {}
    for mod_idx, scores in enumerate(score_dicts):
        if not scores:
            continue
        mw = mod_weights[mod_idx]
        # Deterministic tie-breaking by key order after descending score
        ranked = sorted(scores.items(), key=lambda kv: (-float(kv[1]), str(kv[0])))
        for rank, (cand, _) in enumerate(ranked):
            vote = max(0.0, 1.0 - (rank / float(top_m))) if rank < top_m else 0.0
            fused[cand] = fused.get(cand, 0.0) + mw * vote
    return fused


def rank_order_votes_array(scores: np.ndarray, top_m: int = 5) -> np.ndarray:
    """Vectorized rank-order conversion for a batch/single vector [..., C]."""
    arr = np.asarray(scores, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    n_rows, n_cols = arr.shape
    m = min(int(top_m), n_cols)
    if m <= 0:
        raise ValueError("top_m must be positive")
    votes = np.zeros_like(arr, dtype=np.float64)
    # Descending rank via argsort on negated scores
    order = np.argsort(-arr, axis=1, kind="mergesort")
    vote_ramp = np.maximum(0.0, 1.0 - np.arange(n_cols, dtype=np.float64) / float(top_m))
    vote_ramp[m:] = 0.0
    rows = np.arange(n_rows)[:, None]
    votes[rows, order] = vote_ramp[None, :]
    return votes[0] if single else votes


def reliability_gated_rank_votes_array(
    scores: np.ndarray,
    top_m: int = 5,
    act_eps: float = 1e-5,
    snr_floor: float = 0.35,
    snr_scale: float = 1.25,
) -> np.ndarray:
    """Scale-invariant & dropout-safe rank-order votes gated by modality SNR & presence.

    Combines:
      1. Activity presence gate a = ||S||^2 / (||S||^2 + act_eps^2) -> 0 on dropped-out/silent input.
      2. Scale-invariant sharpness/SNR gate ((max(S) - median(S)) / (std(S) + eps) - floor) / scale
         clipped to [0, 1], which is mathematically invariant to positive rescaling (10x / 0.1x)
         while down-weighting flat or noisy uniform-like outputs.
    """
    arr = np.asarray(scores, dtype=np.float64)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
    votes = rank_order_votes_array(arr, top_m=top_m)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    n2 = norms * norms
    presence = n2 / (n2 + float(act_eps) * float(act_eps))
    med = np.median(arr, axis=1, keepdims=True)
    std = np.std(arr, axis=1, keepdims=True) + 1e-12
    snr = (np.max(arr, axis=1, keepdims=True) - med) / std
    sharpness = np.clip((snr - float(snr_floor)) / float(snr_scale), 0.0, 1.0)
    gated = votes * (presence * sharpness)
    return gated[0] if single else gated


def reliability_gated_rank_fuse(
    modality_scores: Sequence[np.ndarray],
    top_m: int = 4,
    act_eps: float = 1e-5,
    snr_floor: float = 0.35,
    snr_scale: float = 1.25,
) -> np.ndarray:
    """Fuse multiple modality score matrices [N, C] via reliability-gated rank votes."""
    if not modality_scores:
        raise ValueError("modality_scores must be non-empty")
    out = np.zeros_like(np.asarray(modality_scores[0], dtype=np.float64))
    for sc in modality_scores:
        out += reliability_gated_rank_votes_array(
            sc,
            top_m=top_m,
            act_eps=act_eps,
            snr_floor=snr_floor,
            snr_scale=snr_scale,
        )
    return out


def compute_branch_shunting_activations(
    weights: np.ndarray,
    delayed_x: np.ndarray,
    active_mask: np.ndarray,
    shunting_mode: str = "cosine",
    shunting_alpha: float = 1.0,
    eps: float = 1e-6,
    context_gains: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute divisive shunting dendritic activations D_k for K branches of one neuron.

    Args:
        weights: [K, N] synaptic weights.
        delayed_x: [K, N] delayed presynaptic values seen at each branch.
        active_mask: [K] bool mask of recruited/active branches.
        shunting_mode: "cosine", "tanimoto", "l1_shunt", or "raw_dot".
        shunting_alpha: Blend between geometric (1.0 -> cosine) and arithmetic (0.0 -> Tanimoto-like) norm.
        eps: Numerical stabilizer in denominator.
        context_gains: Optional [K] multiplicative apical/interoceptive gain.

    Returns:
        activations: [K] float64 array (inactive branches masked to 0.0).
    """
    dot = np.einsum("kn,kn->k", weights, delayed_x)
    if shunting_mode == "raw_dot":
        raw = dot
    elif shunting_mode == "cosine":
        w_norm = np.linalg.norm(weights, axis=1)
        x_norm = np.linalg.norm(delayed_x, axis=1)
        geom = w_norm * x_norm
        if shunting_alpha >= 1.0 - 1e-12:
            denom = eps + geom
        else:
            arith = 0.5 * (w_norm * w_norm + x_norm * x_norm)
            denom = eps + shunting_alpha * geom + (1.0 - shunting_alpha) * arith
        raw = dot / denom
    elif shunting_mode == "tanimoto":
        w_sq = np.einsum("kn,kn->k", weights, weights)
        x_sq = np.einsum("kn,kn->k", delayed_x, delayed_x)
        denom = eps + w_sq + x_sq - np.minimum(dot, 0.0)
        # Standard Tanimoto uses w^2 + x^2 - dot, clamped safely >= eps
        denom = np.maximum(eps, w_sq + x_sq - dot + eps)
        raw = dot / denom
    elif shunting_mode == "l1_shunt":
        w_l1 = np.sum(np.abs(weights), axis=1)
        x_l1 = np.sum(np.abs(delayed_x), axis=1)
        denom = eps + np.maximum(w_l1, x_l1)
        raw = dot / denom
    else:
        raise ValueError(f"Unknown shunting_mode: {shunting_mode!r}")

    if context_gains is not None:
        raw = raw * context_gains
    return np.where(active_mask, raw, 0.0)


def read_delayed_history(
    x_hist: np.ndarray,
    hist_ptr: int,
    delays: np.ndarray,
    max_delay: int,
) -> np.ndarray:
    """Linearly interpolate delayed presynaptic values from circular history buffer.

    Args:
        x_hist: [H, N] circular history buffer with newest entry written at hist_ptr.
        hist_ptr: Index in [0, H) of the current tick row.
        delays: [K, N] continuous delays in [0, max_delay].
        max_delay: Maximum allowed integer delay (H >= max_delay + 2).

    Returns:
        delayed_x: [K, N] interpolated values.
    """
    hist_len = x_hist.shape[0]
    d_clipped = np.clip(delays, 0.0, float(max_delay))
    d0 = np.floor(d_clipped).astype(np.intp)
    d1 = np.minimum(d0 + 1, int(max_delay))
    frac = d_clipped - d0
    idx0 = (hist_ptr - d0) % hist_len
    idx1 = (hist_ptr - d1) % hist_len
    col_idx = np.arange(x_hist.shape[1])[None, :]
    v0 = x_hist[idx0, col_idx]
    v1 = x_hist[idx1, col_idx]
    return (1.0 - frac) * v0 + frac * v1


class DendriticPAULANeuron(Neuron):
    """PAULA neuron augmented with opt-in multi-branch active dendrites, O(1) spike-age
    delay plasticity, divisive shunting normalization, and M0/M1 structural recruitment.

    Default behavior (metadata without ``dendritic_paula=True``) is bit-identical to
    the base ``Neuron`` class.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        md = self.metadata or {}
        self._paula_d_enabled = bool(md.get("dendritic_paula", False))
        if not self._paula_d_enabled:
            return

        # Port partitioning: optional dedicated apical context ports
        ctx_ports_raw = md.get("context_ports", ())
        self._context_ports: Tuple[int, ...] = tuple(int(p) for p in ctx_ports_raw)
        ctx_set = set(self._context_ports)
        if any(p < 0 or p >= self.params.num_inputs for p in self._context_ports):
            raise ValueError("context_ports out of range for num_inputs")
        if len(ctx_set) != len(self._context_ports):
            raise ValueError("context_ports must be unique")

        info_ports_raw = md.get("info_ports", None)
        if info_ports_raw is None:
            self._info_ports: Tuple[int, ...] = tuple(
                i for i in range(self.params.num_inputs) if i not in ctx_set
            )
        else:
            self._info_ports = tuple(int(p) for p in info_ports_raw)
        self._n_info = len(self._info_ports)
        if self._n_info <= 0:
            raise ValueError("DendriticPAULANeuron requires at least one info port")

        self._context_m_indices: Tuple[int, ...] = tuple(
            int(idx) for idx in md.get("context_m_indices", ())
        )
        self._context_dim: int = int(
            md.get(
                "context_dim",
                len(self._context_ports) if self._context_ports else len(self._context_m_indices),
            )
        )

        # Dendritic compartment configuration
        self.num_branches = int(md.get("num_branches", 8))
        if self.num_branches <= 0:
            raise ValueError("num_branches must be positive")
        self.max_delay = int(md.get("max_delay", 32))
        if self.max_delay < 0:
            raise ValueError("max_delay must be non-negative")
        self.beta_z = float(md.get("beta_z", md.get("delay_tau", 0.92)))
        self.psp_decay = float(md.get("psp_decay", 0.0))
        self.shunting_mode = str(md.get("shunting_mode", "cosine"))
        self.shunting_alpha = float(md.get("shunting_alpha", 1.0))
        self.shunting_eps = float(md.get("shunting_eps", 1e-6))

        self.eta_branch = float(md.get("eta_branch", 0.15))
        self.eta_neg = float(md.get("eta_neg", 0.08))
        self.eta_delay = float(md.get("eta_delay", 0.15))
        self.eta_context = float(md.get("eta_context", 0.20))
        self.consolidation_gamma = float(md.get("consolidation_gamma", 0.5))
        self.novelty_threshold = float(md.get("novelty_threshold", 0.55))
        self.recruit_m0_threshold = float(md.get("recruit_m0_threshold", 0.5))
        self.lock_kappa = float(md.get("lock_kappa", 2.0))
        self.delay_plasticity_enabled = bool(md.get("delay_plasticity_enabled", True))
        self.recruit_enabled = bool(md.get("recruit_enabled", True))
        self.signed_weights = bool(md.get("signed_weights", False))
        self.allow_negative_inputs = bool(md.get("allow_negative_inputs", False))
        self.soma_drive_gain = float(md.get("soma_drive_gain", 1.5))
        self.context_gain_strength = float(md.get("context_gain_strength", 1.0))
        self.context_gain_min = float(md.get("context_gain_min", 0.1))
        self.context_gain_max = float(md.get("context_gain_max", 2.0))
        self.use_instant_mod = bool(md.get("use_instant_mod", True))
        self.m0_index = int(md.get("m0_index", 0))
        self.m1_index = int(md.get("m1_index", 1))
        self.m0_threshold_boost = float(md.get("m0_threshold_boost", 0.0))
        self.weight_cap = float(md.get("dendritic_weight_cap", 10.0))
        self.active_trace_threshold = float(md.get("active_trace_threshold", 1e-4))
        self.initial_weight_scale = float(md.get("initial_weight_scale", 0.0))

        self._init_dendritic_state()

    def _init_dendritic_state(self) -> None:
        """Allocate and reset dendritic compartments, traces, and history buffer."""
        k, n = self.num_branches, self._n_info
        self.branch_weights = np.zeros((k, n), dtype=np.float64)
        if self.initial_weight_scale != 0.0:
            self.branch_weights[0] = self.initial_weight_scale
        self.branch_delays = np.zeros((k, n), dtype=np.float64)
        self.branch_kappa = np.zeros(k, dtype=np.float64)
        self.branch_active_mask = np.zeros(k, dtype=bool)
        if self.recruit_enabled:
            self.branch_active_mask[0] = True
        else:
            self.branch_active_mask[:] = True

        self.context_weights = (
            np.zeros((k, self._context_dim), dtype=np.float64)
            if self._context_dim > 0
            else np.zeros((k, 0), dtype=np.float64)
        )
        self.z_trace = np.zeros(n, dtype=np.float64)
        self.u_trace = np.zeros(n, dtype=np.float64)
        self.psp_trace = np.zeros(n, dtype=np.float64)
        self._hist_len = self.max_delay + 2
        self.x_hist = np.zeros((self._hist_len, n), dtype=np.float64)
        self._hist_ptr = 0
        self.branch_activations = np.zeros(k, dtype=np.float64)
        self.winner_branch = 0
        self.dendritic_drive = 0.0
        self._pending_dendritic_drive: Optional[float] = None
        self.recruit_count = 0
        self.dendritic_update_count = 0

    def reset_additional_state(self) -> None:
        """Called by NeuronNetwork.reset_simulation() to restore clean initial state."""
        if not self._paula_d_enabled:
            return
        self._init_dendritic_state()

    def _extract_context(self) -> np.ndarray:
        """Extract current apical/interoceptive context vector."""
        if self._context_dim == 0:
            return np.zeros(0, dtype=np.float64)
        if self._context_ports:
            return np.asarray(self.input_buffer[list(self._context_ports), 0], dtype=np.float64)
        if self._context_m_indices:
            return np.asarray([self.M_vector[i] for i in self._context_m_indices], dtype=np.float64)
        return np.zeros(self._context_dim, dtype=np.float64)

    def _compute_context_gains(self, ctx: np.ndarray) -> Optional[np.ndarray]:
        if self._context_dim == 0 or ctx.size == 0:
            return None
        ctx_dot = self.context_weights @ ctx
        return np.clip(
            1.0 + self.context_gain_strength * ctx_dot,
            self.context_gain_min,
            self.context_gain_max,
        )

    def _hillock_current(self, current_tick: int, dt: float) -> float:
        """Use active dendritic compartment output instead of point-soma heap when active."""
        if self._paula_d_enabled and self._pending_dendritic_drive is not None:
            return float(self._pending_dendritic_drive)
        return super()._hillock_current(current_tick, dt)

    def _instant_mod_signal(self, external_inputs: Dict[int, Dict[str, Any]]) -> np.ndarray:
        """Compute instantaneous neuromodulatory drive arriving on the current tick."""
        total = np.zeros(self.params.num_neuromodulators, dtype=np.float64)
        nm_int = getattr(self.params, "nm_internal", 0.0)
        if nm_int:
            nm_cols = self.input_buffer[:, 2:]
            if nm_cols.any():
                for sid in np.where(np.abs(nm_cols).sum(axis=1) > 0)[0]:
                    if int(sid) in external_inputs:
                        continue
                    pp = self.postsynaptic_points.get(int(sid))
                    if pp is not None:
                        total += nm_int * nm_cols[sid][: self.params.num_neuromodulators] * pp.u_i.adapt
        for sid, o_ext in external_inputs.items():
            if sid in self.postsynaptic_points and "mod" in o_ext:
                total += np.asarray(o_ext["mod"], dtype=np.float64)[: self.params.num_neuromodulators] * self.postsynaptic_points[sid].u_i.adapt
        return total

    def estimate_spike_ages(self) -> np.ndarray:
        """Exact O(1) elapsed-time spike-age estimate a_i(t) = u_i(t) / (z_i(t) + eps)."""
        ages = np.zeros_like(self.z_trace)
        nz = self.z_trace > self.active_trace_threshold
        ages[nz] = self.u_trace[nz] / (self.z_trace[nz] + 1e-12)
        return np.clip(ages, 0.0, float(self.max_delay))

    def step_dendrites_forward(
        self,
        raw_info: np.ndarray,
        ctx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, int, float, np.ndarray, np.ndarray]:
        """Advance local traces/ring buffer and evaluate all dendritic branches.

        Returns:
            branch_act: [K] branch activations
            winner_k: int index of highest active branch
            max_act: float activation of winning branch
            delayed_x: [K, N] delayed presynaptic values
            ages: [N] exact local O(1) elapsed spike ages
        """
        x_in = raw_info if self.allow_negative_inputs else np.maximum(raw_info, 0.0)
        # Update alpha/exponential traces for exact O(1) elapsed time estimation:
        #   z(t) = beta_z * z(t-1) + s(t)
        #   u(t) = beta_z * (u(t-1) + z(t-1))
        # Order matters: compute u using z(t-1) before adding x_in to z so a spike at t0 yields age 0.
        z_prev = self.z_trace
        self.u_trace = self.beta_z * (self.u_trace + z_prev)
        self.z_trace = self.beta_z * z_prev + x_in

        if self.psp_decay > 0.0:
            self.psp_trace = self.psp_decay * self.psp_trace + x_in
            stored_x = self.psp_trace
        else:
            stored_x = x_in

        self._hist_ptr = (self._hist_ptr + 1) % self._hist_len
        self.x_hist[self._hist_ptr] = stored_x

        delayed_x = read_delayed_history(
            self.x_hist, self._hist_ptr, self.branch_delays, self.max_delay
        )
        ctx_gains = self._compute_context_gains(ctx) if ctx is not None else None
        branch_act = compute_branch_shunting_activations(
            self.branch_weights,
            delayed_x,
            self.branch_active_mask,
            shunting_mode=self.shunting_mode,
            shunting_alpha=self.shunting_alpha,
            eps=self.shunting_eps,
            context_gains=ctx_gains,
        )
        # Only pick winner among active branches
        masked = np.where(self.branch_active_mask, branch_act, -np.inf)
        winner_k = int(np.argmax(masked))
        max_act = float(branch_act[winner_k])
        ages = self.estimate_spike_ages()
        self.branch_activations = branch_act
        self.winner_branch = winner_k
        return branch_act, winner_k, max_act, delayed_x, ages

    def apply_local_plasticity(
        self,
        m0: float,
        m1: float,
        winner_k: int,
        max_act: float,
        delayed_x: np.ndarray,
        ages: np.ndarray,
        ctx: Optional[np.ndarray] = None,
    ) -> int:
        """Apply local M_0 structural branch recruitment & M_1 winner-only target-pull + delay update.

        Returns the branch index that received plasticity (or -1 if none).
        """
        n_info = self._n_info
        active_syn = (self.z_trace > self.active_trace_threshold) | (delayed_x[winner_k] > 1e-8)

        # Normalize current delayed vector for winner target-pull when using cosine shunting
        # so branch weights stay well-conditioned even if input amplitude varies.
        def _target_vec(x_vec: np.ndarray) -> np.ndarray:
            if not self.signed_weights:
                x_vec = np.maximum(x_vec, 0.0)
            norm = float(np.linalg.norm(x_vec))
            if self.shunting_mode == "cosine" and norm > 1e-8:
                return x_vec / norm
            return np.clip(x_vec, -self.weight_cap if self.signed_weights else 0.0, self.weight_cap)

        # Check M_0 surprise / branch recruitment condition:
        # Recruit a dormant branch if M_0 > recruit_m0_threshold AND either:
        #   (a) the pattern is novel to all existing active branches (max_act < novelty_threshold), OR
        #   (b) M_1 > 0 wants to encode/re-map while the winning branch is already consolidated (kappa > lock_kappa)
        #       with non-matching context or residual discrepancy.
        recruited = False
        if self.recruit_enabled and m0 > self.recruit_m0_threshold:
            dormant = np.flatnonzero(~self.branch_active_mask)
            if dormant.size > 0:
                is_novel = max_act < self.novelty_threshold
                is_conflict = (m1 > 0.0) and (self.branch_kappa[winner_k] >= self.lock_kappa) and (max_act < 0.85)
                if is_novel or is_conflict or float(np.linalg.norm(self.branch_weights[winner_k])) == 0.0:
                    b_new = int(dormant[0])
                    self.branch_active_mask[b_new] = True
                    # Initialize delays at the freshly aligned local spike ages before sampling delayed input
                    if self.delay_plasticity_enabled:
                        self.branch_delays[b_new] = np.where(active_syn, ages, 0.0)
                    new_delayed = read_delayed_history(
                        self.x_hist, self._hist_ptr, self.branch_delays[b_new : b_new + 1], self.max_delay
                    )[0]
                    self.branch_weights[b_new] = _target_vec(new_delayed)
                    if ctx is not None and self._context_dim > 0:
                        self.context_weights[b_new] = np.clip(ctx, -2.0, 2.0)
                    self.branch_kappa[b_new] = 1.0
                    self.winner_branch = b_new
                    self.recruit_count += 1
                    self.dendritic_update_count += 1
                    recruited = True
                    return b_new

        if m1 > 0.0:
            # Winner-only target-pull attenuated by consolidation kappa
            b = winner_k
            if float(np.linalg.norm(self.branch_weights[b])) < 1e-12:
                # Fresh empty branch 0: one-shot imprint (with aligned delays if enabled)
                if self.delay_plasticity_enabled:
                    self.branch_delays[b] = np.where(active_syn, ages, 0.0)
                x_b = read_delayed_history(
                    self.x_hist, self._hist_ptr, self.branch_delays[b : b + 1], self.max_delay
                )[0]
                self.branch_weights[b] = _target_vec(x_b)
                if ctx is not None and self._context_dim > 0:
                    self.context_weights[b] = np.clip(ctx, -2.0, 2.0)
                self.branch_kappa[b] += 1.0
                self.dendritic_update_count += 1
                return b

            cons_scale = 1.0 / (1.0 + self.consolidation_gamma * self.branch_kappa[b])
            eff_eta_w = min(1.0, self.eta_branch * m1 * cons_scale)
            eff_eta_d = min(1.0, self.eta_delay * m1 * cons_scale)

            if self.delay_plasticity_enabled:
                # Local O(1) delay alignment on synapses with active trace
                self.branch_delays[b] = np.where(
                    active_syn,
                    self.branch_delays[b] + eff_eta_d * (ages - self.branch_delays[b]),
                    self.branch_delays[b],
                )
                self.branch_delays[b] = np.clip(self.branch_delays[b], 0.0, float(self.max_delay))
                x_b = read_delayed_history(
                    self.x_hist, self._hist_ptr, self.branch_delays[b : b + 1], self.max_delay
                )[0]
            else:
                x_b = delayed_x[b]

            target = _target_vec(x_b)
            self.branch_weights[b] = self.branch_weights[b] + eff_eta_w * (target - self.branch_weights[b])
            if not self.signed_weights:
                self.branch_weights[b] = np.maximum(self.branch_weights[b], 0.0)
            self.branch_weights[b] = np.clip(
                self.branch_weights[b], -self.weight_cap if self.signed_weights else 0.0, self.weight_cap
            )
            if ctx is not None and self._context_dim > 0:
                self.context_weights[b] += min(1.0, self.eta_context * m1 * cons_scale) * (
                    ctx - self.context_weights[b]
                )
            self.branch_kappa[b] += 1.0
            self.dendritic_update_count += 1
            return b

        if m1 < 0.0 and not recruited:
            # False-positive depression strictly on offending winning branch,
            # attenuated by consolidation so new-task errors do not erase locked branches.
            b = winner_k
            cons_scale = 1.0 / (1.0 + self.consolidation_gamma * self.branch_kappa[b])
            eff_neg = min(0.95, self.eta_neg * abs(m1) * cons_scale)
            x_b = np.maximum(delayed_x[b], 0.0)
            x_norm = float(np.linalg.norm(x_b))
            if x_norm > 1e-8:
                x_hat = x_b / x_norm
                if self.signed_weights:
                    self.branch_weights[b] = np.clip(
                        self.branch_weights[b] - eff_neg * x_hat,
                        -self.weight_cap,
                        self.weight_cap,
                    )
                else:
                    self.branch_weights[b] = self.branch_weights[b] * (1.0 - eff_neg * np.minimum(1.0, x_hat))
                    self.branch_weights[b] = np.maximum(self.branch_weights[b], 0.0)
                self.dendritic_update_count += 1
            return b

        return -1

    def tick(
        self,
        external_inputs: Dict[int, Dict[str, Any]],
        current_tick: int,
        dt: float = 1.0,
    ) -> List[NeuronEvent]:
        if not self._paula_d_enabled:
            return super().tick(external_inputs, current_tick, dt)

        # 1. Snapshot presynaptic buffer and context BEFORE clearing buffer[:, 0] for native pass
        raw_info = np.asarray(self.input_buffer[list(self._info_ports), 0], dtype=np.float64).copy()
        ctx = self._extract_context()
        inst_mod = self._instant_mod_signal(external_inputs) if self.use_instant_mod else None

        # 2. Forward dendritic pass -> scalar hillock drive I_dend
        branch_act, winner_k, max_act, delayed_x, ages = self.step_dendrites_forward(raw_info, ctx)
        self.dendritic_drive = self.soma_drive_gain * max(0.0, max_act)
        self._pending_dendritic_drive = self.dendritic_drive

        # 3. Clear buffer[:, 0] temporarily so native Neuron.tick executes 5.A (M_vector, F_avg, r, b)
        #    and 5.D (hillock integration via _hillock_current, spiking, release, reset) cleanly
        #    without bypassing or duplicating native point-synapse plasticity.
        self.input_buffer[:, 0].fill(0.0)
        try:
            events = super().tick(external_inputs, current_tick, dt)
        finally:
            self._pending_dendritic_drive = None

        # Re-read context if it arrived via M_vector rather than input_buffer ports
        if self._context_dim > 0 and not self._context_ports:
            ctx = self._extract_context()

        # Optional dynamic threshold elevation under high M_0 surprise (uncertainty modulation)
        if self.m0_threshold_boost != 0.0:
            m0_val = float(inst_mod[self.m0_index]) if inst_mod is not None else float(self.M_vector[self.m0_index])
            self.r = float(self.r + self.m0_threshold_boost * m0_val)
            self.b = float(self.b + self.m0_threshold_boost * m0_val)

        # 4. Apply M_0 / M_1 local structural and delay-weight plasticity
        if "weight_update_disabled" not in self._ablation:
            if inst_mod is not None:
                m0 = float(inst_mod[self.m0_index]) if self.m0_index < inst_mod.size else 0.0
                m1 = float(inst_mod[self.m1_index]) if self.m1_index < inst_mod.size else 0.0
            else:
                m0 = float(self.M_vector[self.m0_index]) if self.m0_index < self.M_vector.size else 0.0
                m1 = float(self.M_vector[self.m1_index]) if self.m1_index < self.M_vector.size else 0.0
            if m0 != 0.0 or m1 != 0.0:
                self.apply_local_plasticity(m0, m1, winner_k, max_act, delayed_x, ages, ctx=ctx)

        return events


class DendriticPAULAPopulation:
    """Vectorized backprop-free population of P DendriticPAULANeuron cells.

    Maintains bit-equivalent equations to N independent DendriticPAULANeuron instances
    while supporting fast batch/streaming execution on temporal neuromorphic datasets.
    """

    def __init__(
        self,
        num_neurons: int,
        num_inputs: int,
        num_branches: int = 8,
        max_delay: int = 32,
        beta_z: float = 0.92,
        psp_decay: float = 0.0,
        shunting_mode: str = "cosine",
        shunting_alpha: float = 1.0,
        shunting_eps: float = 1e-6,
        eta_branch: float = 0.15,
        eta_neg: float = 0.08,
        eta_delay: float = 0.15,
        eta_context: float = 0.20,
        consolidation_gamma: float = 0.5,
        novelty_threshold: float = 0.55,
        recruit_m0_threshold: float = 0.5,
        lock_kappa: float = 2.0,
        delay_plasticity_enabled: bool = True,
        recruit_enabled: bool = True,
        signed_weights: bool = False,
        allow_negative_inputs: bool = False,
        context_dim: int = 0,
        context_gain_strength: float = 1.0,
        context_gain_min: float = 0.1,
        context_gain_max: float = 2.0,
        active_trace_threshold: float = 1e-4,
        weight_cap: float = 10.0,
        initial_weight_scale: float = 0.0,
        top_m_rank: int = 5,
        use_rank_readout: bool = True,
    ):
        self.P = int(num_neurons)
        self.N = int(num_inputs)
        self.K = int(num_branches)
        self.max_delay = int(max_delay)
        self.beta_z = float(beta_z)
        self.psp_decay = float(psp_decay)
        self.shunting_mode = str(shunting_mode)
        self.shunting_alpha = float(shunting_alpha)
        self.shunting_eps = float(shunting_eps)
        self.eta_branch = float(eta_branch)
        self.eta_neg = float(eta_neg)
        self.eta_delay = float(eta_delay)
        self.eta_context = float(eta_context)
        self.consolidation_gamma = float(consolidation_gamma)
        self.novelty_threshold = float(novelty_threshold)
        self.recruit_m0_threshold = float(recruit_m0_threshold)
        self.lock_kappa = float(lock_kappa)
        self.delay_plasticity_enabled = bool(delay_plasticity_enabled)
        self.recruit_enabled = bool(recruit_enabled)
        self.signed_weights = bool(signed_weights)
        self.allow_negative_inputs = bool(allow_negative_inputs)
        self.context_dim = int(context_dim)
        self.context_gain_strength = float(context_gain_strength)
        self.context_gain_min = float(context_gain_min)
        self.context_gain_max = float(context_gain_max)
        self.active_trace_threshold = float(active_trace_threshold)
        self.weight_cap = float(weight_cap)
        self.initial_weight_scale = float(initial_weight_scale)
        self.top_m_rank = int(top_m_rank)
        self.use_rank_readout = bool(use_rank_readout)

        self.reset_all()

    def reset_all(self) -> None:
        self.weights = np.zeros((self.P, self.K, self.N), dtype=np.float64)
        if self.initial_weight_scale != 0.0:
            self.weights[:, 0, :] = self.initial_weight_scale
        self.delays = np.zeros((self.P, self.K, self.N), dtype=np.float64)
        self.kappa = np.zeros((self.P, self.K), dtype=np.float64)
        self.active_mask = np.zeros((self.P, self.K), dtype=bool)
        if self.recruit_enabled:
            self.active_mask[:, 0] = True
        else:
            self.active_mask[:, :] = True
        self.context_weights = np.zeros((self.P, self.K, self.context_dim), dtype=np.float64)
        self.recruit_count = 0
        self.reset_temporal_state()

    def reset_temporal_state(self) -> None:
        """Reset only fast per-episode/per-utterance traces and ring buffer."""
        self.z_trace = np.zeros(self.N, dtype=np.float64)
        self.u_trace = np.zeros(self.N, dtype=np.float64)
        self.psp_trace = np.zeros(self.N, dtype=np.float64)
        self._hist_len = self.max_delay + 2
        self.x_hist = np.zeros((self._hist_len, self.N), dtype=np.float64)
        self._hist_ptr = 0

    def step(
        self,
        x_now: np.ndarray,
        ctx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance population by 1 tick.

        Because all P neurons in the population share the same incoming sensory/synaptic
        stream x_now, updating one shared (z, u, x_hist) matches P independent
        DendriticPAULANeuron cells seeing the same input vector.
        Returns:
            branch_act: [P, K]
            max_act: [P]
            winner_k: [P]
            ages: [N]
        """
        x_in = np.asarray(x_now, dtype=np.float64)
        if not self.allow_negative_inputs:
            x_in = np.maximum(x_in, 0.0)
        z_prev = self.z_trace
        self.u_trace = self.beta_z * (self.u_trace + z_prev)
        self.z_trace = self.beta_z * z_prev + x_in

        if self.psp_decay > 0.0:
            self.psp_trace = self.psp_decay * self.psp_trace + x_in
            stored_x = self.psp_trace
        else:
            stored_x = x_in

        self._hist_ptr = (self._hist_ptr + 1) % self._hist_len
        self.x_hist[self._hist_ptr] = stored_x

        ages = np.zeros_like(self.z_trace)
        nz = self.z_trace > self.active_trace_threshold
        ages[nz] = self.u_trace[nz] / (self.z_trace[nz] + 1e-12)
        ages = np.clip(ages, 0.0, float(self.max_delay))

        # Vectorized delayed history read across all [P, K, N]
        d_clip = np.clip(self.delays, 0.0, float(self.max_delay))
        d0 = np.floor(d_clip).astype(np.intp)
        d1 = np.minimum(d0 + 1, self.max_delay)
        frac = d_clip - d0
        idx0 = (self._hist_ptr - d0) % self._hist_len
        idx1 = (self._hist_ptr - d1) % self._hist_len
        col_idx = np.arange(self.N)[None, None, :]
        delayed_x = (1.0 - frac) * self.x_hist[idx0, col_idx] + frac * self.x_hist[idx1, col_idx]

        dot = np.einsum("pkn,pkn->pk", self.weights, delayed_x)
        if self.shunting_mode == "raw_dot":
            raw = dot
        elif self.shunting_mode == "cosine":
            w_norm = np.linalg.norm(self.weights, axis=2)
            x_norm = np.linalg.norm(delayed_x, axis=2)
            geom = w_norm * x_norm
            if self.shunting_alpha >= 1.0 - 1e-12:
                denom = self.shunting_eps + geom
            else:
                arith = 0.5 * (w_norm * w_norm + x_norm * x_norm)
                denom = self.shunting_eps + self.shunting_alpha * geom + (1.0 - self.shunting_alpha) * arith
            raw = dot / denom
        elif self.shunting_mode == "tanimoto":
            w_sq = np.einsum("pkn,pkn->pk", self.weights, self.weights)
            x_sq = np.einsum("pkn,pkn->pk", delayed_x, delayed_x)
            denom = np.maximum(self.shunting_eps, w_sq + x_sq - dot + self.shunting_eps)
            raw = dot / denom
        elif self.shunting_mode == "l1_shunt":
            w_l1 = np.sum(np.abs(self.weights), axis=2)
            x_l1 = np.sum(np.abs(delayed_x), axis=2)
            raw = dot / (self.shunting_eps + np.maximum(w_l1, x_l1))
        else:
            raise ValueError(f"Unknown shunting_mode: {self.shunting_mode!r}")

        if ctx is not None and self.context_dim > 0:
            ctx_arr = np.asarray(ctx, dtype=np.float64)
            ctx_gains = np.clip(
                1.0 + self.context_gain_strength * (self.context_weights @ ctx_arr),
                self.context_gain_min,
                self.context_gain_max,
            )
            raw = raw * ctx_gains

        branch_act = np.where(self.active_mask, raw, 0.0)
        masked = np.where(self.active_mask, branch_act, -np.inf)
        winner_k = np.argmax(masked, axis=1)
        max_act = branch_act[np.arange(self.P), winner_k]
        self._last_delayed_x = delayed_x
        self._last_ages = ages
        return branch_act, max_act, winner_k, ages

    def run_episode(
        self,
        seq: np.ndarray,
        ctx: Optional[np.ndarray] = None,
        return_trace: bool = False,
    ) -> Union[Tuple[np.ndarray, int, np.ndarray], Dict[str, Any]]:
        """Run one temporal episode seq [T, N] without updating plastic weights.

        Finds the temporal peak response of each neuron across ticks t in [0, T),
        making neuron evaluation naturally shift-tolerant across utterance onsets.
        """
        self.reset_temporal_state()
        T = seq.shape[0]
        # Snapshot ring/trace at each neuron's peak tick so online learning can occur at peak
        all_max_act = np.empty((T, self.P), dtype=np.float64)
        all_winner_k = np.empty((T, self.P), dtype=np.intp)
        if return_trace:
            traces = []
        best_score = np.full(self.P, -np.inf, dtype=np.float64)
        best_tick = np.zeros(self.P, dtype=np.intp)
        best_branch = np.zeros(self.P, dtype=np.intp)

        # Keep lightweight per-tick delayed taps/ages/traces for exact peak-tick online update
        hist_snapshots = np.empty((T, self.N), dtype=np.float64)
        age_snapshots = np.empty((T, self.N), dtype=np.float64)
        z_snapshots = np.empty((T, self.N), dtype=np.float64)

        for t in range(T):
            _, m_act, w_k, ages = self.step(seq[t], ctx=ctx)
            all_max_act[t] = m_act
            all_winner_k[t] = w_k
            hist_snapshots[t] = self.x_hist[self._hist_ptr]
            age_snapshots[t] = ages
            z_snapshots[t] = self.z_trace
            better = m_act > best_score
            if np.any(better):
                best_score[better] = m_act[better]
                best_tick[better] = t
                best_branch[better] = w_k[better]
            if return_trace:
                traces.append(m_act.copy())

        if return_trace:
            return {
                "peak_scores": best_score,
                "peak_ticks": best_tick,
                "peak_branches": best_branch,
                "trace": np.stack(traces, axis=0),
                "hist_snapshots": hist_snapshots,
                "age_snapshots": age_snapshots,
                "z_snapshots": z_snapshots,
            }
        return best_score, best_tick, best_branch

    def _read_delayed_from_snapshot(
        self,
        hist_snapshots: np.ndarray,
        t_idx: int,
        delays_vec: np.ndarray,
    ) -> np.ndarray:
        """Read linearly interpolated delayed vector at tick t_idx from [T, N] snapshot."""
        d_clip = np.clip(delays_vec, 0.0, float(self.max_delay))
        d0 = np.floor(d_clip).astype(np.intp)
        d1 = np.minimum(d0 + 1, self.max_delay)
        frac = d_clip - d0
        idx0 = t_idx - d0
        idx1 = t_idx - d1
        cols = np.arange(self.N)
        v0 = np.where(idx0 >= 0, hist_snapshots[np.maximum(idx0, 0), cols], 0.0)
        v1 = np.where(idx1 >= 0, hist_snapshots[np.maximum(idx1, 0), cols], 0.0)
        return (1.0 - frac) * v0 + frac * v1

    def learn_episode(
        self,
        seq: np.ndarray,
        target_neuron: Optional[int],
        ctx: Optional[np.ndarray] = None,
        m0_target: Optional[float] = None,
        m1_target: float = 1.0,
        m1_negative: float = 0.0,
    ) -> Dict[str, Any]:
        """Run one episode [T, N] and apply strictly local M_0 / M_1 dendritic plasticity.

        Supports both supervised target neurons (target_neuron is an int) and
        unsupervised competitive WTA plasticity (target_neuron is None -> global argmax neuron).
        """
        ep = self.run_episode(seq, ctx=ctx, return_trace=True)
        peak_scores = ep["peak_scores"]
        peak_ticks = ep["peak_ticks"]
        peak_branches = ep["peak_branches"]
        hist_snap = ep["hist_snapshots"]
        age_snap = ep["age_snapshots"]
        z_snap = ep["z_snapshots"]

        if target_neuron is None:
            p = int(np.argmax(peak_scores))
        else:
            p = int(target_neuron)

        pred_p = int(np.argmax(peak_scores))
        t_p = int(peak_ticks[p])
        b_p = int(peak_branches[p])
        score_p = float(peak_scores[p])

        if m0_target is None:
            m0 = 1.0 if (score_p < self.novelty_threshold or pred_p != p) else 0.0
        else:
            m0 = float(m0_target)

        def _norm_target(v: np.ndarray) -> np.ndarray:
            if not self.signed_weights:
                v = np.maximum(v, 0.0)
            nm = float(np.linalg.norm(v))
            if self.shunting_mode == "cosine" and nm > 1e-8:
                return v / nm
            return np.clip(v, -self.weight_cap if self.signed_weights else 0.0, self.weight_cap)

        # Positive update on target neuron p
        ages_t = age_snap[t_p]
        active_syn = z_snap[t_p] > self.active_trace_threshold
        recruited = False

        if self.recruit_enabled and m0 > self.recruit_m0_threshold:
            dormant = np.flatnonzero(~self.active_mask[p])
            if dormant.size > 0 and (
                score_p < self.novelty_threshold
                or (self.kappa[p, b_p] >= self.lock_kappa and score_p < 0.85)
                or float(np.linalg.norm(self.weights[p, b_p])) == 0.0
            ):
                b_new = int(dormant[0])
                self.active_mask[p, b_new] = True
                if self.delay_plasticity_enabled:
                    self.delays[p, b_new] = np.where(active_syn, ages_t, 0.0)
                x_new = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_new])
                self.weights[p, b_new] = _norm_target(x_new)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_new] = np.clip(ctx, -2.0, 2.0)
                self.kappa[p, b_new] = 1.0
                self.recruit_count += 1
                recruited = True

        if not recruited and m1_target > 0.0:
            if float(np.linalg.norm(self.weights[p, b_p])) < 1e-12:
                if self.delay_plasticity_enabled:
                    self.delays[p, b_p] = np.where(active_syn, ages_t, 0.0)
                x_b = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_p])
                self.weights[p, b_p] = _norm_target(x_b)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_p] = np.clip(ctx, -2.0, 2.0)
                self.kappa[p, b_p] += 1.0
            else:
                cons = 1.0 / (1.0 + self.consolidation_gamma * self.kappa[p, b_p])
                eff_w = min(1.0, self.eta_branch * m1_target * cons)
                eff_d = min(1.0, self.eta_delay * m1_target * cons)
                if self.delay_plasticity_enabled:
                    # Only align delays for synapses active in this pattern
                    syn_mask = active_syn
                    self.delays[p, b_p] = np.where(
                        syn_mask,
                        self.delays[p, b_p] + eff_d * (ages_t - self.delays[p, b_p]),
                        self.delays[p, b_p],
                    )
                    self.delays[p, b_p] = np.clip(self.delays[p, b_p], 0.0, float(self.max_delay))
                x_b = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_p])
                tgt = _norm_target(x_b)
                self.weights[p, b_p] = self.weights[p, b_p] + eff_w * (tgt - self.weights[p, b_p])
                if not self.signed_weights:
                    self.weights[p, b_p] = np.maximum(self.weights[p, b_p], 0.0)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_p] += min(1.0, self.eta_context * m1_target * cons) * (
                        ctx - self.context_weights[p, b_p]
                    )
                self.kappa[p, b_p] += 1.0

        # Optional local false-positive depression ONLY on offending predicted neuron pred_p != p
        if m1_negative > 0.0 and target_neuron is not None and pred_p != p:
            t_neg = int(peak_ticks[pred_p])
            b_neg = int(peak_branches[pred_p])
            cons_neg = 1.0 / (1.0 + self.consolidation_gamma * self.kappa[pred_p, b_neg])
            eff_neg = min(0.95, self.eta_neg * m1_negative * cons_neg)
            x_neg = np.maximum(
                self._read_delayed_from_snapshot(hist_snap, t_neg, self.delays[pred_p, b_neg]),
                0.0,
            )
            xn = float(np.linalg.norm(x_neg))
            if xn > 1e-8:
                x_hat = x_neg / xn
                if self.signed_weights:
                    self.weights[pred_p, b_neg] = np.clip(
                        self.weights[pred_p, b_neg] - eff_neg * x_hat,
                        -self.weight_cap,
                        self.weight_cap,
                    )
                else:
                    self.weights[pred_p, b_neg] *= 1.0 - eff_neg * np.minimum(1.0, x_hat)

        return {
            "predicted": pred_p,
            "target": p,
            "recruited": recruited,
            "peak_scores": peak_scores,
        }

    @staticmethod
    def compute_traces_fast(
        seq: np.ndarray,
        beta_z: float,
        psp_decay: float,
        allow_negative_inputs: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute exact per-tick (z, u, stored_x) traces in C via scipy.signal.lfilter."""
        x_in = np.asarray(seq, dtype=np.float64)
        if not allow_negative_inputs:
            x_in = np.maximum(x_in, 0.0)
        z_seq = lfilter([1.0], [1.0, -beta_z], x_in, axis=0)
        if z_seq.shape[0] > 1:
            z_prev = np.vstack([np.zeros((1, z_seq.shape[1]), dtype=np.float64), z_seq[:-1]])
        else:
            z_prev = np.zeros_like(z_seq)
        u_seq = lfilter([beta_z], [1.0, -beta_z], z_prev, axis=0)
        if psp_decay > 0.0:
            stored_x = lfilter([1.0], [1.0, -psp_decay], x_in, axis=0)
        else:
            stored_x = x_in
        return z_seq, u_seq, stored_x

    def _eval_single_fast(
        self,
        seq: np.ndarray,
        ctx: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized episode forward pass matching step() + run_episode() to machine precision."""
        z_seq, u_seq, stored_x = self.compute_traces_fast(
            seq, self.beta_z, self.psp_decay, allow_negative_inputs=self.allow_negative_inputs
        )
        T = stored_x.shape[0]
        # Zero-padded history [T+1, N]: row 0 is pre-episode 0.0, rows 1..T are stored_x[0..T-1]
        pad_x = np.vstack([np.zeros((1, self.N), dtype=np.float64), stored_x])

        ages_seq = np.zeros_like(z_seq)
        nz = z_seq > self.active_trace_threshold
        ages_seq[nz] = u_seq[nz] / (z_seq[nz] + 1e-12)
        ages_seq = np.clip(ages_seq, 0.0, float(self.max_delay))

        d_clip = np.clip(self.delays, 0.0, float(self.max_delay))
        d0 = np.floor(d_clip).astype(np.intp)
        d1 = np.minimum(d0 + 1, self.max_delay)
        frac = d_clip - d0  # [P, K, N]

        t_grid = np.arange(1, T + 1, dtype=np.intp)[:, None, None]  # [T, 1, 1]
        ctx_gains = None
        if ctx is not None and self.context_dim > 0:
            ctx_arr = np.asarray(ctx, dtype=np.float64)
            ctx_gains = np.clip(
                1.0 + self.context_gain_strength * (self.context_weights @ ctx_arr),
                self.context_gain_min,
                self.context_gain_max,
            )  # [P, K]

        if self.shunting_mode == "cosine":
            w_norm = np.linalg.norm(self.weights, axis=2)  # [P, K]
        elif self.shunting_mode == "tanimoto":
            w_sq = np.einsum("pkn,pkn->pk", self.weights, self.weights)
        elif self.shunting_mode == "l1_shunt":
            w_l1 = np.sum(np.abs(self.weights), axis=2)

        cols = np.arange(self.N)[None, None, :]
        all_max_act = np.empty((T, self.P), dtype=np.float64)
        all_winner_k = np.empty((T, self.P), dtype=np.intp)

        for p in range(self.P):
            act_k = self.active_mask[p]
            idx_act = np.flatnonzero(act_k)
            if idx_act.size == 0:
                all_max_act[:, p] = 0.0
                all_winner_k[:, p] = 0
                continue
            d0_p = d0[p, idx_act][None, :, :]  # [1, Ka, N]
            d1_p = d1[p, idx_act][None, :, :]
            fr_p = frac[p, idx_act][None, :, :]
            i0 = np.maximum(t_grid - d0_p, 0)
            i1 = np.maximum(t_grid - d1_p, 0)
            dx = (1.0 - fr_p) * pad_x[i0, cols] + fr_p * pad_x[i1, cols]  # [T, Ka, N]
            w_p = self.weights[p, idx_act]  # [Ka, N]
            dot = np.einsum("kn,tkn->tk", w_p, dx)
            if self.shunting_mode == "raw_dot":
                raw = dot
            elif self.shunting_mode == "cosine":
                xn = np.linalg.norm(dx, axis=2)
                wn = w_norm[p, idx_act][None, :]
                geom = wn * xn
                if self.shunting_alpha >= 1.0 - 1e-12:
                    denom = self.shunting_eps + geom
                else:
                    denom = self.shunting_eps + self.shunting_alpha * geom + (1.0 - self.shunting_alpha) * 0.5 * (wn * wn + xn * xn)
                raw = dot / denom
            elif self.shunting_mode == "tanimoto":
                x_sq = np.einsum("tkn,tkn->tk", dx, dx)
                ws = w_sq[p, idx_act][None, :]
                raw = dot / np.maximum(self.shunting_eps, ws + x_sq - dot + self.shunting_eps)
            elif self.shunting_mode == "l1_shunt":
                xl1 = np.sum(np.abs(dx), axis=2)
                wl1 = w_l1[p, idx_act][None, :]
                raw = dot / (self.shunting_eps + np.maximum(wl1, xl1))
            if ctx_gains is not None:
                raw = raw * ctx_gains[p, idx_act][None, :]
            local_best = np.argmax(raw, axis=1)
            all_max_act[:, p] = raw[np.arange(T), local_best]
            all_winner_k[:, p] = idx_act[local_best]

        best_tick = np.argmax(all_max_act, axis=0)
        best_score = all_max_act[best_tick, np.arange(self.P)]
        best_branch = all_winner_k[best_tick, np.arange(self.P)]
        return best_score, best_tick, best_branch, stored_x, ages_seq, z_seq, all_max_act

    def run_episode_fast(
        self,
        seq: np.ndarray,
        ctx: Optional[np.ndarray] = None,
        return_trace: bool = False,
    ) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]]:
        """Fast vectorized version of run_episode() matching tick-by-tick semantics."""
        best_score, best_tick, best_branch, stored_x, ages_seq, z_seq, all_max_act = self._eval_single_fast(
            seq, ctx=ctx
        )
        if return_trace:
            return {
                "peak_scores": best_score,
                "peak_ticks": best_tick,
                "peak_branches": best_branch,
                "trace": all_max_act,
                "hist_snapshots": stored_x,
                "age_snapshots": ages_seq,
                "z_snapshots": z_seq,
            }
        return best_score, best_tick, best_branch

    def learn_episode_fast(
        self,
        seq: np.ndarray,
        target_neuron: Optional[int],
        ctx: Optional[np.ndarray] = None,
        m0_target: Optional[float] = None,
        m1_target: float = 1.0,
        m1_negative: float = 0.0,
    ) -> Dict[str, Any]:
        """Vectorized trial-by-trial online learning equivalent to learn_episode()."""
        ep = self.run_episode_fast(seq, ctx=ctx, return_trace=True)
        peak_scores = ep["peak_scores"]
        peak_ticks = ep["peak_ticks"]
        peak_branches = ep["peak_branches"]
        hist_snap = ep["hist_snapshots"]
        age_snap = ep["age_snapshots"]
        z_snap = ep["z_snapshots"]

        if target_neuron is None:
            p = int(np.argmax(peak_scores))
        else:
            p = int(target_neuron)

        pred_p = int(np.argmax(peak_scores))
        t_p = int(peak_ticks[p])
        b_p = int(peak_branches[p])
        score_p = float(peak_scores[p])

        if m0_target is None:
            m0 = 1.0 if (score_p < self.novelty_threshold or pred_p != p) else 0.0
        else:
            m0 = float(m0_target)

        def _norm_target(v: np.ndarray) -> np.ndarray:
            if not self.signed_weights:
                v = np.maximum(v, 0.0)
            nm = float(np.linalg.norm(v))
            if self.shunting_mode == "cosine" and nm > 1e-8:
                return v / nm
            return np.clip(v, -self.weight_cap if self.signed_weights else 0.0, self.weight_cap)

        ages_t = age_snap[t_p]
        active_syn = z_snap[t_p] > self.active_trace_threshold
        recruited = False

        if self.recruit_enabled and m0 > self.recruit_m0_threshold:
            dormant = np.flatnonzero(~self.active_mask[p])
            if dormant.size > 0 and (
                score_p < self.novelty_threshold
                or (self.kappa[p, b_p] >= self.lock_kappa and score_p < 0.85)
                or float(np.linalg.norm(self.weights[p, b_p])) == 0.0
            ):
                b_new = int(dormant[0])
                self.active_mask[p, b_new] = True
                if self.delay_plasticity_enabled:
                    self.delays[p, b_new] = np.where(active_syn, ages_t, 0.0)
                x_new = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_new])
                self.weights[p, b_new] = _norm_target(x_new)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_new] = np.clip(ctx, -2.0, 2.0)
                self.kappa[p, b_new] = 1.0
                self.recruit_count += 1
                recruited = True

        if not recruited and m1_target > 0.0:
            if float(np.linalg.norm(self.weights[p, b_p])) < 1e-12:
                if self.delay_plasticity_enabled:
                    self.delays[p, b_p] = np.where(active_syn, ages_t, 0.0)
                x_b = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_p])
                self.weights[p, b_p] = _norm_target(x_b)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_p] = np.clip(ctx, -2.0, 2.0)
                self.kappa[p, b_p] += 1.0
            else:
                cons = 1.0 / (1.0 + self.consolidation_gamma * self.kappa[p, b_p])
                eff_w = min(1.0, self.eta_branch * m1_target * cons)
                eff_d = min(1.0, self.eta_delay * m1_target * cons)
                if self.delay_plasticity_enabled:
                    self.delays[p, b_p] = np.where(
                        active_syn,
                        self.delays[p, b_p] + eff_d * (ages_t - self.delays[p, b_p]),
                        self.delays[p, b_p],
                    )
                    self.delays[p, b_p] = np.clip(self.delays[p, b_p], 0.0, float(self.max_delay))
                x_b = self._read_delayed_from_snapshot(hist_snap, t_p, self.delays[p, b_p])
                tgt = _norm_target(x_b)
                self.weights[p, b_p] = self.weights[p, b_p] + eff_w * (tgt - self.weights[p, b_p])
                if not self.signed_weights:
                    self.weights[p, b_p] = np.maximum(self.weights[p, b_p], 0.0)
                if ctx is not None and self.context_dim > 0:
                    self.context_weights[p, b_p] += min(1.0, self.eta_context * m1_target * cons) * (
                        ctx - self.context_weights[p, b_p]
                    )
                self.kappa[p, b_p] += 1.0

        if m1_negative > 0.0 and target_neuron is not None and pred_p != p:
            t_neg = int(peak_ticks[pred_p])
            b_neg = int(peak_branches[pred_p])
            cons_neg = 1.0 / (1.0 + self.consolidation_gamma * self.kappa[pred_p, b_neg])
            eff_neg = min(0.95, self.eta_neg * m1_negative * cons_neg)
            x_neg = np.maximum(
                self._read_delayed_from_snapshot(hist_snap, t_neg, self.delays[pred_p, b_neg]),
                0.0,
            )
            xn = float(np.linalg.norm(x_neg))
            if xn > 1e-8:
                x_hat = x_neg / xn
                if self.signed_weights:
                    self.weights[pred_p, b_neg] = np.clip(
                        self.weights[pred_p, b_neg] - eff_neg * x_hat,
                        -self.weight_cap,
                        self.weight_cap,
                    )
                else:
                    self.weights[pred_p, b_neg] *= 1.0 - eff_neg * np.minimum(1.0, x_hat)

        return {
            "predicted": pred_p,
            "target": p,
            "recruited": recruited,
            "peak_scores": peak_scores,
        }

    def evaluate_batch_fast(
        self,
        X_batch: np.ndarray,
        ctx: Optional[np.ndarray] = None,
        batch_size: int = 64,
        use_rank: Optional[bool] = None,
        return_traces: bool = False,
    ) -> np.ndarray:
        """High-throughput vectorized NumPy inference across X_batch [M, T, N] (zero backprop)."""
        rank_flag = self.use_rank_readout if use_rank is None else bool(use_rank)
        X_arr = np.asarray(X_batch, dtype=np.float32)
        M, T, N = X_arr.shape
        if not self.allow_negative_inputs:
            X_arr = np.maximum(X_arr, 0.0)

        if self.psp_decay > 0.0:
            stored_all = lfilter([1.0], [1.0, -self.psp_decay], X_arr.astype(np.float64), axis=1).astype(np.float32)
        else:
            stored_all = X_arr

        active_pairs = np.argwhere(self.active_mask)  # [A, 2]
        if active_pairs.size == 0:
            if return_traces:
                return np.zeros((M, T, self.P), dtype=np.float64)
            return np.zeros((M, self.P), dtype=np.float64)

        p_idx = active_pairs[:, 0]
        k_idx = active_pairs[:, 1]
        A = len(active_pairs)

        w_act = self.weights[p_idx, k_idx].astype(np.float32)  # [A, N]
        d_act = np.clip(self.delays[p_idx, k_idx], 0.0, float(self.max_delay))
        d0 = np.floor(d_act).astype(np.intp)
        d1 = np.minimum(d0 + 1, self.max_delay)
        fr = (d_act - d0).astype(np.float32)

        if ctx is not None and self.context_dim > 0:
            ctx_arr = np.asarray(ctx, dtype=np.float64)
            cg = np.clip(
                1.0 + self.context_gain_strength * (self.context_weights[p_idx, k_idx] @ ctx_arr),
                self.context_gain_min,
                self.context_gain_max,
            ).astype(np.float32)
        else:
            cg = None

        w_norm = np.linalg.norm(w_act, axis=1)
        w_sq = (w_act * w_act).sum(axis=1)
        w_l1 = np.abs(w_act).sum(axis=1)
        t_ticks = np.arange(1, T + 1, dtype=np.intp)
        cols = np.arange(N, dtype=np.intp)

        scores_out = np.empty((M, self.P), dtype=np.float64)
        traces_out = np.empty((M, T, self.P), dtype=np.float64) if return_traces else None

        branch_chunk = max(1, min(A, 32))
        eps = np.float32(self.shunting_eps)

        for start in range(0, M, batch_size):
            end = min(M, start + batch_size)
            bs = end - start
            pad_x = np.concatenate(
                [np.zeros((bs, 1, N), dtype=np.float32), stored_all[start:end]],
                axis=1,
            )  # [bs, T+1, N]
            best_per_p = np.full((bs, T, self.P), -1e9, dtype=np.float32)

            for a0 in range(0, A, branch_chunk):
                a1 = min(A, a0 + branch_chunk)
                i0 = np.maximum(t_ticks[:, None, None] - d0[a0:a1][None, :, :], 0)  # [T, c, N]
                i1 = np.maximum(t_ticks[:, None, None] - d1[a0:a1][None, :, :], 0)
                fr_c = fr[a0:a1][None, None, :, :]
                dx = (1.0 - fr_c) * pad_x[:, i0, cols] + fr_c * pad_x[:, i1, cols]  # [bs, T, c, N]
                wc = w_act[a0:a1]  # [c, N]
                dot = np.einsum("btcn,cn->btc", dx, wc)
                if self.shunting_mode == "raw_dot":
                    raw = dot
                elif self.shunting_mode == "cosine":
                    xn = np.linalg.norm(dx, axis=3)
                    wn = w_norm[a0:a1][None, None, :]
                    geom = wn * xn
                    if self.shunting_alpha >= 1.0 - 1e-12:
                        denom = eps + geom
                    else:
                        arith = np.float32(0.5) * (wn * wn + xn * xn)
                        denom = eps + np.float32(self.shunting_alpha) * geom + np.float32(1.0 - self.shunting_alpha) * arith
                    raw = dot / denom
                elif self.shunting_mode == "tanimoto":
                    x_sq = (dx * dx).sum(axis=3)
                    ws = w_sq[a0:a1][None, None, :]
                    raw = dot / np.maximum(eps, ws + x_sq - dot + eps)
                elif self.shunting_mode == "l1_shunt":
                    xl1 = np.abs(dx).sum(axis=3)
                    wl1 = w_l1[a0:a1][None, None, :]
                    raw = dot / (eps + np.maximum(wl1, xl1))
                if cg is not None:
                    raw = raw * cg[a0:a1][None, None, :]

                p_c = p_idx[a0:a1]
                for p_u in np.unique(p_c):
                    mask_pu = p_c == p_u
                    b_max = raw[:, :, mask_pu].max(axis=2)
                    best_per_p[:, :, p_u] = np.maximum(best_per_p[:, :, p_u], b_max)

            if return_traces:
                traces_out[start:end] = np.where(best_per_p < -1e8, 0.0, best_per_p).astype(np.float64)
            peak_p = best_per_p.max(axis=1).astype(np.float64)
            peak_p = np.where(peak_p < -1e8, 0.0, peak_p)
            scores_out[start:end] = (
                rank_order_votes_array(peak_p, top_m=self.top_m_rank) if rank_flag else peak_p
            )

        if return_traces:
            return traces_out
        return scores_out

    def predict_scores(
        self,
        seqs: Sequence[np.ndarray],
        ctx: Optional[np.ndarray] = None,
        use_rank: Optional[bool] = None,
    ) -> np.ndarray:
        """Compute [M, P] class/neuron scores (raw or rank-order votes) across M episodes."""
        return self.evaluate_batch_fast(np.asarray(seqs), ctx=ctx, use_rank=use_rank, return_traces=False)


class HierarchicalPAULAD:
    """Two-layer 100% local, zero-backprop PAULA-D spatiotemporal architecture.

    Layer 1: Unsupervised competitive PAULA-D motif detectors (P1 neurons, never see labels),
             learning local delay-aligned features across shorter windows and emitting
             sparsified top-k per-tick activations [T, P1].
    Layer 2: Associative PAULA-D class/concept layer receiving Layer 1 spatiotemporal
             traces and learning via local M_0/M_1 dendritic + delay plasticity.
    """

    def __init__(
        self,
        num_inputs: int,
        num_classes: int,
        l1_neurons: int = 128,
        l1_branches: int = 4,
        l1_max_delay: int = 12,
        l1_psp_decay: float = 0.70,
        l1_novelty_threshold: float = 0.65,
        l1_topk: int = 16,
        l2_branches: int = 32,
        l2_max_delay: int = 30,
        l2_psp_decay: float = 0.75,
        l2_eta_branch: float = 0.25,
        l2_eta_neg: float = 0.15,
        l2_eta_delay: float = 0.25,
        l2_consolidation_gamma: float = 0.5,
        l2_novelty_threshold: float = 0.78,
        l2_signed_weights: bool = False,
        shunting_mode: str = "cosine",
        delay_plasticity_enabled: bool = True,
        recruit_enabled: bool = True,
        use_rank_readout: bool = True,
        top_m_rank: int = 5,
    ):
        self.l1_topk = int(l1_topk)
        self.l1 = DendriticPAULAPopulation(
            num_neurons=l1_neurons,
            num_inputs=num_inputs,
            num_branches=l1_branches,
            max_delay=l1_max_delay,
            beta_z=0.90,
            psp_decay=l1_psp_decay,
            shunting_mode=shunting_mode,
            eta_branch=0.25,
            eta_delay=0.25,
            consolidation_gamma=0.4,
            novelty_threshold=l1_novelty_threshold,
            recruit_m0_threshold=0.5,
            delay_plasticity_enabled=delay_plasticity_enabled,
            recruit_enabled=recruit_enabled,
            use_rank_readout=False,
        )
        self.l2 = DendriticPAULAPopulation(
            num_neurons=num_classes,
            num_inputs=l1_neurons,
            num_branches=l2_branches,
            max_delay=l2_max_delay,
            beta_z=0.92,
            psp_decay=l2_psp_decay,
            shunting_mode=shunting_mode,
            eta_branch=l2_eta_branch,
            eta_neg=l2_eta_neg,
            eta_delay=l2_eta_delay,
            consolidation_gamma=l2_consolidation_gamma,
            novelty_threshold=l2_novelty_threshold,
            recruit_m0_threshold=0.5,
            delay_plasticity_enabled=delay_plasticity_enabled,
            recruit_enabled=recruit_enabled,
            signed_weights=l2_signed_weights,
            use_rank_readout=use_rank_readout,
            top_m_rank=top_m_rank,
        )

    def _sparsify_l1_trace(self, l1_trace: np.ndarray) -> np.ndarray:
        """Apply local lateral WTA top-k competition across Layer 1 neurons per tick."""
        if self.l1_topk <= 0 or self.l1_topk >= l1_trace.shape[-1]:
            return np.maximum(l1_trace, 0.0)
        pos = np.maximum(l1_trace, 0.0)
        if pos.ndim == 2:
            kth = np.partition(pos, -self.l1_topk, axis=1)[:, -self.l1_topk : -self.l1_topk + 1]
            return np.where(pos >= kth, pos, 0.0)
        kth = np.partition(pos, -self.l1_topk, axis=2)[:, :, -self.l1_topk : -self.l1_topk + 1]
        return np.where(pos >= kth, pos, 0.0)

    def learn_episode(
        self,
        seq: np.ndarray,
        label: int,
        update_l1: bool = True,
        m1_negative: float = 0.0,
    ) -> Dict[str, Any]:
        """Strictly local 2-layer episode step (no labels ever touch Layer 1)."""
        if update_l1:
            self.l1.learn_episode_fast(seq, target_neuron=None, m1_target=1.0, m1_negative=0.0)
        h1 = self._sparsify_l1_trace(self.l1.run_episode_fast(seq, return_trace=True)["trace"])
        return self.l2.learn_episode_fast(h1, target_neuron=label, m1_target=1.0, m1_negative=m1_negative)

    def predict_scores(self, X_batch: np.ndarray, use_rank: Optional[bool] = None) -> np.ndarray:
        h1_batch = self._sparsify_l1_trace(self.l1.evaluate_batch_fast(X_batch, return_traces=True))
        return self.l2.evaluate_batch_fast(h1_batch, use_rank=use_rank, return_traces=False)

