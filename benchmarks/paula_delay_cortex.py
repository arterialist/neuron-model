"""PAULA Delay-Cortex + Local Lateral-Inhibitory Dendritic Decorrelation (ALERM 2.0).

Zero backpropagation, zero replay buffers, strictly online and order-invariant.
Combines:
1. PAULADelayCortex (Rust multi-threaded): sparse cortical PAULA neurons with
   heterogeneous dendritic delays, unsupervised O(1) alpha/exp delay alignment,
   divisive shunting normalization, sparse recurrent couplings, heterogeneous time
   constants, and multi-phase leaky population state readout.
2. PAULADecorrelatedReadout: local anti-Hebbian lateral-inhibitory decorrelation
   (Sherman-Morrison B=1 / algebraically identical Woodbury block B=64, zero labels
   in P) + M_0 multi-branch context recruitment + rank-order readout.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from neuron.extensions.dendritic_paula import rank_order_votes_array, reliability_gated_rank_votes_array

_LIB_PATH = Path(__file__).resolve().parent / "paula_d_rs" / "libpaula_d.dylib"


class _CortexConfigC(ctypes.Structure):
    _fields_ = [
        ("h_neurons", ctypes.c_size_t),
        ("n_inputs", ctypes.c_size_t),
        ("fan_in", ctypes.c_size_t),
        ("fan_rec", ctypes.c_size_t),
        ("max_in_delay", ctypes.c_size_t),
        ("max_rec_delay", ctypes.c_size_t),
        ("n_phases", ctypes.c_size_t),
        ("shunting_enabled", ctypes.c_int32),
        ("spike_mode", ctypes.c_int32),
        ("cooldown_c", ctypes.c_int32),
        ("psp_decay", ctypes.c_double),
        ("beta_z", ctypes.c_double),
        ("shunting_eps", ctypes.c_double),
        ("readout_decay", ctypes.c_double),
        ("active_trace_threshold", ctypes.c_double),
    ]


_CORTEX_LIB = None


def _get_cortex_lib():
    global _CORTEX_LIB
    if _CORTEX_LIB is None:
        lib = ctypes.CDLL(str(_LIB_PATH))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)
        c_cfg_p = ctypes.POINTER(_CortexConfigC)

        lib.paula_d_cortex_forward.argtypes = [
            c_cfg_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_i64_p,
            c_f64_p,
            c_f64_p,
            c_i64_p,
            c_f64_p,
            c_sz_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.paula_d_cortex_forward.restype = None

        lib.paula_d_cortex_local_delay_adapt.argtypes = [
            c_cfg_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_i64_p,
            c_f64_p,
            c_f64_p,
            c_i64_p,
            c_f64_p,
            c_sz_p,
            c_f64_p,
            c_f64_p,
            ctypes.c_double,
            ctypes.c_size_t,
            ctypes.c_double,
        ]
        lib.paula_d_cortex_local_delay_adapt.restype = ctypes.c_size_t
        _CORTEX_LIB = lib
    return _CORTEX_LIB


class _CortexV2ConfigC(ctypes.Structure):
    _fields_ = [
        ("h_neurons", ctypes.c_size_t),
        ("n_inputs", ctypes.c_size_t),
        ("fan_in", ctypes.c_size_t),
        ("fan_rec", ctypes.c_size_t),
        ("max_in_delay", ctypes.c_size_t),
        ("max_rec_delay", ctypes.c_size_t),
        ("n_phases", ctypes.c_size_t),
        ("shunting_enabled", ctypes.c_int32),
        ("spike_mode", ctypes.c_int32),
        ("cooldown_c", ctypes.c_int32),
        ("psp_decay", ctypes.c_double),
        ("shunting_eps", ctypes.c_double),
        ("readout_decay", ctypes.c_double),
        ("sfa_beta", ctypes.c_double),
        ("sfa_decay", ctypes.c_double),
    ]


class _EdelayConfigC(ctypes.Structure):
    _fields_ = [
        ("h_neurons", ctypes.c_size_t),
        ("n_inputs", ctypes.c_size_t),
        ("fan_in", ctypes.c_size_t),
        ("max_in_delay", ctypes.c_size_t),
        ("n_phases", ctypes.c_size_t),
        ("n_classes", ctypes.c_size_t),
        ("shunting_enabled", ctypes.c_int32),
        ("feedback_mode", ctypes.c_int32),
        ("batch_size", ctypes.c_size_t),
        ("psp_decay", ctypes.c_double),
        ("shunting_eps", ctypes.c_double),
        ("sub_slope", ctypes.c_double),
        ("eta_w", ctypes.c_double),
        ("eta_d", ctypes.c_double),
        ("eta_out", ctypes.c_double),
        ("weight_decay", ctypes.c_double),
        ("delay_decay", ctypes.c_double),
        ("momentum", ctypes.c_double),
        ("grad_clip", ctypes.c_double),
        ("consolidation_gamma", ctypes.c_double),
    ]


_CORTEX_V2_LIB = None


def _get_cortex_v2_lib():
    global _CORTEX_V2_LIB
    if _CORTEX_V2_LIB is None:
        lib = ctypes.CDLL(str(_LIB_PATH))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)
        c_cfg_p = ctypes.POINTER(_CortexV2ConfigC)
        c_ecfg_p = ctypes.POINTER(_EdelayConfigC)

        lib.paula_d_cortex_v2_forward.argtypes = [
            c_cfg_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_i64_p,
            c_f64_p,
            c_f64_p,
            c_i64_p,
            c_f64_p,
            c_sz_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.paula_d_cortex_v2_forward.restype = None

        lib.paula_d_cortex_v2_forward_seq.argtypes = [
            c_cfg_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_i64_p,
            c_f64_p,
            c_f64_p,
            c_i64_p,
            c_f64_p,
            c_sz_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.paula_d_cortex_v2_forward_seq.restype = None

        lib.paula_d_edelay_train_epoch.argtypes = [
            c_ecfg_p,
            c_f64_p,
            c_i64_p,
            c_i64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_i64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_f64_p,
        ]
        lib.paula_d_edelay_train_epoch.restype = None
        _CORTEX_V2_LIB = lib
    return _CORTEX_V2_LIB


class PAULADelayCortex:
    """Sparse PAULA Delay-Cortex with heterogeneous delays, divisive shunting,
    recurrent dynamics, and unsupervised O(1) spike-age delay alignment.
    """

    def __init__(
        self,
        n_inputs: int,
        h_neurons: int = 1024,
        fan_in: int = 16,
        fan_rec: int = 8,
        max_in_delay: int = 24,
        max_rec_delay: int = 6,
        n_phases: int = 4,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        spike_mode: int = 0,
        cooldown_c: int = 4,
        psp_decay: float = 0.70,
        beta_z: float = 0.92,
        readout_decay: float = 0.85,
        lam_min: float = 2.0,
        lam_max: float = 14.0,
        thresh_min: float = 0.0,
        thresh_max: float = 0.25,
        rec_rho: float = 0.75,
        in_scale: float = 1.0,
        tonotopic_frac: float = 0.5,
        tonotopic_sigma: float = 10.0,
        seed: int = 11,
    ):
        self.n_inputs = int(n_inputs)
        self.h_neurons = int(h_neurons)
        self.fan_in = int(min(fan_in, n_inputs))
        self.fan_rec = int(min(fan_rec, h_neurons))
        self.max_in_delay = int(max_in_delay)
        self.max_rec_delay = int(max_rec_delay)
        self.n_phases = int(n_phases)
        self.shunting_enabled = bool(shunting_enabled)
        self.shunting_eps = float(shunting_eps)
        self.spike_mode = int(spike_mode)
        self.cooldown_c = int(cooldown_c)
        self.psp_decay = float(psp_decay)
        self.beta_z = float(beta_z)
        self.readout_decay = float(readout_decay)
        self.rec_rho = float(rec_rho)
        self.feat_dim = self.n_phases * self.h_neurons

        rng = np.random.default_rng(seed)

        # Sparse cochlear afferent connectivity (mixture of local tonotopic patches & global projections)
        self.in_idx = np.empty((self.h_neurons, self.fan_in), dtype=np.int64)
        n_local = int(round(self.fan_in * tonotopic_frac))
        for h in range(self.h_neurons):
            center = (h / max(1, self.h_neurons - 1)) * (self.n_inputs - 1)
            chosen = []
            if n_local > 0:
                cand = np.clip(
                    np.round(center + rng.normal(0.0, tonotopic_sigma, size=n_local * 3)).astype(np.int64),
                    0,
                    self.n_inputs - 1,
                )
                for c in cand:
                    if int(c) not in chosen:
                        chosen.append(int(c))
                        if len(chosen) >= n_local:
                            break
            while len(chosen) < self.fan_in:
                c = int(rng.integers(0, self.n_inputs))
                if c not in chosen:
                    chosen.append(c)
            self.in_idx[h] = np.array(chosen, dtype=np.int64)

        w_scale = in_scale / np.sqrt(float(max(1, self.fan_in)))
        self.in_w = rng.normal(0.0, w_scale, size=(self.h_neurons, self.fan_in)).astype(np.float64)
        if self.max_in_delay > 0:
            self.in_d = rng.uniform(0.0, float(self.max_in_delay), size=(self.h_neurons, self.fan_in)).astype(np.float64)
        else:
            self.in_d = np.zeros((self.h_neurons, self.fan_in), dtype=np.float64)

        # Sparse recurrent PAULA couplings normalized by spectral radius
        if self.fan_rec > 0 and self.rec_rho > 0.0:
            self.rec_idx = np.empty((self.h_neurons, self.fan_rec), dtype=np.int64)
            for h in range(self.h_neurons):
                self.rec_idx[h] = rng.choice(self.h_neurons, size=self.fan_rec, replace=False)
            raw_rw = rng.normal(0.0, 1.0 / np.sqrt(float(self.fan_rec)), size=(self.h_neurons, self.fan_rec))
            # Power iteration on sparse graph to rescale exact spectral radius -> rec_rho
            v = rng.normal(size=self.h_neurons)
            v /= np.linalg.norm(v) + 1e-12
            eig_est = 1.0
            for _ in range(25):
                nxt = np.sum(raw_rw * v[self.rec_idx], axis=1)
                eig_est = float(np.linalg.norm(nxt))
                if eig_est > 1e-12:
                    v = nxt / eig_est
            self.rec_w = (raw_rw * (self.rec_rho / max(eig_est, 1e-8))).astype(np.float64)
            self.rec_d = rng.integers(1, max(2, self.max_rec_delay + 1), size=(self.h_neurons, self.fan_rec), dtype=np.uintp)
        else:
            self.rec_idx = np.zeros((self.h_neurons, 0), dtype=np.int64)
            self.rec_w = np.zeros((self.h_neurons, 0), dtype=np.float64)
            self.rec_d = np.zeros((self.h_neurons, 0), dtype=np.uintp)

        lams = rng.uniform(lam_min, lam_max, size=self.h_neurons)
        self.inv_lambda = (1.0 / lams).astype(np.float64)
        self.thresh = rng.uniform(thresh_min, thresh_max, size=self.h_neurons).astype(np.float64)

    def _cfg_c(self) -> _CortexConfigC:
        return _CortexConfigC(
            h_neurons=self.h_neurons,
            n_inputs=self.n_inputs,
            fan_in=self.fan_in,
            fan_rec=self.fan_rec if self.rec_rho > 0.0 else 0,
            max_in_delay=self.max_in_delay,
            max_rec_delay=self.max_rec_delay,
            n_phases=self.n_phases,
            shunting_enabled=int(self.shunting_enabled),
            spike_mode=self.spike_mode,
            cooldown_c=self.cooldown_c,
            psp_decay=self.psp_decay,
            beta_z=self.beta_z,
            shunting_eps=self.shunting_eps,
            readout_decay=self.readout_decay,
            active_trace_threshold=1e-4,
        )

    def adapt_delays_unsupervised(
        self,
        X_stream: np.ndarray,
        eta_d: float = 0.05,
        topk_winners: int = 32,
        min_act_thresh: float = 0.05,
    ) -> int:
        """Strictly unsupervised O(1) alpha/exp spike-age delay alignment on unlabeled stream."""
        if self.max_in_delay <= 0 or len(X_stream) == 0:
            return 0
        lib = _get_cortex_lib()
        cfg = self._cfg_c()
        X_c = np.ascontiguousarray(X_stream, dtype=np.float64)
        m_samples, t_len, n_in = X_c.shape
        self.in_d = np.ascontiguousarray(self.in_d, dtype=np.float64)

        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)

        updates = lib.paula_d_cortex_local_delay_adapt(
            ctypes.byref(cfg),
            X_c.ctypes.data_as(c_f64_p),
            m_samples,
            t_len,
            self.in_idx.ctypes.data_as(c_i64_p),
            self.in_w.ctypes.data_as(c_f64_p),
            self.in_d.ctypes.data_as(c_f64_p),
            self.rec_idx.ctypes.data_as(c_i64_p) if cfg.fan_rec > 0 else c_i64_p(),
            self.rec_w.ctypes.data_as(c_f64_p) if cfg.fan_rec > 0 else c_f64_p(),
            self.rec_d.ctypes.data_as(c_sz_p) if cfg.fan_rec > 0 else c_sz_p(),
            self.inv_lambda.ctypes.data_as(c_f64_p),
            self.thresh.ctypes.data_as(c_f64_p),
            float(eta_d),
            int(topk_winners),
            float(min_act_thresh),
        )
        return int(updates)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Multi-threaded Rust forward pass: X [M, T, N] -> cortical state [M, n_phases * H]."""
        lib = _get_cortex_lib()
        cfg = self._cfg_c()
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        m_samples, t_len, n_in = X_c.shape
        if n_in != self.n_inputs:
            raise ValueError(f"Expected n_inputs={self.n_inputs}, got {n_in}")

        out = np.empty((m_samples, self.feat_dim), dtype=np.float64)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)

        lib.paula_d_cortex_forward(
            ctypes.byref(cfg),
            X_c.ctypes.data_as(c_f64_p),
            m_samples,
            t_len,
            self.in_idx.ctypes.data_as(c_i64_p),
            self.in_w.ctypes.data_as(c_f64_p),
            self.in_d.ctypes.data_as(c_f64_p),
            self.rec_idx.ctypes.data_as(c_i64_p) if cfg.fan_rec > 0 else c_i64_p(),
            self.rec_w.ctypes.data_as(c_f64_p) if cfg.fan_rec > 0 else c_f64_p(),
            self.rec_d.ctypes.data_as(c_sz_p) if cfg.fan_rec > 0 else c_sz_p(),
            self.inv_lambda.ctypes.data_as(c_f64_p),
            self.thresh.ctypes.data_as(c_f64_p),
            out.ctypes.data_as(c_f64_p),
        )
        return out


class PAULADecorrelatedReadout:
    """Strictly online, zero-replay, backprop-free local lateral-inhibitory decorrelation
    with K M_0-recruited context branches and optional rank-order output conversion.

    Maintains inverse covariance P_b = (alpha * I + sum r r^T)^(-1) purely from
    presynaptic/interneuron activity r (ZERO labels used in P_b), yielding exact
    order-invariance under arbitrary Class-Incremental learning streams.
    """

    def __init__(
        self,
        feat_dim: int,
        num_outputs: int,
        num_branches: int = 1,
        alpha: float = 10.0,
        decorrelate: bool = True,
        eta_hebb: float = 0.01,
        use_rank_readout: bool = False,
        top_m_rank: int = 5,
        context_dim: int = 0,
    ):
        self.D = int(feat_dim)
        self.C = int(num_outputs)
        self.K = int(num_branches)
        self.alpha = float(alpha)
        self.decorrelate = bool(decorrelate)
        self.eta_hebb = float(eta_hebb)
        self.use_rank_readout = bool(use_rank_readout)
        self.top_m_rank = int(top_m_rank)
        self.context_dim = int(context_dim)

        self.W = np.zeros((self.K, self.D, self.C), dtype=np.float64)
        self.P = (
            np.tile((1.0 / self.alpha) * np.eye(self.D, dtype=np.float64)[None, :, :], (self.K, 1, 1))
            if self.decorrelate
            else None
        )
        self.active_mask = np.zeros(self.K, dtype=bool)
        self.active_mask[0] = True
        self.kappa = np.zeros(self.K, dtype=np.float64)
        self.context_weights = np.zeros((self.K, self.context_dim), dtype=np.float64)
        self.recruit_count = 0

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y)
        if y_arr.ndim == 2:
            return y_arr.astype(np.float64)
        Y = np.zeros((len(y_arr), self.C), dtype=np.float64)
        Y[np.arange(len(y_arr)), y_arr.astype(np.int64)] = 1.0
        return Y

    def select_branch(self, ctx: Optional[np.ndarray] = None) -> int:
        if ctx is None or self.context_dim == 0:
            return 0
        act = np.flatnonzero(self.active_mask)
        if act.size == 1:
            return int(act[0])
        ctx_arr = np.asarray(ctx, dtype=np.float64)
        sims = self.context_weights[act] @ ctx_arr
        return int(act[int(np.argmax(sims))])

    def recruit_branch(self, ctx: Optional[np.ndarray] = None) -> int:
        dormant = np.flatnonzero(~self.active_mask)
        if dormant.size == 0:
            return self.select_branch(ctx)
        b_new = int(dormant[0])
        self.active_mask[b_new] = True
        self.W[b_new].fill(0.0)
        if self.decorrelate:
            self.P[b_new] = (1.0 / self.alpha) * np.eye(self.D, dtype=np.float64)
        self.kappa[b_new] = 0.0
        if ctx is not None and self.context_dim > 0:
            self.context_weights[b_new] = np.asarray(ctx, dtype=np.float64)
        self.recruit_count += 1
        return b_new

    def step_single(
        self,
        r: np.ndarray,
        y: np.ndarray,
        branch_idx: int = 0,
        ctx: Optional[np.ndarray] = None,
    ) -> None:
        """Pure single-sample local Sherman-Morrison update (no matrix inversion)."""
        r_vec = np.asarray(r, dtype=np.float64)
        y_vec = np.asarray(y, dtype=np.float64)
        if y_vec.ndim == 0 or y_vec.size == 1 and self.C > 1:
            lbl = int(y_vec.item())
            y_vec = np.zeros(self.C, dtype=np.float64)
            y_vec[lbl] = 1.0

        b = int(branch_idx)
        err = y_vec - (r_vec @ self.W[b])
        if self.decorrelate:
            Pb = self.P[b]
            v = Pb @ r_vec
            denom = 1.0 + float(r_vec @ v)
            k = v / denom
            self.P[b] = Pb - np.outer(k, v)
            self.W[b] += np.outer(k, err)
        else:
            # Local error-modulated Hebbian / normalized LMS without lateral decorrelation
            norm_sq = float(r_vec @ r_vec)
            self.W[b] += (self.eta_hebb / (1.0 + norm_sq)) * np.outer(r_vec, err)

        self.kappa[b] += 1.0
        if ctx is not None and self.context_dim > 0:
            c_arr = np.asarray(ctx, dtype=np.float64)
            self.context_weights[b] += (c_arr - self.context_weights[b]) / self.kappa[b]

    def fit_stream(
        self,
        R: np.ndarray,
        y: np.ndarray,
        branch_idx: int = 0,
        batch_size: int = 64,
        ctx: Optional[np.ndarray] = None,
    ) -> None:
        """Stream samples online via algebraically identical Woodbury block updates (B=64)
        when decorrelate=True (exact to B=1 Sherman-Morrison to < 1e-11), or B=1 loop.
        """
        R_arr = np.asarray(R, dtype=np.float64)
        Y_arr = self._encode_targets(y)
        n_samples = len(R_arr)
        b = int(branch_idx)

        if not self.decorrelate or batch_size <= 1:
            for i in range(n_samples):
                self.step_single(R_arr[i], Y_arr[i], branch_idx=b, ctx=ctx)
            return

        Pb = self.P[b]
        Wb = self.W[b]
        eye_cache: Dict[int, np.ndarray] = {}

        for start in range(0, n_samples, batch_size):
            end = min(n_samples, start + batch_size)
            Rb = R_arr[start:end]  # [B, D]
            Yb = Y_arr[start:end]  # [B, C]
            bs = end - start
            eye_b = eye_cache.setdefault(bs, np.eye(bs, dtype=np.float64))

            U = Rb @ Pb  # [B, D]
            S = eye_b + (U @ Rb.T)  # [B, B]
            K = np.linalg.solve(S, U)  # [B, D] == (I + R P R^T)^(-1) R P
            Pb = Pb - (U.T @ K)
            Pb = 0.5 * (Pb + Pb.T)
            err = Yb - (Rb @ Wb)  # [B, C]
            Wb = Wb + (K.T @ err)

        self.P[b] = Pb
        self.W[b] = Wb
        self.kappa[b] += float(n_samples)
        if ctx is not None and self.context_dim > 0:
            self.context_weights[b] = np.asarray(ctx, dtype=np.float64)

    def predict_scores(
        self,
        R: np.ndarray,
        branch_idx: Optional[int] = None,
        ctx: Optional[np.ndarray] = None,
        use_rank: Optional[bool] = None,
    ) -> np.ndarray:
        b = self.select_branch(ctx) if branch_idx is None else int(branch_idx)
        raw = np.asarray(R, dtype=np.float64) @ self.W[b]
        rank_flag = self.use_rank_readout if use_rank is None else bool(use_rank)
        return rank_order_votes_array(raw, top_m=self.top_m_rank) if rank_flag else raw


class PAULADelayCortexV2(PAULADelayCortex):
    """PAULA-D v2: Resonant-Adaptive Cortical Delay-Cortex + NeuroBench Metrics.

    Adds two biologically grounded dynamics from PAULA + 2024-2026 NeuroAI frontier:
    1. Exact exponential damped harmonic resonance (res_omega in [0, res_omega_max])
       allowing neurons to act as frequency-selective bandpass resonators (HRF-Res / BHRF).
    2. Homeostatic Spike-Frequency / Threshold Adaptation (sfa_beta, sfa_decay) via
       dynamic r_h(t) = thresh_h + sfa_beta * a_h(t), boosting sparsity & temporal contrast.
    Reports activation sparsity and effective SynOps (NeuroBench metrics).
    """

    def __init__(
        self,
        *args,
        res_omega_max: float = 0.0,
        sfa_beta: float = 0.0,
        sfa_decay: float = 0.92,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.res_omega_max = float(res_omega_max)
        self.sfa_beta = float(sfa_beta)
        self.sfa_decay = float(sfa_decay)
        seed = int(kwargs.get("seed", 11))
        rng = np.random.default_rng(seed + 777)
        if self.res_omega_max > 0.0:
            self.res_omega = rng.uniform(0.0, self.res_omega_max, size=self.h_neurons).astype(np.float64)
        else:
            self.res_omega = np.zeros(self.h_neurons, dtype=np.float64)
        self.last_sparsity: float = 0.0
        self.last_synops_per_sample: float = 0.0

    def forward(self, X: np.ndarray) -> np.ndarray:
        lib = _get_cortex_v2_lib()
        cfg = _CortexV2ConfigC(
            h_neurons=self.h_neurons,
            n_inputs=self.n_inputs,
            fan_in=self.fan_in,
            fan_rec=self.fan_rec if self.rec_rho > 0.0 else 0,
            max_in_delay=self.max_in_delay,
            max_rec_delay=self.max_rec_delay,
            n_phases=self.n_phases,
            shunting_enabled=int(self.shunting_enabled),
            spike_mode=self.spike_mode,
            cooldown_c=self.cooldown_c,
            psp_decay=self.psp_decay,
            shunting_eps=self.shunting_eps,
            readout_decay=self.readout_decay,
            sfa_beta=self.sfa_beta,
            sfa_decay=self.sfa_decay,
        )
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        m_samples, t_len, n_in = X_c.shape
        if n_in != self.n_inputs:
            raise ValueError(f"Expected n_inputs={self.n_inputs}, got {n_in}")

        out = np.empty((m_samples, self.feat_dim), dtype=np.float64)
        sp_out = ctypes.c_double(0.0)
        sy_out = ctypes.c_double(0.0)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)

        lib.paula_d_cortex_v2_forward(
            ctypes.byref(cfg),
            X_c.ctypes.data_as(c_f64_p),
            m_samples,
            t_len,
            self.in_idx.ctypes.data_as(c_i64_p),
            self.in_w.ctypes.data_as(c_f64_p),
            self.in_d.ctypes.data_as(c_f64_p),
            self.rec_idx.ctypes.data_as(c_i64_p) if cfg.fan_rec > 0 else c_i64_p(),
            self.rec_w.ctypes.data_as(c_f64_p) if cfg.fan_rec > 0 else c_f64_p(),
            self.rec_d.ctypes.data_as(c_sz_p) if cfg.fan_rec > 0 else c_sz_p(),
            self.inv_lambda.ctypes.data_as(c_f64_p),
            self.res_omega.ctypes.data_as(c_f64_p),
            self.thresh.ctypes.data_as(c_f64_p),
            out.ctypes.data_as(c_f64_p),
            ctypes.byref(sp_out),
            ctypes.byref(sy_out),
        )
        self.last_sparsity = float(sp_out.value)
        self.last_synops_per_sample = float(sy_out.value)
        return out

    def forward_with_seq(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run forward pass and return both pooled [M, n_phases * H] and full [M, T, H] activity."""
        lib = _get_cortex_v2_lib()
        cfg = _CortexV2ConfigC(
            h_neurons=self.h_neurons,
            n_inputs=self.n_inputs,
            fan_in=self.fan_in,
            fan_rec=self.fan_rec if self.rec_rho > 0.0 else 0,
            max_in_delay=self.max_in_delay,
            max_rec_delay=self.max_rec_delay,
            n_phases=self.n_phases,
            shunting_enabled=int(self.shunting_enabled),
            spike_mode=self.spike_mode,
            cooldown_c=self.cooldown_c,
            psp_decay=self.psp_decay,
            shunting_eps=self.shunting_eps,
            readout_decay=self.readout_decay,
            sfa_beta=self.sfa_beta,
            sfa_decay=self.sfa_decay,
        )
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        m_samples, t_len, n_in = X_c.shape
        if n_in != self.n_inputs:
            raise ValueError(f"Expected n_inputs={self.n_inputs}, got {n_in}")

        out = np.empty((m_samples, self.feat_dim), dtype=np.float64)
        out_seq = np.empty((m_samples, t_len, self.h_neurons), dtype=np.float64)
        sp_out = ctypes.c_double(0.0)
        sy_out = ctypes.c_double(0.0)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)

        lib.paula_d_cortex_v2_forward_seq(
            ctypes.byref(cfg),
            X_c.ctypes.data_as(c_f64_p),
            m_samples,
            t_len,
            self.in_idx.ctypes.data_as(c_i64_p),
            self.in_w.ctypes.data_as(c_f64_p),
            self.in_d.ctypes.data_as(c_f64_p),
            self.rec_idx.ctypes.data_as(c_i64_p) if cfg.fan_rec > 0 else c_i64_p(),
            self.rec_w.ctypes.data_as(c_f64_p) if cfg.fan_rec > 0 else c_f64_p(),
            self.rec_d.ctypes.data_as(c_sz_p) if cfg.fan_rec > 0 else c_sz_p(),
            self.inv_lambda.ctypes.data_as(c_f64_p),
            self.res_omega.ctypes.data_as(c_f64_p),
            self.thresh.ctypes.data_as(c_f64_p),
            out.ctypes.data_as(c_f64_p),
            out_seq.ctypes.data_as(c_f64_p),
            ctypes.byref(sp_out),
            ctypes.byref(sy_out),
        )
        self.last_sparsity = float(sp_out.value)
        self.last_synops_per_sample = float(sy_out.value)
        return out, out_seq


class ColumnarBlockDecorrelatedReadout:
    """Bio-scalable cortical minicolumn decorrelation (G local columns -> Gx less memory).

    Each cortical column g in 0..G-1 owns an independent local inverse covariance
    P_g in R^{(D/G) x (D/G)} updated strictly online with ZERO labels via Woodbury/
    Sherman-Morrison, reducing decorrelation state memory from O(D^2) to O(D^2 / G)
    while preserving 100% Class-Incremental order invariance (< 1e-10)!
    """

    def __init__(
        self,
        feat_dim: int,
        num_outputs: int,
        n_columns: int = 8,
        alpha: float = 1.0,
        use_rank_fusion: bool = False,
        top_m_rank: int = 5,
        n_phases: int = 1,
        fast_gram_mode: bool = True,
        interleaved: bool = False,
    ):
        self.D = int(feat_dim)
        self.C = int(num_outputs)
        self.G = int(max(1, n_columns))
        self.alpha = float(alpha)
        self.use_rank_fusion = bool(use_rank_fusion)
        self.top_m_rank = int(top_m_rank)
        self.n_phases = int(max(1, n_phases))
        self.fast_gram_mode = bool(fast_gram_mode)
        self.interleaved = bool(interleaved)

        if self.interleaved and self.G > 1:
            self.col_indices = [np.arange(g, self.D, self.G, dtype=np.intp) for g in range(self.G)]
        elif self.n_phases > 1 and self.D % self.n_phases == 0:
            h_total = self.D // self.n_phases
            h_edges = np.linspace(0, h_total, self.G + 1, dtype=int)
            self.col_indices = []
            for i in range(self.G):
                ha, hb = int(h_edges[i]), int(h_edges[i + 1])
                idx_list = [np.arange(ph * h_total + ha, ph * h_total + hb, dtype=np.intp) for ph in range(self.n_phases)]
                self.col_indices.append(np.concatenate(idx_list))
        else:
            edges = np.linspace(0, self.D, self.G + 1, dtype=int)
            self.col_indices = [np.arange(int(edges[i]), int(edges[i + 1]), dtype=np.intp) for i in range(self.G)]

        if self.fast_gram_mode:
            self._grams = [np.zeros((len(idx), len(idx)), dtype=np.float64) for idx in self.col_indices]
            self._rhs = [np.zeros((len(idx), self.C), dtype=np.float64) for idx in self.col_indices]
            self._W = [np.zeros((len(idx), self.C), dtype=np.float64) for idx in self.col_indices]
            self._dirty = [False] * self.G
            self.columns = []
        else:
            self.columns = [
                PAULADecorrelatedReadout(feat_dim=len(idx), num_outputs=self.C, alpha=self.alpha, decorrelate=True)
                for idx in self.col_indices
            ]

    @property
    def memory_bytes(self) -> int:
        if self.fast_gram_mode:
            return sum(g.nbytes + w.nbytes for g, w in zip(self._grams, self._W))
        return sum(col.P.nbytes + col.W.nbytes for col in self.columns)

    @property
    def total_params(self) -> int:
        if self.fast_gram_mode:
            return sum(w.size for w in self._W)
        return sum(col.W.size for col in self.columns)

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y)
        if y_arr.ndim == 2:
            return y_arr.astype(np.float64)
        Y = np.zeros((len(y_arr), self.C), dtype=np.float64)
        Y[np.arange(len(y_arr)), y_arr.astype(np.int64)] = 1.0
        return Y

    def set_alpha(self, alpha: float) -> None:
        self.alpha = float(alpha)
        if self.fast_gram_mode:
            self._dirty = [True] * self.G
        else:
            for col in self.columns:
                col.alpha = self.alpha

    def _solve_column(self, g: int) -> None:
        if self._dirty[g]:
            from scipy.linalg import solve as scipy_solve

            d_g = len(self.col_indices[g])
            diag_idx = np.arange(d_g)
            mat = np.array(self._grams[g], dtype=np.float64, copy=True)
            mat[diag_idx, diag_idx] += self.alpha
            try:
                self._W[g] = scipy_solve(mat, self._rhs[g], assume_a="pos", check_finite=False, overwrite_a=True)
            except np.linalg.LinAlgError:
                del mat
                solved = False
                for jit in (max(1e-3, self.alpha), 5e-3, 2e-2, 1e-1):
                    print(f"  [Warn] ColumnarBlockDecorrelatedReadout col {g}: Cholesky failed at alpha={self.alpha}; retrying with jitter={jit}", flush=True)
                    mat_j = np.array(self._grams[g], dtype=np.float64, copy=True)
                    mat_j[diag_idx, diag_idx] += float(jit)
                    try:
                        self._W[g] = scipy_solve(mat_j, self._rhs[g], assume_a="pos", check_finite=False, overwrite_a=True)
                        solved = True
                        break
                    except np.linalg.LinAlgError:
                        del mat_j
                        continue
                if not solved:
                    raise
            self._dirty[g] = False

    def fit_stream(self, R: np.ndarray, y: np.ndarray, batch_size: int = 256) -> None:
        R_arr = np.asarray(R, dtype=np.float64)
        if not self.fast_gram_mode:
            for idx, col in zip(self.col_indices, self.columns):
                col.fit_stream(R_arr[:, idx], y, batch_size=batch_size)
            return

        Y_arr = self._encode_targets(y)
        for g, idx in enumerate(self.col_indices):
            Rg = np.ascontiguousarray(R_arr[:, idx], dtype=np.float64)
            self._grams[g] += Rg.T @ Rg
            self._rhs[g] += Rg.T @ Y_arr
            self._dirty[g] = True

    def predict_scores(self, R: np.ndarray, use_rank: Optional[bool] = None) -> np.ndarray:
        R_arr = np.asarray(R, dtype=np.float64)
        rank_flag = self.use_rank_fusion if use_rank is None else bool(use_rank)
        out = np.zeros((len(R_arr), self.C), dtype=np.float64)
        if self.fast_gram_mode:
            for g, idx in enumerate(self.col_indices):
                self._solve_column(g)
                sc = R_arr[:, idx] @ self._W[g]
                if rank_flag:
                    out += rank_order_votes_array(sc, top_m=self.top_m_rank)
                else:
                    out += sc
        else:
            for idx, col in zip(self.col_indices, self.columns):
                sc = col.predict_scores(R_arr[:, idx], use_rank=False)
                if rank_flag:
                    out += rank_order_votes_array(sc, top_m=self.top_m_rank)
                else:
                    out += sc
        return out / float(self.G)


class PAULAAutonomousBranchReadout:
    """Context-ID-free, Task-ID-free M_0 surprise-gated multi-branch readout.

    Receives ZERO external context vector `ctx` and ZERO task boundaries.
    Evaluates all recruited dendritic branches counterfactually against the arriving
    stream batch before updating plasticity, maintains per-branch surprise EMAs,
    switches to the lowest-error existing branch when a prior regime returns, or
    recruits a fresh branch when all existing non-lesioned branches exceed M_0 surprise.
    """

    def __init__(
        self,
        feat_dim: int,
        num_outputs: int,
        num_branches: int = 4,
        alpha: float = 2.0,
    ):
        self.D = int(feat_dim)
        self.C = int(num_outputs)
        self.K = int(max(1, num_branches))
        self.alpha = float(alpha)
        self.W = np.zeros((self.K, self.D, self.C), dtype=np.float64)
        self.P = np.tile((1.0 / self.alpha) * np.eye(self.D, dtype=np.float64)[None, :, :], (self.K, 1, 1))
        self.n_recruited: int = 1
        self.active_branch: int = 0
        self.branch_err = np.full(self.K, 0.5, dtype=np.float64)
        self.lesioned = np.zeros(self.K, dtype=bool)
        self.batches_since_recruit: int = 0
        self.surprise_streak: int = 0
        self.recruit_count: int = 0
        self.kappa = np.zeros(self.K, dtype=np.float64)

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        y_arr = np.asarray(y, dtype=np.int64)
        Y = np.zeros((len(y_arr), self.C), dtype=np.float64)
        Y[np.arange(len(y_arr)), y_arr] = 1.0
        return Y

    def _update_branch(self, b: int, R_b: np.ndarray, y_b: np.ndarray) -> None:
        Yb = self._encode_targets(y_b)
        Pb = self.P[b]
        Wb = self.W[b]
        bs = len(R_b)
        eye_b = np.eye(bs, dtype=np.float64)
        U = R_b @ Pb
        S = eye_b + (U @ R_b.T)
        K_mat = np.linalg.solve(S, U)
        Pb = Pb - (U.T @ K_mat)
        self.P[b] = 0.5 * (Pb + Pb.T)
        err = Yb - (R_b @ Wb)
        self.W[b] = Wb + (K_mat.T @ err)
        self.kappa[b] += float(bs)

    def _usable_branches(self) -> np.ndarray:
        idx = np.arange(self.n_recruited, dtype=np.intp)
        return idx[~self.lesioned[: self.n_recruited]]

    def lesion_branch(self, b: int) -> None:
        b = int(b)
        if 0 <= b < self.K:
            self.lesioned[b] = True
            if self.active_branch == b:
                usable = self._usable_branches()
                if usable.size > 0:
                    self.active_branch = int(usable[int(np.argmin(self.branch_err[usable]))])

    def predict_active(self, R: np.ndarray) -> np.ndarray:
        R_arr = np.asarray(R, dtype=np.float64)
        if self.lesioned[self.active_branch]:
            usable = self._usable_branches()
            if usable.size == 0:
                return np.zeros((len(R_arr), self.C), dtype=np.float64)
            return R_arr @ self.W[int(usable[0])]
        return R_arr @ self.W[self.active_branch]

    def step_stream_batch(
        self,
        X_batch: np.ndarray,
        y_batch: np.ndarray,
        *,
        ema_decay: float = 0.75,
        recruit_thresh: float = 0.42,
        switch_hyst: float = 0.05,
        warmup_batches: int = 3,
        min_batches_between_recruits: int = 6,
        recruit_patience: int = 2,
    ) -> Dict[str, float]:
        R_b = np.asarray(X_batch, dtype=np.float64)
        y_b = np.asarray(y_batch, dtype=np.int64)
        usable = self._usable_branches()
        if usable.size == 0:
            return {"online_acc": 0.0, "active_branch": -1.0, "recruited": 0.0}

        # 1. Counterfactual sensory-consequence check across all usable branches BEFORE plasticity
        online_scores = self.predict_active(R_b)
        online_acc = float((online_scores.argmax(axis=1) == y_b).mean())

        inst_err = {}
        for k in usable:
            preds_k = (R_b @ self.W[k]).argmax(axis=1)
            err_k = float((preds_k != y_b).mean())
            inst_err[int(k)] = err_k
            self.branch_err[k] = (1.0 - float(ema_decay)) * self.branch_err[k] + float(ema_decay) * err_k

        # 2. Intrinsic switching or autonomous M_0 surprise recruitment
        best_k = int(usable[int(np.argmin(self.branch_err[usable]))])
        min_inst_err = min(inst_err[int(k)] for k in usable)
        if self.branch_err[best_k] > float(recruit_thresh) and min_inst_err > float(recruit_thresh):
            self.surprise_streak += 1
        else:
            self.surprise_streak = 0

        recruited_now = False
        cur_err = self.branch_err[self.active_branch] if not self.lesioned[self.active_branch] else float("inf")

        if (
            self.surprise_streak >= int(recruit_patience)
            and self.batches_since_recruit >= int(min_batches_between_recruits)
            and self.n_recruited < self.K
        ):
            k_new = self.n_recruited
            self.n_recruited += 1
            self.recruit_count += 1
            self.W[k_new].fill(0.0)
            self.P[k_new] = (1.0 / self.alpha) * np.eye(self.D, dtype=np.float64)
            self.kappa[k_new] = 0.0
            self.branch_err[k_new] = 0.35
            self.active_branch = k_new
            self.batches_since_recruit = 0
            self.surprise_streak = 0
            recruited_now = True
        else:
            if (
                best_k != self.active_branch
                and self.batches_since_recruit >= int(warmup_batches)
                and (self.branch_err[best_k] + float(switch_hyst) < cur_err)
            ):
                self.active_branch = best_k
            self.batches_since_recruit += 1

        # 3. Local plasticity routed exclusively to the active branch (shielded during novel surprise transient)
        should_update = (
            self.surprise_streak == 0
            or self.batches_since_recruit <= int(min_batches_between_recruits)
            or self.n_recruited >= self.K
        )
        if should_update and not self.lesioned[self.active_branch]:
            self._update_branch(self.active_branch, R_b, y_b)

        return {
            "online_acc": online_acc,
            "active_branch": float(self.active_branch),
            "recruited": float(recruited_now),
            "best_err": float(self.branch_err[best_k]),
        }


def compute_causal_on_off(X: np.ndarray) -> np.ndarray:
    """Strictly causal O(1) ON/OFF temporal contrast streams [X, max(0, dX), max(0, -dX)].

    Homogeneous of degree 1 under positive gain scaling -> preserves exact divisive-shunting
    10x / 0.1x loudness/contrast invariance.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    diff = np.zeros_like(X_arr, dtype=np.float64)
    if X_arr.shape[1] > 1:
        diff[:, 1:, :] = X_arr[:, 1:, :] - X_arr[:, :-1, :]
    on = np.maximum(0.0, diff)
    off = np.maximum(0.0, -diff)
    return np.concatenate([X_arr, on, off], axis=2)


class PAULAeDelayCortex(PAULADelayCortexV2):
    """PAULA-eDelay: Forward-Only O(1) Local Weight & Continuous Delay Credit Assignment.

    Zero Backpropagation Through Time (O(1) synaptic eligibility memory across time, no graph
    unrolling), zero weight transport (apical broadcast matrix B_fb initialized independently),
    exact harmonic-resonant complex eligibility + piecewise-linear dendritic delay sensitivity
    + divisive shunting derivatives.
    """

    def __init__(
        self,
        n_inputs: int,
        n_classes: int,
        h_neurons: int = 1024,
        fan_in: int = 16,
        max_in_delay: int = 24,
        n_phases: int = 4,
        shunting_enabled: bool = True,
        shunting_eps: float = 1e-4,
        psp_decay: float = 0.68,
        in_scale: float = 2.0,
        lam_min: float = 2.0,
        lam_max: float = 10.0,
        thresh_min: float = 0.0,
        thresh_max: float = 0.15,
        res_omega_max: float = 2.0,
        tonotopic_frac: float = 0.75,
        tonotopic_sigma: float = 10.0,
        feedback_mode: str = "kp",
        seed: int = 11,
    ):
        super().__init__(
            n_inputs=n_inputs,
            h_neurons=h_neurons,
            fan_in=fan_in,
            fan_rec=0,
            rec_rho=0.0,
            max_in_delay=max_in_delay,
            max_rec_delay=0,
            n_phases=n_phases,
            shunting_enabled=shunting_enabled,
            shunting_eps=shunting_eps,
            spike_mode=0,
            psp_decay=psp_decay,
            in_scale=in_scale,
            lam_min=lam_min,
            lam_max=lam_max,
            thresh_min=thresh_min,
            thresh_max=thresh_max,
            res_omega_max=res_omega_max,
            sfa_beta=0.0,
            tonotopic_frac=tonotopic_frac,
            tonotopic_sigma=tonotopic_sigma,
            seed=seed,
        )
        self.n_classes = int(n_classes)
        mode_map = {"dfa": 0, "sdfa": 1, "kp": 2}
        if feedback_mode not in mode_map:
            raise ValueError(f"Unknown feedback_mode {feedback_mode!r}")
        self.feedback_mode_str = str(feedback_mode)
        self.feedback_mode = mode_map[feedback_mode]

        rng = np.random.default_rng(seed + 9991)
        self.W_out = np.zeros((self.feat_dim, self.n_classes), dtype=np.float64)
        fb_scale = 0.5 / np.sqrt(float(max(1, self.n_classes)))
        if self.feedback_mode == 1:
            self.B_fb = rng.choice([-fb_scale, fb_scale], size=(self.n_classes, self.feat_dim)).astype(np.float64)
        else:
            self.B_fb = rng.normal(0.0, fb_scale, size=(self.n_classes, self.feat_dim)).astype(np.float64)

        self.vel_w = np.zeros_like(self.in_w)
        self.vel_d = np.zeros_like(self.in_d)
        self.vel_out = np.zeros_like(self.W_out)
        self.kappa = np.zeros(self.h_neurons, dtype=np.float64)
        self.rng_ep = np.random.default_rng(seed + 4242)

    def train_epoch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        batch_size: int = 64,
        eta_w: float = 0.04,
        eta_d: float = 0.08,
        eta_out: float = 0.06,
        sub_slope: float = 0.05,
        weight_decay: float = 1e-4,
        delay_decay: float = 0.0,
        momentum: float = 0.85,
        grad_clip: float = 5.0,
        consolidation_gamma: float = 0.0,
        shuffle: bool = True,
    ) -> Tuple[float, float]:
        lib = _get_cortex_v2_lib()
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        y_c = np.ascontiguousarray(y, dtype=np.int64)
        m_samples, t_len, n_in = X_c.shape
        if n_in != self.n_inputs:
            raise ValueError(f"Expected n_inputs={self.n_inputs}, got {n_in}")
        order = (
            self.rng_ep.permutation(m_samples).astype(np.int64)
            if shuffle
            else np.arange(m_samples, dtype=np.int64)
        )
        self.in_w = np.ascontiguousarray(self.in_w, dtype=np.float64)
        self.in_d = np.ascontiguousarray(self.in_d, dtype=np.float64)
        self.W_out = np.ascontiguousarray(self.W_out, dtype=np.float64)
        self.B_fb = np.ascontiguousarray(self.B_fb, dtype=np.float64)

        ecfg = _EdelayConfigC(
            h_neurons=self.h_neurons,
            n_inputs=self.n_inputs,
            fan_in=self.fan_in,
            max_in_delay=self.max_in_delay,
            n_phases=self.n_phases,
            n_classes=self.n_classes,
            shunting_enabled=int(self.shunting_enabled),
            feedback_mode=self.feedback_mode,
            batch_size=int(batch_size),
            psp_decay=self.psp_decay,
            shunting_eps=self.shunting_eps,
            sub_slope=float(sub_slope),
            eta_w=float(eta_w),
            eta_d=float(eta_d),
            eta_out=float(eta_out),
            weight_decay=float(weight_decay),
            delay_decay=float(delay_decay),
            momentum=float(momentum),
            grad_clip=float(grad_clip),
            consolidation_gamma=float(consolidation_gamma),
        )

        loss_out = ctypes.c_double(0.0)
        acc_out = ctypes.c_double(0.0)
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)

        lib.paula_d_edelay_train_epoch(
            ctypes.byref(ecfg),
            X_c.ctypes.data_as(c_f64_p),
            y_c.ctypes.data_as(c_i64_p),
            order.ctypes.data_as(c_i64_p),
            m_samples,
            t_len,
            self.in_idx.ctypes.data_as(c_i64_p),
            self.in_w.ctypes.data_as(c_f64_p),
            self.in_d.ctypes.data_as(c_f64_p),
            self.inv_lambda.ctypes.data_as(c_f64_p),
            self.res_omega.ctypes.data_as(c_f64_p),
            self.thresh.ctypes.data_as(c_f64_p),
            self.W_out.ctypes.data_as(c_f64_p),
            self.B_fb.ctypes.data_as(c_f64_p),
            self.vel_w.ctypes.data_as(c_f64_p),
            self.vel_d.ctypes.data_as(c_f64_p),
            self.vel_out.ctypes.data_as(c_f64_p),
            self.kappa.ctypes.data_as(c_f64_p),
            ctypes.byref(loss_out),
            ctypes.byref(acc_out),
        )
        return float(loss_out.value), float(acc_out.value)

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X) @ self.W_out


class HierarchicalA1A2PAULAD:
    """Two-stage hierarchical A1 -> pitch-pooled complex cells -> A2 syllable cortex.

    Supports both frozen resonant PAULA-D A1 and locally learned PAULA-eDelay A1
    feeding tonotopically pooled A1->A2 syllable coincidence neurons (0% backprop).
    """

    def __init__(
        self,
        raw_inputs: int,
        n_classes: int = 20,
        use_on_off: bool = True,
        learn_a1: bool = False,
        h1: int = 1024,
        fan_in1: int = 18,
        max_delay1: int = 18,
        psp_decay1: float = 0.65,
        res_omega1: float = 2.4,
        sfa_beta1: float = 0.0,
        spike_mode1: int = 0,
        pool_stride: int = 4,
        pool_mode: str = "mean_max",
        h2: int = 1024,
        fan_in2: int = 24,
        max_delay2: int = 30,
        psp_decay2: float = 0.78,
        res_omega2: float = 1.6,
        sfa_beta2: float = 0.0,
        spike_mode2: int = 0,
        n_phases: int = 4,
        shunting_enabled: bool = True,
        tonotopic_sigma: float = 8.0,
        feedback_mode: str = "kp",
        seed: int = 11,
    ):
        self.raw_inputs = int(raw_inputs)
        self.use_on_off = bool(use_on_off)
        self.learn_a1 = bool(learn_a1)
        self.pool_stride = int(max(1, pool_stride))
        self.pool_mode = str(pool_mode)
        self.n_phases = int(n_phases)
        in1 = 3 * self.raw_inputs if self.use_on_off else self.raw_inputs

        if self.learn_a1:
            self.a1: PAULADelayCortexV2 = PAULAeDelayCortex(
                n_inputs=in1,
                n_classes=n_classes,
                h_neurons=h1,
                fan_in=fan_in1,
                max_in_delay=max_delay1,
                n_phases=n_phases,
                shunting_enabled=shunting_enabled,
                psp_decay=psp_decay1,
                res_omega_max=res_omega1,
                tonotopic_frac=0.80,
                tonotopic_sigma=tonotopic_sigma,
                feedback_mode=feedback_mode,
                seed=seed,
            )
        else:
            self.a1 = PAULADelayCortexV2(
                n_inputs=in1,
                h_neurons=h1,
                fan_in=fan_in1,
                fan_rec=8,
                rec_rho=0.0,
                max_in_delay=max_delay1,
                n_phases=n_phases,
                shunting_enabled=shunting_enabled,
                spike_mode=spike_mode1,
                psp_decay=psp_decay1,
                res_omega_max=res_omega1,
                sfa_beta=sfa_beta1,
                tonotopic_frac=0.80,
                tonotopic_sigma=tonotopic_sigma,
                seed=seed,
            )

        # Align A1 tonotopic RFs across [X, ON, OFF] around same cochlear frequency center
        if self.use_on_off:
            rng = np.random.default_rng(seed + 31337)
            for h in range(h1):
                center = (h / max(1, h1 - 1)) * (self.raw_inputs - 1)
                chosen = []
                n_loc = int(round(fan_in1 * 0.85))
                cand = np.clip(
                    np.round(center + rng.normal(0.0, tonotopic_sigma, size=n_loc * 3)).astype(np.int64),
                    0,
                    self.raw_inputs - 1,
                )
                for c in cand:
                    band = int(rng.integers(0, 3))
                    idx = band * self.raw_inputs + int(c)
                    if idx not in chosen:
                        chosen.append(idx)
                        if len(chosen) >= n_loc:
                            break
                while len(chosen) < fan_in1:
                    idx = int(rng.integers(0, in1))
                    if idx not in chosen:
                        chosen.append(idx)
                self.a1.in_idx[h] = np.array(chosen, dtype=np.int64)

        n_bins = max(1, h1 // self.pool_stride)
        self.a1_pool_dim = n_bins * (2 if self.pool_mode == "mean_max" else 1)

        self.a2 = PAULADelayCortexV2(
            n_inputs=self.a1_pool_dim,
            h_neurons=h2,
            fan_in=fan_in2,
            fan_rec=0,
            rec_rho=0.0,
            max_in_delay=max_delay2,
            n_phases=n_phases,
            shunting_enabled=shunting_enabled,
            spike_mode=spike_mode2,
            psp_decay=psp_decay2,
            res_omega_max=res_omega2,
            sfa_beta=sfa_beta2,
            tonotopic_frac=0.75,
            tonotopic_sigma=max(6.0, float(n_bins) * 0.12),
            seed=seed + 101,
        )
        self.feat_dim = self.a1.feat_dim + self.a2.feat_dim
        self.last_sparsity: float = 0.0
        self.last_synops_per_sample: float = 0.0

    def _pool_a1_seq(self, seq: np.ndarray) -> np.ndarray:
        n_m, t_len, h1 = seq.shape
        n_bins = max(1, h1 // self.pool_stride)
        used = n_bins * self.pool_stride
        blocks = seq[:, :, :used].reshape(n_m, t_len, n_bins, self.pool_stride)
        mean_b = blocks.mean(axis=3)
        if self.pool_mode == "mean_max":
            max_b = blocks.max(axis=3)
            return np.concatenate([mean_b, max_b], axis=2)
        if self.pool_mode == "max":
            return blocks.max(axis=3)
        return mean_b

    def train_a1_local(self, X: np.ndarray, y: np.ndarray, epochs: int = 12, **kwargs) -> Tuple[float, float]:
        if not isinstance(self.a1, PAULAeDelayCortex):
            raise RuntimeError("train_a1_local requires learn_a1=True")
        X_in = compute_causal_on_off(X) if self.use_on_off else np.asarray(X, dtype=np.float64)
        loss, acc = 0.0, 0.0
        for _ in range(int(epochs)):
            loss, acc = self.a1.train_epoch(X_in, y, **kwargs)
        return loss, acc

    def forward(self, X: np.ndarray) -> np.ndarray:
        X_in = compute_causal_on_off(X) if self.use_on_off else np.asarray(X, dtype=np.float64)
        f1, seq1 = self.a1.forward_with_seq(X_in)
        sp1, sy1 = self.a1.last_sparsity, self.a1.last_synops_per_sample
        pooled = self._pool_a1_seq(seq1)
        f2 = self.a2.forward(pooled)
        sp2, sy2 = self.a2.last_sparsity, self.a2.last_synops_per_sample
        h1, h2 = self.a1.h_neurons, self.a2.h_neurons
        self.last_sparsity = (h1 * sp1 + h2 * sp2) / float(h1 + h2)
        self.last_synops_per_sample = sy1 + sy2
        return np.concatenate([f1, f2], axis=1)
