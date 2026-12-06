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

from neuron.extensions.dendritic_paula import rank_order_votes_array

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


_CORTEX_V2_LIB = None


def _get_cortex_v2_lib():
    global _CORTEX_V2_LIB
    if _CORTEX_V2_LIB is None:
        lib = ctypes.CDLL(str(_LIB_PATH))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_sz_p = ctypes.POINTER(ctypes.c_size_t)
        c_cfg_p = ctypes.POINTER(_CortexV2ConfigC)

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
    ):
        self.D = int(feat_dim)
        self.C = int(num_outputs)
        self.G = int(max(1, n_columns))
        self.alpha = float(alpha)
        self.use_rank_fusion = bool(use_rank_fusion)
        self.top_m_rank = int(top_m_rank)
        self.n_phases = int(max(1, n_phases))

        if self.n_phases > 1 and self.D % self.n_phases == 0:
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

        self.columns = [
            PAULADecorrelatedReadout(feat_dim=len(idx), num_outputs=self.C, alpha=self.alpha, decorrelate=True)
            for idx in self.col_indices
        ]

    @property
    def memory_bytes(self) -> int:
        return sum(col.P.nbytes + col.W.nbytes for col in self.columns)

    @property
    def total_params(self) -> int:
        return sum(col.W.size for col in self.columns)

    def fit_stream(self, R: np.ndarray, y: np.ndarray, batch_size: int = 256) -> None:
        R_arr = np.asarray(R, dtype=np.float64)
        for idx, col in zip(self.col_indices, self.columns):
            col.fit_stream(R_arr[:, idx], y, batch_size=batch_size)

    def predict_scores(self, R: np.ndarray, use_rank: Optional[bool] = None) -> np.ndarray:
        R_arr = np.asarray(R, dtype=np.float64)
        rank_flag = self.use_rank_fusion if use_rank is None else bool(use_rank)
        out = np.zeros((len(R_arr), self.C), dtype=np.float64)
        for idx, col in zip(self.col_indices, self.columns):
            sc = col.predict_scores(R_arr[:, idx], use_rank=False)
            if rank_flag:
                out += rank_order_votes_array(sc, top_m=self.top_m_rank)
            else:
                out += sc
        return out / float(self.G)
