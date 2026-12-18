"""Zero-copy ctypes wrapper binding DendriticPAULAPopulation to the Rust cdylib kernel."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from neuron.extensions.dendritic_paula import DendriticPAULAPopulation, rank_order_votes_array

_LIB_PATH = Path(__file__).resolve().parent / "paula_d_rs" / "libpaula_d.dylib"
_SHUNT_MODE_MAP = {"cosine": 0, "tanimoto": 1, "l1_shunt": 2, "raw_dot": 3}


class _PaulaDConfigC(ctypes.Structure):
    _fields_ = [
        ("p_neurons", ctypes.c_size_t),
        ("n_inputs", ctypes.c_size_t),
        ("k_branches", ctypes.c_size_t),
        ("max_delay", ctypes.c_size_t),
        ("context_dim", ctypes.c_size_t),
        ("shunting_mode", ctypes.c_int32),
        ("delay_plasticity_enabled", ctypes.c_int32),
        ("recruit_enabled", ctypes.c_int32),
        ("signed_weights", ctypes.c_int32),
        ("allow_negative_inputs", ctypes.c_int32),
        ("beta_z", ctypes.c_double),
        ("psp_decay", ctypes.c_double),
        ("shunting_alpha", ctypes.c_double),
        ("shunting_eps", ctypes.c_double),
        ("eta_branch", ctypes.c_double),
        ("eta_neg", ctypes.c_double),
        ("eta_delay", ctypes.c_double),
        ("eta_context", ctypes.c_double),
        ("consolidation_gamma", ctypes.c_double),
        ("novelty_threshold", ctypes.c_double),
        ("recruit_m0_threshold", ctypes.c_double),
        ("lock_kappa", ctypes.c_double),
        ("context_gain_strength", ctypes.c_double),
        ("context_gain_min", ctypes.c_double),
        ("context_gain_max", ctypes.c_double),
        ("active_trace_threshold", ctypes.c_double),
        ("weight_cap", ctypes.c_double),
    ]


_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        if not _LIB_PATH.exists():
            raise FileNotFoundError(f"Rust kernel not built at {_LIB_PATH}")
        lib = ctypes.CDLL(str(_LIB_PATH))
        c_f64_p = ctypes.POINTER(ctypes.c_double)
        c_i64_p = ctypes.POINTER(ctypes.c_int64)
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_cfg_p = ctypes.POINTER(_PaulaDConfigC)

        lib.paula_d_eval_batch.argtypes = [
            c_cfg_p,
            c_f64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_f64_p,
            c_f64_p,
            c_u8_p,
            c_f64_p,
            c_f64_p,
            ctypes.c_int32,
            c_f64_p,
            c_i64_p,
            c_i64_p,
            c_f64_p,
        ]
        lib.paula_d_eval_batch.restype = None

        lib.paula_d_train_epoch.argtypes = [
            c_cfg_p,
            c_f64_p,
            c_i64_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            c_f64_p,
            c_f64_p,
            c_f64_p,
            c_u8_p,
            c_f64_p,
            c_f64_p,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            c_i64_p,
            c_i64_p,
        ]
        lib.paula_d_train_epoch.restype = None
        _LIB = lib
    return _LIB


def _to_cfg(pop: DendriticPAULAPopulation) -> _PaulaDConfigC:
    return _PaulaDConfigC(
        p_neurons=pop.P,
        n_inputs=pop.N,
        k_branches=pop.K,
        max_delay=pop.max_delay,
        context_dim=pop.context_dim,
        shunting_mode=_SHUNT_MODE_MAP[pop.shunting_mode],
        delay_plasticity_enabled=int(pop.delay_plasticity_enabled),
        recruit_enabled=int(pop.recruit_enabled),
        signed_weights=int(pop.signed_weights),
        allow_negative_inputs=int(pop.allow_negative_inputs),
        beta_z=pop.beta_z,
        psp_decay=pop.psp_decay,
        shunting_alpha=pop.shunting_alpha,
        shunting_eps=pop.shunting_eps,
        eta_branch=pop.eta_branch,
        eta_neg=pop.eta_neg,
        eta_delay=pop.eta_delay,
        eta_context=pop.eta_context,
        consolidation_gamma=pop.consolidation_gamma,
        novelty_threshold=pop.novelty_threshold,
        recruit_m0_threshold=pop.recruit_m0_threshold,
        lock_kappa=pop.lock_kappa,
        context_gain_strength=pop.context_gain_strength,
        context_gain_min=pop.context_gain_min,
        context_gain_max=pop.context_gain_max,
        active_trace_threshold=pop.active_trace_threshold,
        weight_cap=pop.weight_cap,
    )


def _as_c_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def _prep_ctx(
    pop: DendriticPAULAPopulation, ctx: Optional[np.ndarray], m_samples: int
) -> Tuple[Optional[np.ndarray], int]:
    if ctx is None or pop.context_dim == 0:
        return None, 0
    arr = np.ascontiguousarray(ctx, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape != (m_samples, pop.context_dim):
            raise ValueError(f"ctx shape {arr.shape} != ({m_samples}, {pop.context_dim})")
        return arr, 1
    if arr.shape != (pop.context_dim,):
        raise ValueError(f"ctx shape {arr.shape} != ({pop.context_dim},)")
    return arr, 0


def rust_eval_batch(
    pop: DendriticPAULAPopulation,
    X_batch: np.ndarray,
    ctx: Optional[np.ndarray] = None,
    use_rank: Optional[bool] = None,
    return_traces: bool = False,
) -> Dict[str, np.ndarray]:
    """Multi-threaded exact Rust evaluation of X_batch [M, T, N] matching pop.run_episode."""
    lib = _get_lib()
    cfg = _to_cfg(pop)
    X_c = _as_c_f64(X_batch)
    m_samples, t_len, n_in = X_c.shape
    if n_in != pop.N:
        raise ValueError(f"Input feature mismatch: {n_in} != {pop.N}")

    pop.weights = _as_c_f64(pop.weights)
    pop.delays = _as_c_f64(pop.delays)
    mask_u8 = np.ascontiguousarray(pop.active_mask, dtype=np.uint8)
    cw_c = _as_c_f64(pop.context_weights) if pop.context_dim > 0 else np.empty(0, dtype=np.float64)
    ctx_c, ctx_per_sample = _prep_ctx(pop, ctx, m_samples)

    peak_scores = np.empty((m_samples, pop.P), dtype=np.float64)
    peak_ticks = np.empty((m_samples, pop.P), dtype=np.int64)
    peak_branches = np.empty((m_samples, pop.P), dtype=np.int64)
    traces = np.empty((m_samples, t_len, pop.P), dtype=np.float64) if return_traces else None

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.paula_d_eval_batch(
        ctypes.byref(cfg),
        X_c.ctypes.data_as(c_f64_p),
        m_samples,
        t_len,
        pop.weights.ctypes.data_as(c_f64_p),
        pop.delays.ctypes.data_as(c_f64_p),
        mask_u8.ctypes.data_as(c_u8_p),
        cw_c.ctypes.data_as(c_f64_p) if pop.context_dim > 0 else c_f64_p(),
        ctx_c.ctypes.data_as(c_f64_p) if ctx_c is not None else c_f64_p(),
        ctx_per_sample,
        peak_scores.ctypes.data_as(c_f64_p),
        peak_ticks.ctypes.data_as(c_i64_p),
        peak_branches.ctypes.data_as(c_i64_p),
        traces.ctypes.data_as(c_f64_p) if traces is not None else c_f64_p(),
    )

    rank_flag = pop.use_rank_readout if use_rank is None else bool(use_rank)
    scores = rank_order_votes_array(peak_scores, top_m=pop.top_m_rank) if rank_flag else peak_scores
    out = {
        "scores": scores,
        "peak_scores": peak_scores,
        "peak_ticks": peak_ticks,
        "peak_branches": peak_branches,
    }
    if traces is not None:
        out["traces"] = traces
    return out


def rust_train_epoch(
    pop: DendriticPAULAPopulation,
    X_stream: np.ndarray,
    targets: Optional[np.ndarray] = None,
    ctx: Optional[np.ndarray] = None,
    m0_target: Optional[float] = None,
    m1_target: float = 1.0,
    m1_negative: float = 0.0,
) -> Dict[str, int]:
    """Sequential trial-by-trial online training in Rust matching pop.learn_episode."""
    lib = _get_lib()
    cfg = _to_cfg(pop)
    X_c = _as_c_f64(X_stream)
    m_samples, t_len, n_in = X_c.shape
    if n_in != pop.N:
        raise ValueError(f"Input feature mismatch: {n_in} != {pop.N}")

    if targets is None:
        tgt_c = np.full(m_samples, -1, dtype=np.int64)
    else:
        tgt_c = np.ascontiguousarray(targets, dtype=np.int64)

    pop.weights = _as_c_f64(pop.weights)
    pop.delays = _as_c_f64(pop.delays)
    pop.kappa = _as_c_f64(pop.kappa)
    mask_u8 = np.ascontiguousarray(pop.active_mask, dtype=np.uint8)
    cw_c = _as_c_f64(pop.context_weights) if pop.context_dim > 0 else np.empty(0, dtype=np.float64)
    ctx_c, ctx_per_sample = _prep_ctx(pop, ctx, m_samples)

    recruited_out = ctypes.c_int64(0)
    correct_out = ctypes.c_int64(0)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.paula_d_train_epoch(
        ctypes.byref(cfg),
        X_c.ctypes.data_as(c_f64_p),
        tgt_c.ctypes.data_as(c_i64_p),
        m_samples,
        t_len,
        pop.weights.ctypes.data_as(c_f64_p),
        pop.delays.ctypes.data_as(c_f64_p),
        pop.kappa.ctypes.data_as(c_f64_p),
        mask_u8.ctypes.data_as(c_u8_p),
        cw_c.ctypes.data_as(c_f64_p) if pop.context_dim > 0 else c_f64_p(),
        ctx_c.ctypes.data_as(c_f64_p) if ctx_c is not None else c_f64_p(),
        ctx_per_sample,
        -1.0 if m0_target is None else float(m0_target),
        float(m1_target),
        float(m1_negative),
        ctypes.byref(recruited_out),
        ctypes.byref(correct_out),
    )

    pop.active_mask = mask_u8.astype(bool)
    if pop.context_dim > 0:
        pop.context_weights = cw_c
    pop.recruit_count += int(recruited_out.value)
    return {
        "recruited": int(recruited_out.value),
        "online_correct": int(correct_out.value),
    }
