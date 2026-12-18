"""Native Rust ctypes bridge for spiking PAULA forward & sparse-drive kernels."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Optional, Tuple

import torch


class _PaulaForwardCfg(ctypes.Structure):
    _fields_ = [
        ("b_size", ctypes.c_size_t),
        ("t_len", ctypes.c_size_t),
        ("out_dim", ctypes.c_size_t),
        ("c_ref", ctypes.c_float),
        ("p_spike", ctypes.c_float),
        ("ei_shunting", ctypes.c_int32),
        ("g_shunt", ctypes.c_float),
        ("beta_inh", ctypes.c_float),
        ("w_lat_inh", ctypes.c_float),
        ("sfa_enabled", ctypes.c_int32),
        ("sfa_inc", ctypes.c_float),
        ("sfa_decay", ctypes.c_float),
        ("has_w_rec", ctypes.c_int32),
        ("kwta_k", ctypes.c_size_t),
        ("psi_mode", ctypes.c_int32),
        ("psi_width", ctypes.c_float),
        ("psi_spike_boost", ctypes.c_float),
        ("r_broad_b", ctypes.c_size_t),
    ]


def _default_lib_name() -> str:
    if sys.platform == "darwin":
        return "libpaula_spiking.dylib"
    if sys.platform.startswith("win"):
        return "paula_spiking.dll"
    return "libpaula_spiking.so"


_LIB_PATH = Path(__file__).resolve().parent / _default_lib_name()
_LIB: Optional[ctypes.CDLL] = None

if _LIB_PATH.exists():
    try:
        _lib = ctypes.CDLL(str(_LIB_PATH))
        _lib.paula_sparse_drive_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
        ]
        _lib.paula_sparse_drive_f32.restype = None

        _lib.paula_forward_sequence_f32.argtypes = [
            ctypes.POINTER(_PaulaForwardCfg),
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        _lib.paula_forward_sequence_f32.restype = None
        _LIB = _lib
    except Exception:
        _LIB = None


def rust_available() -> bool:
    """Return True when libpaula_spiking.dylib is loaded and ready."""
    return _LIB is not None


def rust_sparse_drive(X: torch.Tensor, w_bin: torch.Tensor, zero_thresh: float = 1e-8) -> torch.Tensor:
    """Compute I_arr[B, T, H] = sum_k X[t-k] @ w_bin[k] using sparse nonzero iteration in Rust."""
    if _LIB is None:
        raise RuntimeError("Rust spiking library is not available")
    xc = X.contiguous()
    wc = w_bin.contiguous()
    B, T, in_dim = xc.shape
    d_slots, _, out_dim = wc.shape
    out = torch.empty((B, T, out_dim), dtype=torch.float32)
    _LIB.paula_sparse_drive_f32(
        ctypes.c_void_p(xc.data_ptr()),
        ctypes.c_void_p(wc.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        B,
        T,
        in_dim,
        out_dim,
        d_slots,
        float(zero_thresh),
    )
    return out


def rust_forward_sequence(
    I_arr: torch.Tensor,
    r_eff: torch.Tensor,
    b_eff: torch.Tensor,
    inv_lam: torch.Tensor,
    W_rec: Optional[torch.Tensor],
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
    record_psi: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Execute Model-H PAULA membrane, E-I shunting, SFA, k-WTA, and recurrence in Rust."""
    if _LIB is None:
        raise RuntimeError("Rust spiking library is not available")

    ic = I_arr.contiguous()
    rc = r_eff.contiguous()
    bc = b_eff.contiguous()
    lc = inv_lam.contiguous()
    B, T, H = ic.shape

    w_rec_c = W_rec.contiguous() if W_rec is not None else None
    w_rec_ptr = ctypes.c_void_p(w_rec_c.data_ptr()) if w_rec_c is not None else ctypes.c_void_p(0)

    O_seq = torch.empty((B, T, H), dtype=torch.float32)
    V_sum = torch.empty((B, H), dtype=torch.float32)
    psi_hist = torch.empty((T, B, H), dtype=torch.float32) if record_psi else None
    o_prev_hist = torch.empty((T, B, H), dtype=torch.float32) if (record_psi and w_rec_c is not None) else None

    c_cfg = _PaulaForwardCfg(
        b_size=B,
        t_len=T,
        out_dim=H,
        c_ref=float(c_ref),
        p_spike=float(p_spike),
        ei_shunting=1 if ei_shunting else 0,
        g_shunt=float(g_shunt),
        beta_inh=float(beta_inh),
        w_lat_inh=float(w_lat_inh),
        sfa_enabled=1 if sfa_enabled else 0,
        sfa_inc=float(sfa_inc),
        sfa_decay=float(sfa_decay),
        has_w_rec=1 if w_rec_c is not None else 0,
        kwta_k=int(max(0, kwta_k)),
        psi_mode=1 if psi_mode == "membrane" else 0,
        psi_width=float(psi_width),
        psi_spike_boost=float(psi_spike_boost),
        r_broad_b=int(rc.shape[0]),
    )

    _LIB.paula_forward_sequence_f32(
        ctypes.byref(c_cfg),
        ctypes.c_void_p(ic.data_ptr()),
        ctypes.c_void_p(rc.data_ptr()),
        ctypes.c_void_p(bc.data_ptr()),
        ctypes.c_void_p(lc.data_ptr()),
        w_rec_ptr,
        ctypes.c_void_p(O_seq.data_ptr()),
        ctypes.c_void_p(psi_hist.data_ptr()) if psi_hist is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(o_prev_hist.data_ptr()) if o_prev_hist is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(V_sum.data_ptr()),
    )
    return O_seq, psi_hist, o_prev_hist, V_sum
