//! Zero-dependency native Rust cdylib kernel for spiking PAULA networks.
//! Compiled with:
//!   rustc -C opt-level=3 -C target-cpu=native --crate-type=cdylib \
//!     frontier_lab/paula_spiking_rs/paula_spiking_kernel.rs \
//!     -o frontier_lab/paula_spiking_rs/libpaula_spiking.dylib

use std::cmp::Ordering;
use std::slice;
use std::thread;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PaulaForwardCfg {
    pub b_size: usize,
    pub t_len: usize,
    pub out_dim: usize,
    pub c_ref: f32,
    pub p_spike: f32,
    pub ei_shunting: i32,
    pub g_shunt: f32,
    pub beta_inh: f32,
    pub w_lat_inh: f32,
    pub sfa_enabled: i32,
    pub sfa_inc: f32,
    pub sfa_decay: f32,
    pub has_w_rec: i32,
    pub kwta_k: usize,
    pub psi_mode: i32,
    pub psi_width: f32,
    pub psi_spike_boost: f32,
    pub r_broad_b: usize,
}

#[inline]
fn num_workers(units: usize) -> usize {
    if units <= 1 {
        return 1;
    }
    let avail = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    avail.min(8).min(units)
}

/// Compute delayed synaptic arrival tensor I_arr[b, t, h] = sum_k sum_{i: x != 0} x[b, t-k, i] * w_bin[k, i, h].
#[no_mangle]
pub unsafe extern "C" fn paula_sparse_drive_f32(
    x_ptr: *const f32,
    w_bin_ptr: *const f32,
    out_ptr: *mut f32,
    b_size: usize,
    t_len: usize,
    in_dim: usize,
    out_dim: usize,
    d_slots: usize,
    zero_thresh: f32,
) {
    if b_size == 0 || t_len == 0 || in_dim == 0 || out_dim == 0 || d_slots == 0 {
        return;
    }
    let x = slice::from_raw_parts(x_ptr, b_size * t_len * in_dim);
    let w_bin = slice::from_raw_parts(w_bin_ptr, d_slots * in_dim * out_dim);
    let out = slice::from_raw_parts_mut(out_ptr, b_size * t_len * out_dim);
    out.fill(0.0);

    let th = zero_thresh.abs();
    let sample_in_stride = t_len * in_dim;
    let sample_out_stride = t_len * out_dim;
    let d_in_stride = in_dim * out_dim;

    if b_size >= 4 {
        let workers = num_workers(b_size);
        let chunk_b = (b_size + workers - 1) / workers;
        thread::scope(|s| {
            for (w_idx, out_chunk) in out.chunks_mut(chunk_b * sample_out_stride).enumerate() {
                let b_start = w_idx * chunk_b;
                let b_cnt = out_chunk.len() / sample_out_stride;
                s.spawn(move || {
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        let xb = &x[b * sample_in_stride..(b + 1) * sample_in_stride];
                        let ob = &mut out_chunk[lb * sample_out_stride..(lb + 1) * sample_out_stride];
                        for t_src in 0..t_len {
                            let xt = &xb[t_src * in_dim..(t_src + 1) * in_dim];
                            let max_k = d_slots.min(t_len - t_src);
                            for (i, &xv) in xt.iter().enumerate() {
                                if xv.abs() <= th {
                                    continue;
                                }
                                for k in 0..max_k {
                                    let w_row = &w_bin[k * d_in_stride + i * out_dim
                                        ..k * d_in_stride + (i + 1) * out_dim];
                                    let dst = &mut ob[(t_src + k) * out_dim..(t_src + k + 1) * out_dim];
                                    for h in 0..out_dim {
                                        dst[h] += xv * w_row[h];
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
    } else {
        // Low-batch / B=1 regime: parallelize cleanly across destination tick t_dst (zero write races)
        for b in 0..b_size {
            let xb = &x[b * sample_in_stride..(b + 1) * sample_in_stride];
            let ob = &mut out[b * sample_out_stride..(b + 1) * sample_out_stride];
            let total_ops = t_len * in_dim * out_dim;
            if t_len >= 8 && total_ops >= 32_768 {
                let workers = num_workers(t_len);
                let chunk_t = (t_len + workers - 1) / workers;
                thread::scope(|s| {
                    for (w_idx, out_chunk) in ob.chunks_mut(chunk_t * out_dim).enumerate() {
                        let t_start = w_idx * chunk_t;
                        let t_cnt = out_chunk.len() / out_dim;
                        s.spawn(move || {
                            for lt in 0..t_cnt {
                                let t_dst = t_start + lt;
                                let dst = &mut out_chunk[lt * out_dim..(lt + 1) * out_dim];
                                let max_k = d_slots.min(t_dst + 1);
                                for k in 0..max_k {
                                    let t_src = t_dst - k;
                                    let xt = &xb[t_src * in_dim..(t_src + 1) * in_dim];
                                    let wk = &w_bin[k * d_in_stride..(k + 1) * d_in_stride];
                                    for (i, &xv) in xt.iter().enumerate() {
                                        if xv.abs() <= th {
                                            continue;
                                        }
                                        let w_row = &wk[i * out_dim..(i + 1) * out_dim];
                                        for h in 0..out_dim {
                                            dst[h] += xv * w_row[h];
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            } else {
                for t_src in 0..t_len {
                    let xt = &xb[t_src * in_dim..(t_src + 1) * in_dim];
                    let max_k = d_slots.min(t_len - t_src);
                    for (i, &xv) in xt.iter().enumerate() {
                        if xv.abs() <= th {
                            continue;
                        }
                        for k in 0..max_k {
                            let w_row = &w_bin[k * d_in_stride + i * out_dim
                                ..k * d_in_stride + (i + 1) * out_dim];
                            let dst = &mut ob[(t_src + k) * out_dim..(t_src + k + 1) * out_dim];
                            for h in 0..out_dim {
                                dst[h] += xv * w_row[h];
                            }
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_sample_forward(
    b: usize,
    cfg: &PaulaForwardCfg,
    i_arr_b: &[f32],
    r_eff_b: &[f32],
    b_eff_b: &[f32],
    inv_lam: &[f32],
    w_rec: Option<&[f32]>,
    o_seq_b: &mut [f32],
    mut psi_hist_ptr: Option<*mut f32>,
    mut o_prev_hist_ptr: Option<*mut f32>,
    v_sum_b: &mut [f32],
) {
    let t_len = cfg.t_len;
    let h_dim = cfg.out_dim;
    let b_size = cfg.b_size;
    let inv_h = 1.0f32 / (h_dim.max(1) as f32);

    let mut s_vec = vec![0.0f32; h_dim];
    let mut o_prev = vec![0.0f32; h_dim];
    let mut t_last = vec![-1e9f32; h_dim];
    let mut a_sfa = vec![0.0f32; h_dim];
    let mut i_buf = vec![0.0f32; h_dim];
    let mut thresh_buf = vec![0.0f32; h_dim];
    let mut fired_buf = vec![0u8; h_dim];
    let mut cands: Vec<(f32, usize)> = if cfg.kwta_k > 0 {
        Vec::with_capacity(h_dim)
    } else {
        Vec::new()
    };

    v_sum_b.fill(0.0);
    let mut i_inh = 0.0f32;
    let ei_on = cfg.ei_shunting != 0;
    let sfa_on = cfg.sfa_enabled != 0;
    let kwta_k = cfg.kwta_k;
    let psi_mem = cfg.psi_mode == 1;
    let p_safe = cfg.p_spike.max(1e-6);

    for t in 0..t_len {
        let t_f = t as f32;
        let i_in = &i_arr_b[t * h_dim..(t + 1) * h_dim];
        i_buf.copy_from_slice(i_in);

        if let Some(wr) = w_rec {
            for (k, &ok) in o_prev.iter().enumerate() {
                if ok == 0.0 {
                    continue;
                }
                let w_row = &wr[k * h_dim..(k + 1) * h_dim];
                for h in 0..h_dim {
                    i_buf[h] += ok * w_row[h];
                }
            }
        }

        if let Some(op_ptr) = o_prev_hist_ptr.as_mut() {
            let off = (t * b_size + b) * h_dim;
            unsafe {
                std::ptr::copy_nonoverlapping(o_prev.as_ptr(), (*op_ptr).add(off), h_dim);
            }
        }

        if sfa_on {
            for h in 0..h_dim {
                a_sfa[h] = cfg.sfa_decay * a_sfa[h] + cfg.sfa_inc * o_prev[h];
            }
        }

        if ei_on {
            let mut sum_o = 0.0f32;
            for &v in o_prev.iter() {
                sum_o += v;
            }
            let mean_o = sum_o * inv_h;
            i_inh = cfg.beta_inh * i_inh + (1.0 - cfg.beta_inh) * mean_o;
            let leak = 1.0 + cfg.g_shunt * i_inh;
            let inh_sub = cfg.w_lat_inh * i_inh;
            for h in 0..h_dim {
                let s_new = (s_vec[h] + inv_lam[h] * (-leak * s_vec[h] + i_buf[h]) - inh_sub)
                    .clamp(-1000.0, 1000.0);
                s_vec[h] = s_new;
                v_sum_b[h] += s_new;
            }
        } else {
            for h in 0..h_dim {
                let s_new = (s_vec[h] + inv_lam[h] * (-s_vec[h] + i_buf[h])).clamp(-1000.0, 1000.0);
                s_vec[h] = s_new;
                v_sum_b[h] += s_new;
            }
        }

        let mut fired_cnt = 0usize;
        for h in 0..h_dim {
            let dt_fire = t_f - t_last[h];
            let s_cur = s_vec[h];
            let a_h = if sfa_on { a_sfa[h] } else { 0.0 };
            let r_h = r_eff_b[h] + a_h;
            let b_h = b_eff_b[h] + a_h;
            let mut th = if dt_fire <= cfg.c_ref { b_h } else { r_h };
            if s_cur.abs() < 0.005 {
                th = r_h;
            }
            thresh_buf[h] = th;
            let f = (s_cur >= th) && (dt_fire >= cfg.c_ref);
            fired_buf[h] = if f { 1 } else { 0 };
            if f {
                fired_cnt += 1;
            }
        }

        if kwta_k > 0 && fired_cnt > kwta_k {
            cands.clear();
            for h in 0..h_dim {
                if fired_buf[h] != 0 {
                    cands.push((s_vec[h] - thresh_buf[h], h));
                    fired_buf[h] = 0;
                }
            }
            cands.sort_unstable_by(|a, b_pair| {
                b_pair
                    .0
                    .partial_cmp(&a.0)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.1.cmp(&b_pair.1))
            });
            for &(_, h_keep) in cands.iter().take(kwta_k) {
                fired_buf[h_keep] = 1;
            }
        }

        let o_out = &mut o_seq_b[t * h_dim..(t + 1) * h_dim];
        for h in 0..h_dim {
            if fired_buf[h] != 0 {
                o_out[h] = cfg.p_spike;
                o_prev[h] = cfg.p_spike;
                s_vec[h] = 0.0;
                t_last[h] = t_f;
            } else {
                o_out[h] = 0.0;
                o_prev[h] = 0.0;
            }
        }

        if let Some(p_ptr) = psi_hist_ptr.as_mut() {
            let off = (t * b_size + b) * h_dim;
            let psi_dst = unsafe { slice::from_raw_parts_mut((*p_ptr).add(off), h_dim) };
            if psi_mem {
                psi_dst.fill(1.0);
            } else {
                for h in 0..h_dim {
                    let th = thresh_buf[h];
                    let s_prox = if fired_buf[h] != 0 { th } else { s_vec[h] };
                    let scale_w = (th * cfg.psi_width).max(0.05);
                    let mut psi = (1.0 - (s_prox - th).abs() / scale_w).max(0.0);
                    if cfg.psi_spike_boost > 0.0 {
                        psi = (psi + cfg.psi_spike_boost * (o_out[h] / p_safe)).min(2.0);
                    }
                    psi_dst[h] = psi;
                }
            }
        }
    }
}

/// Wrapper struct so raw pointers (written strictly to disjoint b offsets) are Send+Sync inside thread::scope.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

#[no_mangle]
pub unsafe extern "C" fn paula_forward_sequence_f32(
    cfg_ptr: *const PaulaForwardCfg,
    i_arr_ptr: *const f32,
    r_eff_ptr: *const f32,
    b_eff_ptr: *const f32,
    inv_lam_ptr: *const f32,
    w_rec_ptr: *const f32,
    o_seq_ptr: *mut f32,
    psi_hist_ptr: *mut f32,
    o_prev_hist_ptr: *mut f32,
    v_sum_ptr: *mut f32,
) {
    let cfg = *cfg_ptr;
    let b_size = cfg.b_size;
    let t_len = cfg.t_len;
    let h_dim = cfg.out_dim;
    if b_size == 0 || t_len == 0 || h_dim == 0 {
        return;
    }

    let i_arr = slice::from_raw_parts(i_arr_ptr, b_size * t_len * h_dim);
    let r_eff = slice::from_raw_parts(r_eff_ptr, cfg.r_broad_b * h_dim);
    let b_eff = slice::from_raw_parts(b_eff_ptr, cfg.r_broad_b * h_dim);
    let inv_lam = slice::from_raw_parts(inv_lam_ptr, h_dim);
    let w_rec = if cfg.has_w_rec != 0 && !w_rec_ptr.is_null() {
        Some(slice::from_raw_parts(w_rec_ptr, h_dim * h_dim))
    } else {
        None
    };

    let o_seq = slice::from_raw_parts_mut(o_seq_ptr, b_size * t_len * h_dim);
    let v_sum = slice::from_raw_parts_mut(v_sum_ptr, b_size * h_dim);
    let psi_opt = if psi_hist_ptr.is_null() {
        None
    } else {
        Some(SyncMutPtr(psi_hist_ptr))
    };
    let op_opt = if o_prev_hist_ptr.is_null() {
        None
    } else {
        Some(SyncMutPtr(o_prev_hist_ptr))
    };

    let sample_stride = t_len * h_dim;
    if b_size >= 4 && b_size * t_len * h_dim >= 32_768 {
        let workers = num_workers(b_size);
        let chunk_b = (b_size + workers - 1) / workers;
        thread::scope(|s| {
            for (w_idx, (o_chunk, v_chunk)) in o_seq
                .chunks_mut(chunk_b * sample_stride)
                .zip(v_sum.chunks_mut(chunk_b * h_dim))
                .enumerate()
            {
                let b_start = w_idx * chunk_b;
                let b_cnt = v_chunk.len() / h_dim;
                s.spawn(move || {
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        let rb = if cfg.r_broad_b == 1 { 0 } else { b };
                        run_single_sample_forward(
                            b,
                            &cfg,
                            &i_arr[b * sample_stride..(b + 1) * sample_stride],
                            &r_eff[rb * h_dim..(rb + 1) * h_dim],
                            &b_eff[rb * h_dim..(rb + 1) * h_dim],
                            inv_lam,
                            w_rec,
                            &mut o_chunk[lb * sample_stride..(lb + 1) * sample_stride],
                            psi_opt.map(|p| p.0),
                            op_opt.map(|p| p.0),
                            &mut v_chunk[lb * h_dim..(lb + 1) * h_dim],
                        );
                    }
                });
            }
        });
    } else {
        for b in 0..b_size {
            let rb = if cfg.r_broad_b == 1 { 0 } else { b };
            run_single_sample_forward(
                b,
                &cfg,
                &i_arr[b * sample_stride..(b + 1) * sample_stride],
                &r_eff[rb * h_dim..(rb + 1) * h_dim],
                &b_eff[rb * h_dim..(rb + 1) * h_dim],
                inv_lam,
                w_rec,
                &mut o_seq[b * sample_stride..(b + 1) * sample_stride],
                psi_opt.map(|p| p.0),
                op_opt.map(|p| p.0),
                &mut v_sum[b * h_dim..(b + 1) * h_dim],
            );
        }
    }
}
