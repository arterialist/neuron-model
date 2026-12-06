//! Zero-dependency native Rust cdylib kernel for PAULA-D.
//! Compiled with: rustc -C opt-level=3 -C target-cpu=native --crate-type=cdylib

use std::thread;

#[repr(C)]
pub struct PaulaDConfig {
    pub p_neurons: usize,
    pub n_inputs: usize,
    pub k_branches: usize,
    pub max_delay: usize,
    pub context_dim: usize,
    pub shunting_mode: i32, // 0=cosine, 1=tanimoto, 2=l1_shunt, 3=raw_dot
    pub delay_plasticity_enabled: i32,
    pub recruit_enabled: i32,
    pub signed_weights: i32,
    pub allow_negative_inputs: i32,
    pub beta_z: f64,
    pub psp_decay: f64,
    pub shunting_alpha: f64,
    pub shunting_eps: f64,
    pub eta_branch: f64,
    pub eta_neg: f64,
    pub eta_delay: f64,
    pub eta_context: f64,
    pub consolidation_gamma: f64,
    pub novelty_threshold: f64,
    pub recruit_m0_threshold: f64,
    pub lock_kappa: f64,
    pub context_gain_strength: f64,
    pub context_gain_min: f64,
    pub context_gain_max: f64,
    pub active_trace_threshold: f64,
    pub weight_cap: f64,
}

#[inline]
fn compute_episode_traces(
    seq: &[f64],
    t_len: usize,
    n_in: usize,
    cfg: &PaulaDConfig,
    stored_x: &mut [f64],
    ages_seq: &mut [f64],
    z_seq: &mut [f64],
) {
    let max_d = cfg.max_delay as f64;
    let beta = cfg.beta_z;
    let psp_d = cfg.psp_decay;
    let allow_neg = cfg.allow_negative_inputs != 0;
    let act_thresh = cfg.active_trace_threshold;

    let mut z_cur = vec![0.0f64; n_in];
    let mut u_cur = vec![0.0f64; n_in];
    let mut psp_cur = vec![0.0f64; n_in];

    for t in 0..t_len {
        let base = t * n_in;
        for n in 0..n_in {
            let mut x_in = seq[base + n];
            if !allow_neg && x_in < 0.0 {
                x_in = 0.0;
            }
            let z_prev = z_cur[n];
            let u_new = beta * (u_cur[n] + z_prev);
            let z_new = beta * z_prev + x_in;
            u_cur[n] = u_new;
            z_cur[n] = z_new;
            z_seq[base + n] = z_new;

            stored_x[base + n] = if psp_d > 0.0 {
                let pv = psp_d * psp_cur[n] + x_in;
                psp_cur[n] = pv;
                pv
            } else {
                x_in
            };

            ages_seq[base + n] = if z_new > act_thresh {
                (u_new / (z_new + 1e-12)).clamp(0.0, max_d)
            } else {
                0.0
            };
        }
    }
}

#[inline]
fn eval_episode_core(
    stored_x: &[f64],
    t_len: usize,
    cfg: &PaulaDConfig,
    weights: &[f64],
    delays: &[f64],
    active_mask: &[u8],
    ctx_weights: &[f64],
    ctx_vec: Option<&[f64]>,
    peak_scores: &mut [f64],
    peak_ticks: &mut [i64],
    peak_branches: &mut [i64],
    mut out_trace: Option<&mut [f64]>,
) {
    let p_num = cfg.p_neurons;
    let k_num = cfg.k_branches;
    let n_in = cfg.n_inputs;
    let max_d = cfg.max_delay as isize;
    let max_d_f = cfg.max_delay as f64;
    let mode = cfg.shunting_mode;
    let alpha = cfg.shunting_alpha;
    let eps = cfg.shunting_eps;

    for p in 0..p_num {
        peak_scores[p] = f64::NEG_INFINITY;
        peak_ticks[p] = 0;
        peak_branches[p] = 0;
    }

    // Precompute branch norms and integer/fractional delay parts once per episode
    let pk = p_num * k_num;
    let mut w_norm = vec![0.0f64; pk];
    let mut w_sq = vec![0.0f64; pk];
    let mut w_l1 = vec![0.0f64; pk];
    let mut c_gain = vec![1.0f64; pk];
    let has_ctx = ctx_vec.is_some() && cfg.context_dim > 0;

    for p in 0..p_num {
        for k in 0..k_num {
            let b_idx = p * k_num + k;
            if active_mask[b_idx] == 0 {
                continue;
            }
            let w_slice = &weights[b_idx * n_in..(b_idx + 1) * n_in];
            let mut s2 = 0.0f64;
            let mut sl1 = 0.0f64;
            for &w in w_slice {
                s2 += w * w;
                sl1 += w.abs();
            }
            w_sq[b_idx] = s2;
            w_norm[b_idx] = s2.sqrt();
            w_l1[b_idx] = sl1;
            if has_ctx {
                let cv = ctx_vec.unwrap();
                let cw = &ctx_weights[b_idx * cfg.context_dim..(b_idx + 1) * cfg.context_dim];
                let mut cdot = 0.0f64;
                for c in 0..cfg.context_dim {
                    cdot += cw[c] * cv[c];
                }
                c_gain[b_idx] = (1.0 + cfg.context_gain_strength * cdot)
                    .clamp(cfg.context_gain_min, cfg.context_gain_max);
            }
        }
    }

    // Pre-split delays across active branches
    let mut d0_all = vec![0isize; pk * n_in];
    let mut d1_all = vec![0isize; pk * n_in];
    let mut fr_all = vec![0.0f64; pk * n_in];
    for b_idx in 0..pk {
        if active_mask[b_idx] == 0 {
            continue;
        }
        let base = b_idx * n_in;
        for n in 0..n_in {
            let dc = delays[base + n].clamp(0.0, max_d_f);
            let d0 = dc.floor() as isize;
            let d1 = (d0 + 1).min(max_d);
            d0_all[base + n] = d0;
            d1_all[base + n] = d1;
            fr_all[base + n] = dc - (d0 as f64);
        }
    }

    for p in 0..p_num {
        let mut active_ks = [0usize; 256];
        let mut vec_ks: Vec<usize>;
        let n_act: usize;
        let act_slice: &[usize] = if k_num <= 256 {
            let mut cnt = 0usize;
            for k in 0..k_num {
                if active_mask[p * k_num + k] != 0 {
                    active_ks[cnt] = k;
                    cnt += 1;
                }
            }
            n_act = cnt;
            &active_ks[..n_act]
        } else {
            vec_ks = Vec::with_capacity(k_num);
            for k in 0..k_num {
                if active_mask[p * k_num + k] != 0 {
                    vec_ks.push(k);
                }
            }
            n_act = vec_ks.len();
            &vec_ks
        };

        if n_act == 0 {
            peak_scores[p] = 0.0;
            if let Some(ref mut tr) = out_trace {
                for t in 0..t_len {
                    tr[t * p_num + p] = 0.0;
                }
            }
            continue;
        }

        let mut best_p_score = f64::NEG_INFINITY;
        let mut best_p_tick = 0i64;
        let mut best_p_branch = 0i64;

        for t in 0..t_len {
            let t_i = t as isize;
            let mut max_k_act = f64::NEG_INFINITY;
            let mut win_k = 0usize;

            for &k in act_slice {
                let b_idx = p * k_num + k;
                let base = b_idx * n_in;
                let w_s = &weights[base..base + n_in];
                let d0_s = &d0_all[base..base + n_in];
                let d1_s = &d1_all[base..base + n_in];
                let fr_s = &fr_all[base..base + n_in];

                let mut dot = 0.0f64;
                let mut x_sq = 0.0f64;
                let mut x_l1 = 0.0f64;

                for n in 0..n_in {
                    let i0 = t_i - d0_s[n];
                    let i1 = t_i - d1_s[n];
                    let v0 = if i0 >= 0 { stored_x[(i0 as usize) * n_in + n] } else { 0.0 };
                    let v1 = if i1 >= 0 { stored_x[(i1 as usize) * n_in + n] } else { 0.0 };
                    let dx = (1.0 - fr_s[n]) * v0 + fr_s[n] * v1;
                    dot += w_s[n] * dx;
                    if mode != 3 {
                        x_sq += dx * dx;
                        if mode == 2 {
                            x_l1 += dx.abs();
                        }
                    }
                }

                let mut val = match mode {
                    3 => dot,
                    0 => {
                        let xn = x_sq.sqrt();
                        let wn = w_norm[b_idx];
                        let geom = wn * xn;
                        let denom = if alpha >= 1.0 - 1e-12 {
                            eps + geom
                        } else {
                            eps + alpha * geom + (1.0 - alpha) * 0.5 * (w_sq[b_idx] + x_sq)
                        };
                        dot / denom
                    }
                    1 => {
                        let denom = (w_sq[b_idx] + x_sq - dot + eps).max(eps);
                        dot / denom
                    }
                    2 => {
                        let denom = eps + w_l1[b_idx].max(x_l1);
                        dot / denom
                    }
                    _ => dot,
                };

                if has_ctx {
                    val *= c_gain[b_idx];
                }
                if val > max_k_act {
                    max_k_act = val;
                    win_k = k;
                }
            }

            if let Some(ref mut tr) = out_trace {
                tr[t * p_num + p] = max_k_act;
            }
            if max_k_act > best_p_score {
                best_p_score = max_k_act;
                best_p_tick = t as i64;
                best_p_branch = win_k as i64;
            }
        }

        peak_scores[p] = best_p_score;
        peak_ticks[p] = best_p_tick;
        peak_branches[p] = best_p_branch;
    }
}

#[no_mangle]
pub unsafe extern "C" fn paula_d_eval_batch(
    cfg_ptr: *const PaulaDConfig,
    x_ptr: *const f64,
    m_samples: usize,
    t_len: usize,
    weights_ptr: *const f64,
    delays_ptr: *const f64,
    active_mask_ptr: *const u8,
    ctx_weights_ptr: *const f64,
    ctx_ptr: *const f64,
    ctx_per_sample: i32,
    out_peak_scores_ptr: *mut f64,
    out_peak_ticks_ptr: *mut i64,
    out_peak_branches_ptr: *mut i64,
    out_traces_ptr: *mut f64, // nullable
) {
    let cfg = &*cfg_ptr;
    let p_num = cfg.p_neurons;
    let k_num = cfg.k_branches;
    let n_in = cfg.n_inputs;
    let pk = p_num * k_num;

    let x_all = std::slice::from_raw_parts(x_ptr, m_samples * t_len * n_in);
    let weights = std::slice::from_raw_parts(weights_ptr, pk * n_in);
    let delays = std::slice::from_raw_parts(delays_ptr, pk * n_in);
    let active_mask = std::slice::from_raw_parts(active_mask_ptr, pk);
    let ctx_weights = if cfg.context_dim > 0 && !ctx_weights_ptr.is_null() {
        std::slice::from_raw_parts(ctx_weights_ptr, pk * cfg.context_dim)
    } else {
        &[]
    };
    let ctx_all: Option<&[f64]> = if cfg.context_dim > 0 && !ctx_ptr.is_null() {
        let clen = if ctx_per_sample != 0 { m_samples * cfg.context_dim } else { cfg.context_dim };
        Some(std::slice::from_raw_parts(ctx_ptr, clen))
    } else {
        None
    };

    let out_scores = std::slice::from_raw_parts_mut(out_peak_scores_ptr, m_samples * p_num);
    let out_ticks = std::slice::from_raw_parts_mut(out_peak_ticks_ptr, m_samples * p_num);
    let out_branches = std::slice::from_raw_parts_mut(out_peak_branches_ptr, m_samples * p_num);
    let has_traces = !out_traces_ptr.is_null();
    let out_traces = if has_traces {
        std::slice::from_raw_parts_mut(out_traces_ptr, m_samples * t_len * p_num)
    } else {
        &mut []
    };

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(m_samples.max(1));

    let chunk_size = (m_samples + n_threads - 1) / n_threads;

    thread::scope(|s| {
        let mut rem_scores = out_scores;
        let mut rem_ticks = out_ticks;
        let mut rem_branches = out_branches;
        let mut rem_traces = out_traces;

        for tid in 0..n_threads {
            let start = tid * chunk_size;
            if start >= m_samples {
                break;
            }
            let count = (m_samples - start).min(chunk_size);
            let (s_chunk, rest_s) = rem_scores.split_at_mut(count * p_num);
            let (t_chunk, rest_t) = rem_ticks.split_at_mut(count * p_num);
            let (b_chunk, rest_b) = rem_branches.split_at_mut(count * p_num);
            rem_scores = rest_s;
            rem_ticks = rest_t;
            rem_branches = rest_b;

            let tr_chunk: &mut [f64] = if has_traces {
                let (tr_c, rest_tr) = rem_traces.split_at_mut(count * t_len * p_num);
                rem_traces = rest_tr;
                tr_c
            } else {
                &mut []
            };

            s.spawn(move || {
                let mut stored_x = vec![0.0f64; t_len * n_in];
                let mut ages_seq = vec![0.0f64; t_len * n_in];
                let mut z_seq = vec![0.0f64; t_len * n_in];
                for local_i in 0..count {
                    let m = start + local_i;
                    let seq = &x_all[m * t_len * n_in..(m + 1) * t_len * n_in];
                    compute_episode_traces(seq, t_len, n_in, cfg, &mut stored_x, &mut ages_seq, &mut z_seq);
                    let cv = match ctx_all {
                        Some(ca) => {
                            if ctx_per_sample != 0 {
                                Some(&ca[m * cfg.context_dim..(m + 1) * cfg.context_dim])
                            } else {
                                Some(ca)
                            }
                        }
                        None => None,
                    };
                    let tr_opt = if has_traces {
                        Some(&mut tr_chunk[local_i * t_len * p_num..(local_i + 1) * t_len * p_num])
                    } else {
                        None
                    };
                    eval_episode_core(
                        &stored_x,
                        t_len,
                        cfg,
                        weights,
                        delays,
                        active_mask,
                        ctx_weights,
                        cv,
                        &mut s_chunk[local_i * p_num..(local_i + 1) * p_num],
                        &mut t_chunk[local_i * p_num..(local_i + 1) * p_num],
                        &mut b_chunk[local_i * p_num..(local_i + 1) * p_num],
                        tr_opt,
                    );
                }
            });
        }
    });
}

#[inline]
fn read_delayed_snapshot(
    stored_x: &[f64],
    t_idx: usize,
    delays_vec: &[f64],
    n_in: usize,
    max_d: isize,
    max_d_f: f64,
    out: &mut [f64],
) {
    let t_i = t_idx as isize;
    for n in 0..n_in {
        let dc = delays_vec[n].clamp(0.0, max_d_f);
        let d0 = dc.floor() as isize;
        let d1 = (d0 + 1).min(max_d);
        let frac = dc - (d0 as f64);
        let i0 = t_i - d0;
        let i1 = t_i - d1;
        let v0 = if i0 >= 0 { stored_x[(i0 as usize) * n_in + n] } else { 0.0 };
        let v1 = if i1 >= 0 { stored_x[(i1 as usize) * n_in + n] } else { 0.0 };
        out[n] = (1.0 - frac) * v0 + frac * v1;
    }
}

#[inline]
fn normalize_target(vec: &mut [f64], signed_weights: bool, cosine_mode: bool, weight_cap: f64) {
    let mut s2 = 0.0f64;
    for v in vec.iter_mut() {
        if !signed_weights && *v < 0.0 {
            *v = 0.0;
        }
        s2 += *v * *v;
    }
    let norm = s2.sqrt();
    if cosine_mode && norm > 1e-8 {
        let inv = 1.0 / norm;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    } else {
        let lo = if signed_weights { -weight_cap } else { 0.0 };
        for v in vec.iter_mut() {
            *v = v.clamp(lo, weight_cap);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paula_d_train_epoch(
    cfg_ptr: *const PaulaDConfig,
    x_ptr: *const f64,
    targets_ptr: *const i64, // -1 => unsupervised WTA
    m_samples: usize,
    t_len: usize,
    weights_ptr: *mut f64,
    delays_ptr: *mut f64,
    kappa_ptr: *mut f64,
    active_mask_ptr: *mut u8,
    ctx_weights_ptr: *mut f64,
    ctx_ptr: *const f64,
    ctx_per_sample: i32,
    m0_override: f64, // < 0 => automatic surprise/mismatch M_0
    m1_target: f64,
    m1_negative: f64,
    out_recruited_ptr: *mut i64,
    out_correct_ptr: *mut i64,
) {
    let cfg = &*cfg_ptr;
    let p_num = cfg.p_neurons;
    let k_num = cfg.k_branches;
    let n_in = cfg.n_inputs;
    let pk = p_num * k_num;
    let max_d = cfg.max_delay as isize;
    let max_d_f = cfg.max_delay as f64;
    let signed_w = cfg.signed_weights != 0;
    let cosine_mode = cfg.shunting_mode == 0;
    let delay_plast = cfg.delay_plasticity_enabled != 0;
    let recruit_en = cfg.recruit_enabled != 0;

    let x_all = std::slice::from_raw_parts(x_ptr, m_samples * t_len * n_in);
    let targets = std::slice::from_raw_parts(targets_ptr, m_samples);
    let weights = std::slice::from_raw_parts_mut(weights_ptr, pk * n_in);
    let delays = std::slice::from_raw_parts_mut(delays_ptr, pk * n_in);
    let kappa = std::slice::from_raw_parts_mut(kappa_ptr, pk);
    let active_mask = std::slice::from_raw_parts_mut(active_mask_ptr, pk);
    let ctx_weights = if cfg.context_dim > 0 && !ctx_weights_ptr.is_null() {
        std::slice::from_raw_parts_mut(ctx_weights_ptr, pk * cfg.context_dim)
    } else {
        &mut []
    };
    let ctx_all: Option<&[f64]> = if cfg.context_dim > 0 && !ctx_ptr.is_null() {
        let clen = if ctx_per_sample != 0 { m_samples * cfg.context_dim } else { cfg.context_dim };
        Some(std::slice::from_raw_parts(ctx_ptr, clen))
    } else {
        None
    };

    let mut stored_x = vec![0.0f64; t_len * n_in];
    let mut ages_seq = vec![0.0f64; t_len * n_in];
    let mut z_seq = vec![0.0f64; t_len * n_in];
    let mut peak_scores = vec![0.0f64; p_num];
    let mut peak_ticks = vec![0i64; p_num];
    let mut peak_branches = vec![0i64; p_num];
    let mut x_buf = vec![0.0f64; n_in];

    let mut total_recruited: i64 = 0;
    let mut total_correct: i64 = 0;

    for m in 0..m_samples {
        let seq = &x_all[m * t_len * n_in..(m + 1) * t_len * n_in];
        compute_episode_traces(seq, t_len, n_in, cfg, &mut stored_x, &mut ages_seq, &mut z_seq);
        let cv = match ctx_all {
            Some(ca) => {
                if ctx_per_sample != 0 {
                    Some(&ca[m * cfg.context_dim..(m + 1) * cfg.context_dim])
                } else {
                    Some(ca)
                }
            }
            None => None,
        };
        eval_episode_core(
            &stored_x,
            t_len,
            cfg,
            weights,
            delays,
            active_mask,
            ctx_weights,
            cv,
            &mut peak_scores,
            &mut peak_ticks,
            &mut peak_branches,
            None,
        );

        let mut pred_p = 0usize;
        let mut best_s = peak_scores[0];
        for p in 1..p_num {
            if peak_scores[p] > best_s {
                best_s = peak_scores[p];
                pred_p = p;
            }
        }
        let tgt_raw = targets[m];
        let is_supervised = tgt_raw >= 0;
        let p = if is_supervised { tgt_raw as usize } else { pred_p };
        if is_supervised && pred_p == p {
            total_correct += 1;
        }

        let t_p = peak_ticks[p] as usize;
        let b_p = peak_branches[p] as usize;
        let score_p = peak_scores[p];
        let m0 = if m0_override >= 0.0 {
            m0_override
        } else if score_p < cfg.novelty_threshold || pred_p != p {
            1.0
        } else {
            0.0
        };

        let ages_t = &ages_seq[t_p * n_in..(t_p + 1) * n_in];
        let z_t = &z_seq[t_p * n_in..(t_p + 1) * n_in];
        let mut recruited = false;

        let bp_idx = p * k_num + b_p;
        let mut bp_norm_sq = 0.0f64;
        for n in 0..n_in {
            let wv = weights[bp_idx * n_in + n];
            bp_norm_sq += wv * wv;
        }
        let bp_norm = bp_norm_sq.sqrt();

        if recruit_en && m0 > cfg.recruit_m0_threshold {
            let mut dormant_k: Option<usize> = None;
            for k in 0..k_num {
                if active_mask[p * k_num + k] == 0 {
                    dormant_k = Some(k);
                    break;
                }
            }
            if let Some(b_new) = dormant_k {
                let cond = score_p < cfg.novelty_threshold
                    || (kappa[bp_idx] >= cfg.lock_kappa && score_p < 0.85)
                    || bp_norm == 0.0;
                if cond {
                    let bn_idx = p * k_num + b_new;
                    active_mask[bn_idx] = 1;
                    let d_base = bn_idx * n_in;
                    if delay_plast {
                        for n in 0..n_in {
                            delays[d_base + n] = if z_t[n] > cfg.active_trace_threshold {
                                ages_t[n]
                            } else {
                                0.0
                            };
                        }
                    }
                    read_delayed_snapshot(
                        &stored_x,
                        t_p,
                        &delays[d_base..d_base + n_in],
                        n_in,
                        max_d,
                        max_d_f,
                        &mut x_buf,
                    );
                    normalize_target(&mut x_buf, signed_w, cosine_mode, cfg.weight_cap);
                    weights[d_base..d_base + n_in].copy_from_slice(&x_buf);
                    if let Some(cv) = cv {
                        let cw_base = bn_idx * cfg.context_dim;
                        for c in 0..cfg.context_dim {
                            ctx_weights[cw_base + c] = cv[c].clamp(-2.0, 2.0);
                        }
                    }
                    kappa[bn_idx] = 1.0;
                    total_recruited += 1;
                    recruited = true;
                }
            }
        }

        if !recruited && m1_target > 0.0 {
            let d_base = bp_idx * n_in;
            if bp_norm < 1e-12 {
                if delay_plast {
                    for n in 0..n_in {
                        delays[d_base + n] = if z_t[n] > cfg.active_trace_threshold {
                            ages_t[n]
                        } else {
                            0.0
                        };
                    }
                }
                read_delayed_snapshot(
                    &stored_x,
                    t_p,
                    &delays[d_base..d_base + n_in],
                    n_in,
                    max_d,
                    max_d_f,
                    &mut x_buf,
                );
                normalize_target(&mut x_buf, signed_w, cosine_mode, cfg.weight_cap);
                weights[d_base..d_base + n_in].copy_from_slice(&x_buf);
                if let Some(cv) = cv {
                    let cw_base = bp_idx * cfg.context_dim;
                    for c in 0..cfg.context_dim {
                        ctx_weights[cw_base + c] = cv[c].clamp(-2.0, 2.0);
                    }
                }
                kappa[bp_idx] += 1.0;
            } else {
                let cons = 1.0 / (1.0 + cfg.consolidation_gamma * kappa[bp_idx]);
                let eff_w = (cfg.eta_branch * m1_target * cons).min(1.0);
                let eff_d = (cfg.eta_delay * m1_target * cons).min(1.0);
                if delay_plast {
                    for n in 0..n_in {
                        if z_t[n] > cfg.active_trace_threshold {
                            let nd = delays[d_base + n] + eff_d * (ages_t[n] - delays[d_base + n]);
                            delays[d_base + n] = nd.clamp(0.0, max_d_f);
                        }
                    }
                }
                read_delayed_snapshot(
                    &stored_x,
                    t_p,
                    &delays[d_base..d_base + n_in],
                    n_in,
                    max_d,
                    max_d_f,
                    &mut x_buf,
                );
                normalize_target(&mut x_buf, signed_w, cosine_mode, cfg.weight_cap);
                for n in 0..n_in {
                    let mut nw = weights[d_base + n] + eff_w * (x_buf[n] - weights[d_base + n]);
                    if !signed_w && nw < 0.0 {
                        nw = 0.0;
                    }
                    weights[d_base + n] = nw;
                }
                if let Some(cv) = cv {
                    let cw_base = bp_idx * cfg.context_dim;
                    let eff_c = (cfg.eta_context * m1_target * cons).min(1.0);
                    for c in 0..cfg.context_dim {
                        ctx_weights[cw_base + c] += eff_c * (cv[c] - ctx_weights[cw_base + c]);
                    }
                }
                kappa[bp_idx] += 1.0;
            }
        }

        if m1_negative > 0.0 && is_supervised && pred_p != p {
            let t_neg = peak_ticks[pred_p] as usize;
            let b_neg = peak_branches[pred_p] as usize;
            let bn_idx = pred_p * k_num + b_neg;
            let cons_neg = 1.0 / (1.0 + cfg.consolidation_gamma * kappa[bn_idx]);
            let eff_neg = (cfg.eta_neg * m1_negative * cons_neg).min(0.95);
            let d_base = bn_idx * n_in;
            read_delayed_snapshot(
                &stored_x,
                t_neg,
                &delays[d_base..d_base + n_in],
                n_in,
                max_d,
                max_d_f,
                &mut x_buf,
            );
            let mut x_sq = 0.0f64;
            for n in 0..n_in {
                if x_buf[n] < 0.0 {
                    x_buf[n] = 0.0;
                }
                x_sq += x_buf[n] * x_buf[n];
            }
            let xn = x_sq.sqrt();
            if xn > 1e-8 {
                let inv = 1.0 / xn;
                for n in 0..n_in {
                    let x_hat = x_buf[n] * inv;
                    if signed_w {
                        weights[d_base + n] = (weights[d_base + n] - eff_neg * x_hat)
                            .clamp(-cfg.weight_cap, cfg.weight_cap);
                    } else {
                        weights[d_base + n] *= 1.0 - eff_neg * x_hat.min(1.0);
                    }
                }
            }
        }
    }

    if !out_recruited_ptr.is_null() {
        *out_recruited_ptr = total_recruited;
    }
    if !out_correct_ptr.is_null() {
        *out_correct_ptr = total_correct;
    }
}


#[repr(C)]
pub struct CortexConfig {
    pub h_neurons: usize,
    pub n_inputs: usize,
    pub fan_in: usize,
    pub fan_rec: usize,
    pub max_in_delay: usize,
    pub max_rec_delay: usize,
    pub n_phases: usize,
    pub shunting_enabled: i32,
    pub spike_mode: i32, // 0=graded ReLU-PAULA, 1=spiking+cooldown+leaky readout
    pub cooldown_c: i32,
    pub psp_decay: f64,
    pub beta_z: f64,
    pub shunting_eps: f64,
    pub readout_decay: f64,
    pub active_trace_threshold: f64,
}

#[inline]
fn cortex_run_sample(
    seq: &[f64],
    t_len: usize,
    cfg: &CortexConfig,
    in_idx: &[i64],
    in_w: &[f64],
    in_d0: &[isize],
    in_d1: &[isize],
    in_fr: &[f64],
    rec_idx: &[i64],
    rec_w: &[f64],
    rec_d: &[usize],
    inv_lambda: &[f64],
    thresh: &[f64],
    out_feat: &mut [f64],
    mut out_peak_ticks: Option<&mut [usize]>,
    mut out_peak_vals: Option<&mut [f64]>,
    mut out_ages_seq: Option<&mut [f64]>,
    mut out_z_seq: Option<&mut [f64]>,
    stored_x: &mut [f64],
) {
    let h_num = cfg.h_neurons;
    let n_in = cfg.n_inputs;
    let f_in = cfg.fan_in;
    let f_rec = cfg.fan_rec;
    let n_ph = cfg.n_phases.max(1);
    let max_d_rec = cfg.max_rec_delay;
    let r_hist_len = max_d_rec + 2;

    // 1. Precompute local dendritic PSP trace (and optional z/u ages for delay adaptation)
    let psp_d = cfg.psp_decay;
    let need_ages = out_ages_seq.is_some();
    let beta = cfg.beta_z;
    let max_in_d_f = cfg.max_in_delay as f64;
    let act_thresh = cfg.active_trace_threshold;

    let mut psp_cur = vec![0.0f64; n_in];
    let mut z_cur = if need_ages { vec![0.0f64; n_in] } else { Vec::new() };
    let mut u_cur = if need_ages { vec![0.0f64; n_in] } else { Vec::new() };

    for t in 0..t_len {
        let base = t * n_in;
        for n in 0..n_in {
            let x_in = seq[base + n].max(0.0);
            stored_x[base + n] = if psp_d > 0.0 {
                let pv = psp_d * psp_cur[n] + x_in;
                psp_cur[n] = pv;
                pv
            } else {
                x_in
            };
            if need_ages {
                let z_prev = z_cur[n];
                let u_new = beta * (u_cur[n] + z_prev);
                let z_new = beta * z_prev + x_in;
                u_cur[n] = u_new;
                z_cur[n] = z_new;
                if let Some(ref mut zs) = out_z_seq {
                    zs[base + n] = z_new;
                }
                if let Some(ref mut ags) = out_ages_seq {
                    ags[base + n] = if z_new > act_thresh {
                        (u_new / (z_new + 1e-12)).clamp(0.0, max_in_d_f)
                    } else {
                        0.0
                    };
                }
            }
        }
    }

    // 2. Cortical state per sample
    let mut s_mem = vec![0.0f64; h_num];
    let mut last_fire = vec![-1_000_000i32; h_num];
    let mut y_readout = vec![0.0f64; h_num];
    let mut r_hist = vec![0.0f64; r_hist_len * h_num];
    let mut r_ptr = 0usize;

    let shunt = cfg.shunting_enabled != 0;
    let eps = cfg.shunting_eps;
    let spk_mode = cfg.spike_mode != 0;
    let cd_c = cfg.cooldown_c;
    let rd_decay = cfg.readout_decay;

    for v in out_feat.iter_mut() {
        *v = 0.0;
    }
    let mut phase_counts = vec![0usize; n_ph];
    if let Some(ref mut pks) = out_peak_vals {
        for v in pks.iter_mut() {
            *v = -1.0;
        }
    }

    let mut cur_out = vec![0.0f64; h_num];

    for t in 0..t_len {
        let t_i = t as isize;
        let phase = ((t * n_ph) / t_len).min(n_ph - 1);
        phase_counts[phase] += 1;
        let ph_base = phase * h_num;

        for h in 0..h_num {
            // 2a. Delayed sparse cochlear afferent drive + optional divisive shunting
            let ib = h * f_in;
            let mut i_aff = 0.0f64;
            let mut x_sq = 0.0f64;
            for j in 0..f_in {
                let syn_c = in_idx[ib + j] as usize;
                let i0 = t_i - in_d0[ib + j];
                let i1 = t_i - in_d1[ib + j];
                let v0 = if i0 >= 0 { stored_x[(i0 as usize) * n_in + syn_c] } else { 0.0 };
                let v1 = if i1 >= 0 { stored_x[(i1 as usize) * n_in + syn_c] } else { 0.0 };
                let x_del = (1.0 - in_fr[ib + j]) * v0 + in_fr[ib + j] * v1;
                i_aff += in_w[ib + j] * x_del;
                if shunt {
                    x_sq += x_del * x_del;
                }
            }
            if shunt {
                i_aff /= eps + x_sq.sqrt();
            }

            // 2b. Delayed sparse recurrent PAULA drive
            let mut i_rec = 0.0f64;
            if f_rec > 0 {
                let rb = h * f_rec;
                for j in 0..f_rec {
                    let pre_h = rec_idx[rb + j] as usize;
                    let d_r = rec_d[rb + j];
                    let slot = (r_ptr + r_hist_len - d_r) % r_hist_len;
                    i_rec += rec_w[rb + j] * r_hist[slot * h_num + pre_h];
                }
            }

            let i_tot = i_aff + i_rec;
            // PAULA hillock update
            s_mem[h] += inv_lambda[h] * (-s_mem[h] + i_tot);

            let act_val = if spk_mode {
                let t32 = t as i32;
                let will_fire = s_mem[h] >= thresh[h] && (t32 - last_fire[h]) >= cd_c;
                let spk = if will_fire {
                    s_mem[h] = 0.0;
                    last_fire[h] = t32;
                    1.0
                } else {
                    0.0
                };
                cur_out[h] = spk;
                y_readout[h] = rd_decay * y_readout[h] + spk;
                y_readout[h]
            } else {
                // Graded PAULA: clamp negative excursion mildly so ReLU preserves nonlinear coding
                if s_mem[h] < -5.0 {
                    s_mem[h] = -5.0;
                } else if s_mem[h] > 50.0 {
                    s_mem[h] = 50.0;
                }
                let g = (s_mem[h] - thresh[h]).max(0.0);
                cur_out[h] = g;
                g
            };

            out_feat[ph_base + h] += act_val;

            if let Some(ref mut pv) = out_peak_vals {
                if act_val > pv[h] {
                    pv[h] = act_val;
                    if let Some(ref mut pt) = out_peak_ticks {
                        pt[h] = t;
                    }
                }
            }
        }

        r_ptr = (r_ptr + 1) % r_hist_len;
        r_hist[r_ptr * h_num..(r_ptr + 1) * h_num].copy_from_slice(&cur_out);
    }

    for ph in 0..n_ph {
        let cnt = phase_counts[ph].max(1) as f64;
        let inv_cnt = 1.0 / cnt;
        let ph_base = ph * h_num;
        for h in 0..h_num {
            out_feat[ph_base + h] *= inv_cnt;
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn paula_d_cortex_forward(
    cfg_ptr: *const CortexConfig,
    x_ptr: *const f64,
    m_samples: usize,
    t_len: usize,
    in_idx_ptr: *const i64,
    in_w_ptr: *const f64,
    in_d_ptr: *const f64,
    rec_idx_ptr: *const i64,
    rec_w_ptr: *const f64,
    rec_d_ptr: *const usize,
    inv_lambda_ptr: *const f64,
    thresh_ptr: *const f64,
    out_feat_ptr: *mut f64,
) {
    let cfg = &*cfg_ptr;
    let h_num = cfg.h_neurons;
    let n_in = cfg.n_inputs;
    let f_in = cfg.fan_in;
    let f_rec = cfg.fan_rec;
    let feat_dim = cfg.n_phases.max(1) * h_num;
    let max_d = cfg.max_in_delay as isize;
    let max_d_f = cfg.max_in_delay as f64;

    let x_all = std::slice::from_raw_parts(x_ptr, m_samples * t_len * n_in);
    let in_idx = std::slice::from_raw_parts(in_idx_ptr, h_num * f_in);
    let in_w = std::slice::from_raw_parts(in_w_ptr, h_num * f_in);
    let in_d = std::slice::from_raw_parts(in_d_ptr, h_num * f_in);
    let rec_idx = if f_rec > 0 { std::slice::from_raw_parts(rec_idx_ptr, h_num * f_rec) } else { &[] };
    let rec_w = if f_rec > 0 { std::slice::from_raw_parts(rec_w_ptr, h_num * f_rec) } else { &[] };
    let rec_d = if f_rec > 0 { std::slice::from_raw_parts(rec_d_ptr, h_num * f_rec) } else { &[] };
    let inv_lambda = std::slice::from_raw_parts(inv_lambda_ptr, h_num);
    let thresh = std::slice::from_raw_parts(thresh_ptr, h_num);
    let out_feat = std::slice::from_raw_parts_mut(out_feat_ptr, m_samples * feat_dim);

    let hf = h_num * f_in;
    let mut in_d0 = vec![0isize; hf];
    let mut in_d1 = vec![0isize; hf];
    let mut in_fr = vec![0.0f64; hf];
    for idx in 0..hf {
        let dc = in_d[idx].clamp(0.0, max_d_f);
        let d0 = dc.floor() as isize;
        let d1 = (d0 + 1).min(max_d);
        in_d0[idx] = d0;
        in_d1[idx] = d1;
        in_fr[idx] = dc - (d0 as f64);
    }

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(m_samples.max(1));
    let chunk_size = (m_samples + n_threads - 1) / n_threads;

    thread::scope(|s| {
        let mut rem_out = out_feat;
        for tid in 0..n_threads {
            let start = tid * chunk_size;
            if start >= m_samples {
                break;
            }
            let count = (m_samples - start).min(chunk_size);
            let (out_chunk, rest_out) = rem_out.split_at_mut(count * feat_dim);
            rem_out = rest_out;

            let in_d0_r = &in_d0;
            let in_d1_r = &in_d1;
            let in_fr_r = &in_fr;

            s.spawn(move || {
                let mut stored_x = vec![0.0f64; t_len * n_in];
                for local_i in 0..count {
                    let m = start + local_i;
                    let seq = &x_all[m * t_len * n_in..(m + 1) * t_len * n_in];
                    cortex_run_sample(
                        seq,
                        t_len,
                        cfg,
                        in_idx,
                        in_w,
                        in_d0_r,
                        in_d1_r,
                        in_fr_r,
                        rec_idx,
                        rec_w,
                        rec_d,
                        inv_lambda,
                        thresh,
                        &mut out_chunk[local_i * feat_dim..(local_i + 1) * feat_dim],
                        None,
                        None,
                        None,
                        None,
                        &mut stored_x,
                    );
                }
            });
        }
    });
}

#[no_mangle]
pub unsafe extern "C" fn paula_d_cortex_local_delay_adapt(
    cfg_ptr: *const CortexConfig,
    x_ptr: *const f64,
    m_samples: usize,
    t_len: usize,
    in_idx_ptr: *const i64,
    in_w_ptr: *const f64,
    in_d_ptr: *mut f64,
    rec_idx_ptr: *const i64,
    rec_w_ptr: *const f64,
    rec_d_ptr: *const usize,
    inv_lambda_ptr: *const f64,
    thresh_ptr: *const f64,
    eta_d: f64,
    topk_winners: usize,
    min_act_thresh: f64,
) -> usize {
    //! Unsupervised O(1) alpha/exp spike-age dendritic delay alignment (ZERO labels, ZERO backprop).
    //! On each unlabeled stimulus, the top-K most responsive cortical PAULA neurons align their active
    //! afferent delays toward coinciding at their peak activation tick t_peak[h].
    let cfg = &*cfg_ptr;
    let h_num = cfg.h_neurons;
    let n_in = cfg.n_inputs;
    let f_in = cfg.fan_in;
    let f_rec = cfg.fan_rec;
    let feat_dim = cfg.n_phases.max(1) * h_num;
    let max_d = cfg.max_in_delay as isize;
    let max_d_f = cfg.max_in_delay as f64;

    let x_all = std::slice::from_raw_parts(x_ptr, m_samples * t_len * n_in);
    let in_idx = std::slice::from_raw_parts(in_idx_ptr, h_num * f_in);
    let in_w = std::slice::from_raw_parts(in_w_ptr, h_num * f_in);
    let in_d = std::slice::from_raw_parts_mut(in_d_ptr, h_num * f_in);
    let rec_idx = if f_rec > 0 { std::slice::from_raw_parts(rec_idx_ptr, h_num * f_rec) } else { &[] };
    let rec_w = if f_rec > 0 { std::slice::from_raw_parts(rec_w_ptr, h_num * f_rec) } else { &[] };
    let rec_d = if f_rec > 0 { std::slice::from_raw_parts(rec_d_ptr, h_num * f_rec) } else { &[] };
    let inv_lambda = std::slice::from_raw_parts(inv_lambda_ptr, h_num);
    let thresh = std::slice::from_raw_parts(thresh_ptr, h_num);

    let hf = h_num * f_in;
    let mut in_d0 = vec![0isize; hf];
    let mut in_d1 = vec![0isize; hf];
    let mut in_fr = vec![0.0f64; hf];
    let mut stored_x = vec![0.0f64; t_len * n_in];
    let mut ages_seq = vec![0.0f64; t_len * n_in];
    let mut z_seq = vec![0.0f64; t_len * n_in];
    let mut dummy_feat = vec![0.0f64; feat_dim];
    let mut peak_ticks = vec![0usize; h_num];
    let mut peak_vals = vec![0.0f64; h_num];
    let mut order: Vec<usize> = (0..h_num).collect();
    let mut total_updates: usize = 0;

    for m in 0..m_samples {
        for idx in 0..hf {
            let dc = in_d[idx].clamp(0.0, max_d_f);
            let d0 = dc.floor() as isize;
            let d1 = (d0 + 1).min(max_d);
            in_d0[idx] = d0;
            in_d1[idx] = d1;
            in_fr[idx] = dc - (d0 as f64);
        }

        let seq = &x_all[m * t_len * n_in..(m + 1) * t_len * n_in];
        cortex_run_sample(
            seq,
            t_len,
            cfg,
            in_idx,
            in_w,
            &in_d0,
            &in_d1,
            &in_fr,
            rec_idx,
            rec_w,
            rec_d,
            inv_lambda,
            thresh,
            &mut dummy_feat,
            Some(&mut peak_ticks),
            Some(&mut peak_vals),
            Some(&mut ages_seq),
            Some(&mut z_seq),
            &mut stored_x,
        );

        let k_win = if topk_winners == 0 || topk_winners >= h_num {
            h_num
        } else {
            order.sort_unstable_by(|&a, &b| {
                peak_vals[b]
                    .partial_cmp(&peak_vals[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            topk_winners
        };

        for idx_pos in 0..k_win {
            let h = if topk_winners == 0 || topk_winners >= h_num {
                idx_pos
            } else {
                order[idx_pos]
            };
            if peak_vals[h] <= min_act_thresh {
                continue;
            }
            let tp = peak_ticks[h];
            let ib = h * f_in;
            let z_base = tp * n_in;
            for j in 0..f_in {
                let syn_c = in_idx[ib + j] as usize;
                if z_seq[z_base + syn_c] > cfg.active_trace_threshold {
                    let age = ages_seq[z_base + syn_c];
                    in_d[ib + j] = (in_d[ib + j] + eta_d * (age - in_d[ib + j])).clamp(0.0, max_d_f);
                }
            }
            total_updates += 1;
        }
    }
    total_updates
}


#[repr(C)]
pub struct CortexV2Config {
    pub h_neurons: usize,
    pub n_inputs: usize,
    pub fan_in: usize,
    pub fan_rec: usize,
    pub max_in_delay: usize,
    pub max_rec_delay: usize,
    pub n_phases: usize,
    pub shunting_enabled: i32,
    pub spike_mode: i32,
    pub cooldown_c: i32,
    pub psp_decay: f64,
    pub shunting_eps: f64,
    pub readout_decay: f64,
    pub sfa_beta: f64,
    pub sfa_decay: f64,
}

#[inline]
fn cortex_v2_run_sample(
    seq: &[f64],
    t_len: usize,
    cfg: &CortexV2Config,
    in_idx: &[i64],
    in_w: &[f64],
    in_d0: &[isize],
    in_d1: &[isize],
    in_fr: &[f64],
    rec_idx: &[i64],
    rec_w: &[f64],
    rec_d: &[usize],
    inv_lambda: &[f64],
    c_rot: &[f64],
    s_rot: &[f64],
    has_res: &[u8],
    thresh: &[f64],
    out_feat: &mut [f64],
    stored_x: &mut [f64],
) -> (f64, f64) {
    let h_num = cfg.h_neurons;
    let n_in = cfg.n_inputs;
    let f_in = cfg.fan_in;
    let f_rec = cfg.fan_rec;
    let n_ph = cfg.n_phases.max(1);
    let r_hist_len = cfg.max_rec_delay + 2;

    let psp_d = cfg.psp_decay;
    let mut psp_cur = vec![0.0f64; n_in];
    for t in 0..t_len {
        let base = t * n_in;
        for n in 0..n_in {
            let x_in = seq[base + n].max(0.0);
            stored_x[base + n] = if psp_d > 0.0 {
                let pv = psp_d * psp_cur[n] + x_in;
                psp_cur[n] = pv;
                pv
            } else {
                x_in
            };
        }
    }

    let mut s_mem = vec![0.0f64; h_num];
    let mut v_res = vec![0.0f64; h_num];
    let mut sfa_a = vec![0.0f64; h_num];
    let mut last_fire = vec![-1_000_000i32; h_num];
    let mut y_readout = vec![0.0f64; h_num];
    let mut r_hist = vec![0.0f64; r_hist_len * h_num];
    let mut r_ptr = 0usize;
    let mut cur_out = vec![0.0f64; h_num];

    let shunt = cfg.shunting_enabled != 0;
    let eps = cfg.shunting_eps;
    let spk_mode = cfg.spike_mode != 0;
    let cd_c = cfg.cooldown_c;
    let rd_decay = cfg.readout_decay;
    let sfa_b = cfg.sfa_beta;
    let sfa_d = cfg.sfa_decay;

    for v in out_feat.iter_mut() {
        *v = 0.0;
    }
    let mut phase_counts = vec![0usize; n_ph];
    let mut active_events: usize = 0;
    let mut effective_synops: usize = 0;

    for t in 0..t_len {
        let t_i = t as isize;
        let phase = ((t * n_ph) / t_len).min(n_ph - 1);
        phase_counts[phase] += 1;
        let ph_base = phase * h_num;

        for h in 0..h_num {
            let ib = h * f_in;
            let mut i_aff = 0.0f64;
            let mut x_sq = 0.0f64;
            for j in 0..f_in {
                let syn_c = in_idx[ib + j] as usize;
                let i0 = t_i - in_d0[ib + j];
                let i1 = t_i - in_d1[ib + j];
                let v0 = if i0 >= 0 { stored_x[(i0 as usize) * n_in + syn_c] } else { 0.0 };
                let v1 = if i1 >= 0 { stored_x[(i1 as usize) * n_in + syn_c] } else { 0.0 };
                let x_del = (1.0 - in_fr[ib + j]) * v0 + in_fr[ib + j] * v1;
                if x_del > 1e-12 {
                    effective_synops += 1;
                }
                i_aff += in_w[ib + j] * x_del;
                if shunt {
                    x_sq += x_del * x_del;
                }
            }
            if shunt {
                i_aff /= eps + x_sq.sqrt();
            }

            let mut i_rec = 0.0f64;
            if f_rec > 0 {
                let rb = h * f_rec;
                for j in 0..f_rec {
                    let pre_h = rec_idx[rb + j] as usize;
                    let d_r = rec_d[rb + j];
                    let slot = (r_ptr + r_hist_len - d_r) % r_hist_len;
                    let rv = r_hist[slot * h_num + pre_h];
                    if rv > 1e-12 {
                        i_rec += rec_w[rb + j] * rv;
                        effective_synops += 1;
                    }
                }
            }

            let i_tot = i_aff + i_rec;
            if has_res[h] != 0 {
                let s_old = s_mem[h];
                let v_old = v_res[h];
                s_mem[h] = c_rot[h] * s_old - s_rot[h] * v_old + inv_lambda[h] * i_tot;
                v_res[h] = s_rot[h] * s_old + c_rot[h] * v_old;
            } else {
                s_mem[h] += inv_lambda[h] * (-s_mem[h] + i_tot);
            }

            let cur_th = thresh[h] + sfa_b * sfa_a[h];
            let act_val = if spk_mode {
                let t32 = t as i32;
                let will_fire = s_mem[h] >= cur_th && (t32 - last_fire[h]) >= cd_c;
                let spk = if will_fire {
                    s_mem[h] = 0.0;
                    last_fire[h] = t32;
                    1.0
                } else {
                    0.0
                };
                if spk > 0.0 {
                    active_events += 1;
                }
                if sfa_b != 0.0 {
                    sfa_a[h] = sfa_d * sfa_a[h] + spk;
                }
                cur_out[h] = spk;
                y_readout[h] = rd_decay * y_readout[h] + spk;
                y_readout[h]
            } else {
                if s_mem[h] < -5.0 {
                    s_mem[h] = -5.0;
                } else if s_mem[h] > 50.0 {
                    s_mem[h] = 50.0;
                }
                let g = (s_mem[h] - cur_th).max(0.0);
                if g > 0.0 {
                    active_events += 1;
                }
                if sfa_b != 0.0 {
                    sfa_a[h] = sfa_d * sfa_a[h] + g;
                }
                cur_out[h] = g;
                g
            };

            out_feat[ph_base + h] += act_val;
        }

        r_ptr = (r_ptr + 1) % r_hist_len;
        r_hist[r_ptr * h_num..(r_ptr + 1) * h_num].copy_from_slice(&cur_out);
    }

    for ph in 0..n_ph {
        let cnt = phase_counts[ph].max(1) as f64;
        let inv_cnt = 1.0 / cnt;
        let ph_base = ph * h_num;
        for h in 0..h_num {
            out_feat[ph_base + h] *= inv_cnt;
        }
    }

    let total_units = (t_len * h_num).max(1) as f64;
    let sparsity = 1.0 - (active_events as f64) / total_units;
    (sparsity, effective_synops as f64)
}

#[no_mangle]
pub unsafe extern "C" fn paula_d_cortex_v2_forward(
    cfg_ptr: *const CortexV2Config,
    x_ptr: *const f64,
    m_samples: usize,
    t_len: usize,
    in_idx_ptr: *const i64,
    in_w_ptr: *const f64,
    in_d_ptr: *const f64,
    rec_idx_ptr: *const i64,
    rec_w_ptr: *const f64,
    rec_d_ptr: *const usize,
    inv_lambda_ptr: *const f64,
    res_omega_ptr: *const f64,
    thresh_ptr: *const f64,
    out_feat_ptr: *mut f64,
    out_sparsity_ptr: *mut f64,
    out_synops_ptr: *mut f64,
) {
    let cfg = &*cfg_ptr;
    let h_num = cfg.h_neurons;
    let n_in = cfg.n_inputs;
    let f_in = cfg.fan_in;
    let f_rec = cfg.fan_rec;
    let feat_dim = cfg.n_phases.max(1) * h_num;
    let max_d = cfg.max_in_delay as isize;
    let max_d_f = cfg.max_in_delay as f64;

    let x_all = std::slice::from_raw_parts(x_ptr, m_samples * t_len * n_in);
    let in_idx = std::slice::from_raw_parts(in_idx_ptr, h_num * f_in);
    let in_w = std::slice::from_raw_parts(in_w_ptr, h_num * f_in);
    let in_d = std::slice::from_raw_parts(in_d_ptr, h_num * f_in);
    let rec_idx = if f_rec > 0 { std::slice::from_raw_parts(rec_idx_ptr, h_num * f_rec) } else { &[] };
    let rec_w = if f_rec > 0 { std::slice::from_raw_parts(rec_w_ptr, h_num * f_rec) } else { &[] };
    let rec_d = if f_rec > 0 { std::slice::from_raw_parts(rec_d_ptr, h_num * f_rec) } else { &[] };
    let inv_lambda = std::slice::from_raw_parts(inv_lambda_ptr, h_num);
    let res_omega = std::slice::from_raw_parts(res_omega_ptr, h_num);
    let thresh = std::slice::from_raw_parts(thresh_ptr, h_num);
    let out_feat = std::slice::from_raw_parts_mut(out_feat_ptr, m_samples * feat_dim);

    let mut c_rot = vec![0.0f64; h_num];
    let mut s_rot = vec![0.0f64; h_num];
    let mut has_res = vec![0u8; h_num];
    for h in 0..h_num {
        let w_res = res_omega[h];
        if w_res.abs() > 1e-12 {
            has_res[h] = 1;
            let dec = (-inv_lambda[h]).exp();
            let ang = w_res * inv_lambda[h];
            c_rot[h] = dec * ang.cos();
            s_rot[h] = dec * ang.sin();
        }
    }

    let hf = h_num * f_in;
    let mut in_d0 = vec![0isize; hf];
    let mut in_d1 = vec![0isize; hf];
    let mut in_fr = vec![0.0f64; hf];
    for idx in 0..hf {
        let dc = in_d[idx].clamp(0.0, max_d_f);
        let d0 = dc.floor() as isize;
        let d1 = (d0 + 1).min(max_d);
        in_d0[idx] = d0;
        in_d1[idx] = d1;
        in_fr[idx] = dc - (d0 as f64);
    }

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(m_samples.max(1));
    let chunk_size = (m_samples + n_threads - 1) / n_threads;
    let mut thread_stats = vec![(0.0f64, 0.0f64); n_threads];

    thread::scope(|s| {
        let mut rem_out = out_feat;
        let mut rem_stats = thread_stats.as_mut_slice();
        for tid in 0..n_threads {
            let start = tid * chunk_size;
            if start >= m_samples {
                break;
            }
            let count = (m_samples - start).min(chunk_size);
            let (out_chunk, rest_out) = rem_out.split_at_mut(count * feat_dim);
            rem_out = rest_out;
            let (st_slot, rest_st) = rem_stats.split_at_mut(1);
            rem_stats = rest_st;

            let in_d0_r = &in_d0;
            let in_d1_r = &in_d1;
            let in_fr_r = &in_fr;
            let c_rot_r = &c_rot;
            let s_rot_r = &s_rot;
            let has_res_r = &has_res;

            s.spawn(move || {
                let mut stored_x = vec![0.0f64; t_len * n_in];
                let mut sp_sum = 0.0f64;
                let mut sy_sum = 0.0f64;
                for local_i in 0..count {
                    let m = start + local_i;
                    let seq = &x_all[m * t_len * n_in..(m + 1) * t_len * n_in];
                    let (sp, sy) = cortex_v2_run_sample(
                        seq,
                        t_len,
                        cfg,
                        in_idx,
                        in_w,
                        in_d0_r,
                        in_d1_r,
                        in_fr_r,
                        rec_idx,
                        rec_w,
                        rec_d,
                        inv_lambda,
                        c_rot_r,
                        s_rot_r,
                        has_res_r,
                        thresh,
                        &mut out_chunk[local_i * feat_dim..(local_i + 1) * feat_dim],
                        &mut stored_x,
                    );
                    sp_sum += sp;
                    sy_sum += sy;
                }
                st_slot[0] = (sp_sum, sy_sum);
            });
        }
    });

    let mut tot_sp = 0.0f64;
    let mut tot_sy = 0.0f64;
    for (sp, sy) in thread_stats {
        tot_sp += sp;
        tot_sy += sy;
    }
    let m_f = (m_samples.max(1)) as f64;
    if !out_sparsity_ptr.is_null() {
        *out_sparsity_ptr = tot_sp / m_f;
    }
    if !out_synops_ptr.is_null() {
        *out_synops_ptr = tot_sy / m_f;
    }
}
