use std::collections::HashMap;

pub const MAX_MEMBRANE_POTENTIAL: f64 = 1000.0;
pub const MIN_MEMBRANE_POTENTIAL: f64 = -1000.0;
pub const MAX_SYNAPTIC_WEIGHT: f64 = 100.0;
pub const MIN_SYNAPTIC_WEIGHT: f64 = -100.0;
pub const RETRO_MOD_MIN: f64 = -2.0;
pub const RETRO_MOD_MAX: f64 = 2.0;

pub const ABLATION_TREF_FROZEN: u8 = 1 << 0;
pub const ABLATION_RETROGRADE_DISABLED: u8 = 1 << 1;
pub const ABLATION_WEIGHT_UPDATE_DISABLED: u8 = 1 << 2;
pub const ABLATION_THRESHOLDS_FROZEN: u8 = 1 << 3;
pub const ABLATION_DIRECTIONAL_ERROR_DISABLED: u8 = 1 << 4;

pub const PLASTICITY_LEGACY_MULTIPLICATIVE: u8 = 0;
pub const PLASTICITY_ERROR_CORRECTING: u8 = 1;
pub const PLASTICITY_REWARD_HEBB: u8 = 2;

pub const HILLOCK_RING_LEN: usize = 64;
pub const DEFAULT_WHEEL_SIZE: usize = 11; // max_delay (10) + 1

#[inline]
pub fn parse_ablation_str(ablation: Option<&str>) -> u8 {
    let mut flags = 0u8;
    if let Some(s) = ablation {
        for part in s.split(',') {
            match part.trim().to_ascii_lowercase().as_str() {
                "" | "none" => {}
                "tref_frozen" => flags |= ABLATION_TREF_FROZEN,
                "retrograde_disabled" => flags |= ABLATION_RETROGRADE_DISABLED,
                "weight_update_disabled" => flags |= ABLATION_WEIGHT_UPDATE_DISABLED,
                "thresholds_frozen" => flags |= ABLATION_THRESHOLDS_FROZEN,
                "directional_error_disabled" => flags |= ABLATION_DIRECTIONAL_ERROR_DISABLED,
                _ => {}
            }
        }
    }
    flags
}

#[inline]
pub fn parse_plasticity_mode(mode: &str) -> u8 {
    match mode {
        "error_correcting" => PLASTICITY_ERROR_CORRECTING,
        "reward_hebb" => PLASTICITY_REWARD_HEBB,
        _ => PLASTICITY_LEGACY_MULTIPLICATIVE,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PreEvent {
    pub src_neuron: u32,
    pub term_flat: u32,
    pub info: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RetroEvent {
    pub tgt_term_flat: u32,
    pub err_info: f64,
    pub err_mod: [f64; 2],
}

#[derive(Clone, Debug)]
pub struct ExtModEntry {
    pub neuron_idx: u32,
    pub syn_local: u32,
    pub mod_vals: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct TickSummary {
    pub tick: i64,
    pub fired_neuron_ids: Vec<i64>,
    pub arrived_signals: usize,
    pub traveling_signals: usize,
    pub new_signals: usize,
    pub total_activity: usize,
    pub total_events: usize,
    pub presynaptic_events: usize,
    pub retrograde_events: usize,
}

#[derive(Clone, Debug)]
pub struct NetworkSnapshot {
    pub ui_info: Vec<f64>,
    pub ui_plast: Vec<f64>,
    pub ui_adapt: Vec<f64>,
    pub uo_info: Vec<f64>,
    pub uo_mod: Vec<f64>,
    pub ui_retro: Vec<f64>,
}

/// Structure-of-Arrays (SoA) implementation of the PAULA Consolidated Formal Neuron Model
/// and multi-neuron network event wheels.
#[derive(Clone)]
pub struct NetworkCore {
    pub n_neurons: usize,
    pub current_tick: i64,
    pub min_delay: i64,
    pub max_delay: i64,
    pub wheel_size: usize,
    rng_state: u64,

    // ID mappings (preserves insertion order)
    pub idx_to_id: Vec<i64>,
    pub id_to_idx: HashMap<i64, usize>,

    // Per-neuron dynamic state
    pub s: Vec<f64>,
    pub o: Vec<f64>,
    pub t_last_fire: Vec<f64>,
    pub f_avg: Vec<f64>,
    pub r: Vec<f64>,
    pub b: Vec<f64>,
    pub t_ref: Vec<f64>,
    pub upper_t_ref_bound: Vec<f64>,
    pub lower_t_ref_bound: Vec<f64>,

    // Neuromodulator vectors (variable length per neuron via mod_offset/mod_len)
    pub mod_offset: Vec<usize>,
    pub mod_len: Vec<usize>,
    pub m_vec: Vec<f64>,
    pub gamma: Vec<f64>,
    pub w_r: Vec<f64>,
    pub w_b: Vec<f64>,
    pub w_tref: Vec<f64>,

    // Per-neuron parameters
    pub delta_decay: Vec<f64>,
    pub beta_avg: Vec<f64>,
    pub eta_post: Vec<f64>,
    pub eta_retro: Vec<f64>,
    pub plasticity_mode: Vec<u8>,
    pub lr_error: Vec<f64>,
    pub rh_decay: Vec<f64>,
    pub nm_plasticity_kappa: Vec<f64>,
    pub nm_reward_idx: Vec<usize>,
    pub nm_stress_idx: Vec<usize>,
    pub weight_decay_tau: Vec<f64>,
    pub weight_baseline: Vec<f64>,
    pub c: Vec<i64>,
    pub lambda_param: Vec<f64>,
    pub p: Vec<f64>,
    pub r_base: Vec<f64>,
    pub b_base: Vec<f64>,
    pub w_min: Vec<f64>,
    pub w_max: Vec<f64>,
    pub nm_internal: Vec<f64>,
    pub ablation_flags: Vec<u8>,

    // Postsynaptic slots: dense 0..num_inputs per neuron
    pub syn_offset: Vec<usize>,
    pub syn_count: Vec<usize>, // num_inputs per neuron
    pub syn_present: Vec<u8>,
    pub ui_info: Vec<f64>,
    pub ui_plast: Vec<f64>,
    pub ui_adapt_offset: Vec<usize>,
    pub ui_adapt: Vec<f64>,
    pub syn_potential: Vec<f64>,
    pub syn_distance: Vec<i32>,
    pub syn_decay_pow: Vec<f64>,
    pub syn_src_term_flat: Vec<i32>, // -1 if none

    // Input buffer (matches Python's np.float32 shape [num_inputs, 4])
    pub buf_info: Vec<f32>,
    pub buf_plast: Vec<f32>,
    pub buf_mod: Vec<f32>, // 2 floats per synapse slot
    pub neuron_buf_dirty: Vec<u8>,
    pub syn_ext_mod_flag: Vec<u8>, // 1 if externally modulated this tick (skip in nm_internal)

    // Presynaptic terminals (CSR per neuron)
    pub term_offset: Vec<usize>,
    pub term_id: Vec<i32>,
    pub term_owner: Vec<u32>,
    pub uo_info: Vec<f64>,
    pub uo_mod_offset: Vec<usize>,
    pub uo_mod: Vec<f64>,
    pub ui_retro: Vec<f64>,
    pub term_distance: Vec<i32>,
    pub term_id_map: Vec<HashMap<i32, usize>>, // per neuron: terminal_id -> term_flat

    // Outgoing connections CSR per terminal
    pub conn_offset: Vec<usize>,
    pub conn_tgt_neuron: Vec<u32>,
    pub conn_tgt_syn_flat: Vec<u32>,

    // Intra-neuron hillock propagation ring buffer (64 ticks per neuron) + overflow
    pub hillock_ring: Vec<f64>,
    pub hillock_overflow: Vec<Vec<(i64, f64)>>,

    // Inter-neuron event wheels
    pub pre_wheel: Vec<Vec<PreEvent>>,
    pub retro_wheel: Vec<Vec<RetroEvent>>,

    // Pending external inputs cleared each tick
    pub pending_ext_syn: Vec<(u32, u32, f32, f32)>, // (neuron_idx, syn_local, info, plast)
    pub pending_ext_mod: Vec<ExtModEntry>,

    // Reusable per-tick scratch buffers
    scratch_pre: Vec<PreEvent>,
    scratch_retro: Vec<RetroEvent>,
    scratch_emitted_pre: Vec<PreEvent>,
    scratch_emitted_retro: Vec<RetroEvent>,
    scratch_ext_mod_by_neuron: Vec<Vec<usize>>, // indices into pending_ext_mod
    scratch_fired_ids: Vec<i64>,
    scratch_total_adapt: Vec<f64>,
}

impl NetworkCore {
    pub fn new_empty() -> Self {
        Self {
            n_neurons: 0,
            current_tick: 0,
            min_delay: 1,
            max_delay: 1,
            wheel_size: DEFAULT_WHEEL_SIZE,
            rng_state: 0x9e3779b97f4a7c15,
            idx_to_id: Vec::new(),
            id_to_idx: HashMap::new(),
            s: Vec::new(),
            o: Vec::new(),
            t_last_fire: Vec::new(),
            f_avg: Vec::new(),
            r: Vec::new(),
            b: Vec::new(),
            t_ref: Vec::new(),
            upper_t_ref_bound: Vec::new(),
            lower_t_ref_bound: Vec::new(),
            mod_offset: Vec::new(),
            mod_len: Vec::new(),
            m_vec: Vec::new(),
            gamma: Vec::new(),
            w_r: Vec::new(),
            w_b: Vec::new(),
            w_tref: Vec::new(),
            delta_decay: Vec::new(),
            beta_avg: Vec::new(),
            eta_post: Vec::new(),
            eta_retro: Vec::new(),
            plasticity_mode: Vec::new(),
            lr_error: Vec::new(),
            rh_decay: Vec::new(),
            nm_plasticity_kappa: Vec::new(),
            nm_reward_idx: Vec::new(),
            nm_stress_idx: Vec::new(),
            weight_decay_tau: Vec::new(),
            weight_baseline: Vec::new(),
            c: Vec::new(),
            lambda_param: Vec::new(),
            p: Vec::new(),
            r_base: Vec::new(),
            b_base: Vec::new(),
            w_min: Vec::new(),
            w_max: Vec::new(),
            nm_internal: Vec::new(),
            ablation_flags: Vec::new(),
            syn_offset: Vec::new(),
            syn_count: Vec::new(),
            syn_present: Vec::new(),
            ui_info: Vec::new(),
            ui_plast: Vec::new(),
            ui_adapt_offset: Vec::new(),
            ui_adapt: Vec::new(),
            syn_potential: Vec::new(),
            syn_distance: Vec::new(),
            syn_decay_pow: Vec::new(),
            syn_src_term_flat: Vec::new(),
            buf_info: Vec::new(),
            buf_plast: Vec::new(),
            buf_mod: Vec::new(),
            neuron_buf_dirty: Vec::new(),
            syn_ext_mod_flag: Vec::new(),
            term_offset: vec![0],
            term_id: Vec::new(),
            term_owner: Vec::new(),
            uo_info: Vec::new(),
            uo_mod_offset: Vec::new(),
            uo_mod: Vec::new(),
            ui_retro: Vec::new(),
            term_distance: Vec::new(),
            term_id_map: Vec::new(),
            conn_offset: vec![0],
            conn_tgt_neuron: Vec::new(),
            conn_tgt_syn_flat: Vec::new(),
            hillock_ring: Vec::new(),
            hillock_overflow: Vec::new(),
            pre_wheel: vec![Vec::new(); DEFAULT_WHEEL_SIZE],
            retro_wheel: vec![Vec::new(); DEFAULT_WHEEL_SIZE],
            pending_ext_syn: Vec::new(),
            pending_ext_mod: Vec::new(),
            scratch_pre: Vec::new(),
            scratch_retro: Vec::new(),
            scratch_emitted_pre: Vec::new(),
            scratch_emitted_retro: Vec::new(),
            scratch_ext_mod_by_neuron: Vec::new(),
            scratch_fired_ids: Vec::new(),
            scratch_total_adapt: Vec::new(),
        }
    }

    pub fn snapshot_weights(&self) -> NetworkSnapshot {
        NetworkSnapshot {
            ui_info: self.ui_info.clone(),
            ui_plast: self.ui_plast.clone(),
            ui_adapt: self.ui_adapt.clone(),
            uo_info: self.uo_info.clone(),
            uo_mod: self.uo_mod.clone(),
            ui_retro: self.ui_retro.clone(),
        }
    }

    pub fn restore_weights(&mut self, snap: &NetworkSnapshot) {
        self.ui_info.copy_from_slice(&snap.ui_info);
        self.ui_plast.copy_from_slice(&snap.ui_plast);
        self.ui_adapt.copy_from_slice(&snap.ui_adapt);
        self.uo_info.copy_from_slice(&snap.uo_info);
        self.uo_mod.copy_from_slice(&snap.uo_mod);
        self.ui_retro.copy_from_slice(&snap.ui_retro);
    }

    pub fn reset_simulation(&mut self) {
        self.current_tick = 0;
        for slot in &mut self.pre_wheel {
            slot.clear();
        }
        for slot in &mut self.retro_wheel {
            slot.clear();
        }
        self.pending_ext_syn.clear();
        self.pending_ext_mod.clear();
        self.s.fill(0.0);
        self.o.fill(0.0);
        self.t_last_fire.fill(f64::NEG_INFINITY);
        self.f_avg.fill(0.0);
        self.m_vec.fill(0.0);
        self.r.copy_from_slice(&self.r_base);
        self.b.copy_from_slice(&self.b_base);
        self.t_ref.copy_from_slice(&self.upper_t_ref_bound);
        self.hillock_ring.fill(0.0);
        for ov in &mut self.hillock_overflow {
            ov.clear();
        }
        self.buf_info.fill(0.0);
        self.buf_plast.fill(0.0);
        self.buf_mod.fill(0.0);
        self.neuron_buf_dirty.fill(0);
        self.syn_ext_mod_flag.fill(0);
    }

    #[inline]
    pub fn set_external_input(&mut self, neuron_id: i64, synapse_id: usize, info: f64, plast: f64, mod_vals: Option<&[f64]>) {
        if let Some(&n_idx) = self.id_to_idx.get(&neuron_id) {
            if synapse_id < self.syn_count[n_idx] {
                let nu = n_idx as u32;
                let su = synapse_id as u32;
                let mut mod_nz = false;
                if let Some(mv) = mod_vals {
                    for &v in mv {
                        if v != 0.0 {
                            mod_nz = true;
                            break;
                        }
                    }
                    if let Some(existing) = self.pending_ext_mod.iter_mut().find(|e| e.neuron_idx == nu && e.syn_local == su) {
                        if mod_nz {
                            existing.mod_vals.clear();
                            existing.mod_vals.extend_from_slice(mv);
                        } else {
                            existing.mod_vals.clear();
                        }
                    } else if mod_nz {
                        self.pending_ext_mod.push(ExtModEntry {
                            neuron_idx: nu,
                            syn_local: su,
                            mod_vals: mv.to_vec(),
                        });
                    }
                }
                if info != 0.0 || plast != 0.0 || mod_nz {
                    self.pending_ext_syn.push((nu, su, info as f32, plast as f32));
                } else if !self.pending_ext_syn.is_empty() {
                    for e in self.pending_ext_syn.iter_mut() {
                        if e.0 == nu && e.1 == su {
                            e.2 = 0.0;
                            e.3 = 0.0;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub fn queue_pre_event(&mut self, src_neuron_id: i64, term_id: i32, info: f64, arrival_tick: i64) {
        if let Some(&src_idx) = self.id_to_idx.get(&src_neuron_id) {
            if let Some(&term_flat) = self.term_id_map[src_idx].get(&term_id) {
                let slot = (arrival_tick.rem_euclid(self.wheel_size as i64)) as usize;
                self.pre_wheel[slot].push(PreEvent {
                    src_neuron: src_idx as u32,
                    term_flat: term_flat as u32,
                    info,
                });
            }
        }
    }

    #[inline]
    pub fn queue_hillock_arrival(&mut self, neuron_idx: usize, arrival_tick: i64, v_local: f64, decay_pow: f64) {
        let v_arr = v_local * decay_pow;
        if arrival_tick >= self.current_tick && (arrival_tick - self.current_tick) < HILLOCK_RING_LEN as i64 {
            let ring_slot = (arrival_tick as usize) & (HILLOCK_RING_LEN - 1);
            self.hillock_ring[neuron_idx * HILLOCK_RING_LEN + ring_slot] += v_arr;
        } else {
            self.hillock_overflow[neuron_idx].push((arrival_tick, v_arr));
        }
    }

    #[inline]
    fn next_delay(&mut self) -> i64 {
        if self.min_delay == self.max_delay {
            self.min_delay
        } else {
            let mut x = self.rng_state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng_state = x;
            let span = (self.max_delay - self.min_delay + 1) as u64;
            self.min_delay + (x % span) as i64
        }
    }

    #[inline]
    pub fn traveling_signals_count(&self) -> usize {
        let p: usize = self.pre_wheel.iter().map(|v| v.len()).sum();
        let r: usize = self.retro_wheel.iter().map(|v| v.len()).sum();
        p + r
    }

    /// Execute one simulation tick (dt = 1.0), returning summary statistics.
    pub fn step_tick(&mut self) -> TickSummary {
        let tick = self.current_tick;
        let slot = (tick.rem_euclid(self.wheel_size as i64)) as usize;

        // 1. Pop events for this tick into reusable scratch buffers
        std::mem::swap(&mut self.scratch_pre, &mut self.pre_wheel[slot]);
        self.pre_wheel[slot].clear();
        std::mem::swap(&mut self.scratch_retro, &mut self.retro_wheel[slot]);
        self.retro_wheel[slot].clear();

        let pre_count = self.scratch_pre.len();
        let retro_count = self.scratch_retro.len();

        // 2. Deliver pending external inputs into input buffers
        for &(n_idx, syn_local, info, plast) in &self.pending_ext_syn {
            let ni = n_idx as usize;
            let sf = self.syn_offset[ni] + syn_local as usize;
            self.buf_info[sf] = info;
            self.buf_plast[sf] = plast;
            self.neuron_buf_dirty[ni] = 1;
        }
        self.pending_ext_syn.clear();

        // Prepare external mod routing per neuron
        if self.scratch_ext_mod_by_neuron.len() != self.n_neurons {
            self.scratch_ext_mod_by_neuron.resize_with(self.n_neurons, Vec::new);
        }
        for (ei, entry) in self.pending_ext_mod.iter().enumerate() {
            if entry.mod_vals.is_empty() {
                continue;
            }
            let ni = entry.neuron_idx as usize;
            let sl = entry.syn_local as usize;
            if sl < self.syn_count[ni] {
                let sf = self.syn_offset[ni] + sl;
                let mlen = entry.mod_vals.len().min(2);
                for k in 0..mlen {
                    self.buf_mod[sf * 2 + k] = entry.mod_vals[k] as f32;
                }
                self.syn_ext_mod_flag[sf] = 1;
                self.neuron_buf_dirty[ni] = 1;
                self.scratch_ext_mod_by_neuron[ni].push(ei);
            }
        }

        // 3. Deliver presynaptic events to target input buffers
        for &ev in &self.scratch_pre {
            let tf = ev.term_flat as usize;
            let c_start = self.conn_offset[tf];
            let c_end = self.conn_offset[tf + 1];
            if c_start == c_end {
                continue;
            }
            let uo_m_off = self.uo_mod_offset[tf];
            let owner = self.term_owner[tf] as usize;
            let mlen = self.mod_len[owner].min(2);
            let sig_info = ev.info as f32;
            let mod0 = if mlen > 0 { self.uo_mod[uo_m_off] as f32 } else { 0.0 };
            let mod1 = if mlen > 1 { self.uo_mod[uo_m_off + 1] as f32 } else { 0.0 };

            for ci in c_start..c_end {
                let tgt_n = self.conn_tgt_neuron[ci] as usize;
                let tgt_sf = self.conn_tgt_syn_flat[ci] as usize;
                self.buf_info[tgt_sf] += sig_info;
                if mlen > 0 {
                    self.buf_mod[tgt_sf * 2] += mod0;
                }
                if mlen > 1 {
                    self.buf_mod[tgt_sf * 2 + 1] += mod1;
                }
                self.neuron_buf_dirty[tgt_n] = 1;
            }
        }

        // 4. Deliver retrograde events to presynaptic terminals
        for &rev in &self.scratch_retro {
            let tf = rev.tgt_term_flat as usize;
            let owner = self.term_owner[tf] as usize;
            let eta_r = self.eta_retro[owner];
            let mlen = self.mod_len[owner];
            let uo_m_off = self.uo_mod_offset[tf];

            let mut info_val = self.uo_info[tf] + eta_r * rev.err_info;
            info_val = info_val.clamp(MIN_SYNAPTIC_WEIGHT, MAX_SYNAPTIC_WEIGHT);
            self.uo_info[tf] = info_val;

            if mlen == 2 {
                let m0 = (self.uo_mod[uo_m_off] + eta_r * rev.err_mod[0]).clamp(RETRO_MOD_MIN, RETRO_MOD_MAX);
                let m1 = (self.uo_mod[uo_m_off + 1] + eta_r * rev.err_mod[1]).clamp(RETRO_MOD_MIN, RETRO_MOD_MAX);
                self.uo_mod[uo_m_off] = m0;
                self.uo_mod[uo_m_off + 1] = m1;
            }
        }

        // 5. Update all neurons
        self.scratch_emitted_pre.clear();
        self.scratch_emitted_retro.clear();
        self.scratch_fired_ids.clear();

        let ring_slot = (tick as usize) & (HILLOCK_RING_LEN - 1);
        let dt = 1.0f64;

        for ni in 0..self.n_neurons {
            let mlen = self.mod_len[ni];
            let m_off = self.mod_offset[ni];
            let s_off = self.syn_offset[ni];
            let s_cnt = self.syn_count[ni];
            let dirty = self.neuron_buf_dirty[ni] != 0;
            let nm_int = self.nm_internal[ni];
            let ablation = self.ablation_flags[ni];

            // 5.A.1 & 5.A.2: Neuromodulatory input aggregation
            if self.scratch_total_adapt.len() < mlen {
                self.scratch_total_adapt.resize(mlen, 0.0);
            }
            for k in 0..mlen {
                self.scratch_total_adapt[k] = 0.0;
            }

            if dirty && nm_int != 0.0 && mlen > 0 {
                let buf_cols = mlen.min(2);
                for sl in 0..s_cnt {
                    let sf = s_off + sl;
                    if self.syn_ext_mod_flag[sf] != 0 || self.syn_present[sf] == 0 {
                        continue;
                    }
                    let m0 = self.buf_mod[sf * 2];
                    let m1 = self.buf_mod[sf * 2 + 1];
                    if (m0.abs() + m1.abs()) > 0.0 {
                        let a_off = self.ui_adapt_offset[sf];
                        if buf_cols >= 1 {
                            self.scratch_total_adapt[0] += nm_int * (m0 as f64) * self.ui_adapt[a_off];
                        }
                        if buf_cols >= 2 {
                            self.scratch_total_adapt[1] += nm_int * (m1 as f64) * self.ui_adapt[a_off + 1];
                        }
                    }
                }
            }

            if !self.scratch_ext_mod_by_neuron[ni].is_empty() {
                for &ei in &self.scratch_ext_mod_by_neuron[ni] {
                    let entry = &self.pending_ext_mod[ei];
                    let sl = entry.syn_local as usize;
                    let sf = s_off + sl;
                    if self.syn_present[sf] != 0 {
                        let a_off = self.ui_adapt_offset[sf];
                        let kmax = mlen.min(entry.mod_vals.len());
                        for k in 0..kmax {
                            self.scratch_total_adapt[k] += entry.mod_vals[k] * self.ui_adapt[a_off + k];
                        }
                    }
                }
                self.scratch_ext_mod_by_neuron[ni].clear();
            }

            // EMA update for M_vector
            for k in 0..mlen {
                let g = self.gamma[m_off + k];
                self.m_vec[m_off + k] = g * self.m_vec[m_off + k] + (1.0 - g) * self.scratch_total_adapt[k];
            }

            // 5.A.3: Average firing rate F_avg
            let beta = self.beta_avg[ni];
            self.f_avg[ni] = beta * self.f_avg[ni] + (1.0 - beta) * self.o[ni];

            // 5.A.4: Dynamic thresholds r, b and learning window t_ref
            if (ablation & ABLATION_THRESHOLDS_FROZEN) == 0 {
                let mut dot_r = 0.0;
                let mut dot_b = 0.0;
                for k in 0..mlen {
                    let mk = self.m_vec[m_off + k];
                    dot_r += self.w_r[m_off + k] * mk;
                    dot_b += self.w_b[m_off + k] * mk;
                }
                self.r[ni] = self.r_base[ni] + dot_r;
                self.b[ni] = self.b_base[ni] + dot_b;
            }

            if (ablation & ABLATION_TREF_FROZEN) == 0 {
                let c_f = self.c[ni] as f64;
                let norm_f = (self.f_avg[ni] * c_f).clamp(0.0, 1.0);
                let u_tr = self.upper_t_ref_bound[ni];
                let l_tr = self.lower_t_ref_bound[ni];
                let t_ref_homeo = u_tr - (u_tr - l_tr) * norm_f;
                let mut dot_t = 0.0;
                for k in 0..mlen {
                    dot_t += self.w_tref[m_off + k] * self.m_vec[m_off + k];
                }
                self.t_ref[ni] = (t_ref_homeo + dot_t).max(l_tr).min(u_tr);
            }

            // 5.B: Input processing & propagation to hillock
            if dirty {
                for sl in 0..s_cnt {
                    let sf = s_off + sl;
                    let info_f32 = self.buf_info[sf];
                    if info_f32 > 0.0 && self.syn_present[sf] != 0 {
                        let v_local = (info_f32 as f64) * (self.ui_info[sf] + self.ui_plast[sf]);
                        self.syn_potential[sf] = v_local;
                        let dist = self.syn_distance[sf];
                        let arr_tick = tick + dist as i64;
                        let v_arr = v_local * self.syn_decay_pow[sf];
                        if dist >= 0 && (dist as usize) < HILLOCK_RING_LEN {
                            let rslot = (arr_tick as usize) & (HILLOCK_RING_LEN - 1);
                            self.hillock_ring[ni * HILLOCK_RING_LEN + rslot] += v_arr;
                        } else {
                            self.hillock_overflow[ni].push((arr_tick, v_arr));
                        }
                    }
                }
            }

            // 5.C: Integrate signals arriving at the axon hillock
            let mut i_t = self.hillock_ring[ni * HILLOCK_RING_LEN + ring_slot];
            self.hillock_ring[ni * HILLOCK_RING_LEN + ring_slot] = 0.0;
            if !self.hillock_overflow[ni].is_empty() {
                let mut idx = 0;
                while idx < self.hillock_overflow[ni].len() {
                    if self.hillock_overflow[ni][idx].0 <= tick {
                        i_t += self.hillock_overflow[ni][idx].1;
                        self.hillock_overflow[ni].swap_remove(idx);
                    } else {
                        idx += 1;
                    }
                }
            }

            // 5.D: Somatic firing (Model H)
            let ds = (dt / self.lambda_param[ni]) * (-self.s[ni] + i_t);
            let mut s_new = self.s[ni] + ds;
            if s_new > MAX_MEMBRANE_POTENTIAL {
                s_new = MAX_MEMBRANE_POTENTIAL;
            } else if s_new < MIN_MEMBRANE_POTENTIAL {
                s_new = MIN_MEMBRANE_POTENTIAL;
            }
            if !s_new.is_finite() {
                s_new = 0.0;
            }
            self.s[ni] = s_new;

            let time_since_last_fire = (tick as f64) - self.t_last_fire[ni];
            let c_f = self.c[ni] as f64;
            let mut active_threshold = if time_since_last_fire <= c_f {
                self.b[ni]
            } else {
                self.r[ni]
            };
            if s_new.abs() < 0.005 {
                active_threshold = self.r[ni];
            }

            let will_fire = s_new >= active_threshold && time_since_last_fire >= c_f;
            if will_fire {
                self.o[ni] = self.p[ni];
                self.s[ni] = 0.0;
                self.t_last_fire[ni] = tick as f64;
                self.scratch_fired_ids.push(self.idx_to_id[ni]);

                let t_start = self.term_offset[ni];
                let t_end = self.term_offset[ni + 1];
                for tf in t_start..t_end {
                    self.scratch_emitted_pre.push(PreEvent {
                        src_neuron: ni as u32,
                        term_flat: tf as u32,
                        info: self.uo_info[tf],
                    });
                }
            } else {
                self.o[ni] = 0.0;
            }

            // Per-tick passive weight decay
            let wd_tau = self.weight_decay_tau[ni];
            if wd_tau > 0.0 {
                let rate = 1.0 / wd_tau;
                let base = self.weight_baseline[ni];
                for sl in 0..s_cnt {
                    let sf = s_off + sl;
                    if self.syn_present[sf] != 0 {
                        self.ui_info[sf] += -rate * (self.ui_info[sf] - base);
                    }
                }
            }

            // 5.E.2: Dendritic computation & plasticity
            if dirty {
                let delta_t = (tick as f64) - self.t_last_fire[ni];
                let direction = if (ablation & ABLATION_DIRECTIONAL_ERROR_DISABLED) != 0 {
                    1.0
                } else if delta_t <= self.t_ref[ni] {
                    1.0
                } else {
                    -1.0
                };
                let weight_update_on = (ablation & ABLATION_WEIGHT_UPDATE_DISABLED) == 0;
                let retro_on = (ablation & ABLATION_RETROGRADE_DISABLED) == 0;
                let pmode = self.plasticity_mode[ni];
                let eta_p = self.eta_post[ni];
                let lr_err = self.lr_error[ni];
                let rh_dec = self.rh_decay[ni];
                let kappa = self.nm_plasticity_kappa[ni];
                let wmin = self.w_min[ni];
                let wmax = self.w_max[ni];

                let nm_factor = if kappa != 0.0 && (pmode == PLASTICITY_ERROR_CORRECTING || pmode == PLASTICITY_REWARD_HEBB) {
                    let r_i = self.nm_reward_idx[ni];
                    let s_i = self.nm_stress_idx[ni];
                    let mr = if r_i < mlen { self.m_vec[m_off + r_i] } else { 0.0 };
                    let ms = if s_i < mlen { self.m_vec[m_off + s_i] } else { 0.0 };
                    (1.0 + kappa * (mr - ms)).max(0.0)
                } else {
                    1.0
                };

                for sl in 0..s_cnt {
                    let sf = s_off + sl;
                    let info_f32 = self.buf_info[sf];
                    if info_f32 > 0.0 && self.syn_present[sf] != 0 {
                        let info_val = info_f32 as f64;
                        let plast_val = self.buf_plast[sf] as f64;
                        let mod0 = self.buf_mod[sf * 2] as f64;
                        let mod1 = self.buf_mod[sf * 2 + 1] as f64;

                        let e_info = info_val - self.ui_info[sf];
                        let e_plast = plast_val - self.ui_plast[sf];

                        if weight_update_on {
                            let mut w = self.ui_info[sf];
                            match pmode {
                                PLASTICITY_ERROR_CORRECTING => {
                                    w += lr_err * nm_factor * direction * e_info;
                                }
                                PLASTICITY_REWARD_HEBB => {
                                    w += eta_p * (nm_factor * direction * info_val - rh_dec * w);
                                }
                                _ => {
                                    let e_mag = (e_info * e_info + e_plast * e_plast + mod0 * mod0 + mod1 * mod1).sqrt();
                                    let mut du = eta_p * direction * e_mag * w;
                                    let homeo = eta_p * 0.02 * w;
                                    if du > 0.0 {
                                        du *= (1.0 - (w / 10.0)).max(0.0);
                                    }
                                    w += du - homeo;
                                }
                            }
                            if w > wmax {
                                w = wmax;
                            } else if w < wmin {
                                w = wmin;
                            }
                            self.ui_info[sf] = w;
                        }

                        if retro_on {
                            let src_tf = self.syn_src_term_flat[sf];
                            if src_tf >= 0 {
                                self.scratch_emitted_retro.push(RetroEvent {
                                    tgt_term_flat: src_tf as u32,
                                    err_info: e_info * direction,
                                    err_mod: [mod0 * direction, mod1 * direction],
                                });
                            }
                        }
                    }

                    // Clear input buffer slot
                    self.buf_info[sf] = 0.0;
                    self.buf_plast[sf] = 0.0;
                    self.buf_mod[sf * 2] = 0.0;
                    self.buf_mod[sf * 2 + 1] = 0.0;
                    self.syn_ext_mod_flag[sf] = 0;
                }
                self.neuron_buf_dirty[ni] = 0;
            }
        }
        self.pending_ext_mod.clear();

        // 6. Schedule new events to appropriate wheels
        let new_signals = self.scratch_emitted_pre.len() + self.scratch_emitted_retro.len();
        let pre_emitted = std::mem::take(&mut self.scratch_emitted_pre);
        for ev in pre_emitted.iter() {
            let delay = self.next_delay();
            let target_slot = ((tick + delay).rem_euclid(self.wheel_size as i64)) as usize;
            self.pre_wheel[target_slot].push(*ev);
        }
        self.scratch_emitted_pre = pre_emitted;

        let retro_emitted = std::mem::take(&mut self.scratch_emitted_retro);
        for rev in retro_emitted.iter() {
            let delay = self.next_delay();
            let target_slot = ((tick + delay).rem_euclid(self.wheel_size as i64)) as usize;
            self.retro_wheel[target_slot].push(*rev);
        }
        self.scratch_emitted_retro = retro_emitted;

        // 7. Increment tick and build summary
        self.current_tick += 1;
        let traveling_signals = self.traveling_signals_count();
        let total_activity = self.scratch_fired_ids.len();

        TickSummary {
            tick,
            fired_neuron_ids: self.scratch_fired_ids.clone(),
            arrived_signals: pre_count + retro_count,
            traveling_signals,
            new_signals,
            total_activity,
            total_events: new_signals,
            presynaptic_events: pre_count,
            retrograde_events: retro_count,
        }
    }

    /// Run `n_ticks` with fixed per-tick external signals and record dense buffers:
    /// returns `(u_buf, t_ref_buf, fr_buf, spikes_flat)` where buffers are `[n_ticks * n_neurons]`.
    pub fn simulate_ticks_record(
        &mut self,
        n_ticks: usize,
        ext_nids: &[i64],
        ext_sids: &[usize],
        ext_infos: &[f64],
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>) {
        let nn = self.n_neurons;
        let mut u_buf = vec![0.0f32; n_ticks * nn];
        let mut t_ref_buf = vec![0.0f32; n_ticks * nn];
        let mut fr_buf = vec![0.0f32; n_ticks * nn];
        let mut spikes_flat: Vec<i32> = Vec::new();

        // Pre-resolve (neuron_idx, syn_local, info_f32) once for the entire image presentation
        let mut resolved_ext: Vec<(u32, u32, f32)> = Vec::with_capacity(ext_nids.len());
        for ((&nid, &sid), &info) in ext_nids.iter().zip(ext_sids.iter()).zip(ext_infos.iter()) {
            if info != 0.0 {
                if let Some(&n_idx) = self.id_to_idx.get(&nid) {
                    if sid < self.syn_count[n_idx] {
                        resolved_ext.push((n_idx as u32, sid as u32, info as f32));
                    }
                }
            }
        }

        for t in 0..n_ticks {
            for &(n_idx, sid, info) in &resolved_ext {
                self.pending_ext_syn.push((n_idx, sid, info, 0.0));
            }
            let _ = self.step_tick();

            let row_off = t * nn;
            for ni in 0..nn {
                u_buf[row_off + ni] = self.s[ni] as f32;
                t_ref_buf[row_off + ni] = self.t_ref[ni] as f32;
                fr_buf[row_off + ni] = self.f_avg[ni] as f32;
                if self.o[ni] > 0.0 {
                    spikes_flat.push(t as i32);
                    spikes_flat.push(ni as i32);
                }
            }
        }

        (u_buf, t_ref_buf, fr_buf, spikes_flat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_two_neuron_core() -> NetworkCore {
        let mut core = NetworkCore::new_empty();
        core.n_neurons = 2;
        core.idx_to_id = vec![10, 20];
        core.id_to_idx.insert(10, 0);
        core.id_to_idx.insert(20, 1);

        core.s = vec![0.0, 0.0];
        core.o = vec![0.0, 0.0];
        core.t_last_fire = vec![f64::NEG_INFINITY, f64::NEG_INFINITY];
        core.f_avg = vec![0.0, 0.0];
        core.r = vec![1.0, 1.0];
        core.b = vec![1.2, 1.2];
        core.upper_t_ref_bound = vec![20.0, 20.0];
        core.lower_t_ref_bound = vec![20.0, 20.0];
        core.t_ref = vec![20.0, 20.0];

        core.mod_offset = vec![0, 2];
        core.mod_len = vec![2, 2];
        core.m_vec = vec![0.0; 4];
        core.gamma = vec![0.99, 0.995, 0.99, 0.995];
        core.w_r = vec![-0.2, 0.05, -0.2, 0.05];
        core.w_b = vec![-0.2, 0.05, -0.2, 0.05];
        core.w_tref = vec![-20.0, 10.0, -20.0, 10.0];

        core.delta_decay = vec![0.95, 0.95];
        core.beta_avg = vec![0.999, 0.999];
        core.eta_post = vec![0.01, 0.01];
        core.eta_retro = vec![0.01, 0.01];
        core.plasticity_mode = vec![0, 0];
        core.lr_error = vec![0.05, 0.05];
        core.rh_decay = vec![0.1, 0.1];
        core.nm_plasticity_kappa = vec![0.0, 0.0];
        core.nm_reward_idx = vec![1, 1];
        core.nm_stress_idx = vec![0, 0];
        core.weight_decay_tau = vec![0.0, 0.0];
        core.weight_baseline = vec![1.0, 1.0];
        core.c = vec![10, 10];
        core.lambda_param = vec![5.0, 5.0];
        core.p = vec![1.0, 1.0];
        core.r_base = vec![1.0, 1.0];
        core.b_base = vec![1.2, 1.2];
        core.w_min = vec![MIN_SYNAPTIC_WEIGHT; 2];
        core.w_max = vec![MAX_SYNAPTIC_WEIGHT; 2];
        core.nm_internal = vec![1.0, 1.0];
        core.ablation_flags = vec![0, 0];

        core.syn_offset = vec![0, 2];
        core.syn_count = vec![2, 2];
        core.syn_present = vec![1, 1, 1, 1];
        core.ui_info = vec![1.5, 1.0, 2.0, 1.0];
        core.ui_plast = vec![1.0, 1.0, 1.0, 1.0];
        core.ui_adapt_offset = vec![0, 2, 4, 6];
        core.ui_adapt = vec![0.2; 8];
        core.syn_potential = vec![0.0; 4];
        core.syn_distance = vec![1, 1, 1, 1];
        core.syn_decay_pow = vec![0.95; 4];
        core.syn_src_term_flat = vec![-1, -1, 0, -1];

        core.buf_info = vec![0.0; 4];
        core.buf_plast = vec![0.0; 4];
        core.buf_mod = vec![0.0; 8];
        core.neuron_buf_dirty = vec![0, 0];
        core.syn_ext_mod_flag = vec![0; 4];

        core.term_offset = vec![0, 1, 1];
        core.term_id = vec![0];
        core.term_owner = vec![0];
        core.uo_info = vec![2.5];
        core.uo_mod_offset = vec![0];
        core.uo_mod = vec![0.0, 0.0];
        core.ui_retro = vec![1.0];
        core.term_distance = vec![1];
        let mut m0 = HashMap::new();
        m0.insert(0, 0);
        core.term_id_map = vec![m0, HashMap::new()];

        core.conn_offset = vec![0, 1];
        core.conn_tgt_neuron = vec![1];
        core.conn_tgt_syn_flat = vec![2];

        core.hillock_ring = vec![0.0; 2 * HILLOCK_RING_LEN];
        core.hillock_overflow = vec![Vec::new(), Vec::new()];
        core
    }

    #[test]
    fn test_spike_and_propagation() {
        let mut core = make_two_neuron_core();
        let mut fired_n0 = 0;
        let mut fired_n1 = 0;
        for _ in 0..30 {
            core.set_external_input(10, 0, 2.5, 0.0, None);
            let sum = core.step_tick();
            for &id in &sum.fired_neuron_ids {
                if id == 10 {
                    fired_n0 += 1;
                } else if id == 20 {
                    fired_n1 += 1;
                }
            }
        }
        assert!(fired_n0 >= 2);
        assert!(fired_n1 >= 1);
    }
}
