pub mod activity_io;
pub mod json_loader;
pub mod processing;
pub mod sim;
mod stream;

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::activity_io::{
    compress_sample_frame, CompressedSampleFrame, PactFileReader, PactFileWriter, PactMetadata,
};
use crate::json_loader::load_network_core_from_json;
use crate::processing::{
    extract_features_pact as rs_extract_features_pact,
    fit_transform_scaler_flat, load_pdat as rs_load_pdat, save_pdat_f32_list as rs_save_pdat_f32_list,
    save_pdat_i64 as rs_save_pdat_i64, PdatContents,
};
use crate::sim::{
    parse_ablation_str, parse_plasticity_mode, NetworkCore, NetworkSnapshot, HILLOCK_RING_LEN,
};

#[inline]
fn bytes_as_f32_slice(b: &[u8]) -> PyResult<&[f32]> {
    if b.len() % 4 != 0 {
        return Err(PyValueError::new_err("Byte buffer length must be a multiple of 4 for f32"));
    }
    let ptr = b.as_ptr();
    if (ptr as usize) % std::mem::align_of::<f32>() == 0 {
        Ok(unsafe { std::slice::from_raw_parts(ptr as *const f32, b.len() / 4) })
    } else {
        Err(PyValueError::new_err("Unaligned f32 buffer"))
    }
}

#[inline]
fn copy_bytes_to_f32_vec(b: &[u8]) -> PyResult<Vec<f32>> {
    if b.len() % 4 != 0 {
        return Err(PyValueError::new_err("Byte buffer length must be a multiple of 4 for f32"));
    }
    let n = b.len() / 4;
    let mut out = Vec::with_capacity(n);
    for chunk in b.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[inline]
fn copy_bytes_to_i32_vec(b: &[u8]) -> PyResult<Vec<i32>> {
    if b.len() % 4 != 0 {
        return Err(PyValueError::new_err("Byte buffer length must be a multiple of 4 for i32"));
    }
    let n = b.len() / 4;
    let mut out = Vec::with_capacity(n);
    for chunk in b.chunks_exact(4) {
        out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[inline]
fn copy_bytes_to_i64_vec(b: &[u8]) -> PyResult<Vec<i64>> {
    if b.len() % 8 != 0 {
        return Err(PyValueError::new_err("Byte buffer length must be a multiple of 8 for i64"));
    }
    let n = b.len() / 8;
    let mut out = Vec::with_capacity(n);
    for chunk in b.chunks_exact(8) {
        out.push(i64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

#[inline]
fn copy_bytes_to_f64_vec(b: &[u8]) -> PyResult<Vec<f64>> {
    if b.len() % 8 != 0 {
        return Err(PyValueError::new_err("Byte buffer length must be a multiple of 8 for f64"));
    }
    let n = b.len() / 8;
    let mut out = Vec::with_capacity(n);
    for chunk in b.chunks_exact(8) {
        out.push(f64::from_le_bytes(chunk.try_into().unwrap()));
    }
    Ok(out)
}

#[inline]
fn f32_slice_as_pybytes<'py>(py: Python<'py>, data: &[f32]) -> Bound<'py, PyBytes> {
    let byte_slice = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
    };
    PyBytes::new(py, byte_slice)
}

#[inline]
fn i32_slice_as_pybytes<'py>(py: Python<'py>, data: &[i32]) -> Bound<'py, PyBytes> {
    let byte_slice = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
    };
    PyBytes::new(py, byte_slice)
}

#[inline]
fn i64_slice_as_pybytes<'py>(py: Python<'py>, data: &[i64]) -> Bound<'py, PyBytes> {
    let byte_slice = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8)
    };
    PyBytes::new(py, byte_slice)
}

#[pyclass]
pub struct RustNetworkEngine {
    core: NetworkCore,
    initial_snapshot: NetworkSnapshot,
    registered_ext_keys: Vec<(i64, usize)>,
}

#[pymethods]
impl RustNetworkEngine {
    #[staticmethod]
    #[pyo3(signature = (path, ablation = None))]
    pub fn from_json(path: &str, ablation: Option<&str>) -> PyResult<Self> {
        let core = load_network_core_from_json(path, ablation)
            .map_err(PyRuntimeError::new_err)?;
        let initial_snapshot = core.snapshot_weights();
        Ok(Self {
            core,
            initial_snapshot,
            registered_ext_keys: Vec::new(),
        })
    }

    /// Build a RustNetworkEngine directly from Python NeuronNetwork state.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    pub fn build_from_python(
        neuron_ids: Vec<i64>,
        // Per neuron f64 params (length 16 each):
        // [delta_decay, beta_avg, eta_post, eta_retro, lr_error, rh_decay,
        //  nm_plasticity_kappa, weight_decay_tau, weight_baseline, lambda_param, p,
        //  r_base, b_base, w_min, w_max, nm_internal]
        neuron_f64_params: Vec<[f64; 16]>,
        // Per neuron int params:
        // (c, nm_reward_idx, nm_stress_idx, num_inputs, num_neuromodulators, plasticity_mode_str, ablation_str)
        neuron_meta_params: Vec<(i64, usize, usize, usize, usize, String, String)>,
        // Per neuron vector params: (gamma, w_r, w_b, w_tref)
        neuron_vec_params: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)>,
        // Per neuron dynamic state: (s, o, t_last_fire, f_avg, r, b, t_ref, upper_tr, lower_tr, m_vec)
        neuron_states: Vec<(f64, f64, f64, f64, f64, f64, f64, f64, f64, Vec<f64>)>,
        // Per neuron synapses: list of (syn_id, distance, potential, ui_info, ui_plast, ui_adapt)
        neuron_synapses: Vec<Vec<(usize, f64, f64, f64, f64, Vec<f64>)>>,
        // Per neuron terminals: list of (term_id, distance, uo_info, uo_mod, ui_retro)
        neuron_terminals: Vec<Vec<(i32, f64, f64, Vec<f64>, f64)>>,
        // Connections: (src_nid, src_term_id, tgt_nid, tgt_syn_id)
        connections: Vec<(i64, i32, i64, usize)>,
        // Registered retrograde sources: (tgt_nid, tgt_syn_id, src_nid, src_term_id)
        synapse_sources: Vec<(i64, usize, i64, i32)>,
        // Initial input buffers per neuron (flat row-major [num_inputs * 4] f32)
        neuron_input_buffers: Vec<Vec<f32>>,
        // Queued hillock arrivals per neuron: (arrival_tick, v_local, syn_id)
        neuron_prop_queues: Vec<Vec<(f64, f64, usize)>>,
        // Initial traveling pre events: (src_nid, term_id, info, arrival_tick)
        pre_events: Vec<(i64, i32, f64, i64)>,
        current_tick: i64,
        min_delay: i64,
        max_delay: i64,
        wheel_size: usize,
    ) -> PyResult<Self> {
        let n_neurons = neuron_ids.len();
        if neuron_f64_params.len() != n_neurons
            || neuron_meta_params.len() != n_neurons
            || neuron_vec_params.len() != n_neurons
            || neuron_states.len() != n_neurons
            || neuron_synapses.len() != n_neurons
            || neuron_terminals.len() != n_neurons
            || neuron_input_buffers.len() != n_neurons
            || neuron_prop_queues.len() != n_neurons
        {
            return Err(PyValueError::new_err("Mismatched per-neuron list lengths"));
        }

        let mut core = NetworkCore::new_empty();
        core.n_neurons = n_neurons;
        core.current_tick = current_tick;
        core.min_delay = min_delay;
        core.max_delay = max_delay;
        core.wheel_size = wheel_size.max(1);
        core.pre_wheel = vec![Vec::new(); core.wheel_size];
        core.retro_wheel = vec![Vec::new(); core.wheel_size];

        core.idx_to_id = neuron_ids.clone();
        for (i, &nid) in neuron_ids.iter().enumerate() {
            core.id_to_idx.insert(nid, i);
        }

        let mut total_syns = 0usize;
        let mut total_adapt = 0usize;

        for i in 0..n_neurons {
            let fp = &neuron_f64_params[i];
            let mp = &neuron_meta_params[i];
            let vp = &neuron_vec_params[i];
            let st = &neuron_states[i];

            core.delta_decay.push(fp[0]);
            core.beta_avg.push(fp[1]);
            core.eta_post.push(fp[2]);
            core.eta_retro.push(fp[3]);
            core.lr_error.push(fp[4]);
            core.rh_decay.push(fp[5]);
            core.nm_plasticity_kappa.push(fp[6]);
            core.weight_decay_tau.push(fp[7]);
            core.weight_baseline.push(fp[8]);
            core.lambda_param.push(fp[9]);
            core.p.push(fp[10]);
            core.r_base.push(fp[11]);
            core.b_base.push(fp[12]);
            core.w_min.push(fp[13]);
            core.w_max.push(fp[14]);
            core.nm_internal.push(fp[15]);

            core.c.push(mp.0);
            core.nm_reward_idx.push(mp.1);
            core.nm_stress_idx.push(mp.2);
            let num_inputs = mp.3;
            let num_mod = mp.4;
            core.plasticity_mode.push(parse_plasticity_mode(&mp.5));
            core.ablation_flags.push(parse_ablation_str(Some(&mp.6)));

            core.syn_offset.push(total_syns);
            core.syn_count.push(num_inputs);
            total_syns += num_inputs;
            total_adapt += num_inputs * num_mod;

            let m_off = core.m_vec.len();
            core.mod_offset.push(m_off);
            core.mod_len.push(num_mod);
            let mut mvec = st.9.clone();
            mvec.resize(num_mod, 0.0);
            core.m_vec.extend_from_slice(&mvec);

            let mut g = vp.0.clone(); g.resize(num_mod, 0.99);
            let mut wr = vp.1.clone(); wr.resize(num_mod, 0.0);
            let mut wb = vp.2.clone(); wb.resize(num_mod, 0.0);
            let mut wt = vp.3.clone(); wt.resize(num_mod, 0.0);
            core.gamma.extend_from_slice(&g);
            core.w_r.extend_from_slice(&wr);
            core.w_b.extend_from_slice(&wb);
            core.w_tref.extend_from_slice(&wt);

            core.s.push(st.0);
            core.o.push(st.1);
            core.t_last_fire.push(st.2);
            core.f_avg.push(st.3);
            core.r.push(st.4);
            core.b.push(st.5);
            core.t_ref.push(st.6);
            core.upper_t_ref_bound.push(st.7);
            core.lower_t_ref_bound.push(st.8);
        }

        core.syn_present.resize(total_syns, 0);
        core.ui_info.resize(total_syns, 1.0);
        core.ui_plast.resize(total_syns, 1.0);
        core.ui_adapt_offset.resize(total_syns, 0);
        core.ui_adapt.resize(total_adapt, 0.0);
        core.syn_potential.resize(total_syns, 0.0);
        core.syn_distance.resize(total_syns, 0);
        core.syn_decay_pow.resize(total_syns, 1.0);
        core.syn_src_term_flat.resize(total_syns, -1);

        core.buf_info.resize(total_syns, 0.0);
        core.buf_plast.resize(total_syns, 0.0);
        core.buf_mod.resize(total_syns * 2, 0.0);
        core.neuron_buf_dirty.resize(n_neurons, 0);
        core.syn_ext_mod_flag.resize(total_syns, 0);

        let mut a_cursor = 0usize;
        for ni in 0..n_neurons {
            let s_off = core.syn_offset[ni];
            let mlen = core.mod_len[ni];
            for sl in 0..core.syn_count[ni] {
                core.ui_adapt_offset[s_off + sl] = a_cursor;
                a_cursor += mlen;
            }
            for &(sid, dist, pot, ui_i, ui_p, ref ui_a) in &neuron_synapses[ni] {
                if sid < core.syn_count[ni] {
                    let sf = s_off + sid;
                    core.syn_present[sf] = 1;
                    core.syn_distance[sf] = dist.ceil() as i32;
                    core.syn_decay_pow[sf] = core.delta_decay[ni].powf(dist);
                    core.syn_potential[sf] = pot;
                    core.ui_info[sf] = ui_i;
                    core.ui_plast[sf] = ui_p;
                    let a_off = core.ui_adapt_offset[sf];
                    for k in 0..mlen.min(ui_a.len()) {
                        core.ui_adapt[a_off + k] = ui_a[k];
                    }
                }
            }
            // Copy initial input buffer if non-zero
            let buf = &neuron_input_buffers[ni];
            let s_cnt = core.syn_count[ni];
            if buf.len() >= s_cnt * 4 {
                for sl in 0..s_cnt {
                    let sf = s_off + sl;
                    let i0 = buf[sl * 4];
                    let p0 = buf[sl * 4 + 1];
                    let m0 = buf[sl * 4 + 2];
                    let m1 = buf[sl * 4 + 3];
                    if i0 != 0.0 || p0 != 0.0 || m0 != 0.0 || m1 != 0.0 {
                        core.buf_info[sf] = i0;
                        core.buf_plast[sf] = p0;
                        core.buf_mod[sf * 2] = m0;
                        core.buf_mod[sf * 2 + 1] = m1;
                        core.neuron_buf_dirty[ni] = 1;
                    }
                }
            }
        }

        // Terminals
        core.term_offset = Vec::with_capacity(n_neurons + 1);
        core.term_offset.push(0);
        core.term_id_map = vec![HashMap::new(); n_neurons];
        for (ni, terms) in neuron_terminals.iter().enumerate() {
            let mlen = core.mod_len[ni];
            for &(tid, dist, uo_i, ref uo_m, ui_r) in terms {
                let flat = core.term_id.len();
                core.term_id.push(tid);
                core.term_owner.push(ni as u32);
                core.uo_info.push(uo_i);
                let moff = core.uo_mod.len();
                core.uo_mod_offset.push(moff);
                let mut m = uo_m.clone();
                m.resize(mlen, 0.0);
                core.uo_mod.extend_from_slice(&m);
                core.ui_retro.push(ui_r);
                core.term_distance.push(dist.round() as i32);
                core.term_id_map[ni].insert(tid, flat);
            }
            core.term_offset.push(core.term_id.len());
        }

        // Connections
        let n_terms = core.term_id.len();
        let mut per_term_conns: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_terms];
        for &(src_nid, src_tid, tgt_nid, tgt_sid) in &connections {
            let (Some(&src_ni), Some(&tgt_ni)) = (core.id_to_idx.get(&src_nid), core.id_to_idx.get(&tgt_nid)) else {
                continue;
            };
            if tgt_sid >= core.syn_count[tgt_ni] {
                continue;
            }
            if let Some(&src_tf) = core.term_id_map[src_ni].get(&src_tid) {
                let tgt_sf = core.syn_offset[tgt_ni] + tgt_sid;
                per_term_conns[src_tf].push((tgt_ni as u32, tgt_sf as u32));
            }
        }
        core.conn_offset = Vec::with_capacity(n_terms + 1);
        core.conn_offset.push(0);
        for conns in per_term_conns {
            for (tn, tsf) in conns {
                core.conn_tgt_neuron.push(tn);
                core.conn_tgt_syn_flat.push(tsf);
            }
            core.conn_offset.push(core.conn_tgt_neuron.len());
        }

        // Retrograde sources
        for &(tgt_nid, tgt_sid, src_nid, src_tid) in &synapse_sources {
            if let (Some(&tgt_ni), Some(&src_ni)) = (core.id_to_idx.get(&tgt_nid), core.id_to_idx.get(&src_nid)) {
                if tgt_sid < core.syn_count[tgt_ni] {
                    if let Some(&src_tf) = core.term_id_map[src_ni].get(&src_tid) {
                        core.syn_src_term_flat[core.syn_offset[tgt_ni] + tgt_sid] = src_tf as i32;
                    }
                }
            }
        }

        core.hillock_ring = vec![0.0; n_neurons * HILLOCK_RING_LEN];
        core.hillock_overflow = vec![Vec::new(); n_neurons];
        for (ni, pq) in neuron_prop_queues.iter().enumerate() {
            for &(arr_tick, v_local, sid) in pq {
                if sid < core.syn_count[ni] {
                    let decay_pow = core.syn_decay_pow[core.syn_offset[ni] + sid];
                    core.queue_hillock_arrival(ni, arr_tick.ceil() as i64, v_local, decay_pow);
                }
            }
        }

        for &(src_nid, term_id, info, arr_tick) in &pre_events {
            core.queue_pre_event(src_nid, term_id, info, arr_tick);
        }

        let initial_snapshot = core.snapshot_weights();
        Ok(Self {
            core,
            initial_snapshot,
            registered_ext_keys: Vec::new(),
        })
    }

    pub fn step_tick(&mut self, py: Python<'_>) -> (i64, Vec<i64>, usize, usize, usize, usize, usize, usize, usize) {
        let sum = py.allow_threads(|| self.core.step_tick());
        (
            sum.tick,
            sum.fired_neuron_ids,
            sum.arrived_signals,
            sum.traveling_signals,
            sum.new_signals,
            sum.total_activity,
            sum.total_events,
            sum.presynaptic_events,
            sum.retrograde_events,
        )
    }

    #[pyo3(signature = (neuron_id, synapse_id, info, plast = 0.0, mod_vals = None))]
    pub fn set_external_input(
        &mut self,
        neuron_id: i64,
        synapse_id: usize,
        info: f64,
        plast: f64,
        mod_vals: Option<Vec<f64>>,
    ) {
        self.core.set_external_input(
            neuron_id,
            synapse_id,
            info,
            plast,
            mod_vals.as_deref(),
        );
    }

    pub fn register_external_keys(&mut self, neuron_ids: Vec<i64>, synapse_ids: Vec<usize>) -> PyResult<()> {
        if neuron_ids.len() != synapse_ids.len() {
            return Err(PyValueError::new_err("neuron_ids and synapse_ids length mismatch"));
        }
        self.registered_ext_keys = neuron_ids.into_iter().zip(synapse_ids).collect();
        Ok(())
    }

    pub fn set_registered_external_inputs(
        &mut self,
        info_bytes: &[u8],
        plast_bytes: &[u8],
        mod_bytes: &[u8],
        mod_cols: usize,
    ) -> PyResult<()> {
        let info = copy_bytes_to_f64_vec(info_bytes)?;
        let plast = copy_bytes_to_f64_vec(plast_bytes)?;
        let mod_v = copy_bytes_to_f64_vec(mod_bytes)?;
        let n = self.registered_ext_keys.len();
        if info.len() != n || plast.len() != n || mod_v.len() != n * mod_cols {
            return Err(PyValueError::new_err("Array length mismatch in set_registered_external_inputs"));
        }
        for i in 0..n {
            let inf = info[i];
            let pl = plast[i];
            let m_slice = &mod_v[i * mod_cols..(i + 1) * mod_cols];
            let mod_nz = m_slice.iter().any(|&v| v != 0.0);
            if inf != 0.0 || pl != 0.0 || mod_nz {
                let (nid, sid) = self.registered_ext_keys[i];
                self.core.set_external_input(
                    nid,
                    sid,
                    inf,
                    pl,
                    if mod_nz { Some(m_slice) } else { None },
                );
            }
        }
        Ok(())
    }

    /// Bulk-inject external inputs from contiguous numpy buffer bytes without Python loops.
    pub fn set_external_inputs_arrays(
        &mut self,
        neuron_ids: Vec<i64>,
        synapse_ids: Vec<usize>,
        info_bytes: &[u8],
        plast_bytes: &[u8],
        mod_bytes: &[u8],
        mod_cols: usize,
    ) -> PyResult<()> {
        let info = copy_bytes_to_f64_vec(info_bytes)?;
        let plast = copy_bytes_to_f64_vec(plast_bytes)?;
        let mod_v = copy_bytes_to_f64_vec(mod_bytes)?;
        let n = neuron_ids.len();
        if synapse_ids.len() != n || info.len() != n || plast.len() != n || mod_v.len() != n * mod_cols {
            return Err(PyValueError::new_err("Array length mismatch in set_external_inputs_arrays"));
        }
        for i in 0..n {
            let inf = info[i];
            let pl = plast[i];
            let m_slice = &mod_v[i * mod_cols..(i + 1) * mod_cols];
            let mod_nz = m_slice.iter().any(|&v| v != 0.0);
            if inf != 0.0 || pl != 0.0 || mod_nz {
                self.core.set_external_input(
                    neuron_ids[i],
                    synapse_ids[i],
                    inf,
                    pl,
                    if mod_nz { Some(m_slice) } else { None },
                );
            }
        }
        Ok(())
    }

    pub fn set_external_inputs_batch(
        &mut self,
        neuron_ids: Vec<i64>,
        synapse_ids: Vec<usize>,
        infos: Vec<f64>,
    ) {
        for ((&nid, &sid), &info) in neuron_ids.iter().zip(synapse_ids.iter()).zip(infos.iter()) {
            self.core.set_external_input(nid, sid, info, 0.0, None);
        }
    }

    pub fn queue_pre_event(&mut self, src_neuron_id: i64, term_id: i32, info: f64, arrival_tick: i64) {
        self.core.queue_pre_event(src_neuron_id, term_id, info, arrival_tick);
    }

    pub fn reset_simulation(&mut self) {
        self.core.reset_simulation();
    }

    pub fn snapshot_initial_weights(&mut self) {
        self.initial_snapshot = self.core.snapshot_weights();
    }

    pub fn restore_initial_weights(&mut self) {
        self.core.restore_weights(&self.initial_snapshot);
        self.core.reset_simulation();
    }

    pub fn simulate_ticks_record<'py>(
        &mut self,
        py: Python<'py>,
        n_ticks: usize,
        ext_nids: Vec<i64>,
        ext_sids: Vec<usize>,
        ext_infos: Vec<f64>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let (u, t_ref, fr, spikes) = py.allow_threads(|| {
            self.core.simulate_ticks_record(n_ticks, &ext_nids, &ext_sids, &ext_infos)
        });
        (
            f32_slice_as_pybytes(py, &u),
            f32_slice_as_pybytes(py, &t_ref),
            f32_slice_as_pybytes(py, &fr),
            i32_slice_as_pybytes(py, &spikes),
        )
    }

    /// Simulate a batch of samples in parallel with Rayon (fresh weight snapshot per sample)
    /// and append the compressed frames directly into `PactWriter` in deterministic sample order.
    #[allow(clippy::too_many_arguments)]
    pub fn simulate_batch_to_pact(
        &self,
        py: Python<'_>,
        sample_indices: Vec<u32>,
        labels: Vec<i32>,
        samples_nids: Vec<Vec<i64>>,
        samples_sids: Vec<Vec<usize>>,
        samples_infos: Vec<Vec<f64>>,
        ticks_per_image: usize,
        writer: &mut PactWriter,
    ) -> PyResult<()> {
        let n_samples = sample_indices.len();
        if labels.len() != n_samples
            || samples_nids.len() != n_samples
            || samples_sids.len() != n_samples
            || samples_infos.len() != n_samples
        {
            return Err(PyValueError::new_err("Batch input length mismatch"));
        }

        let inner_writer = writer
            .inner
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("PactWriter is closed"))?;

        let use_f16 = (inner_writer.flags & crate::activity_io::FLAG_DTYPE_F16) != 0;
        let zstd_level = inner_writer.zstd_level;
        let n_neurons = self.core.n_neurons;

        let mut base_core = self.core.clone();
        base_core.restore_weights(&self.initial_snapshot);
        base_core.reset_simulation();
        let base_arc = Arc::new(base_core);

        let frames: Vec<CompressedSampleFrame> = py
            .allow_threads(|| -> Result<Vec<CompressedSampleFrame>, String> {
                (0..n_samples)
                    .into_par_iter()
                    .map_init(
                        || (*base_arc).clone(),
                        |local_core, i| {
                            local_core.restore_weights(&self.initial_snapshot);
                            local_core.reset_simulation();
                            let (u, t_ref, fr, spikes) = local_core.simulate_ticks_record(
                                ticks_per_image,
                                &samples_nids[i],
                                &samples_sids[i],
                                &samples_infos[i],
                            );
                            compress_sample_frame(
                                sample_indices[i],
                                labels[i],
                                &u,
                                &t_ref,
                                &fr,
                                &spikes,
                                ticks_per_image,
                                n_neurons,
                                use_f16,
                                zstd_level,
                            )
                        },
                    )
                    .collect()
            })
            .map_err(PyRuntimeError::new_err)?;

        for frame in &frames {
            inner_writer
                .append_compressed_frame(frame)
                .map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    // --- State inspection & mutation accessors ---
    #[getter]
    pub fn n_neurons(&self) -> usize { self.core.n_neurons }
    #[getter]
    pub fn current_tick(&self) -> i64 { self.core.current_tick }
    #[getter]
    pub fn idx_to_id(&self) -> Vec<i64> { self.core.idx_to_id.clone() }
    #[getter]
    pub fn traveling_signals_count(&self) -> usize { self.core.traveling_signals_count() }

    pub fn get_s(&self, idx: usize) -> f64 { self.core.s[idx] }
    pub fn set_s(&mut self, idx: usize, v: f64) { self.core.s[idx] = v; }
    pub fn get_o(&self, idx: usize) -> f64 { self.core.o[idx] }
    pub fn set_o(&mut self, idx: usize, v: f64) { self.core.o[idx] = v; }
    pub fn get_f_avg(&self, idx: usize) -> f64 { self.core.f_avg[idx] }
    pub fn set_f_avg(&mut self, idx: usize, v: f64) { self.core.f_avg[idx] = v; }
    pub fn get_r(&self, idx: usize) -> f64 { self.core.r[idx] }
    pub fn set_r(&mut self, idx: usize, v: f64) { self.core.r[idx] = v; }
    pub fn get_b(&self, idx: usize) -> f64 { self.core.b[idx] }
    pub fn set_b(&mut self, idx: usize, v: f64) { self.core.b[idx] = v; }
    pub fn get_t_ref(&self, idx: usize) -> f64 { self.core.t_ref[idx] }
    pub fn set_t_ref(&mut self, idx: usize, v: f64) { self.core.t_ref[idx] = v; }
    pub fn get_t_last_fire(&self, idx: usize) -> f64 { self.core.t_last_fire[idx] }
    pub fn set_t_last_fire(&mut self, idx: usize, v: f64) { self.core.t_last_fire[idx] = v; }

    pub fn get_m_vec(&self, idx: usize) -> Vec<f64> {
        let off = self.core.mod_offset[idx];
        let len = self.core.mod_len[idx];
        self.core.m_vec[off..off + len].to_vec()
    }
    pub fn set_m_vec(&mut self, idx: usize, vals: Vec<f64>) {
        let off = self.core.mod_offset[idx];
        let len = self.core.mod_len[idx];
        for k in 0..len.min(vals.len()) {
            self.core.m_vec[off + k] = vals[k];
        }
    }

    pub fn get_all_m_vecs(&self) -> Vec<f64> { self.core.m_vec.clone() }
    pub fn set_all_m_vecs(&mut self, vals: Vec<f64>) {
        let n = self.core.m_vec.len().min(vals.len());
        self.core.m_vec[..n].copy_from_slice(&vals[..n]);
    }

    pub fn get_ui_info(&self, n_idx: usize, syn_local: usize) -> f64 {
        self.core.ui_info[self.core.syn_offset[n_idx] + syn_local]
    }
    pub fn set_ui_info(&mut self, n_idx: usize, syn_local: usize, v: f64) {
        self.core.ui_info[self.core.syn_offset[n_idx] + syn_local] = v;
    }
    pub fn get_ui_plast(&self, n_idx: usize, syn_local: usize) -> f64 {
        self.core.ui_plast[self.core.syn_offset[n_idx] + syn_local]
    }
    pub fn set_ui_plast(&mut self, n_idx: usize, syn_local: usize, v: f64) {
        self.core.ui_plast[self.core.syn_offset[n_idx] + syn_local] = v;
    }
    pub fn get_syn_potential(&self, n_idx: usize, syn_local: usize) -> f64 {
        self.core.syn_potential[self.core.syn_offset[n_idx] + syn_local]
    }
    pub fn set_syn_potential(&mut self, n_idx: usize, syn_local: usize, v: f64) {
        self.core.syn_potential[self.core.syn_offset[n_idx] + syn_local] = v;
    }
    pub fn get_ui_adapt(&self, n_idx: usize, syn_local: usize) -> Vec<f64> {
        let sf = self.core.syn_offset[n_idx] + syn_local;
        let off = self.core.ui_adapt_offset[sf];
        let len = self.core.mod_len[n_idx];
        self.core.ui_adapt[off..off + len].to_vec()
    }
    pub fn set_ui_adapt(&mut self, n_idx: usize, syn_local: usize, vals: Vec<f64>) {
        let sf = self.core.syn_offset[n_idx] + syn_local;
        let off = self.core.ui_adapt_offset[sf];
        let len = self.core.mod_len[n_idx];
        for k in 0..len.min(vals.len()) {
            self.core.ui_adapt[off + k] = vals[k];
        }
    }

    pub fn get_uo_info(&self, n_idx: usize, term_id: i32) -> f64 {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            self.core.uo_info[tf]
        } else {
            0.0
        }
    }
    pub fn set_uo_info(&mut self, n_idx: usize, term_id: i32, v: f64) {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            self.core.uo_info[tf] = v;
        }
    }
    pub fn get_uo_mod(&self, n_idx: usize, term_id: i32) -> Vec<f64> {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            let off = self.core.uo_mod_offset[tf];
            let len = self.core.mod_len[n_idx];
            self.core.uo_mod[off..off + len].to_vec()
        } else {
            Vec::new()
        }
    }
    pub fn set_uo_mod(&mut self, n_idx: usize, term_id: i32, vals: Vec<f64>) {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            let off = self.core.uo_mod_offset[tf];
            let len = self.core.mod_len[n_idx];
            for k in 0..len.min(vals.len()) {
                self.core.uo_mod[off + k] = vals[k];
            }
        }
    }
    pub fn get_ui_retro(&self, n_idx: usize, term_id: i32) -> f64 {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            self.core.ui_retro[tf]
        } else {
            0.0
        }
    }
    pub fn set_ui_retro(&mut self, n_idx: usize, term_id: i32, v: f64) {
        if let Some(&tf) = self.core.term_id_map[n_idx].get(&term_id) {
            self.core.ui_retro[tf] = v;
        }
    }

    pub fn get_all_s(&self) -> Vec<f64> { self.core.s.clone() }
    pub fn get_all_o(&self) -> Vec<f64> { self.core.o.clone() }
    pub fn get_all_r(&self) -> Vec<f64> { self.core.r.clone() }
    pub fn get_all_f_avg(&self) -> Vec<f64> { self.core.f_avg.clone() }
    pub fn get_all_t_ref(&self) -> Vec<f64> { self.core.t_ref.clone() }

    pub fn get_hillock_pq_len(&self, n_idx: usize) -> usize {
        let base = n_idx * HILLOCK_RING_LEN;
        let ring_nz = self.core.hillock_ring[base..base + HILLOCK_RING_LEN]
            .iter()
            .filter(|&&v| v != 0.0)
            .count();
        ring_nz + self.core.hillock_overflow[n_idx].len()
    }

    pub fn get_traveling_events(&self) -> (Vec<(i64, i32, f64, i64)>, Vec<(i64, i32, f64, f64, f64, i64)>) {
        let tick = self.core.current_tick;
        let ws = self.core.wheel_size as i64;
        let cur_slot = tick.rem_euclid(ws);
        let mut pre = Vec::new();
        for (slot_idx, vec) in self.core.pre_wheel.iter().enumerate() {
            if vec.is_empty() { continue; }
            let mut dt = (slot_idx as i64) - cur_slot;
            if dt <= 0 { dt += ws; }
            let arr_tick = tick + dt;
            for ev in vec {
                let src_id = self.core.idx_to_id[ev.src_neuron as usize];
                let tid = self.core.term_id[ev.term_flat as usize];
                pre.push((src_id, tid, ev.info, arr_tick));
            }
        }
        let mut retro = Vec::new();
        for (slot_idx, vec) in self.core.retro_wheel.iter().enumerate() {
            if vec.is_empty() { continue; }
            let mut dt = (slot_idx as i64) - cur_slot;
            if dt <= 0 { dt += ws; }
            let arr_tick = tick + dt;
            for rev in vec {
                let tf = rev.tgt_term_flat as usize;
                let owner = self.core.term_owner[tf] as usize;
                let tgt_id = self.core.idx_to_id[owner];
                let tid = self.core.term_id[tf];
                retro.push((tgt_id, tid, rev.err_info, rev.err_mod[0], rev.err_mod[1], arr_tick));
            }
        }
        (pre, retro)
    }
}

#[pyclass]
pub struct PactWriter {
    pub inner: Option<PactFileWriter>,
}

#[pymethods]
impl PactWriter {
    #[staticmethod]
    #[pyo3(signature = (path, ticks, num_neurons, neuron_ids, layer_structure, ablation, attrs_json, use_f16 = false, zstd_level = 3))]
    pub fn create(
        path: &str,
        ticks: u32,
        num_neurons: u32,
        neuron_ids: Vec<String>,
        layer_structure: Vec<i32>,
        ablation: String,
        attrs_json: String,
        use_f16: bool,
        zstd_level: i32,
    ) -> PyResult<Self> {
        let attrs: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&attrs_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid attrs_json: {}", e)))?;
        let meta = PactMetadata {
            neuron_ids,
            layer_structure,
            ablation,
            attrs,
        };
        let writer = PactFileWriter::create(path, ticks, num_neurons, use_f16, zstd_level, meta)
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner: Some(writer) })
    }

    #[staticmethod]
    #[pyo3(signature = (path, truncate_to, zstd_level = 3))]
    pub fn open_for_resume(path: &str, truncate_to: usize, zstd_level: i32) -> PyResult<Self> {
        let writer = PactFileWriter::open_for_resume(path, truncate_to, zstd_level)
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner: Some(writer) })
    }

    pub fn append_sample(
        &mut self,
        sample_idx: u32,
        label: i32,
        u_bytes: &[u8],
        t_ref_bytes: &[u8],
        fr_bytes: &[u8],
        spikes_bytes: &[u8],
    ) -> PyResult<()> {
        let w = self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("PactWriter is closed"))?;
        let u = bytes_as_f32_slice(u_bytes).or_else(|_| Err(PyValueError::new_err("bad u"))).unwrap_or(&[]);
        if u.is_empty() && !u_bytes.is_empty() {
            let uv = copy_bytes_to_f32_vec(u_bytes)?;
            let trv = copy_bytes_to_f32_vec(t_ref_bytes)?;
            let frv = copy_bytes_to_f32_vec(fr_bytes)?;
            let spv = copy_bytes_to_i32_vec(spikes_bytes)?;
            w.append_sample(sample_idx, label, &uv, &trv, &frv, &spv)
                .map_err(PyRuntimeError::new_err)?;
            return Ok(());
        }
        let tr = bytes_as_f32_slice(t_ref_bytes);
        let fr = bytes_as_f32_slice(fr_bytes);
        if let (Ok(tr_s), Ok(fr_s)) = (tr, fr) {
            let spv = copy_bytes_to_i32_vec(spikes_bytes)?;
            w.append_sample(sample_idx, label, u, tr_s, fr_s, &spv)
                .map_err(PyRuntimeError::new_err)
        } else {
            let uv = copy_bytes_to_f32_vec(u_bytes)?;
            let trv = copy_bytes_to_f32_vec(t_ref_bytes)?;
            let frv = copy_bytes_to_f32_vec(fr_bytes)?;
            let spv = copy_bytes_to_i32_vec(spikes_bytes)?;
            w.append_sample(sample_idx, label, &uv, &trv, &frv, &spv)
                .map_err(PyRuntimeError::new_err)
        }
    }

    pub fn flush(&mut self) -> PyResult<()> {
        if let Some(w) = self.inner.as_mut() {
            w.finalize_footer().map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    pub fn close(&mut self) -> PyResult<()> {
        if let Some(mut w) = self.inner.take() {
            w.close().map_err(PyRuntimeError::new_err)?;
        }
        Ok(())
    }

    #[getter]
    pub fn num_samples(&self) -> usize {
        self.inner.as_ref().map_or(0, |w| w.index.len())
    }
    #[getter]
    pub fn ticks(&self) -> u32 {
        self.inner.as_ref().map_or(0, |w| w.ticks)
    }
    #[getter]
    pub fn num_neurons(&self) -> u32 {
        self.inner.as_ref().map_or(0, |w| w.num_neurons)
    }
    #[getter]
    pub fn ablation(&self) -> String {
        self.inner.as_ref().map_or_else(String::new, |w| w.metadata.ablation.clone())
    }
    #[getter]
    pub fn attrs_json(&self) -> PyResult<String> {
        if let Some(w) = self.inner.as_ref() {
            serde_json::to_string(&w.metadata.attrs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        } else {
            Ok("{}".to_string())
        }
    }
}

#[pyclass]
pub struct PactReader {
    inner: Option<PactFileReader>,
}

#[pymethods]
impl PactReader {
    #[staticmethod]
    pub fn open(path: &str) -> PyResult<Self> {
        let reader = PactFileReader::open(path).map_err(PyRuntimeError::new_err)?;
        Ok(Self { inner: Some(reader) })
    }

    #[getter]
    pub fn num_samples(&self) -> usize {
        self.inner.as_ref().map_or(0, |r| r.index.len())
    }
    #[getter]
    pub fn ticks(&self) -> u32 {
        self.inner.as_ref().map_or(0, |r| r.ticks)
    }
    #[getter]
    pub fn num_neurons(&self) -> u32 {
        self.inner.as_ref().map_or(0, |r| r.num_neurons)
    }
    #[getter]
    pub fn use_f16(&self) -> bool {
        self.inner.as_ref().is_some_and(|r| r.use_f16())
    }
    #[getter]
    pub fn neuron_ids(&self) -> Vec<String> {
        self.inner.as_ref().map_or_else(Vec::new, |r| r.metadata.neuron_ids.clone())
    }
    #[getter]
    pub fn layer_structure(&self) -> Vec<i32> {
        self.inner.as_ref().map_or_else(Vec::new, |r| r.metadata.layer_structure.clone())
    }
    #[getter]
    pub fn ablation(&self) -> String {
        self.inner.as_ref().map_or_else(String::new, |r| r.metadata.ablation.clone())
    }
    #[getter]
    pub fn attrs_json(&self) -> PyResult<String> {
        if let Some(r) = self.inner.as_ref() {
            serde_json::to_string(&r.metadata.attrs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
        } else {
            Ok("{}".to_string())
        }
    }

    pub fn read_sample<'py>(
        &mut self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        i32,
    )> {
        let r = self.inner.as_mut().ok_or_else(|| PyRuntimeError::new_err("PactReader is closed"))?;
        let (u, t_ref, fr, spikes, label) = r.read_sample(idx).map_err(PyRuntimeError::new_err)?;
        Ok((
            f32_slice_as_pybytes(py, &u),
            f32_slice_as_pybytes(py, &t_ref),
            f32_slice_as_pybytes(py, &fr),
            i32_slice_as_pybytes(py, &spikes),
            label,
        ))
    }

    pub fn read_labels(&self) -> PyResult<Vec<i64>> {
        let r = self.inner.as_ref().ok_or_else(|| PyRuntimeError::new_err("PactReader is closed"))?;
        Ok(r.index.iter().map(|e| e.label as i64).collect())
    }

    pub fn close(&mut self) {
        self.inner = None;
    }
}

#[pyfunction]
#[pyo3(signature = (path, feature_types, max_ticks = None, max_samples = None))]
pub fn extract_features_pact<'py>(
    py: Python<'py>,
    path: &str,
    feature_types: Vec<String>,
    max_ticks: Option<usize>,
    max_samples: Option<usize>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize, usize, usize)> {
    let (data, labels, n_samples, ticks_eff, total_dim) = py
        .allow_threads(|| rs_extract_features_pact(path, &feature_types, max_ticks, max_samples))
        .map_err(PyRuntimeError::new_err)?;
    Ok((
        f32_slice_as_pybytes(py, &data),
        i64_slice_as_pybytes(py, &labels),
        n_samples,
        ticks_eff,
        total_dim,
    ))
}

#[pyfunction]
pub fn fit_transform_scaler<'py>(
    py: Python<'py>,
    train_bytes: &[u8],
    test_bytes: &[u8],
    dim: usize,
    method: &str,
    eps: f32,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, Vec<f32>, Vec<f32>)> {
    let mut train_v = copy_bytes_to_f32_vec(train_bytes)?;
    let mut test_v = copy_bytes_to_f32_vec(test_bytes)?;
    let (sa, sb) = py
        .allow_threads(|| fit_transform_scaler_flat(&mut train_v, &mut test_v, dim, method, eps))
        .map_err(PyValueError::new_err)?;
    Ok((
        f32_slice_as_pybytes(py, &train_v),
        f32_slice_as_pybytes(py, &test_v),
        sa,
        sb,
    ))
}

#[pyfunction]
#[pyo3(signature = (path, flat_bytes, shapes, zstd_level = 3))]
pub fn save_pdat_f32_list(
    py: Python<'_>,
    path: &str,
    flat_bytes: &[u8],
    shapes: Vec<(usize, usize)>,
    zstd_level: i32,
) -> PyResult<()> {
    let data = copy_bytes_to_f32_vec(flat_bytes)?;
    py.allow_threads(|| rs_save_pdat_f32_list(path, &data, &shapes, zstd_level))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
#[pyo3(signature = (path, data_bytes, zstd_level = 3))]
pub fn save_pdat_i64(
    py: Python<'_>,
    path: &str,
    data_bytes: &[u8],
    zstd_level: i32,
) -> PyResult<()> {
    let data = copy_bytes_to_i64_vec(data_bytes)?;
    py.allow_threads(|| rs_save_pdat_i64(path, &data, zstd_level))
        .map_err(PyRuntimeError::new_err)
}

#[pyfunction]
pub fn load_pdat<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<(String, Bound<'py, PyBytes>, Vec<(usize, usize)>)> {
    let contents = py
        .allow_threads(|| rs_load_pdat(path))
        .map_err(PyRuntimeError::new_err)?;
    match contents {
        PdatContents::F32List { flat, shapes } => {
            Ok(("f32_list".to_string(), f32_slice_as_pybytes(py, &flat), shapes))
        }
        PdatContents::I64Vec(v) => {
            Ok(("i64_1d".to_string(), i64_slice_as_pybytes(py, &v), Vec::new()))
        }
    }
}

#[pymodule]
fn _paula_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustNetworkEngine>()?;
    m.add_class::<stream::StreamKernel>()?;
    m.add_class::<PactWriter>()?;
    m.add_class::<PactReader>()?;
    m.add_function(wrap_pyfunction!(extract_features_pact, m)?)?;
    m.add_function(wrap_pyfunction!(fit_transform_scaler, m)?)?;
    m.add_function(wrap_pyfunction!(save_pdat_f32_list, m)?)?;
    m.add_function(wrap_pyfunction!(save_pdat_i64, m)?)?;
    m.add_function(wrap_pyfunction!(load_pdat, m)?)?;
    Ok(())
}
