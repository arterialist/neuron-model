use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

use crate::sim::{
    parse_ablation_str, parse_plasticity_mode, NetworkCore, HILLOCK_RING_LEN,
    MAX_SYNAPTIC_WEIGHT, MIN_SYNAPTIC_WEIGHT,
};

#[derive(Clone, Debug)]
pub struct ParsedParams {
    pub delta_decay: f64,
    pub beta_avg: f64,
    pub eta_post: f64,
    pub eta_retro: f64,
    pub plasticity_mode: u8,
    pub lr_error: f64,
    pub rh_decay: f64,
    pub nm_plasticity_kappa: f64,
    pub nm_reward_index: usize,
    pub nm_stress_index: usize,
    pub weight_decay_tau: f64,
    pub weight_baseline: f64,
    pub c: i64,
    pub lambda_param: f64,
    pub p: f64,
    pub r_base: f64,
    pub b_base: f64,
    pub gamma: Vec<f64>,
    pub w_r: Vec<f64>,
    pub w_b: Vec<f64>,
    pub w_tref: Vec<f64>,
    pub num_neuromodulators: usize,
    pub num_inputs: usize,
    pub w_min: f64,
    pub w_max: f64,
    pub nm_internal: f64,
}

impl Default for ParsedParams {
    fn default() -> Self {
        Self {
            delta_decay: 0.95,
            beta_avg: 0.999,
            eta_post: 0.01,
            eta_retro: 0.01,
            plasticity_mode: 0,
            lr_error: 0.05,
            rh_decay: 0.1,
            nm_plasticity_kappa: 0.0,
            nm_reward_index: 1,
            nm_stress_index: 0,
            weight_decay_tau: 0.0,
            weight_baseline: 1.0,
            c: 10,
            lambda_param: 20.0,
            p: 1.0,
            r_base: 1.0,
            b_base: 1.2,
            gamma: vec![0.99, 0.995],
            w_r: vec![-0.2, 0.05],
            w_b: vec![-0.2, 0.05],
            w_tref: vec![-20.0, 10.0],
            num_neuromodulators: 2,
            num_inputs: 10,
            w_min: MIN_SYNAPTIC_WEIGHT,
            w_max: MAX_SYNAPTIC_WEIGHT,
            nm_internal: 1.0,
        }
    }
}

impl ParsedParams {
    pub fn apply_json(&mut self, obj: &serde_json::Map<String, Value>) {
        if let Some(v) = obj.get("delta_decay").and_then(|v| v.as_f64()) { self.delta_decay = v; }
        if let Some(v) = obj.get("beta_avg").and_then(|v| v.as_f64()) { self.beta_avg = v; }
        if let Some(v) = obj.get("eta_post").and_then(|v| v.as_f64()) { self.eta_post = v; }
        if let Some(v) = obj.get("eta_retro").and_then(|v| v.as_f64()) { self.eta_retro = v; }
        if let Some(v) = obj.get("plasticity_mode").and_then(|v| v.as_str()) {
            self.plasticity_mode = parse_plasticity_mode(v);
        }
        if let Some(v) = obj.get("lr_error").and_then(|v| v.as_f64()) { self.lr_error = v; }
        if let Some(v) = obj.get("rh_decay").and_then(|v| v.as_f64()) { self.rh_decay = v; }
        if let Some(v) = obj.get("nm_plasticity_kappa").and_then(|v| v.as_f64()) { self.nm_plasticity_kappa = v; }
        if let Some(v) = obj.get("nm_reward_index").and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))) { self.nm_reward_index = v as usize; }
        if let Some(v) = obj.get("nm_stress_index").and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))) { self.nm_stress_index = v as usize; }
        if let Some(v) = obj.get("weight_decay_tau").and_then(|v| v.as_f64()) { self.weight_decay_tau = v; }
        if let Some(v) = obj.get("weight_baseline").and_then(|v| v.as_f64()) { self.weight_baseline = v; }
        if let Some(v) = obj.get("c").and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64))) { self.c = v; }
        if let Some(v) = obj.get("lambda").or_else(|| obj.get("lambda_param")).and_then(|v| v.as_f64()) {
            self.lambda_param = v;
        }
        if let Some(v) = obj.get("p").and_then(|v| v.as_f64()) { self.p = v; }
        if let Some(v) = obj.get("r_base").and_then(|v| v.as_f64()) { self.r_base = v; }
        if let Some(v) = obj.get("b_base").and_then(|v| v.as_f64()) { self.b_base = v; }
        if let Some(v) = obj.get("num_neuromodulators").and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))) {
            self.num_neuromodulators = v as usize;
        }
        if let Some(v) = obj.get("num_inputs").and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64))) {
            self.num_inputs = v as usize;
        }
        if let Some(v) = obj.get("w_min").and_then(|v| v.as_f64()) { self.w_min = v; }
        if let Some(v) = obj.get("w_max").and_then(|v| v.as_f64()) { self.w_max = v; }
        if let Some(v) = obj.get("nm_internal").and_then(|v| v.as_f64()) { self.nm_internal = v; }
        if let Some(arr) = obj.get("gamma").and_then(|v| v.as_array()) {
            self.gamma = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
        if let Some(arr) = obj.get("w_r").and_then(|v| v.as_array()) {
            self.w_r = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
        if let Some(arr) = obj.get("w_b").and_then(|v| v.as_array()) {
            self.w_b = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
        if let Some(arr) = obj.get("w_tref").and_then(|v| v.as_array()) {
            self.w_tref = arr.iter().filter_map(|x| x.as_f64()).collect();
        }
    }

    pub fn normalize(&mut self) {
        let m = self.num_neuromodulators;
        resize_vec(&mut self.gamma, m, 0.99);
        resize_vec(&mut self.w_r, m, 0.0);
        resize_vec(&mut self.w_b, m, 0.0);
        resize_vec(&mut self.w_tref, m, 0.0);
    }
}

fn resize_vec(v: &mut Vec<f64>, target: usize, default_val: f64) {
    if v.len() > target {
        v.truncate(target);
    } else if v.len() < target {
        v.resize(target, default_val);
    }
}

#[derive(Deserialize)]
struct RawNeuron {
    id: i64,
    #[serde(default)]
    params: Option<Value>,
}

#[derive(Deserialize)]
struct RawUi {
    #[serde(default = "one_f64")]
    info: f64,
    #[serde(default = "one_f64")]
    plast: f64,
    #[serde(default)]
    adapt: Vec<f64>,
}

#[derive(Deserialize)]
struct RawUoHelper {
    #[serde(default = "one_f64")]
    info: f64,
    #[serde(default, rename = "mod")]
    mod_vals: Vec<f64>,
}

fn one_f64() -> f64 {
    1.0
}

#[derive(Deserialize)]
struct RawConnection {
    source_neuron: i64,
    #[serde(default)]
    source_terminal: Option<i32>,
    target_neuron: i64,
    target_synapse: Value,
}

#[derive(Deserialize)]
struct RawExternalInput {
    target_neuron: i64,
    target_synapse: Value,
    #[serde(default)]
    info: f64,
    #[serde(default, rename = "mod")]
    mod_vals: Vec<f64>,
}

fn parse_syn_id(val: &Value) -> Result<usize, String> {
    if let Some(n) = val.as_i64() {
        return Ok(n as usize);
    }
    if let Some(s) = val.as_str() {
        if let Ok(n) = s.parse::<usize>() {
            return Ok(n);
        }
        if let Some(rest) = s.strip_prefix("syn_") {
            if let Ok(n) = rest.parse::<usize>() {
                return Ok(n);
            }
        }
        return Err(format!("Invalid synapse ID format: {}", s));
    }
    Err(format!("Unsupported synapse ID: {:?}", val))
}

#[derive(Deserialize)]
struct RawConfigV2 {
    #[serde(default)]
    global_params: Option<Value>,
    #[serde(default)]
    neurons: Vec<RawNeuron>,
    #[serde(default)]
    synaptic_points: Vec<RawSynapticPointV2>,
    #[serde(default)]
    connections: Vec<RawConnection>,
    #[serde(default)]
    external_inputs: Vec<RawExternalInput>,
}

#[derive(Deserialize)]
struct RawSynapticPointV2 {
    neuron_id: i64,
    #[serde(rename = "type")]
    point_type: String,
    #[serde(default)]
    synapse_id: Option<Value>,
    #[serde(default)]
    terminal_id: Option<i32>,
    #[serde(default)]
    distance_to_hillock: Option<f64>,
    #[serde(default)]
    distance_from_hillock: Option<f64>,
    #[serde(default)]
    potential: Option<f64>,
    #[serde(default)]
    u_i: Option<RawUi>,
    #[serde(default)]
    u_o: Option<RawUoHelper>,
    #[serde(default)]
    u_i_retro: Option<f64>,
}

pub fn load_network_core_from_json<P: AsRef<Path>>(
    path: P,
    ablation: Option<&str>,
) -> Result<NetworkCore, String> {
    let file = File::open(path.as_ref()).map_err(|e| format!("Failed to open {:?}: {}", path.as_ref(), e))?;
    let reader = BufReader::new(file);
    let cfg: RawConfigV2 = serde_json::from_reader(reader)
        .map_err(|e| format!("Failed to parse network JSON: {}", e))?;

    let mut global_p = ParsedParams::default();
    if let Some(Value::Object(map)) = &cfg.global_params {
        global_p.apply_json(map);
    }
    global_p.normalize();

    let abl_flag = parse_ablation_str(ablation);
    let n_neurons = cfg.neurons.len();

    let mut core = NetworkCore::new_empty();
    core.n_neurons = n_neurons;
    core.idx_to_id.reserve(n_neurons);
    core.id_to_idx.reserve(n_neurons);

    let mut neuron_params: Vec<ParsedParams> = Vec::with_capacity(n_neurons);
    for (idx, rn) in cfg.neurons.iter().enumerate() {
        let mut p = global_p.clone();
        if let Some(Value::Object(map)) = &rn.params {
            p.apply_json(map);
        }
        p.normalize();

        core.idx_to_id.push(rn.id);
        core.id_to_idx.insert(rn.id, idx);

        core.s.push(0.0);
        core.o.push(0.0);
        core.t_last_fire.push(f64::NEG_INFINITY);
        core.f_avg.push(0.0);
        core.r.push(p.r_base);
        core.b.push(p.b_base);
        let u_tr = (p.c as f64) * (p.num_inputs as f64);
        let l_tr = (2 * p.c) as f64;
        core.upper_t_ref_bound.push(u_tr);
        core.lower_t_ref_bound.push(l_tr);
        core.t_ref.push(u_tr);

        let m_off = core.m_vec.len();
        core.mod_offset.push(m_off);
        core.mod_len.push(p.num_neuromodulators);
        core.m_vec.resize(m_off + p.num_neuromodulators, 0.0);
        core.gamma.extend_from_slice(&p.gamma);
        core.w_r.extend_from_slice(&p.w_r);
        core.w_b.extend_from_slice(&p.w_b);
        core.w_tref.extend_from_slice(&p.w_tref);

        core.delta_decay.push(p.delta_decay);
        core.beta_avg.push(p.beta_avg);
        core.eta_post.push(p.eta_post);
        core.eta_retro.push(p.eta_retro);
        core.plasticity_mode.push(p.plasticity_mode);
        core.lr_error.push(p.lr_error);
        core.rh_decay.push(p.rh_decay);
        core.nm_plasticity_kappa.push(p.nm_plasticity_kappa);
        core.nm_reward_idx.push(p.nm_reward_index);
        core.nm_stress_idx.push(p.nm_stress_index);
        core.weight_decay_tau.push(p.weight_decay_tau);
        core.weight_baseline.push(p.weight_baseline);
        core.c.push(p.c);
        core.lambda_param.push(p.lambda_param);
        core.p.push(p.p);
        core.r_base.push(p.r_base);
        core.b_base.push(p.b_base);
        core.w_min.push(p.w_min);
        core.w_max.push(p.w_max);
        core.nm_internal.push(p.nm_internal);
        core.ablation_flags.push(abl_flag);

        neuron_params.push(p);
    }

    // Allocate postsynaptic slots
    let mut total_syns = 0usize;
    let mut total_adapt = 0usize;
    for p in &neuron_params {
        core.syn_offset.push(total_syns);
        core.syn_count.push(p.num_inputs);
        total_syns += p.num_inputs;
        total_adapt += p.num_inputs * p.num_neuromodulators;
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

    let mut a_cursor = 0usize;
    for ni in 0..n_neurons {
        let s_off = core.syn_offset[ni];
        let mlen = core.mod_len[ni];
        for sl in 0..core.syn_count[ni] {
            core.ui_adapt_offset[s_off + sl] = a_cursor;
            a_cursor += mlen;
        }
    }

    core.buf_info.resize(total_syns, 0.0);
    core.buf_plast.resize(total_syns, 0.0);
    core.buf_mod.resize(total_syns * 2, 0.0);
    core.neuron_buf_dirty.resize(n_neurons, 0);
    core.syn_ext_mod_flag.resize(total_syns, 0);

    // Collect presynaptic terminals per neuron first so CSR is ordered by neuron
    #[derive(Clone)]
    struct TempTerm {
        id: i32,
        uo_info: f64,
        uo_mod: Vec<f64>,
        ui_retro: f64,
        distance: i32,
    }
    let mut per_neuron_terms: Vec<Vec<TempTerm>> = vec![Vec::new(); n_neurons];
    let mut per_neuron_term_idx: Vec<HashMap<i32, usize>> = vec![HashMap::new(); n_neurons];

    for pt in &cfg.synaptic_points {
        let Some(&ni) = core.id_to_idx.get(&pt.neuron_id) else {
            continue;
        };
        if pt.point_type == "postsynaptic" {
            let sid = match &pt.synapse_id {
                Some(v) => parse_syn_id(v)?,
                None => continue,
            };
            if sid < core.syn_count[ni] {
                let sf = core.syn_offset[ni] + sid;
                let dist_f = pt.distance_to_hillock.unwrap_or(0.0);
                core.syn_present[sf] = 1;
                core.syn_distance[sf] = dist_f.ceil() as i32;
                core.syn_decay_pow[sf] = core.delta_decay[ni].powf(dist_f);
                core.syn_potential[sf] = pt.potential.unwrap_or(0.0);
                if let Some(ui) = &pt.u_i {
                    core.ui_info[sf] = ui.info;
                    core.ui_plast[sf] = ui.plast;
                    let a_off = core.ui_adapt_offset[sf];
                    let mlen = core.mod_len[ni];
                    for k in 0..mlen.min(ui.adapt.len()) {
                        core.ui_adapt[a_off + k] = ui.adapt[k];
                    }
                }
            }
        } else if pt.point_type == "presynaptic" {
            let tid = pt.terminal_id.unwrap_or(0);
            let dist = pt.distance_from_hillock.unwrap_or(0.0).round() as i32;
            let mlen = core.mod_len[ni];
            let mut uo_mod = vec![0.0; mlen];
            let mut uo_info = 1.0;
            if let Some(uo) = &pt.u_o {
                uo_info = uo.info;
                for k in 0..mlen.min(uo.mod_vals.len()) {
                    uo_mod[k] = uo.mod_vals[k];
                }
            }
            let ui_retro = pt.u_i_retro.unwrap_or(1.0);
            if let Some(&pos) = per_neuron_term_idx[ni].get(&tid) {
                per_neuron_terms[ni][pos] = TempTerm {
                    id: tid,
                    uo_info,
                    uo_mod,
                    ui_retro,
                    distance: dist,
                };
            } else {
                let pos = per_neuron_terms[ni].len();
                per_neuron_term_idx[ni].insert(tid, pos);
                per_neuron_terms[ni].push(TempTerm {
                    id: tid,
                    uo_info,
                    uo_mod,
                    ui_retro,
                    distance: dist,
                });
            }
        }
    }

    // Build flat terminal arrays
    core.term_offset = Vec::with_capacity(n_neurons + 1);
    core.term_offset.push(0);
    core.term_id_map = vec![HashMap::new(); n_neurons];
    for (ni, terms) in per_neuron_terms.into_iter().enumerate() {
        for t in terms {
            let flat = core.term_id.len();
            core.term_id.push(t.id);
            core.term_owner.push(ni as u32);
            core.uo_info.push(t.uo_info);
            let moff = core.uo_mod.len();
            core.uo_mod_offset.push(moff);
            core.uo_mod.extend_from_slice(&t.uo_mod);
            core.ui_retro.push(t.ui_retro);
            core.term_distance.push(t.distance);
            core.term_id_map[ni].insert(t.id, flat);
        }
        core.term_offset.push(core.term_id.len());
    }

    let n_terms = core.term_id.len();
    let mut per_term_conns: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_terms];
    for c in &cfg.connections {
        let Some(&src_ni) = core.id_to_idx.get(&c.source_neuron) else {
            continue;
        };
        let Some(&tgt_ni) = core.id_to_idx.get(&c.target_neuron) else {
            continue;
        };
        let src_tid = c.source_terminal.unwrap_or(0);
        let tgt_sid = parse_syn_id(&c.target_synapse)?;
        if tgt_sid >= core.syn_count[tgt_ni] {
            continue;
        }
        let tgt_sf = core.syn_offset[tgt_ni] + tgt_sid;
        if let Some(&src_tf) = core.term_id_map[src_ni].get(&src_tid) {
            per_term_conns[src_tf].push((tgt_ni as u32, tgt_sf as u32));
            core.syn_src_term_flat[tgt_sf] = src_tf as i32;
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

    core.hillock_ring = vec![0.0; n_neurons * HILLOCK_RING_LEN];
    core.hillock_overflow = vec![Vec::new(); n_neurons];

    // Load initial external_inputs from JSON
    for ext in &cfg.external_inputs {
        let sid = parse_syn_id(&ext.target_synapse)?;
        let mod_slice = if ext.mod_vals.is_empty() { None } else { Some(ext.mod_vals.as_slice()) };
        core.set_external_input(ext.target_neuron, sid, ext.info, 0.0, mod_slice);
    }

    Ok(core)
}
