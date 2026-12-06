use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::activity_io::{
    decompress_channel, decompress_spikes, PactFileReader, FRAME_MAGIC,
};

pub const PDAT_MAGIC: &[u8; 8] = b"PDAT0001";
pub const PDAT_KIND_F32_LIST: u8 = 0;
pub const PDAT_KIND_I64_1D: u8 = 1;

/// Parallel extraction of requested features directly from a `.pact` file.
/// Only decompresses the channels actually needed by `feature_types`.
/// Output buffer is row-major `[n_samples, ticks_eff, n_neurons * feature_types.len()]`.
pub fn extract_features_pact<P: AsRef<Path>>(
    path: P,
    feature_types: &[String],
    max_ticks: Option<usize>,
    max_samples: Option<usize>,
) -> Result<(Vec<f32>, Vec<i64>, usize, usize, usize), String> {
    let mut reader = PactFileReader::open(path.as_ref())?;
    let total_samples = reader.index.len();
    let n_samples = max_samples.map_or(total_samples, |m| m.min(total_samples));
    let ticks_full = reader.ticks as usize;
    let ticks_eff = max_ticks.map_or(ticks_full, |m| m.min(ticks_full));
    let n_neurons = reader.num_neurons as usize;
    let use_f16 = reader.use_f16();

    let n_feat = feature_types.len();
    let total_dim = n_neurons * n_feat;

    if n_samples == 0 || ticks_eff == 0 || n_neurons == 0 || n_feat == 0 {
        return Ok((Vec::new(), Vec::new(), n_samples, ticks_eff, total_dim));
    }

    let mut need_u = false;
    let mut need_tref = false;
    let mut need_spikes = false;
    let mut feat_codes: Vec<u8> = Vec::with_capacity(n_feat);
    for ft in feature_types {
        match ft.as_str() {
            "firings" => {
                need_spikes = true;
                feat_codes.push(0);
            }
            "avg_S" => {
                need_u = true;
                feat_codes.push(1);
            }
            "avg_t_ref" => {
                need_tref = true;
                feat_codes.push(2);
            }
            other => return Err(format!("Unknown feature type: {}", other)),
        }
    }

    let mut labels = Vec::with_capacity(n_samples);
    let mut raw_frames = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        labels.push(reader.index[i].label as i64);
        raw_frames.push(reader.read_raw_frame(i)?);
    }

    let sample_stride = ticks_eff * total_dim;
    let mut out = vec![0.0f32; n_samples * sample_stride];

    out.par_chunks_mut(sample_stride)
        .enumerate()
        .try_for_each(|(s_idx, out_sample)| -> Result<(), String> {
            let buf = &raw_frames[s_idx];
            if buf.len() < 28 || &buf[0..4] != FRAME_MAGIC {
                return Err(format!("Corrupt sample frame {}", s_idx));
            }
            let u_len = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
            let tr_len = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
            let fr_len = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
            let sp_len = u32::from_le_bytes(buf[24..28].try_into().unwrap()) as usize;

            let u_off = 28usize;
            let tr_off = u_off + u_len;
            let fr_off = tr_off + tr_len;
            let sp_off = fr_off + fr_len;

            let u_vec = if need_u {
                Some(decompress_channel(&buf[u_off..tr_off], ticks_full, n_neurons, use_f16)?)
            } else {
                None
            };
            let tref_vec = if need_tref {
                Some(decompress_channel(&buf[tr_off..fr_off], ticks_full, n_neurons, use_f16)?)
            } else {
                None
            };
            let spikes_vec = if need_spikes {
                Some(decompress_spikes(&buf[sp_off..sp_off + sp_len], n_neurons)?)
            } else {
                None
            };

            for (f_idx, &fcode) in feat_codes.iter().enumerate() {
                let col_off = f_idx * n_neurons;
                match fcode {
                    0 => {
                        if let Some(sp) = &spikes_vec {
                            for k in 0..(sp.len() / 2) {
                                let t = sp[k * 2] as usize;
                                let n = sp[k * 2 + 1] as usize;
                                if t < ticks_eff && n < n_neurons {
                                    out_sample[t * total_dim + col_off + n] = 1.0;
                                }
                            }
                        }
                    }
                    1 => {
                        if let Some(u) = &u_vec {
                            for t in 0..ticks_eff {
                                let src = &u[t * n_neurons..(t + 1) * n_neurons];
                                let dst = &mut out_sample[t * total_dim + col_off..t * total_dim + col_off + n_neurons];
                                dst.copy_from_slice(src);
                            }
                        }
                    }
                    2 => {
                        if let Some(tr) = &tref_vec {
                            for t in 0..ticks_eff {
                                let src = &tr[t * n_neurons..(t + 1) * n_neurons];
                                let dst = &mut out_sample[t * total_dim + col_off..t * total_dim + col_off + n_neurons];
                                dst.copy_from_slice(src);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            Ok(())
        })?;

    Ok((out, labels, n_samples, ticks_eff, total_dim))
}

/// Fit scaler on `train_data` `[n_train, T, D]` (or flat slice of rows `total_train_rows * D`)
/// and transform both `train_data` and `test_data` in parallel.
/// Returns `(stat_a, stat_b)` matching PyTorch `FeatureScaler` state_dict.
pub fn fit_transform_scaler_flat(
    train_flat: &mut [f32],
    test_flat: &mut [f32],
    dim: usize,
    method: &str,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if dim == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let train_rows = train_flat.len() / dim;
    if train_rows == 0 {
        return Err("All training samples are empty; cannot fit scaler".to_string());
    }

    match method {
        "standard" => {
            // Parallel reduction in f64 for accuracy
            let chunk_rows = 256usize;
            let (sums, sumsqs) = train_flat
                .par_chunks(chunk_rows * dim)
                .map(|chunk| {
                    let mut s = vec![0.0f64; dim];
                    let mut ss = vec![0.0f64; dim];
                    for row in chunk.chunks_exact(dim) {
                        for d in 0..dim {
                            let v = row[d] as f64;
                            s[d] += v;
                            ss[d] += v * v;
                        }
                    }
                    (s, ss)
                })
                .reduce(
                    || (vec![0.0f64; dim], vec![0.0f64; dim]),
                    |mut a, b| {
                        for d in 0..dim {
                            a.0[d] += b.0[d];
                            a.1[d] += b.1[d];
                        }
                        a
                    },
                );

            let cnt = train_rows as f64;
            let mut mean = vec![0.0f32; dim];
            let mut std_v = vec![0.0f32; dim];
            let mut inv_denom = vec![0.0f32; dim];
            for d in 0..dim {
                let m = (sums[d] / cnt) as f32;
                let var = ((sumsqs[d] / cnt) as f32 - m * m).max(0.0);
                let sd = var.sqrt();
                mean[d] = m;
                std_v[d] = sd;
                inv_denom[d] = 1.0f32 / (sd + eps);
            }

            let apply = |buf: &mut [f32]| {
                buf.par_chunks_mut(chunk_rows * dim).for_each(|chunk| {
                    for row in chunk.chunks_exact_mut(dim) {
                        for d in 0..dim {
                            row[d] = (row[d] - mean[d]) / (std_v[d] + eps);
                        }
                    }
                });
            };
            apply(train_flat);
            apply(test_flat);
            Ok((mean, std_v))
        }
        "minmax" => {
            let chunk_rows = 256usize;
            let (mins, maxs) = train_flat
                .par_chunks(chunk_rows * dim)
                .map(|chunk| {
                    let mut mn = vec![f32::INFINITY; dim];
                    let mut mx = vec![f32::NEG_INFINITY; dim];
                    for row in chunk.chunks_exact(dim) {
                        for d in 0..dim {
                            let v = row[d];
                            if v < mn[d] { mn[d] = v; }
                            if v > mx[d] { mx[d] = v; }
                        }
                    }
                    (mn, mx)
                })
                .reduce(
                    || (vec![f32::INFINITY; dim], vec![f32::NEG_INFINITY; dim]),
                    |mut a, b| {
                        for d in 0..dim {
                            if b.0[d] < a.0[d] { a.0[d] = b.0[d]; }
                            if b.1[d] > a.1[d] { a.1[d] = b.1[d]; }
                        }
                        a
                    },
                );

            let mut denom = vec![0.0f32; dim];
            for d in 0..dim {
                let mut sc = maxs[d] - mins[d];
                if sc == 0.0 {
                    sc = 1.0;
                }
                denom[d] = sc + eps;
            }

            let apply = |buf: &mut [f32]| {
                buf.par_chunks_mut(chunk_rows * dim).for_each(|chunk| {
                    for row in chunk.chunks_exact_mut(dim) {
                        for d in 0..dim {
                            row[d] = (row[d] - mins[d]) / denom[d];
                        }
                    }
                });
            };
            apply(train_flat);
            apply(test_flat);
            Ok((mins, maxs))
        }
        "maxabs" => {
            let chunk_rows = 256usize;
            let max_abs = train_flat
                .par_chunks(chunk_rows * dim)
                .map(|chunk| {
                    let mut ma = vec![0.0f32; dim];
                    for row in chunk.chunks_exact(dim) {
                        for d in 0..dim {
                            let av = row[d].abs();
                            if av > ma[d] { ma[d] = av; }
                        }
                    }
                    ma
                })
                .reduce(
                    || vec![0.0f32; dim],
                    |mut a, b| {
                        for d in 0..dim {
                            if b[d] > a[d] { a[d] = b[d]; }
                        }
                        a
                    },
                );

            let apply = |buf: &mut [f32]| {
                buf.par_chunks_mut(chunk_rows * dim).for_each(|chunk| {
                    for row in chunk.chunks_exact_mut(dim) {
                        for d in 0..dim {
                            row[d] = row[d] / (max_abs[d] + eps);
                        }
                    }
                });
            };
            apply(train_flat);
            apply(test_flat);
            Ok((max_abs, Vec::new()))
        }
        _ => Err(format!("Unknown scaler method: {}", method)),
    }
}

/// Shuffle bytes of `f32` array into 4 planes and compress with zstd.
fn shuffle_f32_compress(data: &[f32], zstd_level: i32) -> Result<Vec<u8>, String> {
    let n = data.len();
    let mut raw = vec![0u8; n * 4];
    let (p0, rest) = raw.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    for (i, &v) in data.iter().enumerate() {
        let b = v.to_le_bytes();
        p0[i] = b[0];
        p1[i] = b[1];
        p2[i] = b[2];
        p3[i] = b[3];
    }
    zstd::bulk::compress(&raw, zstd_level).map_err(|e| format!("zstd compress pdat: {}", e))
}

fn decompress_unshuffle_f32(comp: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let raw = zstd::bulk::decompress(comp, n * 4)
        .map_err(|e| format!("zstd decompress pdat: {}", e))?;
    if raw.len() != n * 4 {
        return Err("PDAT length mismatch".to_string());
    }
    let p0 = &raw[0..n];
    let p1 = &raw[n..2 * n];
    let p2 = &raw[2 * n..3 * n];
    let p3 = &raw[3 * n..4 * n];
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = f32::from_le_bytes([p0[i], p1[i], p2[i], p3[i]]);
    }
    Ok(out)
}

pub fn save_pdat_f32_list<P: AsRef<Path>>(
    path: P,
    flat_data: &[f32],
    shapes: &[(usize, usize)],
    zstd_level: i32,
) -> Result<(), String> {
    let file = File::create(path.as_ref())
        .map_err(|e| format!("Create {:?} failed: {}", path.as_ref(), e))?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    w.write_all(PDAT_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&[PDAT_KIND_F32_LIST, 0, 0, 0]).map_err(|e| e.to_string())?;
    w.write_all(&(shapes.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    for &(r, c) in shapes {
        w.write_all(&(r as u32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(c as u32).to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.write_all(&(flat_data.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    let comp = shuffle_f32_compress(flat_data, zstd_level)?;
    w.write_all(&comp).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn save_pdat_i64<P: AsRef<Path>>(
    path: P,
    data: &[i64],
    zstd_level: i32,
) -> Result<(), String> {
    let file = File::create(path.as_ref())
        .map_err(|e| format!("Create {:?} failed: {}", path.as_ref(), e))?;
    let mut w = BufWriter::new(file);
    w.write_all(PDAT_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&[PDAT_KIND_I64_1D, 0, 0, 0]).map_err(|e| e.to_string())?;
    w.write_all(&(data.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    let mut raw = Vec::with_capacity(data.len() * 8);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let comp = zstd::bulk::compress(&raw, zstd_level).map_err(|e| e.to_string())?;
    w.write_all(&comp).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub enum PdatContents {
    F32List {
        flat: Vec<f32>,
        shapes: Vec<(usize, usize)>,
    },
    I64Vec(Vec<i64>),
}

pub fn load_pdat<P: AsRef<Path>>(path: P) -> Result<PdatContents, String> {
    let file = File::open(path.as_ref())
        .map_err(|e| format!("Open {:?} failed: {}", path.as_ref(), e))?;
    let mut r = BufReader::with_capacity(256 * 1024, file);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != PDAT_MAGIC {
        return Err("Invalid PDAT magic".to_string());
    }
    let mut hdr4 = [0u8; 4];
    r.read_exact(&mut hdr4).map_err(|e| e.to_string())?;
    let kind = hdr4[0];
    if kind == PDAT_KIND_F32_LIST {
        let mut cnt_b = [0u8; 4];
        r.read_exact(&mut cnt_b).map_err(|e| e.to_string())?;
        let count = u32::from_le_bytes(cnt_b) as usize;
        let mut shapes = Vec::with_capacity(count);
        for _ in 0..count {
            let mut sb = [0u8; 8];
            r.read_exact(&mut sb).map_err(|e| e.to_string())?;
            let rows = u32::from_le_bytes(sb[0..4].try_into().unwrap()) as usize;
            let cols = u32::from_le_bytes(sb[4..8].try_into().unwrap()) as usize;
            shapes.push((rows, cols));
        }
        let mut tot_b = [0u8; 8];
        r.read_exact(&mut tot_b).map_err(|e| e.to_string())?;
        let total_elems = u64::from_le_bytes(tot_b) as usize;
        let mut comp = Vec::new();
        r.read_to_end(&mut comp).map_err(|e| e.to_string())?;
        let flat = decompress_unshuffle_f32(&comp, total_elems)?;
        Ok(PdatContents::F32List { flat, shapes })
    } else if kind == PDAT_KIND_I64_1D {
        let mut len_b = [0u8; 8];
        r.read_exact(&mut len_b).map_err(|e| e.to_string())?;
        let n = u64::from_le_bytes(len_b) as usize;
        let mut comp = Vec::new();
        r.read_to_end(&mut comp).map_err(|e| e.to_string())?;
        let raw = zstd::bulk::decompress(&comp, n * 8).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(i64::from_le_bytes(raw[i * 8..(i + 1) * 8].try_into().unwrap()));
        }
        Ok(PdatContents::I64Vec(out))
    } else {
        Err(format!("Unknown PDAT kind {}", kind))
    }
}

/// Extract labels directly from a PACT file without reading sample frames.
pub fn read_pact_labels<P: AsRef<Path>>(path: P) -> Result<Vec<i64>, String> {
    let reader = PactFileReader::open(path.as_ref())?;
    Ok(reader.index.iter().map(|e| e.label as i64).collect())
}
