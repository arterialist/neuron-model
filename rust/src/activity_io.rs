use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const PACT_MAGIC: &[u8; 8] = b"PACT0001";
pub const PACT_HEADER_SIZE: u64 = 64;
pub const FRAME_MAGIC: &[u8; 4] = b"SMPL";
pub const FLAG_DTYPE_F16: u32 = 1 << 0;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PactMetadata {
    pub neuron_ids: Vec<String>,
    pub layer_structure: Vec<i32>,
    pub ablation: String,
    pub attrs: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Copy, Debug)]
pub struct SampleIndexEntry {
    pub offset: u64,
    pub byte_len: u32,
    pub label: i32,
}

#[derive(Clone, Debug)]
pub struct CompressedSampleFrame {
    pub sample_idx: u32,
    pub label: i32,
    pub u_comp: Vec<u8>,
    pub t_ref_comp: Vec<u8>,
    pub fr_comp: Vec<u8>,
    pub spikes_comp: Vec<u8>,
}

/// IEEE 754 float32 -> float16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let x = val.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let mant = x & 0x007f_ffff;
    let exp = ((x >> 23) & 0xff) as i32;

    if exp == 0xff {
        // Inf or NaN
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7c00 | ((mant >> 13) as u16).max(1);
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00; // overflow -> inf
    }
    if unbiased < -24 {
        return sign; // underflow -> signed zero
    }
    if unbiased < -14 {
        // Subnormal f16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) + 13;
        let round_bit = 1u32 << (shift - 1);
        let sticky = full_mant & (round_bit - 1);
        let mut sub = full_mant >> shift;
        if (full_mant & round_bit) != 0 && (sticky != 0 || (sub & 1) != 0) {
            sub += 1;
        }
        return sign | (sub as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 1u32 << 12;
    let sticky = mant & (round_bit - 1);
    let mut h_mant = mant >> 13;
    if (mant & round_bit) != 0 && (sticky != 0 || (h_mant & 1) != 0) {
        h_mant += 1;
    }
    sign | ((h_exp + h_mant) as u16)
}

/// IEEE 754 float16 -> float32.
#[inline]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1f {
        let f_mant = if mant == 0 { 0 } else { (mant << 13) | 0x0040_0000 };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn write_leb128(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
            out.push(byte);
        } else {
            out.push(byte);
            break;
        }
    }
}

#[inline]
fn read_leb128(data: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut result = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("Unexpected EOF in LEB128".to_string());
        }
        let b = data[*pos];
        *pos += 1;
        result |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift >= 64 {
            return Err("LEB128 overflow".to_string());
        }
    }
}

/// Compress a `[ticks, n_neurons]` row-major `f32` channel into neuron-major
/// constant-eliminated + byte-shuffled + zstd bytes.
pub fn compress_channel(
    data_tn: &[f32],
    ticks: usize,
    n_neurons: usize,
    use_f16: bool,
    zstd_level: i32,
) -> Result<Vec<u8>, String> {
    if ticks == 0 || n_neurons == 0 {
        return Ok(Vec::new());
    }
    debug_assert_eq!(data_tn.len(), ticks * n_neurons);

    let bitmap_bytes = (n_neurons + 7) / 8;
    let elem_bytes = if use_f16 { 2usize } else { 4usize };

    // Identify constant neurons & collect values in neuron-major order
    let mut bitmap = vec![0u8; bitmap_bytes];
    let mut const_count = 0usize;
    let mut is_const = vec![false; n_neurons];

    if use_f16 {
        let mut nm_u16 = vec![0u16; n_neurons * ticks];
        for t in 0..ticks {
            let row = t * n_neurons;
            for n in 0..n_neurons {
                nm_u16[n * ticks + t] = f32_to_f16_bits(data_tn[row + n]);
            }
        }
        for n in 0..n_neurons {
            let slice = &nm_u16[n * ticks..(n + 1) * ticks];
            let first = slice[0];
            if slice.iter().all(|&x| x == first) {
                is_const[n] = true;
                bitmap[n >> 3] |= 1u8 << (n & 7);
                const_count += 1;
            }
        }
        let nc_count = n_neurons - const_count;
        let total_nc_elems = nc_count * ticks;
        let raw_len = bitmap_bytes + const_count * 2 + total_nc_elems * 2;
        let mut raw = Vec::with_capacity(raw_len);
        raw.extend_from_slice(&bitmap);
        for n in 0..n_neurons {
            if is_const[n] {
                raw.extend_from_slice(&nm_u16[n * ticks].to_le_bytes());
            }
        }
        let p0_start = raw.len();
        raw.resize(raw_len, 0);
        let (p0, p1) = raw[p0_start..].split_at_mut(total_nc_elems);
        let mut cur = 0usize;
        for n in 0..n_neurons {
            if !is_const[n] {
                let slice = &nm_u16[n * ticks..(n + 1) * ticks];
                for &v in slice {
                    let b = v.to_le_bytes();
                    p0[cur] = b[0];
                    p1[cur] = b[1];
                    cur += 1;
                }
            }
        }
        let comp = zstd::bulk::compress(&raw, zstd_level)
            .map_err(|e| format!("zstd compress error: {}", e))?;
        let mut out = Vec::with_capacity(4 + comp.len());
        out.extend_from_slice(&(raw_len as u32).to_le_bytes());
        out.extend_from_slice(&comp);
        return Ok(out);
    }

    // Lossless f32 path
    let mut nm_u32 = vec![0u32; n_neurons * ticks];
    for t in 0..ticks {
        let row = t * n_neurons;
        for n in 0..n_neurons {
            nm_u32[n * ticks + t] = data_tn[row + n].to_bits();
        }
    }
    for n in 0..n_neurons {
        let slice = &nm_u32[n * ticks..(n + 1) * ticks];
        let first = slice[0];
        if slice.iter().all(|&x| x == first) {
            is_const[n] = true;
            bitmap[n >> 3] |= 1u8 << (n & 7);
            const_count += 1;
        }
    }
    let nc_count = n_neurons - const_count;
    let total_nc_elems = nc_count * ticks;
    let raw_len = bitmap_bytes + const_count * elem_bytes + total_nc_elems * elem_bytes;
    let mut raw = Vec::with_capacity(raw_len);
    raw.extend_from_slice(&bitmap);
    for n in 0..n_neurons {
        if is_const[n] {
            raw.extend_from_slice(&nm_u32[n * ticks].to_le_bytes());
        }
    }
    let planes_start = raw.len();
    raw.resize(raw_len, 0);
    let planes = &mut raw[planes_start..];
    let (p0, rest) = planes.split_at_mut(total_nc_elems);
    let (p1, rest) = rest.split_at_mut(total_nc_elems);
    let (p2, p3) = rest.split_at_mut(total_nc_elems);

    let mut cur = 0usize;
    for n in 0..n_neurons {
        if !is_const[n] {
            let slice = &nm_u32[n * ticks..(n + 1) * ticks];
            for &v in slice {
                let b = v.to_le_bytes();
                p0[cur] = b[0];
                p1[cur] = b[1];
                p2[cur] = b[2];
                p3[cur] = b[3];
                cur += 1;
            }
        }
    }

    let comp = zstd::bulk::compress(&raw, zstd_level)
        .map_err(|e| format!("zstd compress error: {}", e))?;
    let mut out = Vec::with_capacity(4 + comp.len());
    out.extend_from_slice(&(raw_len as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decompress channel back into `[ticks, n_neurons]` row-major `f32` (exact bits when `!use_f16`).
pub fn decompress_channel(
    compressed: &[u8],
    ticks: usize,
    n_neurons: usize,
    use_f16: bool,
) -> Result<Vec<f32>, String> {
    if ticks == 0 || n_neurons == 0 {
        return Ok(vec![0.0f32; ticks * n_neurons]);
    }
    if compressed.len() < 4 {
        return Err("Corrupt compressed channel: too short".to_string());
    }
    let raw_len = u32::from_le_bytes(compressed[0..4].try_into().unwrap()) as usize;
    let raw = zstd::bulk::decompress(&compressed[4..], raw_len)
        .map_err(|e| format!("zstd decompress error: {}", e))?;
    if raw.len() != raw_len {
        return Err(format!("Decompressed length mismatch: {} vs {}", raw.len(), raw_len));
    }

    let bitmap_bytes = (n_neurons + 7) / 8;
    let bitmap = &raw[..bitmap_bytes];
    let mut is_const = vec![false; n_neurons];
    let mut const_count = 0usize;
    for n in 0..n_neurons {
        if (bitmap[n >> 3] & (1u8 << (n & 7))) != 0 {
            is_const[n] = true;
            const_count += 1;
        }
    }
    let nc_count = n_neurons - const_count;
    let total_nc_elems = nc_count * ticks;

    let mut out_tn = vec![0.0f32; ticks * n_neurons];

    if use_f16 {
        let const_bytes_start = bitmap_bytes;
        let planes_start = const_bytes_start + const_count * 2;
        let p0 = &raw[planes_start..planes_start + total_nc_elems];
        let p1 = &raw[planes_start + total_nc_elems..planes_start + 2 * total_nc_elems];
        let mut c_idx = 0usize;
        let mut nc_idx = 0usize;
        for n in 0..n_neurons {
            if is_const[n] {
                let off = const_bytes_start + c_idx * 2;
                let h = u16::from_le_bytes([raw[off], raw[off + 1]]);
                let val = f16_bits_to_f32(h);
                for t in 0..ticks {
                    out_tn[t * n_neurons + n] = val;
                }
                c_idx += 1;
            } else {
                let base = nc_idx * ticks;
                for t in 0..ticks {
                    let cur = base + t;
                    let h = u16::from_le_bytes([p0[cur], p1[cur]]);
                    out_tn[t * n_neurons + n] = f16_bits_to_f32(h);
                }
                nc_idx += 1;
            }
        }
        return Ok(out_tn);
    }

    let const_bytes_start = bitmap_bytes;
    let planes_start = const_bytes_start + const_count * 4;
    let p0 = &raw[planes_start..planes_start + total_nc_elems];
    let p1 = &raw[planes_start + total_nc_elems..planes_start + 2 * total_nc_elems];
    let p2 = &raw[planes_start + 2 * total_nc_elems..planes_start + 3 * total_nc_elems];
    let p3 = &raw[planes_start + 3 * total_nc_elems..planes_start + 4 * total_nc_elems];

    let mut c_idx = 0usize;
    let mut nc_idx = 0usize;
    for n in 0..n_neurons {
        if is_const[n] {
            let off = const_bytes_start + c_idx * 4;
            let bits = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            let val = f32::from_bits(bits);
            for t in 0..ticks {
                out_tn[t * n_neurons + n] = val;
            }
            c_idx += 1;
        } else {
            let base = nc_idx * ticks;
            for t in 0..ticks {
                let cur = base + t;
                let bits = u32::from_le_bytes([p0[cur], p1[cur], p2[cur], p3[cur]]);
                out_tn[t * n_neurons + n] = f32::from_bits(bits);
            }
            nc_idx += 1;
        }
    }
    Ok(out_tn)
}

/// Compress sparse spikes `[t0, n0, t1, n1, ...]` via sorted linear-index delta varint + zstd.
pub fn compress_spikes(spikes_flat: &[i32], n_neurons: usize, zstd_level: i32) -> Result<Vec<u8>, String> {
    let n_spikes = spikes_flat.len() / 2;
    if n_spikes == 0 || n_neurons == 0 {
        return Ok(Vec::new());
    }
    let mut pairs: Vec<(i32, i32)> = Vec::with_capacity(n_spikes);
    for i in 0..n_spikes {
        pairs.push((spikes_flat[i * 2], spikes_flat[i * 2 + 1]));
    }
    // Preserve exact order if already sorted; sort only if out-of-order
    let mut sorted = true;
    for w in pairs.windows(2) {
        if w[1] < w[0] {
            sorted = false;
            break;
        }
    }
    if !sorted {
        pairs.sort_unstable();
    }

    let mut raw = Vec::with_capacity(8 + n_spikes * 2);
    write_leb128(n_spikes as u64, &mut raw);
    let mut prev = 0u64;
    let stride = n_neurons as u64;
    for (t, n) in pairs {
        let lin = (t.max(0) as u64) * stride + (n.max(0) as u64);
        let delta = lin.saturating_sub(prev);
        write_leb128(delta, &mut raw);
        prev = lin;
    }

    let comp = zstd::bulk::compress(&raw, zstd_level)
        .map_err(|e| format!("zstd spikes compress error: {}", e))?;
    let mut out = Vec::with_capacity(4 + comp.len());
    out.extend_from_slice(&(raw.len() as u32).to_le_bytes());
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Decompress sparse spikes back to flat `[t0, n0, t1, n1, ...]` `i32` vector.
pub fn decompress_spikes(compressed: &[u8], n_neurons: usize) -> Result<Vec<i32>, String> {
    if compressed.is_empty() || n_neurons == 0 {
        return Ok(Vec::new());
    }
    if compressed.len() < 4 {
        return Err("Corrupt compressed spikes: too short".to_string());
    }
    let raw_len = u32::from_le_bytes(compressed[0..4].try_into().unwrap()) as usize;
    let raw = zstd::bulk::decompress(&compressed[4..], raw_len)
        .map_err(|e| format!("zstd spikes decompress error: {}", e))?;

    let mut pos = 0usize;
    let n_spikes = read_leb128(&raw, &mut pos)? as usize;
    let mut out = Vec::with_capacity(n_spikes * 2);
    let mut prev = 0u64;
    let stride = n_neurons as u64;
    for _ in 0..n_spikes {
        let delta = read_leb128(&raw, &mut pos)?;
        let lin = prev + delta;
        prev = lin;
        let t = (lin / stride) as i32;
        let n = (lin % stride) as i32;
        out.push(t);
        out.push(n);
    }
    Ok(out)
}

pub fn compress_sample_frame(
    sample_idx: u32,
    label: i32,
    u_tn: &[f32],
    t_ref_tn: &[f32],
    fr_tn: &[f32],
    spikes_flat: &[i32],
    ticks: usize,
    n_neurons: usize,
    use_f16: bool,
    zstd_level: i32,
) -> Result<CompressedSampleFrame, String> {
    let u_comp = compress_channel(u_tn, ticks, n_neurons, use_f16, zstd_level)?;
    let t_ref_comp = compress_channel(t_ref_tn, ticks, n_neurons, use_f16, zstd_level)?;
    let fr_comp = compress_channel(fr_tn, ticks, n_neurons, use_f16, zstd_level)?;
    let spikes_comp = compress_spikes(spikes_flat, n_neurons, zstd_level)?;
    Ok(CompressedSampleFrame {
        sample_idx,
        label,
        u_comp,
        t_ref_comp,
        fr_comp,
        spikes_comp,
    })
}

pub struct PactFileWriter {
    file: BufWriter<File>,
    pub ticks: u32,
    pub num_neurons: u32,
    pub flags: u32,
    pub zstd_level: i32,
    pub metadata: PactMetadata,
    pub index: Vec<SampleIndexEntry>,
    pub write_pos: u64,
    closed: bool,
}

impl PactFileWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        ticks: u32,
        num_neurons: u32,
        use_f16: bool,
        zstd_level: i32,
        metadata: PactMetadata,
    ) -> Result<Self, String> {
        let file = File::create(path.as_ref())
            .map_err(|e| format!("Failed to create {:?}: {}", path.as_ref(), e))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let flags = if use_f16 { FLAG_DTYPE_F16 } else { 0 };
        let header = Self::encode_header(1, flags, ticks, num_neurons, 0, 0, 0, 0);
        writer.write_all(&header).map_err(|e| format!("Write header failed: {}", e))?;
        Ok(Self {
            file: writer,
            ticks,
            num_neurons,
            flags,
            zstd_level,
            metadata,
            index: Vec::new(),
            write_pos: PACT_HEADER_SIZE,
            closed: false,
        })
    }

    pub fn open_for_resume<P: AsRef<Path>>(
        path: P,
        truncate_to: usize,
        zstd_level: i32,
    ) -> Result<Self, String> {
        let reader = PactFileReader::open(path.as_ref())?;
        if truncate_to > reader.index.len() {
            return Err(format!(
                "truncate_to ({}) exceeds stored samples ({})",
                truncate_to,
                reader.index.len()
            ));
        }
        let trunc_offset = if truncate_to == reader.index.len() {
            reader.frames_end_offset()
        } else if truncate_to == 0 {
            PACT_HEADER_SIZE
        } else {
            reader.index[truncate_to].offset
        };
        let metadata = reader.metadata.clone();
        let ticks = reader.ticks;
        let num_neurons = reader.num_neurons;
        let flags = reader.flags;
        let mut index = reader.index;
        index.truncate(truncate_to);

        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.as_ref())
            .map_err(|e| format!("Failed to open {:?} for resume: {}", path.as_ref(), e))?;
        file.set_len(trunc_offset)
            .map_err(|e| format!("Failed to truncate file: {}", e))?;
        // Mark header index_offset = 0 until finalized
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Seek failed: {}", e))?;
        let header = Self::encode_header(1, flags, ticks, num_neurons, index.len() as u64, 0, 0, 0);
        file.write_all(&header)
            .map_err(|e| format!("Write header failed: {}", e))?;
        file.seek(SeekFrom::Start(trunc_offset))
            .map_err(|e| format!("Seek to end failed: {}", e))?;

        Ok(Self {
            file: BufWriter::with_capacity(256 * 1024, file),
            ticks,
            num_neurons,
            flags,
            zstd_level,
            metadata,
            index,
            write_pos: trunc_offset,
            closed: false,
        })
    }

    fn encode_header(
        version: u32,
        flags: u32,
        ticks: u32,
        num_neurons: u32,
        num_samples: u64,
        index_offset: u64,
        meta_offset: u64,
        meta_len: u64,
    ) -> [u8; 64] {
        let mut h = [0u8; 64];
        h[0..8].copy_from_slice(PACT_MAGIC);
        h[8..12].copy_from_slice(&version.to_le_bytes());
        h[12..16].copy_from_slice(&flags.to_le_bytes());
        h[16..20].copy_from_slice(&ticks.to_le_bytes());
        h[20..24].copy_from_slice(&num_neurons.to_le_bytes());
        h[24..32].copy_from_slice(&num_samples.to_le_bytes());
        h[32..40].copy_from_slice(&index_offset.to_le_bytes());
        h[40..48].copy_from_slice(&meta_offset.to_le_bytes());
        h[48..56].copy_from_slice(&meta_len.to_le_bytes());
        h
    }

    pub fn append_compressed_frame(&mut self, frame: &CompressedSampleFrame) -> Result<(), String> {
        if self.closed {
            return Err("PactFileWriter is closed".to_string());
        }
        let sidx = frame.sample_idx as usize;
        if sidx != self.index.len() {
            return Err(format!(
                "Out-of-order sample_idx {} (expected {})",
                sidx,
                self.index.len()
            ));
        }

        let frame_offset = self.write_pos;
        let payload_len =
            28 + frame.u_comp.len() + frame.t_ref_comp.len() + frame.fr_comp.len() + frame.spikes_comp.len();

        let mut hdr = [0u8; 28];
        hdr[0..4].copy_from_slice(FRAME_MAGIC);
        hdr[4..8].copy_from_slice(&frame.sample_idx.to_le_bytes());
        hdr[8..12].copy_from_slice(&frame.label.to_le_bytes());
        hdr[12..16].copy_from_slice(&(frame.u_comp.len() as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(frame.t_ref_comp.len() as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(frame.fr_comp.len() as u32).to_le_bytes());
        hdr[24..28].copy_from_slice(&(frame.spikes_comp.len() as u32).to_le_bytes());

        self.file.write_all(&hdr).map_err(|e| format!("Write frame hdr: {}", e))?;
        self.file.write_all(&frame.u_comp).map_err(|e| format!("Write u: {}", e))?;
        self.file.write_all(&frame.t_ref_comp).map_err(|e| format!("Write t_ref: {}", e))?;
        self.file.write_all(&frame.fr_comp).map_err(|e| format!("Write fr: {}", e))?;
        self.file.write_all(&frame.spikes_comp).map_err(|e| format!("Write spikes: {}", e))?;

        self.index.push(SampleIndexEntry {
            offset: frame_offset,
            byte_len: payload_len as u32,
            label: frame.label,
        });
        self.write_pos += payload_len as u64;
        Ok(())
    }

    pub fn append_sample(
        &mut self,
        sample_idx: u32,
        label: i32,
        u_tn: &[f32],
        t_ref_tn: &[f32],
        fr_tn: &[f32],
        spikes_flat: &[i32],
    ) -> Result<(), String> {
        let use_f16 = (self.flags & FLAG_DTYPE_F16) != 0;
        let frame = compress_sample_frame(
            sample_idx,
            label,
            u_tn,
            t_ref_tn,
            fr_tn,
            spikes_flat,
            self.ticks as usize,
            self.num_neurons as usize,
            use_f16,
            self.zstd_level,
        )?;
        self.append_compressed_frame(&frame)
    }

    pub fn finalize_footer(&mut self) -> Result<(), String> {
        if self.closed {
            return Ok(());
        }
        self.file.flush().map_err(|e| format!("Flush failed: {}", e))?;

        // Write index table + metadata at current write_pos (frames end), then seek back to write_pos
        // so further appends overwrite the footer cleanly if flushed mid-build!
        let inner = self.file.get_mut();
        inner.seek(SeekFrom::Start(self.write_pos))
            .map_err(|e| format!("Seek to footer failed: {}", e))?;

        let index_offset = self.write_pos;
        let mut footer = Vec::with_capacity(self.index.len() * 16 + 1024);
        for entry in &self.index {
            footer.extend_from_slice(&entry.offset.to_le_bytes());
            footer.extend_from_slice(&entry.byte_len.to_le_bytes());
            footer.extend_from_slice(&entry.label.to_le_bytes());
        }
        let meta_offset = index_offset + (self.index.len() as u64) * 16;
        let meta_json = serde_json::to_vec(&self.metadata)
            .map_err(|e| format!("Serialize metadata failed: {}", e))?;
        let meta_len = meta_json.len() as u64;
        footer.extend_from_slice(&meta_json);
        inner.write_all(&footer).map_err(|e| format!("Write footer failed: {}", e))?;

        let total_len = meta_offset + meta_len;
        inner.set_len(total_len).map_err(|e| format!("Truncate tail failed: {}", e))?;

        let header = Self::encode_header(
            1,
            self.flags,
            self.ticks,
            self.num_neurons,
            self.index.len() as u64,
            index_offset,
            meta_offset,
            meta_len,
        );
        inner.seek(SeekFrom::Start(0)).map_err(|e| format!("Seek header failed: {}", e))?;
        inner.write_all(&header).map_err(|e| format!("Write header failed: {}", e))?;
        inner.flush().map_err(|e| format!("Flush failed: {}", e))?;
        inner.seek(SeekFrom::Start(self.write_pos))
            .map_err(|e| format!("Restore seek failed: {}", e))?;
        Ok(())
    }

    pub fn close(&mut self) -> Result<(), String> {
        if !self.closed {
            self.finalize_footer()?;
            self.closed = true;
        }
        Ok(())
    }
}

impl Drop for PactFileWriter {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub struct PactFileReader {
    file: File,
    pub flags: u32,
    pub ticks: u32,
    pub num_neurons: u32,
    pub index: Vec<SampleIndexEntry>,
    pub metadata: PactMetadata,
}

impl PactFileReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open {:?}: {}", path.as_ref(), e))?;
        let mut hdr = [0u8; 64];
        file.read_exact(&mut hdr).map_err(|e| format!("Read header failed: {}", e))?;
        if &hdr[0..8] != PACT_MAGIC {
            return Err("Invalid PACT magic".to_string());
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if version != 1 {
            return Err(format!("Unsupported PACT version {}", version));
        }
        let flags = u32::from_le_bytes(hdr[12..16].try_into().unwrap());
        let ticks = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let num_neurons = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        let num_samples = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
        let index_offset = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let meta_offset = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
        let meta_len = u64::from_le_bytes(hdr[48..56].try_into().unwrap()) as usize;

        if index_offset == 0 || meta_offset == 0 {
            return Err("PACT file was not finalized cleanly".to_string());
        }

        let mut index = Vec::with_capacity(num_samples);
        file.seek(SeekFrom::Start(index_offset))
            .map_err(|e| format!("Seek index failed: {}", e))?;
        let mut idx_bytes = vec![0u8; num_samples * 16];
        file.read_exact(&mut idx_bytes)
            .map_err(|e| format!("Read index failed: {}", e))?;
        for i in 0..num_samples {
            let b = &idx_bytes[i * 16..(i + 1) * 16];
            let offset = u64::from_le_bytes(b[0..8].try_into().unwrap());
            let byte_len = u32::from_le_bytes(b[8..12].try_into().unwrap());
            let label = i32::from_le_bytes(b[12..16].try_into().unwrap());
            index.push(SampleIndexEntry { offset, byte_len, label });
        }

        file.seek(SeekFrom::Start(meta_offset))
            .map_err(|e| format!("Seek metadata failed: {}", e))?;
        let mut meta_bytes = vec![0u8; meta_len];
        file.read_exact(&mut meta_bytes)
            .map_err(|e| format!("Read metadata failed: {}", e))?;
        let metadata: PactMetadata = serde_json::from_slice(&meta_bytes)
            .map_err(|e| format!("Parse metadata failed: {}", e))?;

        Ok(Self {
            file,
            flags,
            ticks,
            num_neurons,
            index,
            metadata,
        })
    }

    pub fn frames_end_offset(&self) -> u64 {
        if let Some(last) = self.index.last() {
            last.offset + last.byte_len as u64
        } else {
            PACT_HEADER_SIZE
        }
    }

    #[inline]
    pub fn use_f16(&self) -> bool {
        (self.flags & FLAG_DTYPE_F16) != 0
    }

    pub fn read_raw_frame(&mut self, idx: usize) -> Result<Vec<u8>, String> {
        let entry = self.index.get(idx).ok_or_else(|| format!("Sample index {} out of range", idx))?;
        self.file.seek(SeekFrom::Start(entry.offset))
            .map_err(|e| format!("Seek frame failed: {}", e))?;
        let mut buf = vec![0u8; entry.byte_len as usize];
        self.file.read_exact(&mut buf)
            .map_err(|e| format!("Read frame failed: {}", e))?;
        Ok(buf)
    }

    pub fn read_sample(
        &mut self,
        idx: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>, i32), String> {
        let buf = self.read_raw_frame(idx)?;
        decode_raw_frame(&buf, self.ticks as usize, self.num_neurons as usize, self.use_f16())
    }
}

pub fn decode_raw_frame(
    buf: &[u8],
    ticks: usize,
    n_neurons: usize,
    use_f16: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>, i32), String> {
    if buf.len() < 28 || &buf[0..4] != FRAME_MAGIC {
        return Err("Corrupt sample frame header".to_string());
    }
    let label = i32::from_le_bytes(buf[8..12].try_into().unwrap());
    let u_len = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
    let tr_len = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
    let fr_len = u32::from_le_bytes(buf[20..24].try_into().unwrap()) as usize;
    let sp_len = u32::from_le_bytes(buf[24..28].try_into().unwrap()) as usize;

    let mut pos = 28usize;
    let u = decompress_channel(&buf[pos..pos + u_len], ticks, n_neurons, use_f16)?;
    pos += u_len;
    let t_ref = decompress_channel(&buf[pos..pos + tr_len], ticks, n_neurons, use_f16)?;
    pos += tr_len;
    let fr = decompress_channel(&buf[pos..pos + fr_len], ticks, n_neurons, use_f16)?;
    pos += fr_len;
    let spikes = decompress_spikes(&buf[pos..pos + sp_len], n_neurons)?;
    Ok((u, t_ref, fr, spikes, label))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lossless_roundtrip_and_f16() {
        let ticks = 25usize;
        let n = 16usize;
        let mut u = vec![0.0f32; ticks * n];
        for t in 0..ticks {
            for i in 0..n {
                // Keep some neurons constant, others varying
                u[t * n + i] = if i % 3 == 0 {
                    1.25
                } else {
                    ((t * 7 + i * 3) as f32) * 0.03125
                };
            }
        }
        let comp = compress_channel(&u, ticks, n, false, 3).unwrap();
        let dec = decompress_channel(&comp, ticks, n, false).unwrap();
        assert_eq!(u.len(), dec.len());
        for (a, b) in u.iter().zip(dec.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        let comp16 = compress_channel(&u, ticks, n, true, 3).unwrap();
        let dec16 = decompress_channel(&comp16, ticks, n, true).unwrap();
        for (a, b) in u.iter().zip(dec16.iter()) {
            assert!((a - b).abs() < 1e-2);
        }
    }

    #[test]
    fn test_spikes_roundtrip() {
        let spikes = vec![0i32, 3, 0, 12, 5, 1, 19, 15];
        let comp = compress_spikes(&spikes, 16, 3).unwrap();
        let dec = decompress_spikes(&comp, 16).unwrap();
        assert_eq!(spikes, dec);
    }
}
