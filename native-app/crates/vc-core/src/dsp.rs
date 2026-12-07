use std::collections::HashMap;
use std::f32::consts::PI;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use serde::Deserialize;

pub const SR_16K: u32 = 16000;
pub const SR_OUT: u32 = 44100;

#[derive(Debug, Clone, Deserialize)]
pub struct MelBankEntry {
    pub rows: usize,
    pub cols: usize,
    #[serde(rename = "offsetFloats")]
    pub offset_floats: usize,
    #[serde(rename = "lengthFloats")]
    pub length_floats: usize,
}

#[derive(Debug, Clone)]
pub struct SparseBank {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
    pub starts: Vec<usize>,
    pub ends: Vec<usize>,
}

impl SparseBank {
    pub fn from_dense(data: &[f32], rows: usize, cols: usize) -> Self {
        let mut starts = vec![0usize; rows];
        let mut ends = vec![0usize; rows];
        for m in 0..rows {
            let off = m * cols;
            let mut s = 0usize;
            while s < cols && data[off + s] == 0.0 {
                s += 1;
            }
            let mut e = cols.saturating_sub(1);
            while e > s && data[off + e] == 0.0 {
                e -= 1;
            }
            starts[m] = s;
            ends[m] = if s < cols { e } else { 0 };
        }
        Self {
            rows,
            cols,
            data: data.to_vec(),
            starts,
            ends,
        }
    }

    #[inline]
    pub fn dot_row(&self, m: usize, vec: &[f32]) -> f32 {
        let s = self.starts[m];
        let e = self.ends[m];
        if s >= self.cols || e < s {
            return 0.0;
        }
        let off = m * self.cols;
        let mut acc = 0.0f32;
        for k in s..=e {
            acc += self.data[off + k] * vec[k];
        }
        acc
    }
}

pub struct DspContext {
    pub whisper_bank: SparseBank,
    pub kaldi_bank: SparseBank,
    pub bigvgan_bank: SparseBank,
    pub fcpe_bank: Option<SparseBank>,
    hann400: Vec<f32>,
    hann1024: Vec<f32>,
    hann2048: Vec<f32>,
    povey400: Vec<f32>,
    // Exact 400-point (16 x 25) Cooley-Tukey FFT tables for Whisper
    w_d25_cos: Vec<f32>,
    w_d25_sin: Vec<f32>,
    w_tw_cos: Vec<f32>,
    w_tw_sin: Vec<f32>,
    w_d16_cos: Vec<f32>,
    w_d16_sin: Vec<f32>,
    fft512: Arc<dyn Fft<f32>>,
    fft1024: Arc<dyn Fft<f32>>,
    fft2048: Arc<dyn Fft<f32>>,
}

impl DspContext {
    pub fn new(
        banks_meta: &HashMap<String, MelBankEntry>,
        banks_bin: &[f32],
        fcpe_bin: Option<&[f32]>,
    ) -> anyhow::Result<Self> {
        let get_sparse = |name: &str| -> anyhow::Result<SparseBank> {
            let m = banks_meta
                .get(name)
                .ok_or_else(|| anyhow::anyhow!("Missing mel bank '{}'", name))?;
            let slice = &banks_bin[m.offset_floats..m.offset_floats + m.length_floats];
            Ok(SparseBank::from_dense(slice, m.rows, m.cols))
        };

        let whisper_bank = get_sparse("whisper")?;
        let kaldi_bank = get_sparse("kaldi")?;
        let bigvgan_bank = get_sparse("bigvgan")?;
        let fcpe_bank = fcpe_bin.map(|b| SparseBank::from_dense(b, 128, 513));

        let mut w_d25_cos = vec![0.0f32; 25 * 25];
        let mut w_d25_sin = vec![0.0f32; 25 * 25];
        for k in 0..25 {
            for n in 0..25 {
                let ang = -2.0 * PI * (k * n) as f32 / 25.0;
                w_d25_cos[k * 25 + n] = ang.cos();
                w_d25_sin[k * 25 + n] = ang.sin();
            }
        }
        let mut w_tw_cos = vec![0.0f32; 400];
        let mut w_tw_sin = vec![0.0f32; 400];
        for k2 in 0..25 {
            for n1 in 0..16 {
                let ang = -2.0 * PI * (k2 * n1) as f32 / 400.0;
                w_tw_cos[k2 * 16 + n1] = ang.cos();
                w_tw_sin[k2 * 16 + n1] = ang.sin();
            }
        }
        let mut w_d16_cos = vec![0.0f32; 16 * 16];
        let mut w_d16_sin = vec![0.0f32; 16 * 16];
        for k in 0..16 {
            for n in 0..16 {
                let ang = -2.0 * PI * (k * n) as f32 / 16.0;
                w_d16_cos[k * 16 + n] = ang.cos();
                w_d16_sin[k * 16 + n] = ang.sin();
            }
        }

        let mut povey400 = vec![0.0f32; 400];
        for i in 0..400 {
            povey400[i] = (0.5 - 0.5 * (2.0 * PI * i as f32 / 399.0).cos()).powf(0.85);
        }

        let mut planner = FftPlanner::<f32>::new();
        let fft512 = planner.plan_fft_forward(512);
        let fft1024 = planner.plan_fft_forward(1024);
        let fft2048 = planner.plan_fft_forward(2048);

        Ok(Self {
            whisper_bank,
            kaldi_bank,
            bigvgan_bank,
            fcpe_bank,
            hann400: periodic_hann(400),
            hann1024: periodic_hann(1024),
            hann2048: periodic_hann(2048),
            povey400,
            w_d25_cos,
            w_d25_sin,
            w_tw_cos,
            w_tw_sin,
            w_d16_cos,
            w_d16_sin,
            fft512,
            fft1024,
            fft2048,
        })
    }

    pub fn compute_whisper_features(&self, wav16: &[f32], target_frames: usize) -> Vec<f32> {
        let n_fft = 400usize;
        let hop = 160usize;
        let n_frames = target_frames.clamp(150, 3000);
        let max_len = n_frames * hop;
        let active_len = wav16.len().min(max_len);
        let mut padded_sig = vec![0.0f32; max_len];
        padded_sig[..active_len].copy_from_slice(&wav16[..active_len]);

        let sig = reflect_pad(&padded_sig, 200, 200);
        let mut out = vec![0.0f32; 80 * n_frames];
        let active_frames = n_frames.min((active_len + hop - 1) / hop);

        let mut frame = [0.0f32; 400];
        let mut t_re = [0.0f32; 400];
        let mut t_im = [0.0f32; 400];
        let mut pow = [0.0f32; 201];

        let mut global_max = -1e9f32;
        for t in 0..active_frames {
            let off = t * hop;
            for n in 0..n_fft {
                frame[n] = sig[off + n] * self.hann400[n];
            }
            for n1 in 0..16 {
                let mut s0 = 0.0f32;
                for n2 in 0..25 {
                    s0 += frame[n2 * 16 + n1];
                }
                t_re[n1] = s0;
                t_im[n1] = 0.0;
                for k2 in 1..=12 {
                    let b = k2 * 25;
                    let mut re = 0.0f32;
                    let mut im = 0.0f32;
                    for n2 in 0..25 {
                        let v = frame[n2 * 16 + n1];
                        re += v * self.w_d25_cos[b + n2];
                        im += v * self.w_d25_sin[b + n2];
                    }
                    let tw_idx = k2 * 16 + n1;
                    let tc = self.w_tw_cos[tw_idx];
                    let ts = self.w_tw_sin[tw_idx];
                    t_re[tw_idx] = re * tc - im * ts;
                    t_im[tw_idx] = re * ts + im * tc;
                    let twc_idx = (25 - k2) * 16 + n1;
                    let tcc = self.w_tw_cos[twc_idx];
                    let tsc = self.w_tw_sin[twc_idx];
                    t_re[twc_idx] = re * tcc + im * tsc;
                    t_im[twc_idx] = re * tsc - im * tcc;
                }
            }
            for k2 in 0..25 {
                let row = k2 * 16;
                let k1_max = if k2 == 0 { 8 } else { 7 };
                for k1 in 0..=k1_max {
                    let d_off = k1 * 16;
                    let mut re = 0.0f32;
                    let mut im = 0.0f32;
                    for n1 in 0..16 {
                        let xr = t_re[row + n1];
                        let xi = t_im[row + n1];
                        let c = self.w_d16_cos[d_off + n1];
                        let s = self.w_d16_sin[d_off + n1];
                        re += xr * c - xi * s;
                        im += xr * s + xi * c;
                    }
                    pow[25 * k1 + k2] = re * re + im * im;
                }
            }
            for m in 0..80 {
                let acc = self.whisper_bank.dot_row(m, &pow);
                let v = acc.max(1e-10).log10();
                out[m * n_frames + t] = v;
                if v > global_max {
                    global_max = v;
                }
            }
        }

        let floor_val = global_max - 8.0;
        let pad_val = (floor_val + 4.0) / 4.0;
        for m in 0..80 {
            let row = m * n_frames;
            for t in 0..active_frames {
                let clamped = out[row + t].max(floor_val);
                out[row + t] = (clamped + 4.0) / 4.0;
            }
            for t in active_frames..n_frames {
                out[row + t] = pad_val;
            }
        }
        out
    }

    pub fn compute_kaldi_fbank(&self, wav16: &[f32]) -> (Vec<f32>, usize) {
        let frame_len = 400usize;
        let frame_shift = 160usize;
        let n_fft = 512usize;
        let n_freq = 257usize;
        let num_frames = if wav16.len() >= frame_len {
            1 + (wav16.len() - frame_len) / frame_shift
        } else {
            1
        };

        let mut out = vec![0.0f32; num_frames * 80];
        let mut col_means = [0.0f32; 80];
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let mut pow = [0.0f32; 257];
        let mut tmp = [0.0f32; 400];

        for t in 0..num_frames {
            let off = t * frame_shift;
            let mut mean = 0.0f32;
            for i in 0..frame_len {
                let s = if off + i < wav16.len() { wav16[off + i] } else { 0.0 };
                tmp[i] = s;
                mean += s;
            }
            mean /= frame_len as f32;
            for s in &mut tmp {
                *s -= mean;
            }
            for c in &mut buf {
                *c = Complex::new(0.0, 0.0);
            }
            buf[0].re = (tmp[0] - 0.97 * tmp[0]) * self.povey400[0];
            for i in 1..frame_len {
                buf[i].re = (tmp[i] - 0.97 * tmp[i - 1]) * self.povey400[i];
            }
            self.fft512.process(&mut buf);
            for k in 0..n_freq {
                pow[k] = buf[k].re * buf[k].re + buf[k].im * buf[k].im;
            }
            for m in 0..80 {
                let acc = self.kaldi_bank.dot_row(m, &pow);
                let v = acc.max(1.1920929e-7).ln();
                out[t * 80 + m] = v;
                col_means[m] += v;
            }
        }
        for m in 0..80 {
            col_means[m] /= num_frames as f32;
        }
        for t in 0..num_frames {
            let row = t * 80;
            for m in 0..80 {
                out[row + m] -= col_means[m];
            }
        }
        (out, num_frames)
    }

    pub fn compute_bigvgan_mel(&self, wav44: &[f32]) -> (Vec<f32>, usize) {
        let n_fft = 2048usize;
        let hop = 512usize;
        let n_freq = 1025usize;
        let pad = (n_fft - hop) / 2; // 768
        let sig = reflect_pad(wav44, pad, pad);
        let n_frames = if sig.len() >= n_fft {
            (sig.len() - n_fft) / hop + 1
        } else {
            1
        };
        let mut out = vec![0.0f32; 128 * n_frames];
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let mut mag = vec![0.0f32; n_freq];

        for t in 0..n_frames {
            let off = t * hop;
            for n in 0..n_fft {
                buf[n] = Complex::new(sig[off + n] * self.hann2048[n], 0.0);
            }
            self.fft2048.process(&mut buf);
            for k in 0..n_freq {
                mag[k] = (buf[k].re * buf[k].re + buf[k].im * buf[k].im + 1e-9).sqrt();
            }
            for m in 0..128 {
                let acc = self.bigvgan_bank.dot_row(m, &mag);
                out[m * n_frames + t] = acc.max(1e-5).ln();
            }
        }
        (out, n_frames)
    }

    pub fn compute_fcpe_mel(&self, wav16: &[f32]) -> Option<(Vec<f32>, usize)> {
        let bank = self.fcpe_bank.as_ref()?;
        let n_fft = 1024usize;
        let hop = 160usize;
        let n_freq = 513usize;
        let sig = reflect_pad(wav16, 512, 512);
        let n_frames = if sig.len() >= n_fft {
            (sig.len() - n_fft) / hop + 1
        } else {
            1
        };
        let mut out = vec![0.0f32; n_frames * 128];
        let mut buf = vec![Complex::new(0.0f32, 0.0f32); n_fft];
        let mut mag = [0.0f32; 513];

        for t in 0..n_frames {
            let off = t * hop;
            for n in 0..n_fft {
                buf[n] = Complex::new(sig[off + n] * self.hann1024[n], 0.0);
            }
            self.fft1024.process(&mut buf);
            for k in 0..n_freq {
                mag[k] = (buf[k].re * buf[k].re + buf[k].im * buf[k].im + 1e-9).sqrt();
            }
            let row_out = t * 128;
            for m in 0..128 {
                let acc = bank.dot_row(m, &mag);
                out[row_out + m] = acc.max(1e-5).ln();
            }
        }
        Some((out, n_frames))
    }
}

pub fn periodic_hann(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * i as f32 / n as f32).cos()))
        .collect()
}

pub fn reflect_pad(sig: &[f32], pad_left: usize, pad_right: usize) -> Vec<f32> {
    let n = sig.len();
    let mut out = vec![0.0f32; pad_left + n + pad_right];
    if n == 0 {
        return out;
    }
    for i in 0..pad_left {
        let mut idx = (pad_left - i) as isize;
        while idx < 0 || idx >= n as isize {
            if idx < 0 {
                idx = -idx;
            }
            if idx >= n as isize {
                idx = 2 * (n as isize) - 2 - idx;
            }
            if n == 1 {
                idx = 0;
                break;
            }
        }
        out[i] = sig[idx as usize];
    }
    out[pad_left..pad_left + n].copy_from_slice(sig);
    for i in 0..pad_right {
        let mut idx = (n as isize) - 2 - (i as isize);
        while idx < 0 || idx >= n as isize {
            if idx < 0 {
                idx = -idx;
            }
            if idx >= n as isize {
                idx = 2 * (n as isize) - 2 - idx;
            }
            if n == 1 {
                idx = 0;
                break;
            }
        }
        out[pad_left + n + i] = sig[idx as usize];
    }
    out
}

pub fn resample_linear(audio: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if src_rate == dst_rate || audio.is_empty() {
        return audio.to_vec();
    }
    let dst_len = (((audio.len() as f64) * (dst_rate as f64) / (src_rate as f64)).round() as usize)
        .max(1);
    let mut out = vec![0.0f32; dst_len];
    let ratio = src_rate as f64 / dst_rate as f64;
    let last = audio.len() - 1;
    for i in 0..dst_len {
        let pos = i as f64 * ratio;
        let i0 = (pos.floor() as usize).min(last);
        let i1 = (i0 + 1).min(last);
        let frac = (pos - i0 as f64) as f32;
        out[i] = audio[i0] * (1.0 - frac) + audio[i1] * frac;
    }
    out
}

pub fn resample_44_to_16_fast(src44: &[f32]) -> Vec<f32> {
    let n = src44.len();
    if n == 0 {
        return Vec::new();
    }
    let dst_len = (((n as f64) * (SR_16K as f64) / (SR_OUT as f64)).round() as usize).max(1);
    let mut out = vec![0.0f32; dst_len];
    let ratio = SR_OUT as f64 / SR_16K as f64;
    let last = n - 1;
    for i in 0..dst_len {
        let center = i as f64 * ratio;
        let idx = center.floor() as usize;
        let frac = (center - idx as f64) as f32;
        let s0 = src44[idx.saturating_sub(1).min(last)];
        let s1 = src44[idx.min(last)];
        let s2 = src44[(idx + 1).min(last)];
        let s3 = src44[(idx + 2).min(last)];
        let a = 0.25 * s0 + 0.5 * s1 + 0.25 * s2;
        let b = 0.25 * s1 + 0.5 * s2 + 0.25 * s3;
        out[i] = a + (b - a) * frac;
    }
    out
}

pub fn decode_fcpe_f0(logits: &[f32], n_frames: usize, threshold: f32) -> Vec<f32> {
    let n_bins = 360usize;
    let c_min = 2051.148681640625f64;
    let c_step = (9151.2890625f64 - c_min) / 359.0;
    let mut f0 = vec![0.0f32; n_frames];
    for t in 0..n_frames {
        let base = t * n_bins;
        let mut max_val = -1e9f32;
        let mut max_idx = 0usize;
        for i in 0..n_bins {
            let v = logits[base + i];
            if v > max_val {
                max_val = v;
                max_idx = i;
            }
        }
        if max_val <= threshold {
            continue;
        }
        let s0 = max_idx.saturating_sub(4);
        let s1 = (max_idx + 5).min(n_bins);
        let mut prod = 0.0f64;
        let mut wsum = 0.0f64;
        for i in s0..s1 {
            let w = logits[base + i].max(0.0) as f64;
            prod += w * (c_min + i as f64 * c_step);
            wsum += w;
        }
        let cents = if wsum > 0.0 {
            prod / wsum
        } else {
            c_min + max_idx as f64 * c_step
        };
        f0[t] = (10.0 * (2.0f64).powf(cents / 1200.0)) as f32;
    }
    f0
}

pub fn compute_yin_f0(wav16: &[f32]) -> Vec<f32> {
    let sr = SR_16K as f32;
    let win = 400usize;
    let hop = 160usize;
    let min_tau = 21usize;
    let max_tau = 213usize;
    let n_lags = max_tau - min_tau + 1;
    let n_frames = if wav16.len() >= win {
        1 + (wav16.len() - win) / hop
    } else {
        1
    };
    let pad_left = win >> 1;
    let mut padded = vec![0.0f32; wav16.len() + pad_left + (win >> 1) + max_tau];
    padded[pad_left..pad_left + wav16.len()].copy_from_slice(wav16);

    let mut cmnd = vec![0.0f32; n_lags];
    let mut raw_f0 = vec![0.0f32; n_frames];

    for t in 0..n_frames {
        let ref_start = t * hop + max_tau;
        let mut energy = 0.0f32;
        for j in 0..win {
            let v = padded[ref_start + j];
            energy += v * v;
        }
        if (energy / win as f32 + 1e-12).sqrt() < 0.005 {
            continue;
        }
        let mut cum = 0.0f32;
        let mut first_dip: Option<usize> = None;
        let mut min_idx = 0usize;
        let mut min_val = 1e9f32;
        for k in 0..n_lags {
            let tau = min_tau + k;
            let lag_start = ref_start - tau;
            let mut sum_sq = 0.0f32;
            for j in 0..win {
                let diff = padded[ref_start + j] - padded[lag_start + j];
                sum_sq += diff * diff;
            }
            cum += sum_sq;
            let c_val = (sum_sq * (k + 1) as f32) / (cum + 1e-8);
            cmnd[k] = c_val;
            if c_val < min_val {
                min_val = c_val;
                min_idx = k;
            }
        }
        for k in 1..n_lags - 1 {
            if cmnd[k] < 0.22 && cmnd[k] <= cmnd[k - 1] && cmnd[k] <= cmnd[k + 1] {
                first_dip = Some(k);
                break;
            }
        }
        let idx = first_dip.unwrap_or(min_idx);
        if cmnd[idx] > 0.35 {
            continue;
        }
        let mut delta = 0.0f32;
        if idx > 0 && idx < n_lags - 1 {
            let denom = 2.0 * (cmnd[idx - 1] - 2.0 * cmnd[idx] + cmnd[idx + 1]);
            if denom.abs() > 1e-6 {
                delta = ((cmnd[idx - 1] - cmnd[idx + 1]) / denom).clamp(-0.5, 0.5);
            }
        }
        raw_f0[t] = sr / (min_tau as f32 + idx as f32 + delta);
    }

    let mut out = raw_f0.clone();
    for t in 1..n_frames.saturating_sub(1) {
        let mut vals = [0.0f32; 3];
        let mut cnt = 0usize;
        if raw_f0[t - 1] > 0.0 {
            vals[cnt] = raw_f0[t - 1];
            cnt += 1;
        }
        if raw_f0[t] > 0.0 {
            vals[cnt] = raw_f0[t];
            cnt += 1;
        }
        if raw_f0[t + 1] > 0.0 {
            vals[cnt] = raw_f0[t + 1];
            cnt += 1;
        }
        if cnt >= 2 {
            vals[..cnt].sort_by(|a, b| a.total_cmp(b));
            out[t] = vals[cnt >> 1];
        }
    }
    out
}

pub fn pick_best_reference_segment<'a>(
    audio: &'a [f32],
    sample_rate: u32,
    max_sec: f32,
    focus_sec: f32,
) -> &'a [f32] {
    let n = audio.len();
    let max_len = (sample_rate as f32 * max_sec).round() as usize;
    let focus_len = (sample_rate as f32 * focus_sec).round() as usize;
    if n <= focus_len {
        return audio;
    }
    let hop = ((sample_rate as f32 * 0.02).round() as usize).max(1);
    let n_frames = n / hop;
    let focus_f = (focus_len / hop).max(1);
    let max_f = n_frames.min(focus_f.max(max_len / hop));
    if n_frames <= focus_f {
        return &audio[..n.min(max_len)];
    }

    let mut rms = vec![0.0f32; n_frames];
    for f in 0..n_frames {
        let off = f * hop;
        let mut sq = 0.0f32;
        for i in 0..hop {
            let v = audio[off + i];
            sq += v * v;
        }
        rms[f] = (sq / hop as f32 + 1e-12).sqrt();
    }

    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p95 = sorted[((n_frames as f32 * 0.95) as usize).min(n_frames - 1)];
    if p95 < 1e-4 {
        return &audio[..n.min(max_len)];
    }

    let thr = 0.01f32.max(p95 * 0.12);
    let mut cs_act = vec![0.0f32; n_frames + 1];
    let mut cs_rms = vec![0.0f32; n_frames + 1];
    for f in 0..n_frames {
        cs_act[f + 1] = cs_act[f] + if rms[f] >= thr { 1.0 } else { 0.0 };
        cs_rms[f + 1] = cs_rms[f] + rms[f];
    }

    let cand_end_f = if n_frames > max_f {
        n_frames - max_f
    } else {
        n_frames - focus_f
    };
    let mut best_f = 0usize;
    let mut best_score = -1e9f32;
    let inv_p95 = 1.0 / (p95 + 1e-6);

    for f in 0..=cand_end_f {
        let act_focus = (cs_act[f + focus_f] - cs_act[f]) / focus_f as f32;
        let end_max = n_frames.min(f + max_f);
        let act_max = (cs_act[end_max] - cs_act[f]) / (end_max - f).max(1) as f32;
        let mean_rms_focus = (cs_rms[f + focus_f] - cs_rms[f]) / focus_f as f32;

        let tail_start = f.max(f + focus_f - 3);
        let tail_sum: f32 = rms[tail_start..f + focus_f].iter().sum();
        let tail_bonus = if tail_sum / ((f + focus_f - tail_start).max(1) as f32) < thr {
            0.06
        } else {
            0.0
        };

        let head_end = n_frames.min(f + 3);
        let head_sum: f32 = rms[f..head_end].iter().sum();
        let head_bonus = if head_sum / ((head_end - f).max(1) as f32) >= thr {
            0.03
        } else {
            0.0
        };

        let score = 0.70 * act_focus
            + 0.25 * act_max
            + 0.05 * (mean_rms_focus * inv_p95).min(1.0)
            + tail_bonus
            + head_bonus;
        if score > best_score {
            best_score = score;
            best_f = f;
        }
    }

    let start = best_f * hop;
    let end = n.min(start + max_len);
    &audio[start..end]
}

pub fn compute_feature_stats(
    data: &[f32],
    frames: usize,
    dim: usize,
    wav16: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>) {
    let mut mean = vec![0.0f32; dim];
    let mut std = vec![0.0f32; dim];
    if frames == 0 {
        std.fill(1.0);
        return (mean, std);
    }

    let mut active_mask: Option<Vec<bool>> = None;
    let mut active_count = frames;
    if let Some(w) = wav16 {
        if w.len() >= 320 {
            let hop = 320usize;
            let mut rms = vec![0.0f32; frames];
            let mut max_rms = 0.0f32;
            for t in 0..frames {
                let s = t * hop;
                let e = w.len().min(s + hop);
                if e <= s {
                    continue;
                }
                let sq: f32 = w[s..e].iter().map(|v| v * v).sum();
                let r = (sq / (e - s) as f32).sqrt();
                rms[t] = r;
                if r > max_rms {
                    max_rms = r;
                }
            }
            let thr = 0.008f32.max(max_rms * 0.12);
            let mut mask = vec![false; frames];
            let mut cnt = 0usize;
            for t in 0..frames {
                if rms[t] > thr {
                    mask[t] = true;
                    cnt += 1;
                }
            }
            if cnt >= 10 {
                active_mask = Some(mask);
                active_count = cnt;
            }
        }
    }

    for t in 0..frames {
        if let Some(ref mask) = active_mask {
            if !mask[t] {
                continue;
            }
        }
        let off = t * dim;
        for d in 0..dim {
            mean[d] += data[off + d];
        }
    }
    for d in 0..dim {
        mean[d] /= active_count as f32;
    }
    for t in 0..frames {
        if let Some(ref mask) = active_mask {
            if !mask[t] {
                continue;
            }
        }
        let off = t * dim;
        for d in 0..dim {
            let diff = data[off + d] - mean[d];
            std[d] += diff * diff;
        }
    }
    for d in 0..dim {
        std[d] = (std[d] / active_count as f32).sqrt() + 1e-5;
    }
    (mean, std)
}

pub fn apply_soft_adain(
    data: &[f32],
    frames: usize,
    dim: usize,
    wav16: &[f32],
    m_ori: &[f32],
    s_ori: &[f32],
    ema_mean: &mut Option<Vec<f32>>,
    ema_std: &mut Option<Vec<f32>>,
    use_stream_ema: bool,
    strength: f32,
) -> Vec<f32> {
    if frames <= 1 || strength <= 0.0 {
        return data.to_vec();
    }
    let (mut m_src, mut s_src) = compute_feature_stats(data, frames, dim, Some(wav16));
    if use_stream_ema {
        match (ema_mean.as_mut(), ema_std.as_mut()) {
            (Some(em), Some(es)) if em.len() == dim && es.len() == dim => {
                for d in 0..dim {
                    em[d] = 0.75 * em[d] + 0.25 * m_src[d];
                    es[d] = 0.75 * es[d] + 0.25 * s_src[d];
                }
                m_src = em.clone();
                s_src = es.clone();
            }
            _ => {
                *ema_mean = Some(m_src.clone());
                *ema_std = Some(s_src.clone());
            }
        }
    }

    let hop = 320usize;
    let mut out = vec![0.0f32; data.len()];
    for t in 0..frames {
        let mut gate = 1.0f32;
        if wav16.len() >= hop {
            let s = t * hop;
            let e = wav16.len().min(s + hop);
            let rms = if e > s {
                let sq: f32 = wav16[s..e].iter().map(|v| v * v).sum();
                (sq / (e - s) as f32).sqrt()
            } else {
                0.0
            };
            gate = ((rms - 0.006) / 0.012).clamp(0.0, 1.0);
        }
        let alpha = strength * gate;
        let off = t * dim;
        if alpha <= 1e-6 {
            out[off..off + dim].copy_from_slice(&data[off..off + dim]);
        } else {
            for d in 0..dim {
                let adain_val = ((data[off + d] - m_src[d]) / s_src[d]) * s_ori[d] + m_ori[d];
                out[off + d] = data[off + d] * (1.0 - alpha) + adain_val * alpha;
            }
        }
    }
    out
}

pub fn compute_smooth_env(wav: &[f32], n_frames: usize, hop: usize, radius: usize) -> Vec<f32> {
    let mut raw = vec![0.0f32; n_frames];
    for f in 0..n_frames {
        let s = f * hop;
        let e = wav.len().min(s + hop);
        if e <= s {
            continue;
        }
        let sq: f32 = wav[s..e].iter().map(|v| v * v).sum();
        raw[f] = (sq / (e - s) as f32).sqrt();
    }
    let mut smooth = vec![0.0f32; n_frames];
    for f in 0..n_frames {
        let a = f.saturating_sub(radius);
        let b = (n_frames - 1).min(f + radius);
        let acc: f32 = raw[a..=b].iter().sum();
        smooth[f] = acc / (b - a + 1) as f32;
    }
    smooth
}

pub fn apply_envelope_match(out: &mut [f32], src_env: &[f32], start_frame: usize) {
    let hop = 512usize;
    let n_frames = (out.len() + hop - 1) / hop;
    if n_frames == 0 || src_env.is_empty() {
        return;
    }
    let out_env = compute_smooth_env(out, n_frames, hop, 10);
    let mut gains = vec![1.0f32; n_frames];
    for f in 0..n_frames {
        let s_idx = (src_env.len() - 1).min(start_frame + f);
        let s_rms = src_env[s_idx];
        let o_rms = out_env[f];
        gains[f] = if s_rms < 0.003 {
            0.0
        } else if o_rms < 0.015 {
            1.0
        } else {
            (s_rms / o_rms).min(1.0)
        };
    }
    for f in 0..n_frames {
        let g0 = gains[f];
        let g1 = if f + 1 < n_frames { gains[f + 1] } else { g0 };
        let s = f * hop;
        let e = out.len().min(s + hop);
        let len = e - s;
        for i in 0..len {
            let t = i as f32 / len as f32;
            out[s + i] *= g0 + (g1 - g0) * t;
        }
    }
}

pub fn make_mulberry32_randn(seed: u32, len: usize) -> Vec<f32> {
    let mut a = seed;
    let mut next_u = || -> f64 {
        a = a.wrapping_add(0x6d2b79f5);
        let mut t = (a ^ (a >> 15)).wrapping_mul(1 | a);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        ((t ^ (t >> 14)) as f64) / 4294967296.0
    };
    let mut out = vec![0.0f32; len];
    for v in &mut out {
        let u1 = next_u().max(1e-12);
        let u2 = next_u();
        *v = ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32;
    }
    out
}

pub fn compute_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sq: f32 = samples.iter().map(|v| v * v).sum();
    (sq / samples.len() as f32).sqrt()
}

pub fn generate_synthetic_reference(seconds: f32, base_hz: f32, sr: u32) -> Vec<f32> {
    let len = (sr as f32 * seconds) as usize;
    let mut out = vec![0.0f32; len];
    for i in 0..len {
        let t = i as f32 / sr as f32;
        let vibrato = 1.0 + 0.015 * (2.0 * PI * 5.2 * t).sin();
        let f = base_hz * vibrato;
        let env = 0.5 + 0.5 * (2.0 * PI * 1.4 * t).sin();
        let wave = 0.55 * (2.0 * PI * f * t).sin()
            + 0.28 * (2.0 * PI * 2.0 * f * t).sin()
            + 0.16 * (2.0 * PI * 3.0 * f * t).sin()
            + 0.09 * (2.0 * PI * 4.0 * f * t).sin();
        out[i] = 0.35 * env * wave;
    }
    out
}
