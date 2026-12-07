use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ort::environment::Environment;
use ort::ep;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::dsp::{
    apply_envelope_match, apply_soft_adain, compute_feature_stats, compute_rms, compute_smooth_env,
    compute_yin_f0, decode_fcpe_f0, make_mulberry32_randn, pick_best_reference_segment,
    resample_44_to_16_fast, resample_linear, DspContext, MelBankEntry, SR_16K, SR_OUT,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReferenceData {
    pub label: String,
    pub mel2: Vec<f32>,
    pub t_prompt: usize,
    pub style2: Vec<f32>,
    pub prompt_cond: Vec<f32>,
    pub s_ori_mean: Vec<f32>,
    pub s_ori_std: Vec<f32>,
    pub seconds: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReferenceSummary {
    pub label: String,
    pub seconds: f32,
    pub frames: usize,
    pub build_ms: f64,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChunkTimings {
    pub whisper_ms: f64,
    pub f0_ms: f64,
    pub dit_ms: f64,
    pub bigvgan_ms: f64,
}

#[derive(Debug, Clone)]
pub struct ConvertResult {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub elapsed_ms: f64,
    pub timings: ChunkTimings,
    pub rms: f32,
    pub peak: f32,
    pub skipped_silence: bool,
}

struct DitShapeCache {
    cat_cond: Vec<f32>,
    base_x: Vec<f32>,
    x_buf: Vec<f32>,
    prompt_x: Vec<f32>,
    vc_target: Vec<f32>,
}

pub struct SeedVcEngine {
    env: Environment,
    model_dir: PathBuf,
    backend_label: String,
    dsp: DspContext,
    sess_whisper: Option<Session>,
    sess_fcpe: Option<Session>,
    sess_lr: Option<Session>,
    sess_dit: Option<Session>,
    sess_bigvgan: Option<Session>,
    reference: Option<ReferenceData>,
    dit_cache: HashMap<(usize, usize), DitShapeCache>,

    // Streaming state (L72/C40/R8 -> W150 bucket for Whisper, L48/C40/R8 = 96fr for DiT/BigVGAN)
    pub stream_whisper_ctx_samples: usize,
    pub stream_ctx_samples: usize,
    pub stream_chunk_samples: usize,
    pub stream_right_samples: usize,
    pub stream_xfade_samples: usize,
    stream_left_ctx: Vec<f32>,
    stream_prev_tail: Option<Vec<f32>>,
    stream_ada_mean: Option<Vec<f32>>,
    stream_ada_std: Option<Vec<f32>>,
}

impl SeedVcEngine {
    pub fn load(model_dir: &Path) -> anyhow::Result<Self> {
        let env = ort::init()
            .build()
            .map_err(|e| anyhow::anyhow!("ORT init failed: {e}"))?;
        let meta_str = fs::read_to_string(model_dir.join("mel_banks.json"))?;
        let banks_meta: HashMap<String, MelBankEntry> = serde_json::from_str(&meta_str)?;
        let bin_bytes = fs::read(model_dir.join("mel_banks.bin"))?;
        let banks_bin = bytes_to_f32(&bin_bytes);
        let fcpe_path = model_dir.join("fcpe_mel_128x513.bin");
        let fcpe_bin = if fcpe_path.exists() {
            Some(bytes_to_f32(&fs::read(fcpe_path)?))
        } else {
            None
        };
        let dsp = DspContext::new(&banks_meta, &banks_bin, fcpe_bin.as_deref())?;

        let backend_label = detect_backend_label();
        let mut engine = Self {
            env,
            model_dir: model_dir.to_path_buf(),
            backend_label,
            dsp,
            sess_whisper: None,
            sess_fcpe: None,
            sess_lr: None,
            sess_dit: None,
            sess_bigvgan: None,
            reference: None,
            dit_cache: HashMap::new(),
            stream_whisper_ctx_samples: 72 * 512,
            stream_ctx_samples: 48 * 512,
            stream_chunk_samples: 40 * 512,
            stream_right_samples: 8 * 512,
            stream_xfade_samples: 1024,
            stream_left_ctx: vec![0.0f32; 72 * 512],
            stream_prev_tail: None,
            stream_ada_mean: None,
            stream_ada_std: None,
        };
        engine.reset_stream();
        Ok(engine)
    }

    pub fn backend_label(&self) -> &str {
        &self.backend_label
    }

    pub fn has_reference(&self) -> bool {
        self.reference.is_some()
    }

    pub fn reference_summary(&self) -> Option<ReferenceSummary> {
        self.reference.as_ref().map(|r| ReferenceSummary {
            label: r.label.clone(),
            seconds: r.seconds,
            frames: r.t_prompt,
            build_ms: 0.0,
            embedding: r.style2.clone(),
        })
    }

    pub fn save_reference_cache(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(ref r) = self.reference {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            let json = serde_json::to_vec(r)?;
            fs::write(path, json)?;
        }
        Ok(())
    }

    pub fn load_reference_cache(&mut self, path: &Path) -> anyhow::Result<Option<ReferenceSummary>> {
        if !path.exists() {
            return Ok(None);
        }
        let bytes = fs::read(path)?;
        let r: ReferenceData = serde_json::from_slice(&bytes)?;
        let summary = ReferenceSummary {
            label: r.label.clone(),
            seconds: r.seconds,
            frames: r.t_prompt,
            build_ms: 0.0,
            embedding: r.style2.clone(),
        };
        self.dit_cache.clear();
        self.reference = Some(r);
        Ok(Some(summary))
    }

    pub fn reset_stream(&mut self) {
        self.stream_left_ctx.fill(0.0);
        self.stream_prev_tail = None;
        self.stream_ada_mean = None;
        self.stream_ada_std = None;
    }

    fn build_session(&self, filename: &str) -> anyhow::Result<Session> {
        let path = self.model_dir.join(filename);
        let builder = Session::builder(&self.env)
            .map_err(|e| anyhow::anyhow!("Session builder init: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("Session opt level: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("Session threads: {e}"))?;

        #[cfg(target_os = "windows")]
        let mut builder = builder
            .with_execution_providers([
                ep::DirectML::default().build(),
                ep::CPU::default().build(),
            ])
            .map_err(|e| anyhow::anyhow!("Session EP DirectML: {e}"))?;

        #[cfg(any(target_os = "ios", target_os = "macos"))]
        let mut builder = builder
            .with_execution_providers([
                ep::CoreML::default().build(),
                ep::CPU::default().build(),
            ])
            .map_err(|e| anyhow::anyhow!("Session EP CoreML: {e}"))?;

        #[cfg(target_os = "android")]
        let mut builder = builder
            .with_execution_providers([
                ep::NNAPI::default().build(),
                ep::CPU::default().build(),
            ])
            .map_err(|e| anyhow::anyhow!("Session EP NNAPI: {e}"))?;

        #[cfg(not(any(
            target_os = "windows",
            target_os = "ios",
            target_os = "macos",
            target_os = "android"
        )))]
        let mut builder = builder
            .with_execution_providers([ep::CPU::default().build()])
            .map_err(|e| anyhow::anyhow!("Session EP CPU: {e}"))?;

        builder
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("Session load {filename}: {e}"))
    }

    fn ensure_whisper(&mut self) -> anyhow::Result<()> {
        if self.sess_whisper.is_none() {
            self.sess_whisper = Some(self.build_session("whisper_small_enc.onnx")?);
        }
        Ok(())
    }

    fn ensure_fcpe(&mut self) -> anyhow::Result<()> {
        if self.sess_fcpe.is_none() {
            self.sess_fcpe = Some(self.build_session("fcpe.onnx")?);
        }
        Ok(())
    }

    fn ensure_lr(&mut self) -> anyhow::Result<()> {
        if self.sess_lr.is_none() {
            self.sess_lr = Some(self.build_session("length_regulator_fp16.onnx")?);
        }
        Ok(())
    }

    fn ensure_dit(&mut self) -> anyhow::Result<()> {
        if self.sess_dit.is_none() {
            self.sess_dit = Some(self.build_session("dit_student_fp16.onnx")?);
        }
        Ok(())
    }

    fn ensure_bigvgan(&mut self) -> anyhow::Result<()> {
        if self.sess_bigvgan.is_none() {
            self.sess_bigvgan = Some(self.build_session("bigvgan.onnx")?);
        }
        Ok(())
    }

    fn run_whisper(&mut self, wav16: &[f32]) -> anyhow::Result<(Vec<f32>, usize)> {
        let needed_mel = (wav16.len() + 159) / 160;
        let win_frames = if needed_mel <= 140 {
            150
        } else if needed_mel <= 260 {
            300
        } else if needed_mel <= 540 {
            600
        } else if needed_mel <= 1100 {
            1200
        } else {
            3000
        };
        let feats = self.dsp.compute_whisper_features(wav16, win_frames);
        let n_frames = ((wav16.len() as f64 / SR_16K as f64) * 50.0).floor() as usize;

        self.ensure_whisper()?;
        let sess = self.sess_whisper.as_mut().unwrap();
        let inp = Tensor::from_array(([1usize, 80, win_frames], feats))?;
        let outputs = sess.run(ort::inputs!["input_features" => inp])?;
        let (_shape, full) = outputs[0].try_extract_tensor::<f32>()?;
        let mut out = vec![0.0f32; n_frames * 768];
        let copy_len = out.len().min(full.len());
        out[..copy_len].copy_from_slice(&full[..copy_len]);
        Ok((out, n_frames))
    }

    fn run_f0(&mut self, wav16: &[f32], prefer_fast_yin: bool) -> anyhow::Result<Vec<f32>> {
        if !prefer_fast_yin {
            if let Some((mel, n_frames)) = self.dsp.compute_fcpe_mel(wav16) {
                if self.ensure_fcpe().is_ok() {
                    let sess = self.sess_fcpe.as_mut().unwrap();
                    let max_win = 500usize;
                    let mut full_f0 = vec![0.0f32; n_frames];
                    let mut off = 0usize;
                    while off < n_frames {
                        let len = max_win.min(n_frames - off);
                        let slice = mel[off * 128..(off + len) * 128].to_vec();
                        let inp = Tensor::from_array(([1usize, len, 128], slice))?;
                        let outputs = sess.run(ort::inputs!["mel" => inp])?;
                        let (_shape, logits) = outputs[0].try_extract_tensor::<f32>()?;
                        let part = decode_fcpe_f0(logits, len, 0.10);
                        full_f0[off..off + len].copy_from_slice(&part);
                        off += len;
                    }
                    return Ok(full_f0);
                }
            }
        }
        Ok(compute_yin_f0(wav16))
    }

    pub fn set_reference(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        label: &str,
    ) -> anyhow::Result<ReferenceSummary> {
        let t0 = Instant::now();
        let trimmed_prompt = pick_best_reference_segment(audio, sample_rate, 8.0, 3.0);
        let trimmed_style = if audio.len() > (sample_rate as usize * 15) {
            pick_best_reference_segment(audio, sample_rate, 15.0, 15.0)
        } else {
            audio
        };

        let raw_ref44 = resample_linear(trimmed_prompt, sample_rate, SR_OUT);
        let fade_samples = raw_ref44.len().min((SR_OUT as f32 * 0.04).round() as usize);
        let pad_samples = (SR_OUT as f32 * 0.08).round() as usize;
        let mut ref44 = vec![0.0f32; raw_ref44.len() + pad_samples];
        ref44[..raw_ref44.len()].copy_from_slice(&raw_ref44);
        for i in 0..fade_samples {
            let idx = raw_ref44.len() - fade_samples + i;
            ref44[idx] *= 1.0 - (i as f32 / fade_samples as f32);
        }

        let ref16 = resample_44_to_16_fast(&ref44);
        let style16 = if std::ptr::eq(trimmed_style.as_ptr(), trimmed_prompt.as_ptr())
            && trimmed_style.len() == trimmed_prompt.len()
        {
            ref16.clone()
        } else {
            resample_linear(trimmed_style, sample_rate, SR_16K)
        };

        let (mel2, t_prompt) = self.dsp.compute_bigvgan_mel(&ref44);
        let (s_ori_data, s_ori_frames) = self.run_whisper(&ref16)?;
        let f0_ori = self.run_f0(&ref16, false)?;

        // CAMPPlus is only needed once during reference registration; drop immediately after use.
        let (fbank, fb_frames) = self.dsp.compute_kaldi_fbank(&style16);
        let style2 = {
            let mut cp_sess = self.build_session("campplus_fp16.onnx")?;
            let inp = Tensor::from_array(([1usize, fb_frames, 80], fbank))?;
            let outputs = cp_sess.run(ort::inputs!["fbank" => inp])?;
            let (_s, data) = outputs[0].try_extract_tensor::<f32>()?;
            data.to_vec()
        };

        self.ensure_lr()?;
        let prompt_cond = {
            let lr_sess = self.sess_lr.as_mut().unwrap();
            let sem_t = Tensor::from_array(([1usize, s_ori_frames, 768], s_ori_data.clone()))?;
            let ylen_t = Tensor::from_array(([1usize], vec![t_prompt as i64]))?;
            let f0_t = Tensor::from_array(([1usize, f0_ori.len()], f0_ori))?;
            let outputs = lr_sess.run(ort::inputs![
                "semantic" => sem_t,
                "ylens" => ylen_t,
                "f0" => f0_t
            ])?;
            let (_s, data) = outputs[0].try_extract_tensor::<f32>()?;
            data.to_vec()
        };

        let (s_ori_mean, s_ori_std) =
            compute_feature_stats(&s_ori_data, s_ori_frames, 768, Some(&ref16));

        let seconds = ref44.len() as f32 / SR_OUT as f32;
        self.dit_cache.clear();
        self.reference = Some(ReferenceData {
            label: label.to_string(),
            mel2,
            t_prompt,
            style2: style2.clone(),
            prompt_cond,
            s_ori_mean,
            s_ori_std,
            seconds,
        });

        Ok(ReferenceSummary {
            label: label.to_string(),
            seconds,
            frames: t_prompt,
            build_ms: t0.elapsed().as_secs_f64() * 1000.0,
            embedding: style2,
        })
    }

    fn run_dit_and_bigvgan(
        &mut self,
        cond: &[f32],
        t_src: usize,
        max_prompt_frames: usize,
        skip_stats: bool,
    ) -> anyhow::Result<(Vec<f32>, f64, f64, f32, f32)> {
        let ref_data = self
            .reference
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("先に参照音声を登録してください"))?;
        let t_full_prompt = ref_data.t_prompt;
        let t_prompt = if max_prompt_frames > 0 {
            t_full_prompt.min(max_prompt_frames)
        } else {
            t_full_prompt
        };
        let t_total = t_prompt + t_src;
        let style2 = ref_data.style2.clone();

        let key = (t_prompt, t_src);
        if !self.dit_cache.contains_key(&key) {
            let mut cat_cond = vec![0.0f32; t_total * 768];
            cat_cond[..t_prompt * 768].copy_from_slice(&ref_data.prompt_cond[..t_prompt * 768]);

            let mut base_x = make_mulberry32_randn(42, 128 * t_total);
            for c in 0..128 {
                let row = c * t_total;
                base_x[row..row + t_prompt].fill(0.0);
            }

            let mut prompt_x = vec![0.0f32; 128 * t_total];
            for c in 0..128 {
                let dst_row = c * t_total;
                let src_row = c * t_full_prompt;
                prompt_x[dst_row..dst_row + t_prompt]
                    .copy_from_slice(&ref_data.mel2[src_row..src_row + t_prompt]);
            }

            self.dit_cache.insert(
                key,
                DitShapeCache {
                    cat_cond,
                    base_x,
                    x_buf: vec![0.0f32; 128 * t_total],
                    prompt_x,
                    vc_target: vec![0.0f32; 128 * t_src],
                },
            );
        }

        // Fill dynamic source conditioning and reset x from cached base_x
        {
            let entry = self.dit_cache.get_mut(&key).unwrap();
            entry.cat_cond[t_prompt * 768..t_total * 768].copy_from_slice(&cond[..t_src * 768]);
            entry.x_buf.copy_from_slice(&entry.base_x);
        }

        self.ensure_dit()?;
        let t_d0 = Instant::now();
        {
            let entry = self.dit_cache.get_mut(&key).unwrap();
            let dit_sess = self.sess_dit.as_mut().unwrap();
            let x_t = Tensor::from_array(([1usize, 128, t_total], entry.x_buf.clone()))?;
            let px_t = Tensor::from_array(([1usize, 128, t_total], entry.prompt_x.clone()))?;
            let xl_t = Tensor::from_array(([1usize], vec![t_total as i64]))?;
            let t_t = Tensor::from_array(([1usize], vec![0.0f32]))?;
            let s_t = Tensor::from_array(([1usize, 192], style2))?;
            let c_t = Tensor::from_array(([1usize, t_total, 768], entry.cat_cond.clone()))?;

            let outputs = dit_sess.run(ort::inputs![
                "x" => x_t,
                "prompt_x" => px_t,
                "x_lens" => xl_t,
                "t" => t_t,
                "style" => s_t,
                "cond" => c_t
            ])?;
            let (_s, v) = outputs[0].try_extract_tensor::<f32>()?;
            for (dst, &dv) in entry.x_buf.iter_mut().zip(v.iter()) {
                *dst += dv;
            }
            for c in 0..128 {
                let src_off = c * t_total + t_prompt;
                let dst_off = c * t_src;
                entry.vc_target[dst_off..dst_off + t_src]
                    .copy_from_slice(&entry.x_buf[src_off..src_off + t_src]);
            }
        }
        let dit_ms = t_d0.elapsed().as_secs_f64() * 1000.0;

        self.ensure_bigvgan()?;
        let t_b0 = Instant::now();
        let mut out_wav = {
            let entry = self.dit_cache.get(&key).unwrap();
            let bv_sess = self.sess_bigvgan.as_mut().unwrap();
            let mel_t = Tensor::from_array(([1usize, 128, t_src], entry.vc_target.clone()))?;
            let outputs = bv_sess.run(ort::inputs!["mel" => mel_t])?;
            let (_s, wav) = outputs[0].try_extract_tensor::<f32>()?;
            wav.to_vec()
        };
        let bigvgan_ms = t_b0.elapsed().as_secs_f64() * 1000.0;

        if skip_stats {
            return Ok((out_wav, dit_ms, bigvgan_ms, 0.0, 0.0));
        }

        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for v in &mut out_wav {
            if !v.is_finite() {
                *v = 0.0;
                continue;
            }
            let av = v.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += *v * *v;
        }
        let rms = if out_wav.is_empty() {
            0.0
        } else {
            (sum_sq / out_wav.len() as f32).sqrt()
        };
        Ok((out_wav, dit_ms, bigvgan_ms, rms, peak))
    }

    pub fn convert_audio(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        pitch_shift: f32,
        max_prompt_frames: usize,
        dit_tail_frames: usize,
        is_stream: bool,
        skip_stats: bool,
    ) -> anyhow::Result<ConvertResult> {
        if self.reference.is_none() {
            anyhow::bail!("先に参照音声を登録してください");
        }
        let t0 = Instant::now();
        let src44 = if sample_rate == SR_OUT {
            audio.to_vec()
        } else {
            resample_linear(audio, sample_rate, SR_OUT)
        };
        let src16 = resample_44_to_16_fast(&src44);
        let t_src = ((src44.len() as isize + 1536 - 2048) / 512 + 1).max(1) as usize;

        let t_w0 = Instant::now();
        let (mut s_data, s_frames) = self.run_whisper(&src16)?;
        {
            let r = self.reference.as_ref().unwrap();
            let m_ori = r.s_ori_mean.clone();
            let s_ori = r.s_ori_std.clone();
            s_data = apply_soft_adain(
                &s_data,
                s_frames,
                768,
                &src16,
                &m_ori,
                &s_ori,
                &mut self.stream_ada_mean,
                &mut self.stream_ada_std,
                is_stream,
                0.25,
            );
        }
        let whisper_ms = t_w0.elapsed().as_secs_f64() * 1000.0;

        let t_y0 = Instant::now();
        let mut f0_alt = self.run_f0(&src16, false)?;
        let f0_ms = t_y0.elapsed().as_secs_f64() * 1000.0;
        if pitch_shift.abs() > 1e-4 {
            let factor = 2.0f32.powf(pitch_shift / 12.0);
            for v in &mut f0_alt {
                if *v > 0.0 {
                    *v *= factor;
                }
            }
        }

        self.ensure_lr()?;
        let cond = {
            let lr_sess = self.sess_lr.as_mut().unwrap();
            let sem_t = Tensor::from_array(([1usize, s_frames, 768], s_data))?;
            let ylen_t = Tensor::from_array(([1usize], vec![t_src as i64]))?;
            let f0_t = Tensor::from_array(([1usize, f0_alt.len()], f0_alt))?;
            let outputs = lr_sess.run(ort::inputs![
                "semantic" => sem_t,
                "ylens" => ylen_t,
                "f0" => f0_t
            ])?;
            let (_s, data) = outputs[0].try_extract_tensor::<f32>()?;
            data.to_vec()
        };

        let (cond_slice, dit_frames) = if dit_tail_frames > 0 && dit_tail_frames < t_src {
            (&cond[(t_src - dit_tail_frames) * 768..], dit_tail_frames)
        } else {
            (cond.as_slice(), t_src)
        };

        let (out_wav, dit_ms, bigvgan_ms, rms, peak) =
            self.run_dit_and_bigvgan(cond_slice, dit_frames, max_prompt_frames, skip_stats)?;

        Ok(ConvertResult {
            audio: out_wav,
            sample_rate: SR_OUT,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            timings: ChunkTimings {
                whisper_ms,
                f0_ms,
                dit_ms,
                bigvgan_ms,
            },
            rms,
            peak,
            skipped_silence: false,
        })
    }

    pub fn convert_chunk_stream(
        &mut self,
        new_chunk44: &[f32],
        right_ctx: Option<&[f32]>,
        pitch_shift: f32,
    ) -> anyhow::Result<ConvertResult> {
        let t0 = Instant::now();
        let n_new = new_chunk44.len();
        let xfade = self.stream_xfade_samples.min(n_new);
        let in_rms = compute_rms(new_chunk44);

        if in_rms < 0.004 {
            let mut silent = vec![0.0f32; n_new];
            if let Some(ref prev_tail) = self.stream_prev_tail {
                let len = xfade.min(prev_tail.len());
                for i in 0..len {
                    let w = 0.5 * (1.0 + (std::f32::consts::PI * i as f32 / len as f32).cos());
                    silent[i] = prev_tail[i] * w;
                }
                self.stream_prev_tail = None;
            }
            self.update_left_ctx(new_chunk44);
            return Ok(ConvertResult {
                audio: silent,
                sample_rate: SR_OUT,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                timings: ChunkTimings {
                    whisper_ms: 0.0,
                    f0_ms: 0.0,
                    dit_ms: 0.0,
                    bigvgan_ms: 0.0,
                },
                rms: 0.0,
                peak: 0.0,
                skipped_silence: true,
            });
        }

        let wh_ctx_len = self.stream_whisper_ctx_samples;
        let ctx_len = self.stream_ctx_samples;
        let total_len = wh_ctx_len + self.stream_chunk_samples + self.stream_right_samples;
        let mut comb = vec![0.0f32; total_len];
        comb[..wh_ctx_len].copy_from_slice(&self.stream_left_ctx);
        let take_new = n_new.min(self.stream_chunk_samples);
        comb[wh_ctx_len..wh_ctx_len + take_new].copy_from_slice(&new_chunk44[..take_new]);
        if let Some(rc) = right_ctx {
            if n_new == self.stream_chunk_samples && !rc.is_empty() {
                let r_len = self.stream_right_samples.min(rc.len());
                comb[wh_ctx_len + self.stream_chunk_samples
                    ..wh_ctx_len + self.stream_chunk_samples + r_len]
                    .copy_from_slice(&rc[..r_len]);
            }
        }

        let conv = self.convert_audio(&comb, SR_OUT, pitch_shift, 258, 96, true, true)?;
        let full_out = &conv.audio;

        let mut start_off = ctx_len.saturating_sub(xfade);
        if let Some(ref prev_tail) = self.stream_prev_tail {
            if prev_tail.len() == xfade && full_out.len() > n_new + xfade {
                let max_lag = 256usize;
                let min_off = start_off.saturating_sub(max_lag);
                let max_off = (full_out.len() - n_new - xfade).min(start_off + max_lag);
                let mut best_off = start_off;
                let mut best_corr = -1e18f32;
                let mut off = min_off;
                while off <= max_off {
                    let mut dot = 0.0f32;
                    let mut e_new = 1e-9f32;
                    let mut i = 0usize;
                    while i < xfade {
                        let a = prev_tail[i];
                        let b = full_out[off + i];
                        dot += a * b;
                        e_new += b * b;
                        i += 2;
                    }
                    let score = dot / e_new.sqrt();
                    if score > best_corr {
                        best_corr = score;
                        best_off = off;
                    }
                    off += 2;
                }
                start_off = best_off;
            }
        }

        let mut out = vec![0.0f32; n_new];
        if start_off < full_out.len() {
            let copy_len = n_new.min(full_out.len() - start_off);
            out[..copy_len].copy_from_slice(&full_out[start_off..start_off + copy_len]);
        }
        if let Some(ref prev_tail) = self.stream_prev_tail {
            if prev_tail.len() == xfade {
                for i in 0..xfade {
                    let fade_out =
                        0.5 * (1.0 + (std::f32::consts::PI * i as f32 / xfade as f32).cos());
                    out[i] = prev_tail[i] * fade_out + out[i] * (1.0 - fade_out);
                }
            }
        }

        let tail_start = start_off + n_new;
        if tail_start + xfade <= full_out.len() {
            self.stream_prev_tail = Some(full_out[tail_start..tail_start + xfade].to_vec());
        } else {
            self.stream_prev_tail = None;
        }
        self.update_left_ctx(new_chunk44);

        let chunk_env = compute_smooth_env(new_chunk44, (n_new + 511) / 512, 512, 10);
        apply_envelope_match(&mut out, &chunk_env, 0);

        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &v in &out {
            let av = v.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += v * v;
        }
        let rms = (sum_sq / out.len().max(1) as f32).sqrt();

        Ok(ConvertResult {
            audio: out,
            sample_rate: SR_OUT,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            timings: conv.timings,
            rms,
            peak,
            skipped_silence: false,
        })
    }

    pub fn convert_full_audio(
        &mut self,
        audio: &[f32],
        sample_rate: u32,
        pitch_shift: f32,
    ) -> anyhow::Result<ConvertResult> {
        let t0 = Instant::now();
        let src44 = if sample_rate == SR_OUT {
            audio.to_vec()
        } else {
            resample_linear(audio, sample_rate, SR_OUT)
        };
        let src16 = resample_44_to_16_fast(&src44);
        let t_full = ((src44.len() as isize + 1536 - 2048) / 512 + 1).max(1) as usize;

        let t_w0 = Instant::now();
        let max_win = 16000 * 30;
        let mut s_data = Vec::new();
        let mut s_frames = 0usize;
        let mut off = 0usize;
        while off < src16.len() {
            let end = src16.len().min(off + max_win);
            let (part, pf) = self.run_whisper(&src16[off..end])?;
            s_data.extend_from_slice(&part);
            s_frames += pf;
            off = end;
        }
        let whisper_ms = t_w0.elapsed().as_secs_f64() * 1000.0;

        let t_y0 = Instant::now();
        let mut f0 = self.run_f0(&src16, false)?;
        let f0_ms = t_y0.elapsed().as_secs_f64() * 1000.0;

        {
            let r = self
                .reference
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("先に参照音声を登録してください"))?;
            let m_ori = r.s_ori_mean.clone();
            let s_ori = r.s_ori_std.clone();
            let mut dummy_m = None;
            let mut dummy_s = None;
            s_data = apply_soft_adain(
                &s_data,
                s_frames,
                768,
                &src16,
                &m_ori,
                &s_ori,
                &mut dummy_m,
                &mut dummy_s,
                false,
                0.25,
            );
        }
        if pitch_shift.abs() > 1e-4 {
            let factor = 2.0f32.powf(pitch_shift / 12.0);
            for v in &mut f0 {
                if *v > 0.0 {
                    *v *= factor;
                }
            }
        }

        self.ensure_lr()?;
        let cond_full = {
            let lr_sess = self.sess_lr.as_mut().unwrap();
            let sem_t = Tensor::from_array(([1usize, s_frames, 768], s_data))?;
            let ylen_t = Tensor::from_array(([1usize], vec![t_full as i64]))?;
            let f0_t = Tensor::from_array(([1usize, f0.len()], f0))?;
            let outputs = lr_sess.run(ort::inputs![
                "semantic" => sem_t,
                "ylens" => ylen_t,
                "f0" => f0_t
            ])?;
            let (_s, data) = outputs[0].try_extract_tensor::<f32>()?;
            data.to_vec()
        };

        let src_env = compute_smooth_env(&src44, t_full, 512, 10);
        let chunk_frames = 516usize;
        let left_frames = 16usize;
        let right_frames = 8usize;
        let xfade = self.stream_xfade_samples;
        let mut out_full = vec![0.0f32; t_full * 512];
        let mut prev_tail: Option<Vec<f32>> = None;
        let mut total_dit_ms = 0.0;
        let mut total_bv_ms = 0.0;

        let mut start_frame = 0usize;
        while start_frame < t_full {
            let win_frames = left_frames + chunk_frames + right_frames;
            let n_out_frames = chunk_frames.min(t_full - start_frame);
            let n_out_samples = n_out_frames * 512;
            let mut cond_win = vec![0.0f32; win_frames * 768];
            let w_start = start_frame as isize - left_frames as isize;
            let src_start = w_start.max(0) as usize;
            let dst_start = (src_start as isize - w_start) as usize;
            let src_end = t_full.min((w_start + win_frames as isize) as usize);
            if src_end > src_start {
                cond_win[dst_start * 768..(dst_start + (src_end - src_start)) * 768]
                    .copy_from_slice(&cond_full[src_start * 768..src_end * 768]);
            }

            let (out_wav, d_ms, b_ms, _, _) =
                self.run_dit_and_bigvgan(&cond_win, win_frames, 0, true)?;
            total_dit_ms += d_ms;
            total_bv_ms += b_ms;

            let start_off = left_frames * 512 - xfade.min(left_frames * 512);
            let mut seg = vec![0.0f32; n_out_samples];
            if start_off < out_wav.len() {
                let copy_len = n_out_samples.min(out_wav.len() - start_off);
                seg[..copy_len].copy_from_slice(&out_wav[start_off..start_off + copy_len]);
            }
            if let Some(ref pt) = prev_tail {
                let xf = xfade.min(pt.len()).min(seg.len());
                for i in 0..xf {
                    let fo = 0.5 * (1.0 + (std::f32::consts::PI * i as f32 / xf as f32).cos());
                    seg[i] = pt[i] * fo + seg[i] * (1.0 - fo);
                }
            }
            let tail_start = start_off + n_out_samples;
            prev_tail = if tail_start + xfade <= out_wav.len() {
                Some(out_wav[tail_start..tail_start + xfade].to_vec())
            } else {
                None
            };
            apply_envelope_match(&mut seg, &src_env, start_frame);
            out_full[start_frame * 512..start_frame * 512 + n_out_samples].copy_from_slice(&seg);
            start_frame += chunk_frames;
        }

        out_full.truncate(src44.len());
        let mut peak = 0.0f32;
        let mut sum_sq = 0.0f32;
        for &v in &out_full {
            let av = v.abs();
            if av > peak {
                peak = av;
            }
            sum_sq += v * v;
        }
        let rms = (sum_sq / out_full.len().max(1) as f32).sqrt();

        Ok(ConvertResult {
            audio: out_full,
            sample_rate: SR_OUT,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            timings: ChunkTimings {
                whisper_ms,
                f0_ms,
                dit_ms: total_dit_ms,
                bigvgan_ms: total_bv_ms,
            },
            rms,
            peak,
            skipped_silence: false,
        })
    }

    fn update_left_ctx(&mut self, new_chunk: &[f32]) {
        let len = self.stream_whisper_ctx_samples;
        let n = new_chunk.len();
        if n >= len {
            self.stream_left_ctx.copy_from_slice(&new_chunk[n - len..]);
        } else {
            self.stream_left_ctx.copy_within(n.., 0);
            self.stream_left_ctx[len - n..].copy_from_slice(new_chunk);
        }
    }
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn detect_backend_label() -> String {
    #[cfg(target_os = "windows")]
    {
        "Native DirectML / CPU (Windows)".to_string()
    }
    #[cfg(target_os = "ios")]
    {
        "Native CoreML / Neural Engine (iOS)".to_string()
    }
    #[cfg(target_os = "macos")]
    {
        "Native CoreML / Metal (macOS)".to_string()
    }
    #[cfg(target_os = "android")]
    {
        "Native NNAPI / CPU (Android)".to_string()
    }
    #[cfg(not(any(
        target_os = "windows",
        target_os = "ios",
        target_os = "macos",
        target_os = "android"
    )))]
    {
        "Native CPU".to_string()
    }
}
