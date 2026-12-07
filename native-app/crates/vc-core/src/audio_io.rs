use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use serde::Serialize;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

use crate::dsp::{compute_rms, SR_OUT};
use crate::engine::SeedVcEngine;

#[derive(Debug, Clone, Serialize)]
pub struct AudioDeviceList {
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub default_input: Option<String>,
    pub default_output: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RealtimeMetrics {
    pub running: bool,
    pub input_rms: f32,
    pub output_rms: f32,
    pub last_infer_ms: f64,
    pub last_rtf: f64,
    pub total_chunks: u64,
    pub input_wave: Vec<f32>,
    pub output_wave: Vec<f32>,
    pub last_error: Option<String>,
}

pub fn list_audio_devices() -> AudioDeviceList {
    let host = cpal::default_host();
    let default_input = host.default_input_device().map(|d| d.to_string());
    let default_output = host.default_output_device().map(|d| d.to_string());
    let inputs = host
        .input_devices()
        .map(|it| it.map(|d| d.to_string()).collect())
        .unwrap_or_default();
    let outputs = host
        .output_devices()
        .map(|it| it.map(|d| d.to_string()).collect())
        .unwrap_or_default();
    AudioDeviceList {
        inputs,
        outputs,
        default_input,
        default_output,
    }
}

/// Decode WAV / MP3 / FLAC / OGG / M4A file into mono f32 + native sample rate.
pub fn decode_audio_file(path: &Path) -> anyhow::Result<(Vec<f32>, u32)> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    )?;
    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| anyhow::anyhow!("音声トラックが見つかりません"))?;
    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow::anyhow!("サンプルレート不明"))?;
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;

    let mut mono = Vec::<f32>::new();
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphError::IoError(_)) => break,
            Err(SymphError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphError::DecodeError(_)) => continue,
            Err(e) => return Err(e.into()),
        };
        let spec = *decoded.spec();
        let channels = spec.channels.count().max(1);
        let mut sbuf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
        sbuf.copy_interleaved_ref(decoded);
        let samples = sbuf.samples();
        if channels == 1 {
            mono.extend_from_slice(samples);
        } else {
            let inv = 1.0 / channels as f32;
            for frame in samples.chunks_exact(channels) {
                let sum: f32 = frame.iter().sum();
                mono.push(sum * inv);
            }
        }
    }
    if mono.is_empty() {
        anyhow::bail!("音声データが空です");
    }
    Ok((mono, sample_rate))
}

pub fn save_wav_16bit(path: &Path, samples: &[f32], sample_rate: u32) -> anyhow::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let v = if clamped < 0.0 {
            (clamped * 32768.0) as i16
        } else {
            (clamped * 32767.0) as i16
        };
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Record `seconds` of mono audio from the default (or named) native microphone.
pub fn record_mic_seconds(
    seconds: f32,
    input_name: Option<&str>,
) -> anyhow::Result<(Vec<f32>, u32)> {
    let host = cpal::default_host();
    let device = select_input_device(&host, input_name)?;
    let supported = device.default_input_config()?;
    let sr = supported.sample_rate();
    let channels = supported.channels() as usize;
    let target = (sr as f32 * seconds).round() as usize;

    let buf = Arc::new(Mutex::new(Vec::<f32>::with_capacity(target + 4096)));
    let done = Arc::new((Mutex::new(false), Condvar::new()));
    let buf_c = buf.clone();
    let done_c = done.clone();
    let config: StreamConfig = supported.clone().into();

    let push_mono = move |mono: &[f32]| {
        let mut g = buf_c.lock().unwrap();
        if g.len() < target {
            g.extend_from_slice(mono);
            if g.len() >= target {
                let (lock, cv) = &*done_c;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
        }
    };

    let err_fn = |err| eprintln!("[vc-core] record stream error: {err}");
    let stream = match supported.sample_format() {
        SampleFormat::F32 => device.build_input_stream(
            config,
            move |data: &[f32], _| {
                let m = mix_down_f32(data, channels);
                push_mono(&m);
            },
            err_fn,
            None,
        )?,
        SampleFormat::I16 => device.build_input_stream(
            config,
            move |data: &[i16], _| {
                let m: Vec<f32> = data
                    .chunks_exact(channels)
                    .map(|c| c.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / channels as f32)
                    .collect();
                push_mono(&m);
            },
            err_fn,
            None,
        )?,
        fmt => anyhow::bail!("未対応の入力サンプル形式: {fmt:?}"),
    };
    stream.play()?;

    let (lock, cv) = &*done;
    let mut finished = lock.lock().unwrap();
    let timeout = std::time::Duration::from_secs_f32(seconds + 3.0);
    while !*finished {
        let (g, res) = cv.wait_timeout(finished, timeout).unwrap();
        finished = g;
        if res.timed_out() {
            break;
        }
    }
    drop(stream);

    let mut samples = buf.lock().unwrap().clone();
    samples.truncate(target);
    if samples.is_empty() {
        anyhow::bail!("マイクから音声を取得できませんでした");
    }
    Ok((samples, sr))
}

struct RingQueue {
    buf: Vec<f32>,
    read: usize,
    write: usize,
    count: usize,
    max_queued: usize,
}

impl RingQueue {
    fn new(cap: usize, max_queued: usize) -> Self {
        Self {
            buf: vec![0.0; cap],
            read: 0,
            write: 0,
            count: 0,
            max_queued,
        }
    }

    fn push(&mut self, data: &[f32]) {
        let cap = self.buf.len();
        for &s in data {
            self.buf[self.write] = s;
            self.write = (self.write + 1) % cap;
            self.count += 1;
            if self.count > cap {
                self.read = (self.read + 1) % cap;
                self.count = cap;
            }
        }
        if self.count > self.max_queued {
            let excess = self.count - self.max_queued;
            self.read = (self.read + excess) % cap;
            self.count = self.max_queued;
        }
    }

    fn read_into(&mut self, dst: &mut [f32], consume: bool) -> usize {
        let cap = self.buf.len();
        let n = dst.len().min(self.count);
        let mut r = self.read;
        for d in dst.iter_mut().take(n) {
            *d = self.buf[r];
            r = (r + 1) % cap;
        }
        if consume {
            self.read = r;
            self.count -= n;
        }
        n
    }
}

pub struct RealtimeSession {
    running: Arc<AtomicBool>,
    bypass: Arc<AtomicBool>,
    pitch_bits: Arc<AtomicU32>,
    in_rms_bits: Arc<AtomicU32>,
    out_rms_bits: Arc<AtomicU32>,
    infer_ms_bits: Arc<AtomicU64>,
    rtf_bits: Arc<AtomicU64>,
    total_chunks: Arc<AtomicU64>,
    waves: Arc<Mutex<(Vec<f32>, Vec<f32>)>>,
    last_error: Arc<Mutex<Option<String>>>,
    in_wake: Arc<(Mutex<RingQueue>, Condvar)>,
    _in_stream: Stream,
    _out_stream: Stream,
    worker: Option<JoinHandle<()>>,
}

impl RealtimeSession {
    pub fn start(
        engine: Arc<Mutex<SeedVcEngine>>,
        input_name: Option<&str>,
        output_name: Option<&str>,
        initial_pitch: f32,
        initial_bypass: bool,
    ) -> anyhow::Result<Self> {
        let host = cpal::default_host();
        let in_dev = select_input_device(&host, input_name)?;
        let out_dev = select_output_device(&host, output_name)?;
        let in_cfg_sup = in_dev.default_input_config()?;
        let out_cfg_sup = out_dev.default_output_config()?;

        let in_sr = in_cfg_sup.sample_rate();
        let in_ch = in_cfg_sup.channels() as usize;
        let out_sr = out_cfg_sup.sample_rate();
        let out_ch = out_cfg_sup.channels() as usize;

        let (chunk_samples, right_samples) = {
            let mut eng = engine.lock().unwrap();
            eng.reset_stream();
            (eng.stream_chunk_samples, eng.stream_right_samples)
        };
        let need_samples = chunk_samples + right_samples;

        let running = Arc::new(AtomicBool::new(true));
        let bypass = Arc::new(AtomicBool::new(initial_bypass));
        let pitch_bits = Arc::new(AtomicU32::new(initial_pitch.to_bits()));
        let in_rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let out_rms_bits = Arc::new(AtomicU32::new(0.0f32.to_bits()));
        let infer_ms_bits = Arc::new(AtomicU64::new(0.0f64.to_bits()));
        let rtf_bits = Arc::new(AtomicU64::new(0.0f64.to_bits()));
        let total_chunks = Arc::new(AtomicU64::new(0));
        let waves = Arc::new(Mutex::new((Vec::new(), Vec::new())));
        let last_error = Arc::new(Mutex::new(None));

        let in_wake = Arc::new((
            Mutex::new(RingQueue::new(
                chunk_samples * 4 + right_samples,
                chunk_samples * 2 + right_samples,
            )),
            Condvar::new(),
        ));
        let out_ring = Arc::new(Mutex::new(RingQueue::new(
            SR_OUT as usize * 3,
            SR_OUT as usize * 2,
        )));

        // Input capture stream (continuous resampler from hardware in_sr -> 44.1kHz)
        let in_wake_c = in_wake.clone();
        let in_rms_c = in_rms_bits.clone();
        let running_in = running.clone();
        let rs_step_in = in_sr as f64 / SR_OUT as f64;
        let mut rs_pos_in = 0.0f64;
        let mut rs_prev_in = 0.0f32;
        let mut handle_in = move |mono: &[f32]| {
            if !running_in.load(Ordering::Relaxed) || mono.is_empty() {
                return;
            }
            in_rms_c.store(compute_rms(mono).to_bits(), Ordering::Relaxed);
            let resampled: Vec<f32> = if in_sr == SR_OUT {
                mono.to_vec()
            } else {
                let mut out = Vec::with_capacity((mono.len() as f64 / rs_step_in) as usize + 4);
                let len = mono.len() as f64;
                while rs_pos_in < len {
                    let i0 = rs_pos_in.floor() as usize;
                    let frac = (rs_pos_in - i0 as f64) as f32;
                    let s0 = if i0 == 0 { rs_prev_in } else { mono[i0 - 1] };
                    let s1 = mono[i0.min(mono.len() - 1)];
                    out.push(s0 + (s1 - s0) * frac);
                    rs_pos_in += rs_step_in;
                }
                rs_pos_in -= len;
                rs_prev_in = *mono.last().unwrap();
                out
            };
            let (lock, cv) = &*in_wake_c;
            let mut q = lock.lock().unwrap();
            q.push(&resampled);
            if q.count >= need_samples {
                cv.notify_one();
            }
        };

        let in_config: StreamConfig = in_cfg_sup.clone().into();
        let err_in = |e| eprintln!("[vc-core] input stream err: {e}");
        let in_stream = match in_cfg_sup.sample_format() {
            SampleFormat::F32 => in_dev.build_input_stream(
                in_config,
                move |data: &[f32], _| {
                    let m = mix_down_f32(data, in_ch);
                    handle_in(&m);
                },
                err_in,
                None,
            )?,
            SampleFormat::I16 => in_dev.build_input_stream(
                in_config,
                move |data: &[i16], _| {
                    let m: Vec<f32> = data
                        .chunks_exact(in_ch)
                        .map(|c| c.iter().map(|&v| v as f32 / 32768.0).sum::<f32>() / in_ch as f32)
                        .collect();
                    handle_in(&m);
                },
                err_in,
                None,
            )?,
            fmt => anyhow::bail!("未対応の入力形式: {fmt:?}"),
        };

        // Output playback stream (continuous resampler from 44.1kHz -> hardware out_sr)
        let out_ring_c = out_ring.clone();
        let running_out = running.clone();
        let out_step = SR_OUT as f64 / out_sr as f64;
        let mut out_frac = 0.0f64;
        let mut out_cur = 0.0f32;
        let mut out_next = 0.0f32;
        let mut out_has_pair = false;
        let mut fill_out = move |n_frames: usize| -> Vec<f32> {
            let mut dst = vec![0.0f32; n_frames];
            if !running_out.load(Ordering::Relaxed) {
                return dst;
            }
            let mut q = out_ring_c.lock().unwrap();
            if out_sr == SR_OUT {
                q.read_into(&mut dst, true);
            } else {
                let needed = (n_frames as f64 * out_step).ceil() as usize + 2;
                if q.count >= needed {
                    let mut one = [0.0f32; 1];
                    if !out_has_pair {
                        q.read_into(&mut one, true);
                        out_cur = one[0];
                        q.read_into(&mut one, true);
                        out_next = one[0];
                        out_frac = 0.0;
                        out_has_pair = true;
                    }
                    for s in &mut dst {
                        *s = out_cur + (out_next - out_cur) * out_frac as f32;
                        out_frac += out_step;
                        while out_frac >= 1.0 {
                            out_frac -= 1.0;
                            out_cur = out_next;
                            if q.read_into(&mut one, true) == 1 {
                                out_next = one[0];
                            } else {
                                out_next = 0.0;
                            }
                        }
                    }
                } else {
                    out_has_pair = false;
                }
            }
            dst
        };

        let out_config: StreamConfig = out_cfg_sup.clone().into();
        let err_out = |e| eprintln!("[vc-core] output stream err: {e}");
        let out_stream = match out_cfg_sup.sample_format() {
            SampleFormat::F32 => out_dev.build_output_stream(
                out_config,
                move |data: &mut [f32], _| {
                    let frames = data.len() / out_ch.max(1);
                    let mono = fill_out(frames);
                    for (i, &s) in mono.iter().enumerate() {
                        for c in 0..out_ch {
                            data[i * out_ch + c] = s;
                        }
                    }
                },
                err_out,
                None,
            )?,
            SampleFormat::I16 => out_dev.build_output_stream(
                out_config,
                move |data: &mut [i16], _| {
                    let frames = data.len() / out_ch.max(1);
                    let mono = fill_out(frames);
                    for (i, &s) in mono.iter().enumerate() {
                        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
                        for c in 0..out_ch {
                            data[i * out_ch + c] = v;
                        }
                    }
                },
                err_out,
                None,
            )?,
            fmt => anyhow::bail!("未対応の出力形式: {fmt:?}"),
        };

        in_stream.play()?;
        out_stream.play()?;

        // Inference worker thread
        let running_w = running.clone();
        let bypass_w = bypass.clone();
        let pitch_w = pitch_bits.clone();
        let out_rms_w = out_rms_bits.clone();
        let infer_ms_w = infer_ms_bits.clone();
        let rtf_w = rtf_bits.clone();
        let chunks_w = total_chunks.clone();
        let waves_w = waves.clone();
        let err_w = last_error.clone();
        let in_wake_w = in_wake.clone();
        let out_ring_w = out_ring.clone();

        let worker = thread::spawn(move || {
            let mut piece = vec![0.0f32; chunk_samples];
            let mut right_ctx = vec![0.0f32; right_samples];
            while running_w.load(Ordering::Relaxed) {
                {
                    let (lock, cv) = &*in_wake_w;
                    let mut q = lock.lock().unwrap();
                    while running_w.load(Ordering::Relaxed) && q.count < need_samples {
                        let (g, _) = cv
                            .wait_timeout(q, std::time::Duration::from_millis(50))
                            .unwrap();
                        q = g;
                    }
                    if !running_w.load(Ordering::Relaxed) {
                        break;
                    }
                    q.read_into(&mut piece, true);
                    q.read_into(&mut right_ctx, false);
                }

                let is_bypass = bypass_w.load(Ordering::Relaxed);
                let pitch = f32::from_bits(pitch_w.load(Ordering::Relaxed));
                let (out_audio, out_rms, elapsed_ms) = if is_bypass {
                    (piece.clone(), compute_rms(&piece), 0.0)
                } else {
                    let res = {
                        let mut eng = engine.lock().unwrap();
                        eng.convert_chunk_stream(&piece, Some(&right_ctx), pitch)
                    };
                    match res {
                        Ok(conv) => (conv.audio, conv.rms, conv.elapsed_ms),
                        Err(e) => {
                            *err_w.lock().unwrap() = Some(e.to_string());
                            continue;
                        }
                    }
                };

                {
                    let mut oq = out_ring_w.lock().unwrap();
                    oq.push(&out_audio);
                }
                let dur_sec = out_audio.len() as f64 / SR_OUT as f64;
                out_rms_w.store(out_rms.to_bits(), Ordering::Relaxed);
                infer_ms_w.store(elapsed_ms.to_bits(), Ordering::Relaxed);
                rtf_w.store((elapsed_ms / 1000.0 / dur_sec.max(0.01)).to_bits(), Ordering::Relaxed);
                chunks_w.fetch_add(1, Ordering::Relaxed);

                // Downsample 128 points for UI waveform display
                let ds = |src: &[f32]| -> Vec<f32> {
                    if src.is_empty() {
                        return Vec::new();
                    }
                    (0..128)
                        .map(|i| src[(i * src.len()) / 128])
                        .collect()
                };
                *waves_w.lock().unwrap() = (ds(&piece), ds(&out_audio));
            }
        });

        Ok(Self {
            running,
            bypass,
            pitch_bits,
            in_rms_bits,
            out_rms_bits,
            infer_ms_bits,
            rtf_bits,
            total_chunks,
            waves,
            last_error,
            in_wake,
            _in_stream: in_stream,
            _out_stream: out_stream,
            worker: Some(worker),
        })
    }

    pub fn set_pitch(&self, pitch: f32) {
        self.pitch_bits.store(pitch.to_bits(), Ordering::Relaxed);
    }

    pub fn set_bypass(&self, v: bool) {
        self.bypass.store(v, Ordering::Relaxed);
    }

    pub fn metrics(&self) -> RealtimeMetrics {
        let (in_w, out_w) = self.waves.lock().unwrap().clone();
        RealtimeMetrics {
            running: self.running.load(Ordering::Relaxed),
            input_rms: f32::from_bits(self.in_rms_bits.load(Ordering::Relaxed)),
            output_rms: f32::from_bits(self.out_rms_bits.load(Ordering::Relaxed)),
            last_infer_ms: f64::from_bits(self.infer_ms_bits.load(Ordering::Relaxed)),
            last_rtf: f64::from_bits(self.rtf_bits.load(Ordering::Relaxed)),
            total_chunks: self.total_chunks.load(Ordering::Relaxed),
            input_wave: in_w,
            output_wave: out_w,
            last_error: self.last_error.lock().unwrap().clone(),
        }
    }

    pub fn stop(&mut self) {
        self.running.store(false, Ordering::Relaxed);
        let (_, cv) = &*self.in_wake;
        cv.notify_all();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl Drop for RealtimeSession {
    fn drop(&mut self) {
        self.stop();
    }
}

fn mix_down_f32(interleaved: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let inv = 1.0 / channels as f32;
    interleaved
        .chunks_exact(channels)
        .map(|f| f.iter().sum::<f32>() * inv)
        .collect()
}

fn select_input_device(host: &cpal::Host, name: Option<&str>) -> anyhow::Result<cpal::Device> {
    if let Some(target) = name {
        if !target.is_empty() {
            if let Ok(devs) = host.input_devices() {
                for d in devs {
                    if d.to_string() == target {
                        return Ok(d);
                    }
                }
            }
        }
    }
    host.default_input_device()
        .ok_or_else(|| anyhow::anyhow!("入力マイクデバイスが見つかりません"))
}

fn select_output_device(host: &cpal::Host, name: Option<&str>) -> anyhow::Result<cpal::Device> {
    if let Some(target) = name {
        if !target.is_empty() {
            if let Ok(devs) = host.output_devices() {
                for d in devs {
                    if d.to_string() == target {
                        return Ok(d);
                    }
                }
            }
        }
    }
    host.default_output_device()
        .ok_or_else(|| anyhow::anyhow!("出力スピーカーデバイスが見つかりません"))
}
