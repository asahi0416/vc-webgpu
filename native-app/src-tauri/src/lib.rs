use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use vc_core::audio_io::{
    decode_audio_file, list_audio_devices, record_mic_seconds, save_wav_16bit, AudioDeviceList,
    RealtimeMetrics, RealtimeSession,
};
use vc_core::dsp::{generate_synthetic_reference, SR_OUT};
use vc_core::engine::{ChunkTimings, ReferenceSummary, SeedVcEngine};
use vc_core::models::ensure_models;

struct AppState {
    engine: Mutex<Option<Arc<Mutex<SeedVcEngine>>>>,
    realtime: Mutex<Option<RealtimeSession>>,
    pitch_shift: Mutex<f32>,
    bypass: Mutex<bool>,
    cache_dir: Mutex<Option<PathBuf>>,
}

impl Default for AppState {
    fn default() -> Self {
        Self {
            engine: Mutex::new(None),
            realtime: Mutex::new(None),
            pitch_shift: Mutex::new(0.0),
            bypass: Mutex::new(false),
            cache_dir: Mutex::new(None),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct InitResponse {
    backend: String,
    model_dir: String,
    restored_ref: Option<ReferenceSummary>,
}

#[derive(Debug, Clone, Serialize)]
struct BenchmarkResponse {
    elapsed_ms: f64,
    rtf: f64,
    rms: f32,
    peak: f32,
    timings: ChunkTimings,
}

#[derive(Debug, Clone, Serialize)]
struct FileConvertResponse {
    output_path: String,
    duration_sec: f32,
    elapsed_ms: f64,
    rms: f32,
    peak: f32,
}

fn ref_cache_path(state: &State<'_, AppState>) -> Option<PathBuf> {
    state
        .cache_dir
        .lock()
        .unwrap()
        .as_ref()
        .map(|d| d.join("last_reference.json"))
}

fn get_engine(state: &State<'_, AppState>) -> Result<Arc<Mutex<SeedVcEngine>>, String> {
    state
        .engine
        .lock()
        .unwrap()
        .clone()
        .ok_or_else(|| "エンジンがまだ初期化されていません".to_string())
}

#[tauri::command]
async fn init_engine(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<InitResponse, String> {
    let cache_dir = app
        .path()
        .app_data_dir()
        .unwrap_or_else(|_| PathBuf::from(".vc-native-cache"));
    *state.cache_dir.lock().unwrap() = Some(cache_dir.clone());

    let app_clone = app.clone();
    let model_dir = tauri::async_runtime::spawn_blocking(move || {
        ensure_models(&cache_dir, None, |msg| {
            let _ = app_clone.emit("vc-progress", msg);
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let _ = app.emit("vc-progress", "ONNX Runtime ネイティブエンジン初期化中...");
    let model_dir_c = model_dir.clone();
    let ref_path = ref_cache_path(&state);
    let (eng, restored_ref) = tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<_> {
        let mut engine = SeedVcEngine::load(&model_dir_c)?;
        let restored = if let Some(ref p) = ref_path {
            engine.load_reference_cache(p).ok().flatten()
        } else {
            None
        };
        Ok((engine, restored))
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let backend = eng.backend_label().to_string();
    *state.engine.lock().unwrap() = Some(Arc::new(Mutex::new(eng)));

    Ok(InitResponse {
        backend,
        model_dir: model_dir.to_string_lossy().to_string(),
        restored_ref,
    })
}

#[tauri::command]
fn get_audio_devices() -> AudioDeviceList {
    list_audio_devices()
}

#[tauri::command]
async fn set_reference_file(
    path: String,
    state: State<'_, AppState>,
) -> Result<ReferenceSummary, String> {
    let eng_arc = get_engine(&state)?;
    let cache_path = ref_cache_path(&state);
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<ReferenceSummary> {
        let p = PathBuf::from(&path);
        let label = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("参照音声")
            .to_string();
        let (samples, sr) = decode_audio_file(&p)?;
        let mut eng = eng_arc.lock().unwrap();
        let summary = eng.set_reference(&samples, sr, &label)?;
        if let Some(ref cp) = cache_path {
            let _ = eng.save_reference_cache(cp);
        }
        Ok(summary)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn set_test_reference(state: State<'_, AppState>) -> Result<ReferenceSummary, String> {
    let eng_arc = get_engine(&state)?;
    let cache_path = ref_cache_path(&state);
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<ReferenceSummary> {
        let synth = generate_synthetic_reference(3.0, 220.0, SR_OUT);
        let mut eng = eng_arc.lock().unwrap();
        let summary = eng.set_reference(&synth, SR_OUT, "内蔵テスト音声 (220Hz)")?;
        if let Some(ref cp) = cache_path {
            let _ = eng.save_reference_cache(cp);
        }
        Ok(summary)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn record_reference_3s(
    input_device: Option<String>,
    state: State<'_, AppState>,
) -> Result<ReferenceSummary, String> {
    let eng_arc = get_engine(&state)?;
    let cache_path = ref_cache_path(&state);
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<ReferenceSummary> {
        let (samples, sr) = record_mic_seconds(3.0, input_device.as_deref())?;
        let mut eng = eng_arc.lock().unwrap();
        let summary = eng.set_reference(&samples, sr, "マイク録音 (3秒)")?;
        if let Some(ref cp) = cache_path {
            let _ = eng.save_reference_cache(cp);
        }
        Ok(summary)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
fn start_realtime_vc(
    input_device: Option<String>,
    output_device: Option<String>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let eng_arc = get_engine(&state)?;
    if !eng_arc.lock().unwrap().has_reference() {
        return Err("先にSTEP 1で参照音声を登録してください".to_string());
    }
    let mut rt_guard = state.realtime.lock().unwrap();
    if rt_guard.is_some() {
        return Ok(());
    }
    let pitch = *state.pitch_shift.lock().unwrap();
    let bypass = *state.bypass.lock().unwrap();
    let sess = RealtimeSession::start(
        eng_arc,
        input_device.as_deref(),
        output_device.as_deref(),
        pitch,
        bypass,
    )
    .map_err(|e| e.to_string())?;
    *rt_guard = Some(sess);
    Ok(())
}

#[tauri::command]
fn stop_realtime_vc(state: State<'_, AppState>) -> Result<(), String> {
    let mut rt_guard = state.realtime.lock().unwrap();
    if let Some(mut sess) = rt_guard.take() {
        sess.stop();
    }
    Ok(())
}

#[tauri::command]
fn set_pitch_shift(pitch: f32, state: State<'_, AppState>) {
    *state.pitch_shift.lock().unwrap() = pitch;
    if let Some(ref sess) = *state.realtime.lock().unwrap() {
        sess.set_pitch(pitch);
    }
}

#[tauri::command]
fn set_bypass(bypass: bool, state: State<'_, AppState>) {
    *state.bypass.lock().unwrap() = bypass;
    if let Some(ref sess) = *state.realtime.lock().unwrap() {
        sess.set_bypass(bypass);
    }
}

#[tauri::command]
fn get_realtime_metrics(state: State<'_, AppState>) -> RealtimeMetrics {
    if let Some(ref sess) = *state.realtime.lock().unwrap() {
        sess.metrics()
    } else {
        RealtimeMetrics {
            running: false,
            input_rms: 0.0,
            output_rms: 0.0,
            last_infer_ms: 0.0,
            last_rtf: 0.0,
            total_chunks: 0,
            input_wave: Vec::new(),
            output_wave: Vec::new(),
            last_error: None,
        }
    }
}

#[tauri::command]
async fn convert_audio_file(
    input_path: String,
    output_path: String,
    state: State<'_, AppState>,
) -> Result<FileConvertResponse, String> {
    let eng_arc = get_engine(&state)?;
    let pitch = *state.pitch_shift.lock().unwrap();
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<FileConvertResponse> {
        let (samples, sr) = decode_audio_file(&PathBuf::from(&input_path))?;
        let conv = {
            let mut eng = eng_arc.lock().unwrap();
            eng.convert_full_audio(&samples, sr, pitch)?
        };
        let out_p = PathBuf::from(&output_path);
        save_wav_16bit(&out_p, &conv.audio, conv.sample_rate)?;
        Ok(FileConvertResponse {
            output_path,
            duration_sec: conv.audio.len() as f32 / conv.sample_rate as f32,
            elapsed_ms: conv.elapsed_ms,
            rms: conv.rms,
            peak: conv.peak,
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
async fn run_benchmark(state: State<'_, AppState>) -> Result<BenchmarkResponse, String> {
    let eng_arc = get_engine(&state)?;
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<BenchmarkResponse> {
        let mut eng = eng_arc.lock().unwrap();
        if !eng.has_reference() {
            let synth = generate_synthetic_reference(3.0, 220.0, SR_OUT);
            eng.set_reference(&synth, SR_OUT, "ベンチマーク話者")?;
        }
        let sr = SR_OUT;
        let src: Vec<f32> = (0..sr as usize)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / sr as f32).sin())
            .collect();
        let conv = eng.convert_audio(&src, sr, 0.0, 258, 0, false, false)?;
        Ok(BenchmarkResponse {
            elapsed_ms: conv.elapsed_ms,
            rtf: conv.elapsed_ms / 1000.0,
            rms: conv.rms,
            peak: conv.peak,
            timings: conv.timings,
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            init_engine,
            get_audio_devices,
            set_reference_file,
            set_test_reference,
            record_reference_3s,
            start_realtime_vc,
            stop_realtime_vc,
            set_pitch_shift,
            set_bypass,
            get_realtime_metrics,
            convert_audio_file,
            run_benchmark,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Seed-VC Native application");
}
