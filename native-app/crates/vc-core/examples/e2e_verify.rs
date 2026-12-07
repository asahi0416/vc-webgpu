use std::path::Path;
use vc_core::audio_io::{decode_audio_file, list_audio_devices, save_wav_16bit};
use vc_core::engine::SeedVcEngine;

fn main() -> anyhow::Result<()> {
    let devs = list_audio_devices();
    println!(
        "[Devices] inputs={} outputs={} default_in={:?} default_out={:?}",
        devs.inputs.len(),
        devs.outputs.len(),
        devs.default_input,
        devs.default_output
    );

    let model_dir = Path::new("../models/seedvc");
    let mut engine = SeedVcEngine::load(model_dir)?;
    println!("[Engine] backend={}", engine.backend_label());

    let (ref_wav, ref_sr) = decode_audio_file(Path::new(r"C:\Users\terus\Downloads\音声\参考音声.mp3"))?;
    let ref_res = engine.set_reference(&ref_wav, ref_sr, "参考音声.mp3")?;
    println!(
        "[Ref] frames={} dur={:.2}s build_ms={:.1}ms",
        ref_res.frames, ref_res.seconds, ref_res.build_ms
    );

    let (src_wav, src_sr) = decode_audio_file(Path::new(r"C:\Users\terus\Downloads\音声\変換元音声.mp3"))?;
    let conv_full = engine.convert_full_audio(&src_wav, src_sr, 0.0)?;
    let out_path = Path::new("../outputs/user_eval/native_rust_speech.wav");
    if let Some(p) = out_path.parent() {
        std::fs::create_dir_all(p)?;
    }
    save_wav_16bit(out_path, &conv_full.audio, conv_full.sample_rate)?;
    println!(
        "[Full] dur={:.2}s elapsed={:.1}ms rms={:.4} pk={:.4} [W:{:.0}ms F0:{:.0}ms D:{:.0}ms BV:{:.0}ms]",
        conv_full.audio.len() as f32 / conv_full.sample_rate as f32,
        conv_full.elapsed_ms,
        conv_full.rms,
        conv_full.peak,
        conv_full.timings.whisper_ms,
        conv_full.timings.f0_ms,
        conv_full.timings.dit_ms,
        conv_full.timings.bigvgan_ms
    );

    // Live 464ms chunk benchmark (2 warm chunks)
    engine.reset_stream();
    let src44 = vc_core::dsp::resample_linear(&src_wav, src_sr, vc_core::dsp::SR_OUT);
    let c_len = engine.stream_chunk_samples;
    let r_len = engine.stream_right_samples;
    for i in 0..3 {
        let off = i * c_len;
        if off + c_len + r_len > src44.len() {
            break;
        }
        let piece = &src44[off..off + c_len];
        let right = &src44[off + c_len..off + c_len + r_len];
        let r = engine.convert_chunk_stream(piece, Some(right), 0.0)?;
        let dur_ms = c_len as f64 / vc_core::dsp::SR_OUT as f64 * 1000.0;
        println!(
            "[Live c={}] elapsed={:.1}ms/{:.0}ms (RTF {:.3}) rms={:.4} pk={:.4} skip={} [W:{:.0}ms F0:{:.0}ms D:{:.0}ms BV:{:.0}ms]",
            i + 1,
            r.elapsed_ms,
            dur_ms,
            r.elapsed_ms / dur_ms,
            r.rms,
            r.peak,
            r.skipped_silence,
            r.timings.whisper_ms,
            r.timings.f0_ms,
            r.timings.dit_ms,
            r.timings.bigvgan_ms
        );
    }
    Ok(())
}
