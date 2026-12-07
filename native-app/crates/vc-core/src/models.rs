use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const DEFAULT_HF_REPO: &str = "sakurailina/vc-web-models";

pub const REQUIRED_MODEL_FILES: &[(&str, &str)] = &[
    ("mel_banks.json", "models/seedvc/mel_banks.json"),
    ("mel_banks.bin", "models/seedvc/mel_banks.bin"),
    ("fcpe_mel_128x513.bin", "models/seedvc/fcpe_mel_128x513.bin"),
    ("campplus_fp16.onnx", "models/seedvc/campplus_fp16.onnx"),
    ("length_regulator_fp16.onnx", "models/seedvc/length_regulator_fp16.onnx"),
    ("fcpe.onnx", "models/seedvc/fcpe.onnx"),
    ("whisper_small_enc.onnx", "models/seedvc/whisper_small_enc.onnx"),
    ("dit_student_fp16.onnx", "models/seedvc/dit_student_fp16.onnx"),
    ("bigvgan.onnx", "models/seedvc/bigvgan.onnx"),
];

/// Resolve an existing local `models/seedvc` directory (during dev) or create/download into `cache_dir`.
pub fn ensure_models<F>(
    cache_dir: &Path,
    local_override: Option<&Path>,
    mut on_progress: F,
) -> anyhow::Result<PathBuf>
where
    F: FnMut(String),
{
    // 1. Check explicit local override or dev workspace `models/seedvc`
    if let Some(dir) = local_override {
        if all_models_present(dir) {
            on_progress(format!("ローカルモデルを検出: {}", dir.display()));
            return Ok(dir.to_path_buf());
        }
    }
    let cwd_candidates = [
        PathBuf::from("models/seedvc"),
        PathBuf::from("../models/seedvc"),
        PathBuf::from("../../models/seedvc"),
    ];
    for cand in &cwd_candidates {
        if all_models_present(cand) {
            on_progress(format!("ローカルモデルを使用: {}", cand.display()));
            return Ok(cand.clone());
        }
    }

    // 2. Ensure cache directory exists and download any missing files from Hugging Face Hub
    let target_dir = cache_dir.join("seedvc");
    fs::create_dir_all(&target_dir)?;

    let total = REQUIRED_MODEL_FILES.len();
    for (idx, (local_name, hf_rel)) in REQUIRED_MODEL_FILES.iter().enumerate() {
        let dest = target_dir.join(local_name);
        if dest.exists() && dest.metadata().map(|m| m.len() > 0).unwrap_or(false) {
            continue;
        }
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            DEFAULT_HF_REPO, hf_rel
        );
        on_progress(format!(
            "モデル取得中 ({}/{}): {} ...",
            idx + 1,
            total,
            local_name
        ));
        download_file(&url, &dest, |got, total_bytes| {
            if let Some(tb) = total_bytes {
                let pct = (got as f64 / tb.max(1) as f64) * 100.0;
                on_progress(format!(
                    "モデル取得中 ({}/{}): {} ({:.1}% / {:.0}MB)",
                    idx + 1,
                    total,
                    local_name,
                    pct,
                    tb as f64 / 1048576.0
                ));
            }
        })?;
    }
    on_progress("全モデルの準備が完了しました".to_string());
    Ok(target_dir)
}

pub fn all_models_present(dir: &Path) -> bool {
    REQUIRED_MODEL_FILES.iter().all(|(name, _)| {
        let p = dir.join(name);
        p.exists() && p.metadata().map(|m| m.len() > 0).unwrap_or(false)
    })
}

fn download_file<F>(url: &str, dest: &Path, mut on_chunk: F) -> anyhow::Result<()>
where
    F: FnMut(u64, Option<u64>),
{
    let resp = ureq::get(url).call()?;
    let total_bytes = resp
        .header("Content-Length")
        .and_then(|v| v.parse::<u64>().ok());
    let tmp = dest.with_extension("part");
    let mut reader = resp.into_reader();
    let mut file = fs::File::create(&tmp)?;
    let mut buf = vec![0u8; 256 * 1024];
    let mut got = 0u64;
    let mut last_report = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        got += n as u64;
        if got - last_report >= 4 * 1024 * 1024 {
            last_report = got;
            on_chunk(got, total_bytes);
        }
    }
    file.flush()?;
    drop(file);
    fs::rename(&tmp, dest)?;
    on_chunk(got, total_bytes);
    Ok(())
}
