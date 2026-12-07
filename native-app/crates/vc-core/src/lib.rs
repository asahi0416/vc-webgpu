pub mod audio_io;
pub mod dsp;
pub mod engine;
pub mod models;

#[cfg(test)]
mod tests {
    use super::dsp::*;

    #[test]
    fn sparse_bank_matches_dense_bit_exact() {
        let rows = 8;
        let cols = 64;
        let mut dense = vec![0.0f32; rows * cols];
        for m in 0..rows {
            let s = m * 6 + 2;
            let e = (s + 8).min(cols - 1);
            for k in s..=e {
                dense[m * cols + k] = (k as f32 + 1.0) * 0.05;
            }
        }
        let sb = SparseBank::from_dense(&dense, rows, cols);
        let x: Vec<f32> = (0..cols).map(|k| ((k as f32) * 0.31).sin().abs() + 0.1).collect();
        for m in 0..rows {
            let mut d = 0.0f32;
            for k in 0..cols {
                d += dense[m * cols + k] * x[k];
            }
            assert_eq!(d, sb.dot_row(m, &x));
        }
    }

    #[test]
    fn best_reference_segment_skips_leading_silence() {
        let sr = 44100u32;
        let mut wav = vec![0.0f32; sr as usize * 6];
        for i in (sr as usize * 2)..(sr as usize * 6) {
            wav[i] = 0.2 * (i as f32 * 0.05).sin();
        }
        let seg = pick_best_reference_segment(&wav, sr, 8.0, 3.0);
        assert!(seg.len() >= sr as usize * 3);
        assert!(compute_rms(&seg[..sr as usize]) > 0.05);
    }

    #[test]
    fn mulberry32_randn_is_deterministic_and_zero_mean() {
        let a = make_mulberry32_randn(42, 4096);
        let b = make_mulberry32_randn(42, 4096);
        assert_eq!(a, b);
        let mean: f32 = a.iter().sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.08);
    }
}
