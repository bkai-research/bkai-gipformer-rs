//! Reads wav, cuts long audio, and Kaldi-style log-mel fbank (same parameters as sherpa-onnx / lhotse).
use anyhow::{Result, ensure};
use realfft::RealFftPlanner;
use std::f32::consts::PI;

pub const SAMPLE_RATE: usize = 16_000;
pub const MELS: usize = 80;
const FRAME: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
/// Pieces shorter than 0.1 s are skipped, as in the Python harness.
pub const MIN_SAMPLES: usize = SAMPLE_RATE / 10;

pub fn read_wav(path: &str) -> Result<Vec<f32>> {
    parse_wav(std::io::BufReader::new(std::fs::File::open(path)?))
}

/// 16 kHz wav, channels mixed to one, samples in [-1, 1].
pub fn parse_wav(r: impl std::io::Read) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::new(r)?;
    let spec = r.spec();
    // NOTE: no resampling; if needed, `ffmpeg -i in -ar 16000 -ac 1 out.wav`.
    ensure!(
        spec.sample_rate as usize == SAMPLE_RATE,
        "need 16 kHz wav, this file is {} Hz",
        spec.sample_rate
    );
    ensure!(
        spec.channels > 0 && spec.bits_per_sample > 0,
        "malformed wav"
    );
    let x: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.map(|v| v as f32 / scale))
                .collect::<Result<_, _>>()?
        }
    };
    ensure!(x.iter().all(|v| v.is_finite()), "NaN/Inf sample");
    let ch = spec.channels as usize;
    Ok(x.chunks_exact(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect())
}

/// Cuts audio > 25 s at the quietest 0.1 s frame in the last 5 s of each 25 s window.
pub fn cut(mut x: &[f32]) -> Vec<&[f32]> {
    const W: usize = 25 * SAMPLE_RATE;
    const B: usize = 5 * SAMPLE_RATE;
    const F: usize = SAMPLE_RATE / 10;
    let mut out = vec![];
    while x.len() > W {
        let energy = |c: &[f32]| c.iter().map(|v| v * v).sum::<f32>();
        let (i, _) = x[W - B..W]
            .chunks_exact(F)
            .map(energy)
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("a window always has 50 frames");
        let (head, tail) = x.split_at(W - B + i * F + F / 2);
        out.push(head);
        x = tail;
    }
    out.push(x);
    out
}

pub struct Fbank {
    fft: std::sync::Arc<dyn realfft::RealToComplex<f32>>,
    window: Vec<f32>,
    /// (first FFT bin, weights) of each mel filter.
    mel: Vec<(usize, Vec<f32>)>,
}

impl Fbank {
    pub fn new() -> Self {
        let to_mel = |f: f32| 1127.0 * (1.0 + f / 700.0).ln();
        let (lo, hi) = (to_mel(20.0), to_mel(SAMPLE_RATE as f32 / 2.0 - 400.0));
        let step = (hi - lo) / (MELS + 1) as f32;
        let mel = (0..MELS)
            .map(|b| {
                let left = lo + b as f32 * step;
                let right = left + 2.0 * step;
                let w: Vec<(usize, f32)> = (0..FFT / 2)
                    .map(|i| (i, to_mel(i as f32 * SAMPLE_RATE as f32 / FFT as f32)))
                    .filter(|&(_, m)| m > left && m < right)
                    .map(|(i, m)| (i, ((m - left) / step).min((right - m) / step)))
                    .collect();
                (
                    w.first().map_or(0, |p| p.0),
                    w.iter().map(|p| p.1).collect(),
                )
            })
            .collect();
        Self {
            fft: RealFftPlanner::new().plan_fft_forward(FFT),
            window: (0..FRAME)
                .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f32 / (FRAME - 1) as f32).cos()).powf(0.85))
                .collect(),
            mel,
        }
    }

    /// Returns (T * 80) row-major; snip_edges = false, dither = 0.
    pub fn compute(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() as isize;
        let frames = (x.len() + SHIFT / 2) / SHIFT;
        let mut out = Vec::with_capacity(frames * MELS);
        let mut buf = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        for t in 0..frames {
            let start = (t * SHIFT + SHIFT / 2) as isize - (FRAME / 2) as isize;
            for (i, b) in buf[..FRAME].iter_mut().enumerate() {
                let mut s = start + i as isize;
                // Reflect at both ends.
                while s < 0 || s >= n {
                    s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
                }
                *b = x[s as usize];
            }
            let mean = buf[..FRAME].iter().sum::<f32>() / FRAME as f32;
            buf[..FRAME].iter_mut().for_each(|v| *v -= mean);
            for i in (1..FRAME).rev() {
                buf[i] -= 0.97 * buf[i - 1];
            }
            buf[0] -= 0.97 * buf[0];
            for (b, w) in buf.iter_mut().zip(&self.window) {
                *b *= w;
            }
            buf[FRAME..].fill(0.0);
            self.fft
                .process(&mut buf, &mut spec)
                .expect("buffer size comes from the planner itself");
            out.extend(self.mel.iter().map(|(first, w)| {
                let e: f32 = w
                    .iter()
                    .zip(&spec[*first..])
                    .map(|(w, c)| w * c.norm_sqr())
                    .sum();
                e.max(f32::EPSILON).ln()
            }));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Outside data: corrupting any header byte may only return an error, never panic.
    #[test]
    fn corrupt_header_never_panics() {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut b = std::io::Cursor::new(vec![]);
        let mut w = hound::WavWriter::new(&mut b, spec).unwrap();
        (0..64).for_each(|i| w.write_sample(i as i16).unwrap());
        w.finalize().unwrap();
        let good = b.into_inner();
        assert_eq!(parse_wav(&good[..]).unwrap().len(), 32);
        for i in 0..good.len().min(60) {
            for v in 0..=255 {
                let mut x = good.clone();
                x[i] = v;
                let _ = parse_wav(&x[..]);
            }
            let _ = parse_wav(&good[..i]);
        }
    }

    #[test]
    fn cut_keeps_every_sample_and_splits_at_silence() {
        let mut x = vec![0.5f32; 60 * SAMPLE_RATE];
        x[22 * SAMPLE_RATE..22 * SAMPLE_RATE + 1600].fill(0.0);
        let parts = cut(&x);
        assert_eq!(parts[0].len(), 22 * SAMPLE_RATE + 800);
        assert!(parts.iter().all(|p| p.len() <= 25 * SAMPLE_RATE));
        assert_eq!(parts.concat(), x);
    }

    #[test]
    fn fbank_shape_and_tone_peak() {
        let x: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| (2.0 * PI * 1000.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let f = Fbank::new().compute(&x);
        assert_eq!(f.len(), 100 * MELS);
        let row = &f[50 * MELS..51 * MELS];
        let peak = (0..MELS)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap();
        // 1 kHz = 1000 mel; mel step ~34.1 from 31.7 => filter 27-28.
        assert!((27..=28).contains(&peak), "peak {peak}");
    }

    #[test]
    fn fbank_handles_clip_shorter_than_a_frame() {
        assert_eq!(Fbank::new().compute(&[0.1; 100]).len(), MELS);
    }
}
