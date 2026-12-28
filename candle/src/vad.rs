//! Finds speech regions with Silero VAD v6 (`DIR/vad.onnx`, the version that takes a whole sequence in one run).
//! Each region must be transcribed on its own: gluing regions into one audio makes the model drop more text than using no VAD.
use anyhow::{Result, anyhow};
use gipformer_core::audio::SAMPLE_RATE;
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::path::Path;

/// Each probability covers 512 samples (32 ms), plus the 64 samples before.
const HOP: usize = 512;
const BEFORE: usize = 64;
/// Speech starts when the probability reaches ON and ends below OFF.
const ON: f32 = 0.5;
const OFF: f32 = 0.35;
/// Pad both ends of each region; merge regions less than GAP apart.
const PAD: usize = SAMPLE_RATE * 3 / 10;
const GAP: usize = SAMPLE_RATE;

pub struct Vad(Session);

impl Vad {
    pub fn load(env: &Environment, path: &Path) -> Result<Self> {
        gipdec::cpu_session(env, path)
            .map(Self)
            .map_err(|e| anyhow!("{}: {e}", path.display()))
    }

    /// Speech regions [start, end), in samples.
    pub fn speech(&mut self, x: &[f32]) -> Result<Vec<(usize, usize)>> {
        let n = x.len().div_ceil(HOP);
        let mut rows = vec![0f32; n * (BEFORE + HOP)];
        for (i, row) in rows.chunks_exact_mut(BEFORE + HOP).enumerate() {
            let (s, e) = (i * HOP, ((i + 1) * HOP).min(x.len()));
            if i > 0 {
                row[..BEFORE].copy_from_slice(&x[s - BEFORE..s]);
            }
            row[BEFORE..BEFORE + e - s].copy_from_slice(&x[s..e]);
        }
        let zero = [0f32; 128];
        let out = self.0.run(ort::inputs![
            "input" => TensorRef::from_array_view(([n, BEFORE + HOP], &rows[..]))?,
            "h" => TensorRef::from_array_view(([1usize, 1, 128], &zero[..]))?,
            "c" => TensorRef::from_array_view(([1usize, 1, 128], &zero[..]))?,
        ])?;
        Ok(regions(
            out["speech_probs"].try_extract_tensor::<f32>()?.1,
            x.len(),
        ))
    }
}

fn regions(p: &[f32], len: usize) -> Vec<(usize, usize)> {
    let (mut out, mut from): (Vec<(usize, usize)>, _) = (vec![], None);
    for (i, v) in p.iter().copied().chain([0.0]).enumerate() {
        match from {
            None if v >= ON => from = Some(i * HOP),
            Some(s) if v < OFF => {
                from = None;
                match out.last_mut() {
                    Some(last) if s - last.1 < GAP => last.1 = i * HOP,
                    _ => out.push((s, i * HOP)),
                }
            }
            _ => {}
        }
    }
    out.into_iter()
        .map(|(s, e)| (s.saturating_sub(PAD), (e + PAD).min(len)))
        .collect()
}

#[test]
fn regions_merge_close_and_split_far() {
    let mut p = vec![0.0; 200];
    p[10..20].fill(0.9);
    p[20..30].fill(0.4); // still above OFF, so still speech
    p[40..50].fill(0.9); // 10 steps apart = 0.32 s: merged
    p[120..200].fill(0.9); // 70 steps apart = 2.2 s: split; runs to the end of audio
    let len = 200 * HOP - 100;
    assert_eq!(
        regions(&p, len),
        [(10 * HOP - PAD, 50 * HOP + PAD), (120 * HOP - PAD, len)]
    );
    assert!(regions(&[0.1; 50], 50 * HOP).is_empty());
}
