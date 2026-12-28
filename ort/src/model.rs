//! Zipformer transducer: encoder / decoder / joiner ONNX + modified beam search.
use anyhow::{Context, Result, anyhow, ensure};
use gipformer_core::{
    audio::{Fbank, MELS},
    search::{CACHE, Ctx, Tokens, beam_search},
};
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::{collections::HashMap, path::Path};

/// The int8 joiner picks its quantisation scale per batch, so ask one frame at a time: text must not depend on batching.
const AHEAD: usize = 1;

pub struct Recognizer {
    encoder: Session,
    decoder: Session,
    joiner: Session,
    tokens: Tokens,
    fbank: Fbank,
    beam: usize,
    /// Decoder output per context.
    dec_cache: HashMap<Ctx, Vec<f32>>,
}

fn session(env: &Environment, path: &Path, threads: usize) -> Result<Session> {
    let build = || -> ort::Result<Session> {
        Session::builder(env)?
            .with_intra_threads(threads)?
            .commit_from_file(path)
    };
    build().map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// Loads ONNX Runtime from `ORT_DYLIB_PATH`, by default the library file in the model folder.
pub fn environment(dir: &Path) -> Result<Environment> {
    use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
    let lib = std::env::var_os("ORT_DYLIB_PATH")
        .map(Into::into)
        .unwrap_or_else(|| dir.join(format!("{DLL_PREFIX}onnxruntime{DLL_SUFFIX}")));
    let env = ort::init_from(&lib).with_context(|| format!("loading {}", lib.display()))?;
    Ok(env.with_telemetry(false).build()?)
}

impl Recognizer {
    pub fn load(env: &Environment, dir: &Path, threads: usize, beam: usize) -> Result<Self> {
        Ok(Self {
            encoder: session(env, &dir.join("encoder.onnx"), threads)?,
            decoder: session(env, &dir.join("decoder.onnx"), 1)?,
            joiner: session(env, &dir.join("joiner.onnx"), 1)?,
            tokens: Tokens::load(dir)?,
            fbank: Fbank::new(),
            beam,
            dec_cache: HashMap::new(),
        })
    }

    /// A piece <= 25 s, already cut.
    pub fn transcribe(&mut self, x: &[f32]) -> Result<String> {
        let feats = self.fbank.compute(x);
        let frames = feats.len() / MELS;
        let lens = [frames as i64];
        let out = self.encoder.run(ort::inputs![
            "x" => TensorRef::from_array_view(([1, frames, MELS], &feats[..]))?,
            "x_lens" => TensorRef::from_array_view(([1], &lens[..]))?,
        ])?;
        let (shape, enc) = out["encoder_out"].try_extract_tensor::<f32>()?;
        let dim = shape[2] as usize;
        let len = out["encoder_out_lens"].try_extract_tensor::<i64>()?.1[0] as usize;

        ensure!(
            enc.iter().all(|v| v.is_finite()),
            "encoder output has NaN/Inf"
        );

        let (decoder, joiner, cache) = (&mut self.decoder, &mut self.joiner, &mut self.dec_cache);
        if cache.len() > CACHE {
            cache.clear();
        }
        let ys = beam_search(len, AHEAD, self.beam, self.tokens.unk, |f, need| {
            let (mut e, mut d) = (vec![], vec![]);
            for ctx in need {
                if !cache.contains_key(ctx) {
                    let out = decoder.run(
                        ort::inputs!["y" => TensorRef::from_array_view(([1, 2], &ctx[..]))?],
                    )?;
                    cache.insert(
                        *ctx,
                        out["decoder_out"].try_extract_tensor::<f32>()?.1.to_vec(),
                    );
                }
                e.extend_from_slice(&enc[f.start * dim..f.end * dim]);
                d.extend(cache[ctx].repeat(f.len()));
            }
            let n = need.len() * f.len();
            let out = joiner.run(ort::inputs![
                "encoder_out" => TensorRef::from_array_view(([n, dim], &e[..]))?,
                "decoder_out" => TensorRef::from_array_view(([n, dim], &d[..]))?,
            ])?;
            Ok(out["logit"].try_extract_tensor::<f32>()?.1.to_vec())
        })?;
        self.tokens.text(&ys)
    }
}
