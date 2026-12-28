//! CPU recognition of one piece: fbank, encoder, beam search.
use crate::model::Model;
use anyhow::{Result, ensure};
use candle_core::Tensor;
use gipformer_core::{
    audio::{Fbank, MELS},
    search::{CACHE, Ctx, Tokens, beam_search},
};
use std::collections::HashMap;

/// Frames scored at once per context. The main cost is reading the 512 x 2000 matrix from RAM,
/// so batching more frames costs almost nothing.
const AHEAD: usize = 8;

/// Read-only part, shared by all workers.
pub struct Shared {
    model: Model,
    pub tokens: Tokens,
    beam: usize,
}
impl Shared {
    pub fn load(dir: &str, beam: usize) -> Result<Self> {
        Ok(Self {
            model: Model::load(&format!("{dir}/model.safetensors"))?,
            tokens: Tokens::load(dir)?,
            beam,
        })
    }
}

/// Per-worker part.
pub struct Recognizer<'a> {
    shared: &'a Shared,
    fbank: Fbank,
    dec_cache: HashMap<Ctx, Tensor>,
}
impl<'a> Recognizer<'a> {
    pub fn new(shared: &'a Shared) -> Self {
        Self {
            shared,
            fbank: Fbank::new(),
            dec_cache: HashMap::new(),
        }
    }

    /// A piece <= 25 s, already cut.
    pub fn transcribe(&mut self, x: &[f32]) -> Result<String> {
        self.recognize(&self.fbank.compute(x))
    }

    /// Like `transcribe`, from precomputed fbank (frames x mels).
    pub fn recognize(&mut self, feats: &[f32]) -> Result<String> {
        let enc = self.shared.model.encode(feats, MELS, &mut |_, _| Ok(()))?;
        self.search(&self.shared.model.encoder_proj.forward(&enc)?)
    }

    /// Beam search on (frames, 512) past encoder_proj.
    pub fn search(&mut self, enc: &Tensor) -> Result<String> {
        ensure!(
            enc.sum_all()?.to_scalar::<f32>()?.is_finite(),
            "encoder output has NaN/Inf"
        );
        let (
            Shared {
                model,
                tokens,
                beam,
            },
            cache,
        ) = (self.shared, &mut self.dec_cache);
        if cache.len() > CACHE {
            cache.clear();
        }
        let ys = beam_search(enc.dim(0)?, AHEAD, *beam, tokens.unk, |f, need| {
            let frames = enc.narrow(0, f.start, f.len())?;
            let mut x = Vec::with_capacity(need.len());
            for &ctx in need {
                if !cache.contains_key(&ctx) {
                    cache.insert(ctx, model.decode(ctx)?);
                }
                x.push(frames.broadcast_add(&cache[&ctx])?);
            }
            Ok(model.join(&Tensor::cat(&x, 0)?)?.flatten_all()?.to_vec1()?)
        })?;
        tokens.text(&ys)
    }
}
