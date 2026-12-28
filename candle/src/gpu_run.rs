//! Commands `gpu` and `check-gpu`: fbank on CPU, encoder and beam search on GPU.
use crate::same;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, Tensor, safetensors::load};
use gipformer_candle::{gpu::Gpu, search};
use gipformer_core::{
    audio,
    cli::{env, flag},
    search::Tokens,
};
use std::{cmp::Reverse, time::Instant};

/// A piece <= 25 s: (file index, piece index, audio samples).
type Piece = (usize, usize, Vec<f32>);

/// Max fbank frames per batch, padding included. `encode` takes pieces longest first and returns results for a leading part of them.
struct Encoder(usize);
impl Encoder {
    fn encode(&self, g: &Gpu, feats: &[&[f32]]) -> Result<(Tensor, Vec<usize>)> {
        let longest = feats.first().context("empty batch")?.len() / audio::MELS;
        let n = (self.0 / longest.max(1)).clamp(1, feats.len());
        g.encode(&feats[..n], audio::MELS, &mut |_, _| Ok(()))
    }
}

fn encoder() -> Result<Encoder> {
    Ok(Encoder(env("BATCH", 300)? * 100))
}

/// Recognition for the server: batches the waiting pieces.
#[cfg(feature = "server")]
pub struct Batcher {
    g: Gpu,
    enc: Encoder,
    tokens: Tokens,
    beam: usize,
}
#[cfg(feature = "server")]
impl Batcher {
    pub fn load(dir: &str) -> Result<Self> {
        let mut b = Self {
            g: open(dir)?,
            enc: encoder()?,
            tokens: Tokens::load(dir)?,
            beam: env("BEAM", 4)?,
        };
        // Warm up a few lengths so the first request does not wait for the GPU to start.
        for secs in [1, 6, 12, 24] {
            b.some(&[&vec![0.0; secs * 100 * audio::MELS]])?;
        }
        Ok(b)
    }

    /// `feats` longest first; returns text for a leading part of them.
    fn some(&mut self, feats: &[&[f32]]) -> Result<Vec<String>> {
        let (e, n) = self.enc.encode(&self.g, feats)?;
        self.g
            .search(&e, &n, self.beam, self.tokens.unk)?
            .iter()
            .map(|ys| self.tokens.text(ys))
            .collect()
    }

    /// Runs until all senders close.
    pub fn serve(&mut self, jobs: std::sync::mpsc::Receiver<crate::server::Job>) {
        while let Ok(first) = jobs.recv() {
            let mut todo: Vec<_> = std::iter::once(first)
                .chain(jobs.try_iter())
                .filter(|j| !j.reply.is_closed())
                .collect();
            todo.sort_by_key(|j| Reverse(j.feats.len()));
            while !todo.is_empty() {
                let feats: Vec<&[f32]> = todo.iter().map(|j| &j.feats[..]).collect();
                match self.some(&feats) {
                    Ok(texts) => {
                        for (j, t) in todo.drain(..texts.len()).zip(texts) {
                            let _ = j.reply.send(Ok(t));
                        }
                    }
                    // A bad piece must not break other people's pieces: rerun them one by one.
                    Err(_) => {
                        for j in todo.drain(..) {
                            let _ = j
                                .reply
                                .send(self.some(&[&j.feats]).map(|mut t| t.remove(0)));
                        }
                    }
                }
            }
        }
    }
}

fn open(dir: &str) -> Result<Gpu> {
    let dtype = if flag("F16")? { DType::F16 } else { DType::F32 };
    Gpu::load(&format!("{dir}/model.safetensors"), dtype)
}

/// Compares each block with a 1-utterance PyTorch reference. With F16=1 only prints differences.
pub fn check(dir: &str) -> Result<()> {
    let r = load(format!("{dir}/ref.safetensors"), &Device::Cpu)?;
    let f = r["fbank"].flatten_all()?.to_vec1::<f32>()?;
    let mut bad = 0;
    let g = open(dir)?;
    let (e, n) = g.encode(&[&f], audio::MELS, &mut |n, x| {
        let x = x
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        if let Err(e) = same(n, &x, &r[n].flatten_all()?) {
            println!("  FAIL: {e:#}");
            bad += 1;
        }
        Ok(())
    })?;
    // GPU beam search must give the same text as the CPU one on the same encoder output.
    let shared = search::Shared::load(dir, 4)?;
    let cpu = search::Recognizer::new(&shared)
        .search(&e.get(0)?.narrow(0, 0, n[0])?.to_device(&Device::Cpu)?)?;
    let gpu = shared
        .tokens
        .text(&g.search(&e, &n, 4, shared.tokens.unk)?[0])?;
    println!("beam GPU: {gpu}");
    ensure!(cpu == gpu, "GPU beam differs from CPU: {cpu}");
    ensure!(
        flag("F16")? || bad == 0,
        "{bad} blocks do not match PyTorch"
    );
    Ok(())
}

/// BATCH = seconds of audio (padding included) per batch; F16=1 uses fp16; SERIAL=1 runs one by one to measure latency.
pub fn run(dir: &str, wavs: &[String]) -> Result<()> {
    let workers = env(
        "WORKERS",
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .div_ceil(2),
    )?;
    let t0 = Instant::now();
    let (tokens, beam) = (Tokens::load(dir)?, env("BEAM", 4)?);
    let (g, enc) = (open(dir)?, encoder()?);
    let mut pieces: Vec<Piece> = vec![];
    let mut bad = vec![false; wavs.len()];
    // NOTE: loads all audio into RAM to sort by length; for many hours of audio, split into chunks.
    for (file, w) in wavs.iter().enumerate() {
        let x = match audio::read_wav(w) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("ERROR {w}: {e:#}");
                bad[file] = true;
                continue;
            }
        };
        let cut = audio::cut(&x)
            .into_iter()
            .filter(|p| p.len() >= audio::MIN_SAMPLES)
            .enumerate();
        pieces.extend(cut.map(|(n, p)| (file, n, p.to_vec())));
    }
    let secs = pieces.iter().map(|p| p.2.len()).sum::<usize>() as f64 / audio::SAMPLE_RATE as f64;
    // Warm up with one piece so timing does not include GPU startup.
    if let Some(p) = pieces.first() {
        let (e, n) = enc.encode(&g, &[&audio::Fbank::new().compute(&p.2)])?;
        g.search(&e, &n, beam, tokens.unk)?;
    }
    let ready = t0.elapsed().as_secs_f64();
    if flag("SERIAL")? {
        let fb = audio::Fbank::new();
        for (file, _, x) in &pieces {
            let t = Instant::now();
            let ms = || t.elapsed().as_secs_f64() * 1e3;
            let f = fb.compute(x);
            let a = ms();
            let (e, n) = enc.encode(&g, &[&f])?;
            g.wait()?;
            let b = ms();
            let text = tokens.text(&g.search(&e, &n, beam, tokens.unk)?[0])?;
            let c = ms();
            eprintln!(
                "{c:.1} ms = fbank {a:.1} + encoder {:.1} + beam {:.1} | {:.1}s",
                b - a,
                c - b,
                x.len() as f64 / 16e3
            );
            println!("{}\t{text}", wavs[*file]);
        }
        return report(&bad);
    }
    let t1 = Instant::now();
    pieces.sort_by_key(|p| Reverse(p.2.len()));
    let feats: Vec<Vec<f32>> = std::thread::scope(|s| {
        let pieces = &pieces;
        let work = |w| {
            move || {
                let f = audio::Fbank::new();
                pieces
                    .iter()
                    .skip(w)
                    .step_by(workers)
                    .map(|p| f.compute(&p.2))
                    .collect::<Vec<_>>()
            }
        };
        let h: Vec<_> = (0..workers).map(|w| s.spawn(work(w))).collect();
        let mut parts: Vec<_> = h
            .into_iter()
            .map(|h| h.join().expect("fbank panic").into_iter())
            .collect();
        (0..pieces.len())
            .map(|i| parts[i % workers].next().expect("enough pieces"))
            .collect()
    });
    let fbank = t1.elapsed().as_secs_f64();
    let feats: Vec<&[f32]> = feats.iter().map(Vec::as_slice).collect();
    let (mut encoder, mut batches, mut texts) = (0.0, 0, vec![]);
    while texts.len() < feats.len() {
        let t = Instant::now();
        let (e, len) = enc.encode(&g, &feats[texts.len()..])?;
        g.wait()?;
        batches += 1;
        encoder += t.elapsed().as_secs_f64();
        for ys in g.search(&e, &len, beam, tokens.unk)? {
            let p = &pieces[texts.len()];
            texts.push((p.0, p.1, tokens.text(&ys)?));
        }
    }
    let total = t1.elapsed().as_secs_f64();
    texts.sort();
    for (file, w) in wavs.iter().enumerate().filter(|f| !bad[f.0]) {
        let t: Vec<&str> = texts
            .iter()
            .filter(|t| t.0 == file && !t.2.is_empty())
            .map(|t| t.2.as_str())
            .collect();
        println!("{w}\t{}", t.join(" "));
    }
    eprintln!(
        "{secs:.0}s audio, {batches} batch | setup {ready:.2}s | processing {total:.3}s = {:.0} x real time (fbank {fbank:.3}, encoder {encoder:.3}, beam and text {:.3})",
        secs / total,
        total - fbank - encoder
    );
    report(&bad)
}

/// Exits with an error if any file could not be read.
fn report(bad: &[bool]) -> Result<()> {
    let n = bad.iter().filter(|b| **b).count();
    ensure!(n == 0, "{n}/{} files failed", bad.len());
    Ok(())
}
