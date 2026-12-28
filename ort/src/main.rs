mod model;

use anyhow::{Result, bail};
use gipformer_core::cli::{self, env};
use std::{path::Path, time::Instant};

/// gipformer-ort <model dir> <a.wav> [b.wav ...]
/// Env vars: WORKERS (pieces run at once), THREADS (threads per worker), BEAM, TIME (print time per piece).
/// stdout: one "path<TAB>text" per line; stderr: speed and failed files.
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, wavs @ ..] = &args[..] else {
        bail!("usage: gipformer-ort <model dir> <a.wav> [b.wav ...]")
    };
    if wavs.is_empty() {
        bail!("no wav files given")
    }
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = env(
        "WORKERS",
        if wavs.len() > 1 { cores.div_ceil(2) } else { 1 },
    )?;
    let (threads, beam) = (
        env("THREADS", (cores / 2 / workers).max(1))?,
        env("BEAM", 4)?,
    );
    let (dir, t0) = (Path::new(dir), Instant::now());
    let ort = model::environment(dir)?;
    // One session set per worker: `Session::run` needs &mut.
    cli::run(
        wavs,
        workers,
        t0,
        &format!("{workers} worker x {threads} threads"),
        || {
            let mut rec = model::Recognizer::load(&ort, dir, threads, beam)?;
            Ok(move |x: &[f32]| rec.transcribe(x))
        },
    )
}
