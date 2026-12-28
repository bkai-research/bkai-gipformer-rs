//! Shared part of the two command-line programs: read env vars, hand work to workers, print results.
use crate::audio;
use anyhow::{Context, Result, bail, ensure};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc},
    time::Instant,
};

/// Positive integer from an env var.
pub fn env(k: &str, default: usize) -> Result<usize> {
    let Ok(v) = std::env::var(k) else {
        return Ok(default);
    };
    v.parse()
        .ok()
        .filter(|n| *n > 0)
        .with_context(|| format!("{k} must be a positive integer, got {v:?}"))
}

/// On/off flag from an env var: 1 is on; 0, empty or unset is off.
pub fn flag(k: &str) -> Result<bool> {
    parse_flag(
        std::env::var_os(k)
            .map(|v| v.to_string_lossy().into_owned())
            .as_deref(),
    )
    .with_context(|| format!("variable {k}"))
}
fn parse_flag(v: Option<&str>) -> Result<bool> {
    match v {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => bail!("only 0 or 1 allowed, got {v:?}"),
    }
}
#[test]
fn flag_zero_means_off() {
    for (v, want) in [
        (None, false),
        (Some(""), false),
        (Some("0"), false),
        (Some("1"), true),
    ] {
        assert_eq!(parse_flag(v).unwrap(), want, "{v:?}");
    }
    assert!(parse_flag(Some("false")).is_err());
}

/// Transcribes `wavs` on `workers` threads; each calls `make` once to get a recogniser for a piece <= 25 s.
/// stdout: "path<TAB>text" in file order; stderr: failed files and a summary line with `note`.
/// TIME=1 prints time per piece. `t0`: when model loading started.
pub fn run<F>(
    wavs: &[String],
    workers: usize,
    t0: Instant,
    note: &str,
    make: impl Fn() -> Result<F> + Sync,
) -> Result<()>
where
    F: FnMut(&[f32]) -> Result<String>,
{
    let time = flag("TIME")?;
    // The queue is bounded, so RAM does not grow with the number of files.
    let (tx, rx) = mpsc::sync_channel::<(usize, usize, Vec<f32>)>(workers);
    let rx = Arc::new(Mutex::new(rx));
    // Result per piece (file, piece, Some(text)); (file, n, None) says the file has n pieces.
    let (done, results) = mpsc::channel::<(usize, usize, Option<Result<String>>)>();
    let (samples, bad) = std::thread::scope(|s| -> Result<_> {
        let spawn = |_| {
            let (rx, done, make) = (rx.clone(), done.clone(), &make);
            s.spawn(move || -> Result<()> {
                let mut transcribe = make()?;
                loop {
                    let next = rx.lock().expect("no panic while holding the lock").recv();
                    let Ok((file, part, x)) = next else { break };
                    let t = Instant::now();
                    let text = transcribe(&x);
                    if time {
                        eprintln!("{:.1} ms {}", t.elapsed().as_secs_f64() * 1e3, wavs[file]);
                    }
                    let _ = done.send((file, part, Some(text)));
                }
                Ok(())
            })
        };
        let hs: Vec<_> = (0..workers).map(spawn).collect();
        // Only workers hold the receiver: if all have exited (e.g. model load failed), `send` errors instead of waiting forever.
        drop(rx);
        let reader = s.spawn(move || {
            let mut samples = 0;
            for (file, w) in wavs.iter().enumerate() {
                let mut n = 0;
                match audio::read_wav(w) {
                    Ok(x) => {
                        samples += x.len();
                        for p in audio::cut(&x)
                            .into_iter()
                            .filter(|p| p.len() >= audio::MIN_SAMPLES)
                        {
                            if tx.send((file, n, p.to_vec())).is_err() {
                                return samples;
                            }
                            n += 1;
                        }
                    }
                    Err(e) => {
                        let _ = done.send((file, 0, Some(Err(e))));
                        n = 1;
                    }
                }
                let _ = done.send((file, n, None));
            }
            samples
        });
        // Print each file once it and all before it are done, so stopping midway keeps what has run.
        let (mut wait, mut next, mut bad) =
            (HashMap::<usize, (Option<usize>, Vec<_>)>::new(), 0, 0);
        for (file, part, text) in results {
            let f = wait.entry(file).or_default();
            match text {
                Some(t) => f.1.push((part, t)),
                None => f.0 = Some(part),
            }
            while wait.get(&next).is_some_and(|f| f.0 == Some(f.1.len())) {
                let (_, mut parts) = wait.remove(&next).expect("just checked");
                parts.sort_by_key(|p| p.0);
                match parts.into_iter().map(|p| p.1).collect::<Result<Vec<_>>>() {
                    Ok(p) => println!(
                        "{}\t{}",
                        wavs[next],
                        p.into_iter()
                            .filter(|p| !p.is_empty())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                    Err(e) => {
                        eprintln!("ERROR {}: {e:#}", wavs[next]);
                        bad += 1;
                    }
                }
                next += 1;
            }
        }
        for h in hs {
            h.join().expect("worker panic")?;
        }
        Ok((reader.join().expect("file reader thread panic"), bad))
    })?;
    let (secs, r) = (
        samples as f64 / audio::SAMPLE_RATE as f64,
        t0.elapsed().as_secs_f64(),
    );
    eprintln!(
        "{secs:.1}s audio in {r:.2}s (incl. model load) | {:.1}x real time | {note}",
        secs / r
    );
    ensure!(bad == 0, "{bad}/{} files failed", wavs.len());
    Ok(())
}
