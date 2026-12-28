//! Commands `serve`, `serve-gpu` and `serve-npu`: load the model once, take wav over HTTP.
//!   POST /transcribe   body is a 16 kHz wav file -> {"text", "audio_seconds", "ms"}
//!   GET  /health       -> ok
//! Env vars: ADDR (default 127.0.0.1:8080), MAX_MB (file size, 20 MB ~ 11 min), QUEUE (requests accepted at once), WORKERS, BEAM.
// NOTE: no login or HTTPS; to expose it, put it behind nginx.
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use gipformer_candle::search::{Recognizer, Shared};
use gipformer_core::{audio, cli::env};
use http_body_util::{BodyExt, Limited};
use serde_json::json;
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio::sync::{Semaphore, oneshot};

/// Max time to wait for the client to send the whole file.
const UPLOAD: Duration = Duration::from_secs(60);
/// On shutdown, wait at most this long for running requests.
const DRAIN: Duration = Duration::from_secs(30);

/// Fbank of a piece <= 25 s (NPU: of a whole speech region, any length) and where to send the result.
pub struct Job {
    pub feats: Vec<f32>,
    pub reply: oneshot::Sender<Result<String>>,
}

/// Splits audio into pieces recognised separately, in order.
pub type Split = Box<dyn Fn(&[f32]) -> Result<Vec<&[f32]>> + Send + Sync>;

struct App {
    jobs: mpsc::Sender<Job>,
    slots: Semaphore,
    fbank: audio::Fbank,
    max_bytes: usize,
    split: Split,
}

fn error(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({ "error": msg.to_string() }))).into_response()
}

/// Reads and discards the body before refusing; else a client mid-send sees only a dropped connection, not the status.
async fn refuse(body: Body, max: usize, res: Response) -> Response {
    let mut body = Limited::new(body, max);
    let _ = tokio::time::timeout(UPLOAD, async {
        while let Some(Ok(_)) = body.frame().await {}
    })
    .await;
    res
}

async fn transcribe(State(app): State<Arc<App>>, req: Request) -> Response {
    let t = Instant::now();
    // Take a slot before holding the body in RAM. Each costs at most about 7x the file size (8-bit wav expands to f32, fbank).
    let Ok(_slot) = app.slots.try_acquire() else {
        return refuse(
            req.into_body(),
            app.max_bytes,
            error(
                StatusCode::SERVICE_UNAVAILABLE,
                "server is overloaded, try again later",
            ),
        )
        .await;
    };
    let too_big = || {
        error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("file is larger than {} MB", app.max_bytes >> 20),
        )
    };
    let size = req
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok()?.parse::<usize>().ok());
    if size.is_some_and(|n| n > app.max_bytes) {
        return refuse(req.into_body(), app.max_bytes * 4, too_big()).await;
    }
    let body = match tokio::time::timeout(UPLOAD, to_bytes(req.into_body(), app.max_bytes)).await {
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "file upload too slow"),
        Ok(Err(_)) => return too_big(),
        Ok(Ok(b)) => b,
    };
    let a = app.clone();
    let split = move || -> Result<_> {
        let x = audio::parse_wav(&body[..])?;
        drop(body);
        let mut replies = vec![];
        for p in (a.split)(&x)?
            .into_iter()
            .filter(|p| p.len() >= audio::MIN_SAMPLES)
        {
            let (reply, r) = oneshot::channel();
            // An error here means the worker stopped; `r` will report it.
            let _ = a.jobs.send(Job {
                feats: a.fbank.compute(p),
                reply,
            });
            replies.push(r);
        }
        Ok((replies, x.len() as f64 / audio::SAMPLE_RATE as f64))
    };
    let (replies, secs) = match tokio::task::spawn_blocking(split).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, format!("cannot read wav: {e:#}")),
        Err(_) => return error(StatusCode::BAD_REQUEST, "cannot read wav"),
    };
    let mut texts = vec![];
    for r in replies {
        match r.await {
            Ok(Ok(t)) if t.is_empty() => {}
            Ok(Ok(t)) => texts.push(t),
            Ok(Err(e)) => {
                eprintln!("ERROR recognition: {e:#}");
                return error(StatusCode::INTERNAL_SERVER_ERROR, "recognition failed");
            }
            Err(_) => return error(StatusCode::INTERNAL_SERVER_ERROR, "worker stopped"),
        }
    }
    Json(json!({ "text": texts.join(" "), "audio_seconds": secs, "ms": t.elapsed().as_secs_f64() * 1e3 })).into_response()
}

fn router(jobs: mpsc::Sender<Job>, queue: usize, max_bytes: usize, split: Split) -> Router {
    let app = App {
        jobs,
        slots: Semaphore::new(queue),
        fbank: audio::Fbank::new(),
        max_bytes,
        split,
    };
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/transcribe", post(transcribe))
        .with_state(Arc::new(app))
}

/// Runs a worker on its own thread. If it panics, stop the process, so no live server is left not answering.
pub fn spawn(f: impl FnOnce() + Send + 'static) -> JoinHandle<()> {
    std::thread::spawn(|| {
        if catch_unwind(AssertUnwindSafe(f)).is_err() {
            eprintln!("ERROR: worker panic, stopping server");
            std::process::exit(1);
        }
    })
}

fn cpu(dir: &str, jobs: mpsc::Receiver<Job>) -> Result<Vec<JoinHandle<()>>> {
    let workers = env(
        "WORKERS",
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .div_ceil(2),
    )?;
    let shared = Arc::new(Shared::load(dir, env("BEAM", 4)?)?);
    let jobs = Arc::new(Mutex::new(jobs));
    let work = |_| {
        let (shared, jobs) = (shared.clone(), jobs.clone());
        spawn(move || {
            let mut rec = Recognizer::new(&shared);
            loop {
                let next = jobs.lock().expect("no panic while holding the lock").recv();
                let Ok(j) = next else { break };
                // Skip the work if the client has gone.
                if !j.reply.is_closed() {
                    let _ = j.reply.send(rec.recognize(&j.feats));
                }
            }
        })
    };
    Ok((0..workers).map(work).collect())
}

#[cfg(feature = "cuda")]
fn gpu(dir: &str, jobs: mpsc::Receiver<Job>) -> Result<Vec<JoinHandle<()>>> {
    // All GPU things live on one thread.
    let (dir, (ready, loaded)) = (dir.to_string(), mpsc::channel());
    let h = spawn(move || {
        match crate::gpu_run::Batcher::load(&dir) {
            Ok(mut b) => {
                let _ = ready.send(Ok(()));
                b.serve(jobs);
            }
            Err(e) => {
                let _ = ready.send(Err(e));
            }
        };
    });
    loaded.recv().context("GPU thread stopped")??;
    Ok(vec![h])
}

async fn stop() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}

#[derive(Clone, Copy)]
pub enum Device {
    Cpu,
    Gpu,
    Npu,
}

pub fn run(dir: &str, on: Device) -> Result<()> {
    let addr = std::env::var("ADDR").unwrap_or_else(|_| "127.0.0.1:8080".into());
    let (queue, max) = (env("QUEUE", 32)?, env("MAX_MB", 20)? << 20);
    let t = Instant::now();
    let (tx, rx) = mpsc::channel();
    let fixed: Split = Box::new(|x| Ok(audio::cut(x)));
    let (workers, split) = match on {
        Device::Cpu => (cpu(dir, rx)?, fixed),
        #[cfg(feature = "cuda")]
        Device::Gpu => (gpu(dir, rx)?, fixed),
        #[cfg(feature = "npu")]
        Device::Npu => crate::npu::serve(dir, env("BEAM", 4)?, rx)?,
        #[allow(unreachable_patterns)]
        _ => anyhow::bail!(
            "serve-gpu needs a build with --features cuda, serve-npu with --features npu"
        ),
    };
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        let l = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("binding {addr}"))?;
        eprintln!("ready after {:.1}s: http://{}", t.elapsed().as_secs_f64(), l.local_addr()?);
        let (stopping, stopped) = oneshot::channel();
        let signal = async move {
            stop().await;
            eprintln!("shutting down");
            let _ = stopping.send(());
        };
        let serve = axum::serve(l, router(tx, queue, max, split)).with_graceful_shutdown(signal);
        // A hung client must not keep the server alive forever.
        let late = async {
            let _ = stopped.await;
            tokio::time::sleep(DRAIN).await;
        };
        tokio::select! { r = serve => r?, _ = late => eprintln!("connections still hung after {}s, shutting down", DRAIN.as_secs()) }
        anyhow::Ok(())
    })?;
    // Close all connections so workers run out of jobs, then wait for them to free the GPU before exit.
    rt.shutdown_timeout(Duration::from_secs(5));
    for w in workers {
        let _ = w.join();
    }
    Ok(())
}

/// Real server on a temp port, fake worker: checks status codes and piece joining order.
#[test]
fn http_status_codes_and_order() {
    use std::io::{Read, Write};
    let (tx, rx) = mpsc::channel::<Job>();
    let (hold, held) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        for (n, j) in rx.into_iter().enumerate() {
            // The first piece holds its slot until released, to test overload.
            if n == 0 {
                held.recv().unwrap();
            }
            let _ = j.reply.send(if n == 3 {
                Err(anyhow::anyhow!("fake"))
            } else {
                Ok(format!("piece{n}"))
            });
        }
    });
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    l.set_nonblocking(true).unwrap();
    std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            axum::serve(
                tokio::net::TcpListener::from_std(l).unwrap(),
                router(tx, 1, 2 << 20, Box::new(|x| Ok(audio::cut(x)))),
            )
            .await
            .unwrap();
        })
    });
    let ask = move |body: &[u8]| {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        write!(s, "POST /transcribe HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", body.len()).unwrap();
        s.write_all(body)
            .expect("server must read the whole body before refusing");
        let mut out = vec![];
        let _ = s.read_to_end(&mut out);
        String::from_utf8_lossy(&out).into_owned()
    };
    let wav = |secs: usize| {
        let mut b = std::io::Cursor::new(vec![]);
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: 16000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::new(&mut b, spec).unwrap();
        (0..secs * 16000).for_each(|i| w.write_sample((i % 99) as i16).unwrap());
        w.finalize().unwrap();
        b.into_inner()
    };
    let one = wav(1);
    let first = std::thread::spawn({
        let one = one.clone();
        move || ask(&one)
    });
    std::thread::sleep(Duration::from_millis(300));
    let mut big = one.clone();
    big.resize(2 << 20, 0);
    assert!(
        ask(&big).contains(" 503 "),
        "a full queue must return 503, even for a big file"
    );
    hold.send(()).unwrap();
    assert!(first.join().unwrap().contains("piece0"));
    let long = ask(&wav(40));
    assert!(
        long.contains("piece1 piece2") && long.contains("\"audio_seconds\":40.0"),
        "{long}"
    );
    assert!(
        ask(&one).contains(" 500 "),
        "a failed worker must return 500"
    );
    assert!(ask(b"not a wav").contains(" 400 "));
    assert!(ask(b"").contains(" 400 "));
    assert!(ask(&vec![0; 3 << 20]).contains(" 413 "));
    assert!(
        ask(&one).contains("piece4"),
        "still works after the errors above"
    );
}
