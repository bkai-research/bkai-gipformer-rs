//! Encoder on a Qualcomm NPU (ONNX Runtime + QNN), decoding on CPU. Used by `serve-npu`.
//! The NPU takes only fixed-length input, so each window is a precompiled `DIR/npu/*_ctx.onnx`; all in the folder are used.
//! Audio longer than the largest window: cut at the quietest spot, give pieces side context, drop it after the encoder, decode once.
use crate::{
    server::{Job, Split},
    vad::Vad,
};
use anyhow::{Context, Result, anyhow, ensure};
use gipdec::Dec;
use gipformer_core::audio::{MELS, SAMPLE_RATE};
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::{
    path::Path,
    sync::{Mutex, mpsc},
    thread::JoinHandle,
};

const EP: &str = "QNNExecutionProvider";
/// ln(2^-23), the fbank value of absolute silence.
const SILENCE: f32 = -15.9424;
/// Context audio frames on each side of a piece; multiple of 4 as the encoder emits 1 frame per 4 fbank frames.
const CONTEXT: usize = 152;
/// Cut pieces are at least this many frames long.
const SHORTEST: usize = 400;
/// Encoder frames decoding may look ahead in one joiner call.
const AHEAD: usize = 8;

/// Max real frames a window of `t` frames takes: encoder downsampling eats 7 frames.
fn capacity(t: usize) -> usize {
    (t - 7) / 4 * 4
}

/// Splits `n` frames into adjacent pieces; each plus CONTEXT on both sides fits in `max` frames.
fn plan(loud: &[f32], max: usize) -> Vec<(usize, usize)> {
    const SMOOTH: usize = 25;
    let (n, most) = (loud.len(), max - 2 * CONTEXT);
    let level = |i: usize| {
        loud[i.saturating_sub(SMOOTH / 2)..(i + SMOOTH / 2 + 1).min(n)]
            .iter()
            .sum::<f32>()
    };
    let (mut s, mut out) = (0, vec![]);
    if n > max {
        // The last piece has no right context, so it may be longer.
        while n - s > most + CONTEXT {
            let (a, b) = (
                (s + SHORTEST).div_ceil(4) * 4,
                (s + most).min(n - 100) / 4 * 4,
            );
            let e = (a..=b)
                .step_by(4)
                .min_by(|&x, &y| level(x).total_cmp(&level(y)))
                .expect("SHORTEST < most");
            out.push((s, e));
            s = e;
        }
    }
    out.push((s, n));
    out
}

/// Runs the encoder per piece and joins the outputs. `run(window, frames)` returns (floats, dim).
fn encode(
    feats: &[f32],
    windows: &[usize],
    mut run: impl FnMut(usize, &[f32]) -> Result<(Vec<f32>, usize)>,
) -> Result<(Vec<f32>, usize)> {
    let n = feats.len() / MELS;
    let loud: Vec<f32> = feats.chunks_exact(MELS).map(|r| r.iter().sum()).collect();
    let pieces = plan(&loud, capacity(*windows.last().context("no windows")?));
    let (mut out, mut dim, last) = (vec![], 0, pieces.len() - 1);
    for (i, &(s, e)) in pieces.iter().enumerate() {
        let (l, r) = (s.saturating_sub(CONTEXT), (e + CONTEXT).min(n));
        let w = windows
            .iter()
            .position(|&t| r - l <= capacity(t))
            .context("piece longer than window")?;
        let mut x = feats[l * MELS..r * MELS].to_vec();
        x.resize(windows[w] * MELS, SILENCE);
        let (y, d) = run(w, &x)?;
        let end = if i < last {
            (e - l) / 4
        } else {
            ((r - l).saturating_sub(7) / 4 + 12).min(y.len() / d)
        };
        out.extend_from_slice(&y[(s - l) / 4 * d..end * d]);
        dim = d;
    }
    Ok((out, dim))
}

/// Asks for high CPU clocks for this process (Linux kernel >= 5.3). If refused, it is just slower.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
fn boost() {
    #[repr(C)]
    struct Attr {
        size: u32,
        policy: u32,
        flags: u64,
        nice: i32,
        priority: u32,
        deadline: [u64; 3],
        util_min: u32,
        util_max: u32,
    }
    unsafe extern "C" {
        fn syscall(n: i64, ...) -> i64;
    }
    const SCHED_SETATTR: i64 = 274;
    // KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN; threads created later inherit it.
    let a = Attr {
        size: 56,
        policy: 0,
        flags: 0x38,
        nice: 0,
        priority: 0,
        deadline: [0; 3],
        util_min: 1024,
        util_max: 1024,
    };
    if unsafe { syscall(SCHED_SETATTR, 0i32, &a as *const Attr, 0u32) } != 0 {
        eprintln!("could not get high CPU clocks, decoding will be slower");
    }
}
#[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
fn boost() {}

fn load(dir: &Path) -> Result<(Vec<usize>, Vec<Session>, Environment)> {
    let var =
        |k: &str| std::env::var(k).with_context(|| format!("missing environment variable {k}"));
    let (lib, qnn) = (var("ORT_DYLIB_PATH")?, var("QNN_DIR")?);
    let env = ort::init_from(&lib)
        .with_context(|| format!("loading {lib}"))?
        .with_telemetry(false)
        .build()?;
    env.register_ep_library(EP, format!("{qnn}/libonnxruntime_providers_qnn.so"))?;
    let options = [
        ("backend_path", format!("{qnn}/libQnnHtp.so")),
        ("htp_arch", std::env::var("HTP_ARCH").unwrap_or("68".into())),
        (
            "soc_model",
            std::env::var("SOC_MODEL").unwrap_or("35".into()),
        ),
        ("htp_performance_mode", "burst".into()),
        ("rpc_control_latency", "100".into()),
    ]
    .map(|(k, v)| (format!("{EP}.{k}"), v));
    let open = |p: &Path| -> ort::Result<Session> {
        let device = env.devices().rfind(|d| d.ep().is_ok_and(|e| e == EP));
        Session::builder(&env)?
            .with_devices(device, Some(&options))?
            .commit_from_file(p)
    };
    let mut found = vec![];
    for f in std::fs::read_dir(dir.join("npu"))
        .with_context(|| format!("reading {}/npu", dir.display()))?
    {
        let p = f?.path();
        if p.to_string_lossy().ends_with("_ctx.onnx") {
            let s = open(&p).map_err(|e| anyhow!("{}: {e}", p.display()))?;
            let t = s.inputs()[0]
                .dtype()
                .tensor_shape()
                .and_then(|d| usize::try_from(d[1]).ok())
                .context("window has no fixed length")?;
            found.push((t, s));
        }
    }
    found.sort_by_key(|(t, _)| *t);
    let (windows, sessions): (Vec<_>, _) = found.into_iter().unzip();
    let largest = *windows.last().context("no npu/*_ctx.onnx file")?;
    ensure!(
        capacity(largest) > 2 * CONTEXT + SHORTEST + 4,
        "largest window of {largest} frames is too short to cut long audio"
    );
    Ok((windows, sessions, env))
}

/// With `DIR/vad.onnx`, files longer than the largest window transcribe only speech regions; shorter files take one pass, so skip VAD.
fn split(env: &Environment, dir: &Path, largest: usize) -> Result<Split> {
    let path = dir.join("vad.onnx");
    if !path.exists() {
        eprintln!("no {}: transcribing silence too", path.display());
        return Ok(Box::new(|x| Ok(vec![x])));
    }
    let vad = Mutex::new(Vad::load(env, &path)?);
    let short = largest * SAMPLE_RATE / 100;
    Ok(Box::new(move |x| {
        if x.len() <= short {
            return Ok(vec![x]);
        }
        let speech = vad
            .lock()
            .map_err(|_| anyhow!("VAD broke in an earlier request"))?
            .speech(x)?;
        Ok(speech.into_iter().map(|(s, e)| &x[s..e]).collect())
    }))
}

/// One NPU thread, one decode thread: the NPU computes the next utterance while the CPU decodes.
pub fn serve(
    dir: &str,
    beam: usize,
    jobs: mpsc::Receiver<Job>,
) -> Result<(Vec<JoinHandle<()>>, Split)> {
    boost();
    let (windows, mut sessions, env) = load(dir.as_ref())?;
    let split = split(&env, dir.as_ref(), capacity(windows[windows.len() - 1]))?;
    let mut dec = Dec::new(env, dir.as_ref(), beam, AHEAD)?;
    eprintln!("NPU: windows of {windows:?} frames");
    // Keep at most 2 utterances waiting to decode, so RAM does not grow when decoding is slower.
    let (tx, rx) = mpsc::sync_channel::<(
        Vec<f32>,
        usize,
        tokio::sync::oneshot::Sender<Result<String>>,
    )>(2);
    // NOTE: first in, first out; a long file blocks short ones after it (10 min audio ~ 20 s NPU). If needed, take one piece per file in turn.
    let encoder = crate::server::spawn(move || {
        for j in jobs {
            if j.reply.is_closed() {
                continue;
            }
            let y = encode(&j.feats, &windows, |w, x| {
                let out = sessions[w].run(ort::inputs![TensorRef::from_array_view((
                    [1, windows[w], MELS],
                    x
                ))?])?;
                let (shape, y) = out[0].try_extract_tensor::<f32>()?;
                Ok((y.to_vec(), shape[2] as usize))
            });
            match y {
                Ok((y, dim)) => drop(tx.send((y, dim, j.reply))),
                Err(e) => drop(j.reply.send(Err(e))),
            }
        }
    });
    let decoder = crate::server::spawn(move || {
        for (y, dim, reply) in rx {
            let _ = reply.send(dec.run(&y, dim));
        }
    });
    Ok((vec![encoder, decoder], split))
}

/// Fake encoder returns fbank frame indices: joined output must be complete, ordered, no repeats, at every length.
#[test]
fn pieces_join_without_gap_or_overlap() {
    let windows = [311, 503, 663, 999];
    for n in [
        1, 50, 304, 305, 656, 660, 992, 993, 1000, 1192, 1500, 2017, 6003, 30011,
    ] {
        let feats: Vec<f32> = (0..n * MELS)
            .map(|i| {
                if i % MELS == 0 {
                    (i / MELS) as f32
                } else {
                    ((i / MELS * 7919) % 13) as f32
                }
            })
            .collect();
        let (y, dim) = encode(&feats, &windows, |w, x| {
            assert_eq!(x.len(), windows[w] * MELS);
            Ok((
                (0..capacity(windows[w]) / 4)
                    .map(|i| x[i * 4 * MELS])
                    .collect(),
                1,
            ))
        })
        .unwrap();
        let y: Vec<f32> = y.into_iter().filter(|&v| v != SILENCE).collect();
        assert_eq!(dim, 1);
        assert!(
            y.iter().enumerate().all(|(i, &v)| v == (i * 4) as f32),
            "n={n}"
        );
        assert!(
            y.len() >= n.saturating_sub(7) / 4,
            "n={n}: missing final frames, got {}",
            y.len()
        );
    }
}
