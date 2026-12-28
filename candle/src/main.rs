//! gipformer on Candle: `run` transcribes wav, `check` compares blocks with PyTorch, `bench` times Linear and Swoosh.
#[cfg(feature = "cuda")]
mod gpu_run;
#[cfg(feature = "npu")]
mod npu;
#[cfg(feature = "server")]
mod server;
#[cfg(feature = "npu")]
mod vad;
use anyhow::{Context, Result, bail, ensure};
use candle_core::{
    D, Device, Module, Tensor,
    quantized::{GgmlDType, QMatMul, QTensor},
    safetensors::load,
};
use gipformer_candle::{kernel, model, search};
use gipformer_core::{
    audio,
    cli::{self, env},
};
use std::{collections::HashMap, hint::black_box, sync::Arc, time::Instant};

type Map = HashMap<String, Tensor>;
/// Frame reduction factor of the 6 stacks.
const DS: [usize; 6] = [1, 2, 4, 8, 4, 2];

fn same(name: &str, a: &Tensor, b: &Tensor) -> Result<()> {
    ensure!(
        a.dims() == b.dims(),
        "{name}: {:?} differs from {:?}",
        a.dims(),
        b.dims()
    );
    let e = (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    let m = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
    println!("{name}: max diff {e:.1e} (magnitude {m:.2})");
    ensure!(e <= 1e-4 * m.max(1.0), "{name} does not match PyTorch");
    Ok(())
}

fn check(dir: &str) -> Result<()> {
    let r = load(format!("{dir}/ref.safetensors"), &Device::Cpu)?;
    // The reference has a batch dim = 1 at a different position per block.
    let want = |n: &str| -> Result<Tensor> {
        let t = r.get(n).with_context(|| format!("missing reference {n}"))?;
        Ok(match t.dims() {
            [1, ..] => t.squeeze(0)?,
            [_, 1, ..] => t.squeeze(1)?,
            _ => t.clone(),
        })
    };
    let m = model::Model::load(&format!("{dir}/model.safetensors"))?;
    let f = want("fbank")?.flatten_all()?.to_vec1::<f32>()?;
    let mut bad = 0;
    let mut see = |n: &str, x: &Tensor| -> Result<()> {
        if let Err(e) = same(n, x, &want(n)?) {
            println!("  FAIL: {e:#}");
            bad += 1;
        }
        Ok(())
    };
    let enc = m.encode(&f, audio::MELS, &mut see)?;
    let e = m.encoder_proj.forward(&enc.narrow(0, 0, 2)?)?;
    let d = Tensor::cat(&[m.decode([0, 0])?, m.decode([5, 7])?], 0)?;
    see("joiner_enc", &e)?;
    see("joiner_dec", &d)?;
    see("logit", &m.join(&(e + d)?)?)?;
    ensure!(bad == 0, "{bad} blocks do not match PyTorch");
    Ok(())
}

/// Env vars: WORKERS (pieces run at once, sharing one model), BEAM, TIME.
fn run(dir: &str, wavs: &[String]) -> Result<()> {
    let workers = env(
        "WORKERS",
        std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .div_ceil(2),
    )?;
    let t0 = Instant::now();
    let shared = search::Shared::load(dir, env("BEAM", 4)?)?;
    cli::run(wavs, workers, t0, &format!("{workers} worker"), || {
        let mut rec = search::Recognizer::new(&shared);
        Ok(move |x: &[f32]| rec.transcribe(x))
    })
}

/// Median ms of n runs.
fn ms(n: usize, mut f: impl FnMut() -> Result<()>) -> Result<f64> {
    let mut t = vec![];
    for _ in 0..n {
        let s = Instant::now();
        f()?;
        t.push(s.elapsed().as_secs_f64() * 1e3);
    }
    t.sort_by(f64::total_cmp);
    Ok(t[n / 2])
}

/// Reruns every encoder Linear layer at the exact size of a 6 s utterance.
fn bench(w: &Map, frames: usize) -> Result<()> {
    let (mut dense, mut q8, mut macs) = (vec![], vec![], 0);
    for (k, t) in w {
        let Some(rest) = k.strip_prefix("encoder.encoders.") else {
            continue;
        };
        if !k.ends_with(".weight") || t.rank() != 2 {
            continue;
        }
        let n = frames.div_ceil(DS[rest[..1].parse::<usize>()?]);
        let n = if k.contains("linear_pos") {
            2 * n - 1
        } else {
            n
        };
        let (o, i) = t.dims2()?;
        macs += n * o * i;
        let x = Tensor::randn(0f32, 1., (n, i), &Device::Cpu)?;
        dense.push((x.clone(), t.t()?.contiguous()?));
        if i % 32 == 0 {
            let q = QTensor::quantize(t, GgmlDType::Q8_0)?;
            q8.push((x, QMatMul::from_arc(Arc::new(q))?));
        }
    }
    println!(
        "{} Linear layers, {:.2} GMAC, {} layers can be Q8_0",
        dense.len(),
        macs as f64 / 1e9,
        q8.len()
    );
    let a = ms(9, || {
        dense.iter().try_for_each(|(x, w)| {
            black_box(x.matmul(w)?);
            Ok(())
        })
    })?;
    let b = ms(9, || {
        q8.iter().try_for_each(|(x, w)| {
            black_box(w.forward(x)?);
            Ok(())
        })
    })?;
    println!("Linear fp32 {a:.1} ms | Q8_0 {b:.1} ms");
    let x = Tensor::randn(0f32, 3., (295, 1536), &Device::Cpu)?;
    let naive = ms(15, || {
        let y = ((&x - 4.)?.exp()? + 1.)?.log()?;
        black_box(((y - (&x * 0.08)?)? - 0.035)?);
        Ok(())
    })?;
    let mut v = x.flatten_all()?.to_vec1::<f32>()?;
    let own = ms(15, || {
        kernel::swoosh_l(black_box(&mut v));
        Ok(())
    })?;
    println!(
        "Swoosh {} elements: composed Candle ops {naive:.2} ms | own kernel {own:.2} ms",
        x.elem_count()
    );
    let s = Tensor::randn(0f32, 1., (4, 295, 295), &Device::Cpu)?;
    let sm = ms(15, || {
        let m = s.max_keepdim(D::Minus1)?;
        let e = s.broadcast_sub(&m)?.exp()?;
        black_box(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?);
        Ok(())
    })?;
    println!("Softmax attention 4x295x295: {sm:.2} ms");
    Ok(())
}

/// Writes the features of each wav to `out/<name>.f32` (frames x 80, little endian), to calibrate npu/export.py.
fn fbank(out: &str, wavs: &[String]) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let f = audio::Fbank::new();
    for w in wavs {
        let x = audio::read_wav(w)?;
        let bytes: Vec<u8> = f.compute(&x).iter().flat_map(|v| v.to_le_bytes()).collect();
        let name = std::path::Path::new(w)
            .file_stem()
            .context("not a file name")?;
        std::fs::write(
            std::path::Path::new(out).join(name).with_extension("f32"),
            bytes,
        )?;
    }
    Ok(())
}

fn main() -> Result<()> {
    // Each piece is fastest on 1 thread; parallelism is the workers' job.
    for k in ["VECLIB_MAXIMUM_THREADS", "RAYON_NUM_THREADS"] {
        if std::env::var_os(k).is_none() {
            // SAFETY: just entered main, no other threads yet.
            unsafe { std::env::set_var(k, "1") }
        }
    }
    let a: Vec<String> = std::env::args().skip(1).collect();
    match &a.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["run", dir, _, ..] => run(dir, &a[2..]),
        ["check", dir] => check(dir),
        #[cfg(feature = "cuda")]
        ["gpu", dir, _, ..] => gpu_run::run(dir, &a[2..]),
        #[cfg(feature = "cuda")]
        ["check-gpu", dir] => gpu_run::check(dir),
        #[cfg(feature = "server")]
        ["serve", dir] => server::run(dir, server::Device::Cpu),
        #[cfg(feature = "server")]
        ["serve-gpu", dir] => server::run(dir, server::Device::Gpu),
        #[cfg(feature = "server")]
        ["serve-npu", dir] => server::run(dir, server::Device::Npu),
        ["fbank", out, _, ..] => fbank(out, &a[2..]),
        ["bench", dir] => bench(
            &load(format!("{dir}/model.safetensors"), &Device::Cpu)?,
            295,
        ),
        _ => bail!(
            "usage: gipformer-candle run|gpu <model> <a.wav>... | serve|serve-gpu|serve-npu <model> | check|check-gpu|bench <model> | fbank <out> <a.wav>..."
        ),
    }
}
