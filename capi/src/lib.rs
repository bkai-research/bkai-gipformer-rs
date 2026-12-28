//! C ABI for decoding (decoder + joiner + beam search); the encoder runs elsewhere, e.g. NPU via Python.
use anyhow::{Context, Result, anyhow, ensure};
use gipformer_core::search::{CACHE, Ctx, Tokens, beam_search};
use ort::{environment::Environment, session::Session, value::TensorRef};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char},
    path::Path,
    ptr, slice,
};

pub struct Dec {
    decoder: Session,
    joiner: Session,
    tokens: Tokens,
    beam: usize,
    ahead: usize,
    cache: HashMap<Ctx, Vec<f32>>,
    _env: Environment,
}

/// Runs on the CPU with one thread. The provider must be named: once a plugin is loaded, ort picks a device by itself, and QNN also offers a CPU device.
pub fn cpu_session(env: &Environment, path: &Path) -> ort::Result<Session> {
    let cpu = env
        .devices()
        .filter(|d| d.ep().is_ok_and(|e| e == "CPUExecutionProvider"));
    Session::builder(env)?
        .with_devices(cpu, None)?
        .with_intra_threads(1)?
        .commit_from_file(path)
}

impl Dec {
    pub fn new(env: Environment, dir: &Path, beam: usize, ahead: usize) -> Result<Self> {
        ensure!(
            beam > 0 && ahead > 0,
            "beam and ahead must be greater than 0"
        );
        let open = |f: &str| cpu_session(&env, &dir.join(f)).map_err(|e| anyhow!("{f}: {e}"));
        Ok(Self {
            decoder: open("decoder.onnx")?,
            joiner: open("joiner.onnx")?,
            tokens: Tokens::load(dir)?,
            beam,
            ahead,
            cache: HashMap::new(),
            _env: env,
        })
    }

    /// Encoder output of one utterance, `dim` numbers per frame -> text.
    pub fn run(&mut self, enc: &[f32], dim: usize) -> Result<String> {
        ensure!(
            enc.iter().all(|v| v.is_finite()),
            "encoder output has NaN/Inf"
        );
        let (decoder, joiner, cache) = (&mut self.decoder, &mut self.joiner, &mut self.cache);
        let ys = beam_search(
            enc.len() / dim,
            self.ahead,
            self.beam,
            self.tokens.unk,
            |f, need| {
                if cache.len() > CACHE {
                    cache.clear();
                }
                let miss: Vec<Ctx> = need
                    .iter()
                    .filter(|c| !cache.contains_key(*c))
                    .copied()
                    .collect();
                if !miss.is_empty() {
                    let out = decoder.run(ort::inputs!["y" => TensorRef::from_array_view(([miss.len(), 2], miss.as_flattened()))?])?;
                    let rows = out["decoder_out"].try_extract_tensor::<f32>()?.1;
                    cache.extend(
                        miss.iter()
                            .copied()
                            .zip(rows.chunks_exact(dim).map(<[f32]>::to_vec)),
                    );
                }
                let n = need.len() * f.len();
                let (mut e, mut d) = (Vec::with_capacity(n * dim), Vec::with_capacity(n * dim));
                for ctx in need {
                    e.extend_from_slice(&enc[f.start * dim..f.end * dim]);
                    (0..f.len()).for_each(|_| d.extend_from_slice(&cache[ctx]));
                }
                let out = joiner.run(ort::inputs![
                    "encoder_out" => TensorRef::from_array_view(([n, dim], &e[..]))?,
                    "decoder_out" => TensorRef::from_array_view(([n, dim], &d[..]))?,
                ])?;
                Ok(out["logit"].try_extract_tensor::<f32>()?.1.to_vec())
            },
        )?;
        self.tokens.text(&ys)
    }
}

/// Returns null on error (reason printed to stderr).
/// # Safety
/// `lib` and `dir` are valid C strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gipdec_new(
    lib: *const c_char,
    dir: *const c_char,
    beam: usize,
    ahead: usize,
) -> *mut Dec {
    let go = || -> Result<Dec> {
        let (lib, dir) = unsafe { (CStr::from_ptr(lib).to_str()?, CStr::from_ptr(dir).to_str()?) };
        let env = ort::init_from(lib)
            .with_context(|| format!("loading {lib}"))?
            .with_telemetry(false)
            .build()?;
        Dec::new(env, Path::new(dir), beam, ahead)
    };
    go().map_or_else(
        |e| {
            eprintln!("gipdec: {e:#}");
            ptr::null_mut()
        },
        |d| Box::into_raw(Box::new(d)),
    )
}

/// Decodes `frames` x `dim` floats, writes UTF-8 (no trailing NUL) to `out`. Returns byte count, -1 on error.
/// # Safety
/// `dec` is from `gipdec_new` and not used by two threads at once; `enc` has frames*dim floats; `out` has `cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gipdec_run(
    dec: *mut Dec,
    enc: *const f32,
    frames: usize,
    dim: usize,
    out: *mut u8,
    cap: usize,
) -> isize {
    let go = || -> Result<isize> {
        ensure!(!dec.is_null() && dim > 0 && frames > 0, "empty argument");
        let text = unsafe { (*dec).run(slice::from_raw_parts(enc, frames * dim), dim)? };
        ensure!(
            text.len() <= cap,
            "text is {} bytes, buffer holds {cap}",
            text.len()
        );
        unsafe { ptr::copy_nonoverlapping(text.as_ptr(), out, text.len()) };
        Ok(text.len() as isize)
    };
    go().unwrap_or_else(|e| {
        eprintln!("gipdec: {e:#}");
        -1
    })
}

/// # Safety
/// `dec` is from `gipdec_new`, freed only once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gipdec_free(dec: *mut Dec) {
    if !dec.is_null() {
        drop(unsafe { Box::from_raw(dec) });
    }
}
