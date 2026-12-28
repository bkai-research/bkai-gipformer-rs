//! Encoder and beam search on an NVIDIA GPU, many utterances at once. Same math as model.rs, plus batch dim and padding mask.
use crate::model::{POS_EMB, Probe, QUERY, STACKS, pos_encoding};
use anyhow::{Context, Result, ensure};
use candle_core::{
    CudaDevice, DType, Device, Storage, Tensor,
    cuda_backend::{
        WrapErr,
        cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg},
    },
};
use std::{cell::RefCell, collections::HashMap};

const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/gpu.ptx"));
/// log(EPSILON): fbank value of a silent frame, used to pad short utterances.
pub const SILENCE: f32 = -15.942_385;
const PLAIN: usize = 0;
const SWOOSH_L: usize = 1;
const SWOOSH_R: usize = 2;

pub struct Gpu {
    dev: Device,
    cuda: CudaDevice,
    dtype: DType,
    w: HashMap<String, Tensor>,
    /// Position codes by frame count.
    pos: RefCell<HashMap<usize, Tensor>>,
}

/// GPU address of a contiguous tensor.
fn ptr(t: &Tensor) -> Result<u64> {
    let (s, l) = t.storage_and_layout();
    let (Storage::Cuda(s), Some((at, _))) = (&*s, l.contiguous_offsets()) else {
        anyhow::bail!("need a contiguous CUDA tensor")
    };
    let q = s.device.cuda_stream();
    let p = match t.dtype() {
        DType::F32 => s.as_cuda_slice::<f32>()?.device_ptr(&q).0,
        DType::F16 => s.as_cuda_slice::<half::f16>()?.device_ptr(&q).0,
        DType::I32 => s.as_cuda_slice::<i32>()?.device_ptr(&q).0,
        d => anyhow::bail!("dtype {d:?} not supported yet"),
    };
    Ok(p + (at * t.dtype().size_in_bytes()) as u64)
}

impl Gpu {
    pub fn load(path: &str, dtype: DType) -> Result<Self> {
        let dev = Device::new_cuda(0)?;
        let mut w = HashMap::new();
        for (k, t) in candle_core::safetensors::load(path, &Device::Cpu)? {
            let is = |s: &str| k.ends_with(s);
            let t = if k.starts_with("decoder.") {
                t
            } else if is("log_scale") {
                t.exp()?
            } else if (is("sample.bias") || is("sample_output.bias")) && t.rank() == 1 {
                let e = t.exp()?;
                e.broadcast_div(&e.sum_all()?)?
            } else if is("depthwise_conv.weight") {
                t.flatten_from(1)?.t()?.contiguous()?
            } else if is("weight") && t.rank() > 1 {
                t.flatten_from(1)?.t()?.contiguous()?
            } else {
                t
            };
            // The bias_norm kernel takes f32 coefficients; beam search always computes in f32.
            let search = ["decoder.", "joiner.decoder_proj", "joiner.output_linear"]
                .iter()
                .any(|p| k.starts_with(p));
            let to = if search || is("log_scale") {
                DType::F32
            } else {
                dtype
            };
            w.insert(k, t.to_dtype(to)?.to_device(&dev)?);
        }
        // As in model.rs: swap (channel, freq) to (freq, channel).
        let c = w["encoder_embed.conv.7.bias"].dim(0)?;
        let out = w
            .get_mut("encoder_embed.out.weight")
            .context("missing encoder_embed.out")?;
        let (n, d) = out.dims2()?;
        *out = out
            .reshape((c, n / c, d))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, d))?;
        Ok(Self {
            cuda: dev.as_cuda_device()?.clone(),
            dev,
            dtype,
            w,
            pos: Default::default(),
        })
    }

    fn w(&self, k: &str) -> Result<&Tensor> {
        self.w.get(k).with_context(|| format!("missing weight {k}"))
    }

    /// Calls a kernel: pointers then integers, in the order declared in gpu.cu.
    fn call(
        &self,
        name: &str,
        ptrs: &[u64],
        ints: &[usize],
        blocks: usize,
        threads: u32,
    ) -> Result<()> {
        self.launch(
            &format!(
                "{name}{}",
                if self.dtype == DType::F16 { "_h" } else { "_f" }
            ),
            ptrs,
            ints,
            blocks,
            threads,
        )
    }
    fn launch(
        &self,
        name: &str,
        ptrs: &[u64],
        ints: &[usize],
        blocks: usize,
        threads: u32,
    ) -> Result<()> {
        let f = self.cuda.get_or_load_custom_func(name, "gipformer", PTX)?;
        let ints: Vec<i32> = ints
            .iter()
            .map(|&i| i32::try_from(i))
            .collect::<Result<_, _>>()?;
        let mut b = f.builder();
        ptrs.iter().for_each(|p| {
            b.arg(p);
        });
        ints.iter().for_each(|i| {
            b.arg(i);
        });
        let cfg = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: arguments match the signature in gpu.cu; all work is on one stream, so memory is used in order.
        unsafe { b.launch(cfg) }.w()?;
        Ok(())
    }
    /// Element-wise kernel.
    fn each(&self, name: &str, ptrs: &[u64], n: usize, ints: &[usize]) -> Result<()> {
        self.call(name, ptrs, &[&[n], ints].concat(), n.div_ceil(256), 256)
    }
    fn new(&self, shape: &[usize]) -> Result<Tensor> {
        // SAFETY: the kernel called right after writes every element.
        Ok(unsafe { Tensor::empty(shape, self.dtype, &self.dev)? })
    }

    /// (.., in) -> (.., out), bias and activation in one kernel.
    fn linear(&self, p: &str, x: &Tensor, kind: usize) -> Result<Tensor> {
        let w = self.w(&format!("{p}.weight"))?;
        let mut shape = x.dims().to_vec();
        let c = w.dim(1)?;
        *shape.last_mut().expect("has a channel dim") = c;
        let y = x.reshape(((), w.dim(0)?))?.matmul(w)?;
        let b = self
            .w
            .get(&format!("{p}.bias"))
            .map(ptr)
            .transpose()?
            .unwrap_or(0);
        if b != 0 || kind != PLAIN {
            self.each("bias_act", &[ptr(&y)?, b], y.elem_count(), &[c, kind])?;
        }
        Ok(y.reshape(shape)?)
    }
    /// x: (b, h, w, c)
    fn depthwise(
        &self,
        p: &str,
        x: &Tensor,
        (kh, kw): (usize, usize),
        len: &Tensor,
        kind: usize,
    ) -> Result<Tensor> {
        let (_, h, w, c) = x.dims4()?;
        let out = self.new(x.dims())?;
        let (k, b) = (
            self.w(&format!("{p}.weight"))?,
            self.w(&format!("{p}.bias"))?,
        );
        self.each(
            "depthwise",
            &[ptr(x)?, ptr(k)?, ptr(b)?, ptr(len)?, ptr(&out)?],
            out.elem_count(),
            &[h, w, c, kh, kw, kind],
        )?;
        Ok(out)
    }
    fn norm(&self, p: &str, x: Tensor) -> Result<Tensor> {
        let c = x.dim(2)?;
        let (b, s) = (
            self.w(&format!("{p}.bias"))?,
            self.w(&format!("{p}.log_scale"))?,
        );
        self.call(
            "bias_norm",
            &[ptr(&x)?, ptr(b)?, ptr(s)?],
            &[c],
            x.elem_count() / c,
            128,
        )?;
        Ok(x)
    }
    fn bypass(&self, p: &str, orig: &Tensor, x: Tensor) -> Result<Tensor> {
        let s = self.w(&format!("{p}.bypass_scale"))?;
        self.each(
            "bypass",
            &[ptr(&x)?, ptr(orig)?, ptr(s)?],
            x.elem_count(),
            &[x.dim(2)?],
        )?;
        Ok(x)
    }

    fn embed(&self, f: Tensor, len: &Tensor) -> Result<Tensor> {
        let e = |n: &str| format!("encoder_embed.{n}");
        let mut x = f.unsqueeze(3)?;
        for (n, (sh, sw), pad) in [
            ("conv.0", (1, 1), 1),
            ("conv.4", (2, 2), 0),
            ("conv.7", (1, 2), 0),
        ] {
            let (b, h, w, c) = x.dims4()?;
            let (oh, ow) = ((h - 3) / sh + 1, (w + 2 * pad - 3) / sw + 1);
            let u = self.new(&[b, oh, ow, 9 * c])?;
            self.each(
                "unfold3",
                &[ptr(&x)?, ptr(&u)?],
                u.elem_count(),
                &[h, w, c, oh, ow, sh, sw, pad],
            )?;
            x = self.linear(&e(n), &u, SWOOSH_R)?;
        }
        let y = self.depthwise(&e("convnext.depthwise_conv"), &x, (7, 7), len, PLAIN)?;
        let y = self.linear(&e("convnext.pointwise_conv1"), &y, SWOOSH_L)?;
        let x = (self.linear(&e("convnext.pointwise_conv2"), &y, PLAIN)? + x)?;
        self.norm(
            &e("out_norm"),
            self.linear(&e("out"), &x.flatten_from(2)?, PLAIN)?,
        )
    }

    fn layer(
        &self,
        p: &str,
        orig: &Tensor,
        len: &Tensor,
        heads: usize,
        k: usize,
        probe: Probe,
    ) -> Result<Tensor> {
        let (b, t, _) = orig.dims3()?;
        let io = |m: &str| (format!("{p}.{m}.in_proj"), format!("{p}.{m}.out_proj"));
        // (b, t, heads * d) -> (b * heads, t, d)
        let split = |x: &Tensor| -> Result<Tensor> {
            Ok(x.reshape((b, t, heads, ()))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b * heads, t, ()))?)
        };
        let attn = {
            let x = self.linear(&format!("{p}.self_attn_weights.in_proj"), orig, PLAIN)?;
            let hq = heads * QUERY;
            let (q, key) = (split(&x.narrow(2, 0, hq)?)?, split(&x.narrow(2, hq, hq)?)?);
            let s = q.matmul(&key.t()?)?;
            let r = x.narrow(2, 2 * hq, heads * 4)?.contiguous()?;
            let pos = self.linear(
                &format!("{p}.self_attn_weights.linear_pos"),
                &self.pos(t)?,
                PLAIN,
            )?;
            self.call(
                "attn",
                &[ptr(&s)?, ptr(&r)?, ptr(&pos)?, ptr(len)?],
                &[t, heads],
                b * heads * t,
                128,
            )?;
            s
        };
        let ff = |n: usize, x: &Tensor| {
            let (i, o) = io(&format!("feed_forward{n}"));
            self.linear(&o, &self.linear(&i, x, SWOOSH_L)?, PLAIN)
        };
        let sa = |n: usize, x: &Tensor| -> Result<Tensor> {
            let (i, o) = io(&format!("self_attn{n}"));
            let v = attn.matmul(&split(&self.linear(&i, x, PLAIN)?)?)?;
            let v = v
                .reshape((b, heads, t, ()))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, t, ()))?;
            self.linear(&o, &v, PLAIN)
        };
        let conv = |n: usize, x: &Tensor| -> Result<Tensor> {
            let (i, o) = io(&format!("conv_module{n}"));
            let x = self.linear(&i, x, PLAIN)?;
            let c = x.dim(2)? / 2;
            let y = self.new(&[b, t, 1, c])?;
            self.each("glu", &[ptr(&x)?, ptr(&y)?], y.elem_count(), &[c])?;
            let y = self.depthwise(
                &format!("{p}.conv_module{n}.depthwise_conv"),
                &y,
                (k, 1),
                len,
                SWOOSH_R,
            )?;
            self.linear(&o, &y.squeeze(2)?, PLAIN)
        };
        let nonlin = |x: &Tensor| -> Result<Tensor> {
            let (i, o) = io("nonlin_attention");
            let x = self.linear(&i, x, PLAIN)?;
            let c = x.dim(2)? / 3;
            let v = (x.narrow(2, c, c)? * x.narrow(2, 0, c)?.tanh()?)?;
            // Only the first head is used.
            let a = attn
                .reshape((b, heads, t, t))?
                .narrow(1, 0, 1)?
                .squeeze(1)?
                .contiguous()?;
            self.linear(&o, &(a.matmul(&v)? * x.narrow(2, 2 * c, c)?)?, PLAIN)
        };
        let mut step = |n: &str, x: &Tensor, y: Tensor| -> Result<Tensor> {
            probe(n, &y)?;
            Ok((x + y)?)
        };
        let x = step("feed_forward1", orig, ff(1, orig)?)?;
        let x = step("nonlin_attention", &x, nonlin(&x)?)?;
        let x = step("self_attn1", &x, sa(1, &x)?)?;
        let x = step("conv_module1", &x, conv(1, &x)?)?;
        let x = step("feed_forward2", &x, ff(2, &x)?)?;
        let x = self.bypass(&format!("{p}.bypass_mid"), orig, x)?;
        probe("bypass_mid", &x)?;
        let x = (&x + sa(2, &x)?)?;
        let x = (&x + conv(2, &x)?)?;
        let x = (&x + ff(3, &x)?)?;
        let x = self.norm(&format!("{p}.norm"), x)?;
        probe("norm", &x)?;
        self.bypass(&format!("{p}.bypass"), orig, x)
    }

    fn pos(&self, t: usize) -> Result<Tensor> {
        if let Some(p) = self.pos.borrow().get(&t) {
            return Ok(p.clone());
        }
        let p = pos_encoding(t)?
            .to_dtype(self.dtype)?
            .to_device(&self.dev)?;
        debug_assert_eq!(p.dim(1)?, POS_EMB);
        self.pos.borrow_mut().insert(t, p.clone());
        Ok(p)
    }

    /// Weighted mean of every n frames, repeating each utterance's last real frame (overwrites x padding).
    fn downsample(&self, p: &str, x: &Tensor, len: &Tensor) -> Result<Tensor> {
        let ((b, t, c), w) = (x.dims3()?, self.w(&format!("{p}.bias"))?);
        let n = w.dim(0)?;
        let x = x.pad_with_same(1, 0, t.div_ceil(n) * n - t)?.contiguous()?;
        self.each(
            "hold",
            &[ptr(&x)?, ptr(len)?],
            x.elem_count(),
            &[x.dim(1)?, c],
        )?;
        let x = x.reshape((b, (), n, c))?;
        Ok(x.broadcast_mul(&w.reshape((n, 1))?)?.sum(2)?)
    }

    /// A batch of fbank (frames x mels) -> (utterance, frames', 512) f32 on GPU, past the joiner's encoder_proj, plus each utterance's real frames' count.
    pub fn encode(
        &self,
        batch: &[&[f32]],
        mels: usize,
        probe: Probe,
    ) -> Result<(Tensor, Vec<usize>)> {
        let frames: Vec<usize> = batch.iter().map(|f| f.len() / mels).collect();
        ensure!(
            frames.iter().all(|&n| n >= crate::model::MIN_FRAMES),
            "a piece is too short"
        );
        let max = *frames.iter().max().context("empty batch")?;
        let mut f = vec![SILENCE; batch.len() * max * mels];
        f.chunks_exact_mut(max * mels)
            .zip(batch)
            .for_each(|(o, x)| o[..x.len()].copy_from_slice(x));
        let f = Tensor::from_vec(f, (batch.len(), max, mels), &self.dev)?.to_dtype(self.dtype)?;
        let len: Vec<usize> = frames.iter().map(|n| (n - 7) / 2).collect();
        let lens = Tensor::from_vec(
            len.iter().map(|&n| n as i32).collect(),
            len.len(),
            &self.dev,
        )?;
        let mut x = self.embed(f, &lens)?;
        probe("embed", &x)?;
        let (_, t, _) = x.dims3()?;
        let mut outs = vec![];
        for (i, &(n, ds, dim, heads)) in STACKS.iter().enumerate() {
            let have = x.dim(2)?;
            let orig = if have >= dim {
                x.narrow(2, 0, dim)?
            } else {
                x.pad_with_zeros(2, 0, dim - have)?
            }
            .contiguous()?;
            let l: Vec<i32> = len.iter().map(|n| n.div_ceil(ds) as i32).collect();
            let l = Tensor::from_vec(l, len.len(), &self.dev)?;
            let mut p = format!("encoder.encoders.{i}");
            let outer = p.clone();
            x = orig.clone();
            if ds > 1 {
                x = self.downsample(&format!("{p}.downsample"), &x, &lens)?;
                p += ".encoder";
            }
            for j in 0..n {
                let first = i == 0 && j == 0;
                x = self.layer(
                    &format!("{p}.layers.{j}"),
                    &x,
                    &l,
                    heads,
                    if ds <= 2 { 31 } else { 15 },
                    &mut |n, v| {
                        if first {
                            probe(&format!("layer0.{n}"), v)
                        } else {
                            Ok(())
                        }
                    },
                )?;
            }
            if ds > 1 {
                let (b, s, c) = x.dims3()?;
                x = x
                    .unsqueeze(2)?
                    .broadcast_as((b, s, ds, c))?
                    .reshape((b, s * ds, c))?
                    .narrow(1, 0, t)?
                    .contiguous()?;
                x = self.bypass(&format!("{outer}.out_combiner"), &orig, x)?;
            }
            probe(&format!("stack{i}"), &x)?;
            outs.push(x.clone());
        }
        let x = Tensor::cat(
            &[
                &outs[5],
                &outs[4].narrow(2, 256, 128)?,
                &outs[3].narrow(2, 384, 128)?,
            ],
            2,
        )?;
        let x = self.downsample("encoder.downsample_output", &x, &lens)?;
        probe("encoder_out", &x)?;
        let x = self.linear("joiner.encoder_proj", &x, PLAIN)?;
        Ok((
            x.to_dtype(DType::F32)?,
            len.iter().map(|n| n.div_ceil(2)).collect(),
        ))
    }

    /// Waits for the GPU to finish all submitted work.
    pub fn wait(&self) -> Result<()> {
        Ok(self.dev.synchronize()?)
    }

    /// Modified beam search as in search.rs for the batch; `enc`, `len` come from `encode`. Returns tokens per utterance.
    /// All state stays on the GPU; the CPU only sends commands and reads the result once at the end.
    pub fn search(
        &self,
        enc: &Tensor,
        len: &[usize],
        beam: usize,
        unk: Option<usize>,
    ) -> Result<Vec<Vec<i64>>> {
        ensure!((1..=16).contains(&beam), "BEAM on GPU must be 1 to 16");
        let (b, t, c) = enc.dims3()?;
        ensure!(
            b == len.len() && len.iter().all(|&n| (1..=t).contains(&n)),
            "lengths do not match the batch"
        );
        let (emb, conv) = (
            self.w("decoder.embedding.weight")?,
            self.w("decoder.conv.weight")?,
        );
        let (dec, dec_b) = (
            self.w("joiner.decoder_proj.weight")?,
            self.w("joiner.decoder_proj.bias")?,
        );
        let (out, out_b) = (
            self.w("joiner.output_linear.weight")?,
            self.w("joiner.output_linear.bias")?,
        );
        let vocab = out.dim(1)?;
        // Per hypothesis: logp (f32 bits), 2 hash halves, token count, last 2 tokens.
        const FIELDS: usize = 6;
        let dead = [f32::NEG_INFINITY.to_bits() as i32, 0, 0, 0, 0, 0];
        let start = [0f32.to_bits() as i32, 0, 0, 2, -1, 0];
        let init = (0..b * beam)
            .flat_map(|i| if i % beam == 0 { start } else { dead })
            .collect();
        let state = Tensor::from_vec(init, (b * beam, FIELDS), &self.dev)?;
        // (frame, utterance, beam, [parent hypothesis, token or -1])
        let hist = Tensor::zeros((t, b, beam, 2), DType::I32, &self.dev)?;
        let lens = Tensor::from_vec(len.iter().map(|&n| n as i32).collect(), b, &self.dev)?;
        for i in 0..t {
            // Drop the utterances at the end of the batch that have no frames left.
            let Some(last) = len.iter().rposition(|&n| n > i) else {
                break;
            };
            let rows = (last + 1) * beam;
            // SAFETY: beam_ctx writes every element.
            let x = unsafe { Tensor::empty((rows, c), DType::F32, &self.dev)? };
            let blocks = (rows * c).div_ceil(256);
            self.launch(
                "beam_ctx",
                &[ptr(&state)?, ptr(emb)?, ptr(conv)?, ptr(&x)?],
                &[rows * c, c],
                blocks,
                256,
            )?;
            let x = x.matmul(dec)?;
            self.launch(
                "beam_join",
                &[ptr(&x)?, ptr(dec_b)?, ptr(enc)?],
                &[rows * c, c, t, i, beam],
                blocks,
                256,
            )?;
            let x = x.matmul(out)?;
            let ptrs = [
                ptr(&x)?,
                ptr(out_b)?,
                ptr(&state)?,
                ptr(&hist)?,
                ptr(&lens)?,
            ];
            // Token 0 is blank, so use 0 when there is no <unk>.
            self.launch(
                "beam_step",
                &ptrs,
                &[i, b, beam, vocab, unk.unwrap_or(0)],
                last + 1,
                128,
            )?;
        }
        let state = state.flatten_all()?.to_vec1::<i32>()?;
        let hist = hist.flatten_all()?.to_vec1::<i32>()?;
        let best = |n: usize| -> Result<Vec<i64>> {
            let score = |k: usize| {
                let h = &state[(n * beam + k) * FIELDS..];
                f32::from_bits(h[0] as u32) / h[3].max(1) as f32
            };
            let mut k = (0..beam)
                .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                .expect("beam >= 1");
            ensure!(score(k).is_finite(), "encoder output has NaN/Inf");
            let mut ys = vec![];
            for i in (0..len[n]).rev() {
                let at = ((i * b + n) * beam + k) * 2;
                if hist[at + 1] >= 0 {
                    ys.push(hist[at + 1] as i64);
                }
                k = hist[at] as usize;
            }
            ys.reverse();
            Ok(ys)
        };
        (0..b).map(best).collect()
    }
}
