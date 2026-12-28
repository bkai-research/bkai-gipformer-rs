//! Zipformer transducer (70M parameters) on Candle, CPU, one utterance at a time. Tensor (frame, channel), no batch dim.
//! Weight names are the same as in icefall.
use crate::kernel;
use anyhow::{Context, Result, ensure};
use candle_core::{
    CpuStorage, Device, InplaceOp1, Layout, Storage, Tensor, safetensors::MmapedSafetensors,
};

/// (layers, frame reduction factor, channels, heads) of each stack.
pub const STACKS: [(usize, usize, usize, usize); 6] = [
    (2, 1, 192, 4),
    (2, 2, 256, 4),
    (3, 4, 384, 4),
    (4, 8, 512, 8),
    (3, 4, 384, 4),
    (2, 2, 256, 4),
];
pub const QUERY: usize = 32;
const POS: usize = 4;
pub const POS_EMB: usize = 48;
/// Min fbank frames for the downsampling to output 1 frame.
pub const MIN_FRAMES: usize = 9;

/// Lets a kernel read `x` memory directly and write a new tensor of size `shape`.
fn kernel(x: &Tensor, shape: &[usize], f: impl FnOnce(&[f32], &mut [f32])) -> Result<Tensor> {
    let x = x.contiguous()?;
    let mut out = vec![0f32; shape.iter().product()];
    let (s, l) = x.storage_and_layout();
    let Storage::Cpu(s) = &*s else {
        anyhow::bail!("CPU only")
    };
    let a = &s.as_slice::<f32>()?[l.start_offset()..][..x.elem_count()];
    f(a, &mut out);
    Ok(Tensor::from_vec(out, shape, &Device::Cpu)?)
}

/// The kernel edits the tensor memory directly.
struct InPlace<F>(F);
impl<F: Fn(&mut [f32])> InplaceOp1 for InPlace<F> {
    fn name(&self) -> &'static str {
        "in_place"
    }
    fn cpu_fwd(&self, s: &mut CpuStorage, l: &Layout) -> candle_core::Result<()> {
        let (CpuStorage::F32(v), Some((a, b))) = (s, l.contiguous_offsets()) else {
            candle_core::bail!("need a contiguous f32 tensor")
        };
        (self.0)(&mut v[a..b]);
        Ok(())
    }
}

/// Edits in place. Takes `x` by value: pass only a freshly computed tensor whose memory no one else holds.
fn edit(x: Tensor, f: impl Fn(&mut [f32])) -> Result<Tensor> {
    x.inplace_op1(&InPlace(f))?;
    Ok(x)
}

/// Edits `y` in place with data from `x` of the same size (`x` contiguous, memory distinct from `y`).
fn edit_with(y: Tensor, x: &Tensor, f: impl Fn(&mut [f32], &[f32])) -> Result<Tensor> {
    ensure!(
        x.dims() == y.dims(),
        "size mismatch {:?} {:?}",
        x.dims(),
        y.dims()
    );
    let (s, l) = x.storage_and_layout();
    let (Storage::Cpu(s), Some((a, b))) = (&*s, l.contiguous_offsets()) else {
        anyhow::bail!("need a contiguous CPU tensor")
    };
    let x = &s.as_slice::<f32>()?[a..b];
    edit(y, |y| f(y, x))
}

/// y + x, written to `y`.
fn add(y: Tensor, x: &Tensor) -> Result<Tensor> {
    edit_with(y, x, |y, x| y.iter_mut().zip(x).for_each(|(y, x)| *y += x))
}

/// Memory-mapped weight file: loading keeps only the transposed copy, not the original too.
struct Weights(MmapedSafetensors);
impl Weights {
    fn get(&self, name: &str) -> Result<Tensor> {
        self.0
            .load(name, &Device::Cpu)
            .with_context(|| format!("weight {name}"))
    }
    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        Ok(self.get(name)?.flatten_all()?.to_vec1()?)
    }
    fn linear(&self, p: &str) -> Result<Linear> {
        let w = self.get(&format!("{p}.weight"))?.flatten_from(1)?;
        let b = format!("{p}.bias");
        let b = self.0.get(&b).is_ok().then(|| self.vec(&b)).transpose()?;
        Ok(Linear {
            wt: w.t()?.contiguous()?,
            b,
        })
    }
    /// Depthwise (c, 1, dims...) -> (dims..., c).
    fn depthwise(&self, p: &str, size: (usize, usize)) -> Result<Depthwise> {
        let k = self
            .get(&format!("{p}.weight"))?
            .flatten_from(1)?
            .t()?
            .flatten_all()?
            .to_vec1()?;
        Ok(Depthwise {
            k,
            size,
            bias: self.vec(&format!("{p}.bias"))?,
        })
    }
    fn norm(&self, p: &str) -> Result<BiasNorm> {
        Ok(BiasNorm {
            bias: self.vec(&format!("{p}.bias"))?,
            scale: self
                .get(&format!("{p}.log_scale"))?
                .to_scalar::<f32>()?
                .exp(),
        })
    }
    /// SimpleDownsample softmax weights.
    fn down(&self, p: &str) -> Result<Vec<f32>> {
        let mut w = self.vec(&format!("{p}.bias"))?;
        let n = w.len();
        kernel::softmax(&mut w, n);
        Ok(w)
    }
}

pub struct Linear {
    /// Transposed weight: (in, out).
    wt: Tensor,
    b: Option<Vec<f32>>,
}
impl Linear {
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.forward_act(x, |_| ())
    }
    /// Adds bias and applies `act` in one pass per row.
    fn forward_act(&self, x: &Tensor, act: impl Fn(&mut [f32])) -> Result<Tensor> {
        let c = self.wt.dim(1)?;
        edit(x.matmul(&self.wt)?, |y| {
            for y in y.chunks_exact_mut(c) {
                if let Some(b) = &self.b {
                    y.iter_mut().zip(b).for_each(|(y, b)| *y += b);
                }
                act(y);
            }
        })
    }
}

struct Depthwise {
    k: Vec<f32>,
    size: (usize, usize),
    bias: Vec<f32>,
}
impl Depthwise {
    fn forward(&self, x: &Tensor, hw: (usize, usize)) -> Result<Tensor> {
        kernel(x, x.dims(), |a, b| {
            kernel::depthwise(a, hw, &self.k, self.size, &self.bias, b)
        })
    }
}

struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}
impl BiasNorm {
    fn forward(&self, x: Tensor) -> Result<Tensor> {
        edit(x, |x| {
            x.chunks_exact_mut(self.bias.len())
                .for_each(|x| kernel::bias_norm(x, &self.bias, self.scale))
        })
    }
}

/// orig + (x - orig) * scale, written to `x`.
fn bypass(orig: &Tensor, x: Tensor, scale: &[f32]) -> Result<Tensor> {
    edit_with(x, orig, |x, orig| kernel::bypass(x, orig, scale))
}

struct FeedForward(Linear, Linear);
impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.1.forward(&self.0.forward_act(x, kernel::swoosh_l)?)
    }
}

struct ConvModule {
    in_proj: Linear,
    conv: Depthwise,
    out_proj: Linear,
}
impl ConvModule {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (t, c) = x.dims2()?;
        let x = kernel(&self.in_proj.forward(x)?, &[t, c], |a, b| {
            for (a, b) in a.chunks_exact(2 * c).zip(b.chunks_exact_mut(c)) {
                kernel::glu(&a[..c], &a[c..], b);
            }
        })?;
        let x = edit(self.conv.forward(&x, (t, 1))?, kernel::swoosh_r)?;
        self.out_proj.forward(&x)
    }
}

/// Takes `heads * d` channels of `x` from channel `at`, as (heads, t, d), or (heads, d, t) if `flip`.
fn heads(x: &Tensor, at: usize, heads: usize, d: usize, flip: bool) -> Result<Tensor> {
    let (t, c) = x.dims2()?;
    let (m, n) = if flip { (d, t) } else { (t, d) };
    kernel(x, &[heads, m, n], |a, b| {
        for (h, b) in b.chunks_exact_mut(t * d).enumerate() {
            for (i, row) in a.chunks_exact(c).enumerate() {
                let row = &row[at + h * d..][..d];
                if flip {
                    row.iter().enumerate().for_each(|(j, v)| b[j * t + i] = *v);
                } else {
                    b[i * d..][..d].copy_from_slice(row);
                }
            }
        }
    })
}

struct SelfAttention(Linear, Linear);
impl SelfAttention {
    fn forward(&self, x: &Tensor, attn: &Tensor) -> Result<Tensor> {
        let x = self.0.forward(x)?;
        let ((h, t, _), c) = (attn.dims3()?, x.dim(1)?);
        let d = c / h;
        let x = attn.matmul(&heads(&x, 0, h, d, false)?)?;
        // (h, t, d) -> (t, h * d)
        let x = kernel(&x, &[t, c], |a, b| {
            for (n, a) in a.chunks_exact(d).enumerate() {
                b[n % t * c + n / t * d..][..d].copy_from_slice(a);
            }
        })?;
        self.1.forward(&x)
    }
}

/// Only the first attention head is used.
struct NonlinAttention(Linear, Linear);
impl NonlinAttention {
    fn forward(&self, x: &Tensor, attn: &Tensor) -> Result<Tensor> {
        let x = self.0.forward(x)?;
        let c = x.dim(1)? / 3;
        let t = x.dim(0)?;
        // x has 3 parts (s, v, y): combine v * tanh(s) by attention, then multiply by y.
        let v = kernel(&x, &[t, c], |a, b| {
            for (a, b) in a.chunks_exact(3 * c).zip(b.chunks_exact_mut(c)) {
                kernel::mul_tanh(&a[c..2 * c], &a[..c], b);
            }
        })?;
        let v = attn.get(0)?.matmul(&v)?;
        let y = heads(&x, 2 * c, 1, c, false)?.squeeze(0)?;
        self.1.forward(&edit_with(v, &y, |v, y| {
            v.iter_mut().zip(y).for_each(|(v, y)| *v *= y)
        })?)
    }
}

struct AttentionWeights {
    in_proj: Linear,
    linear_pos: Linear,
    heads: usize,
}
impl AttentionWeights {
    fn forward(&self, x: &Tensor, pos_emb: &Tensor) -> Result<Tensor> {
        let (t, h, q) = (x.dim(0)?, self.heads, self.heads * QUERY);
        let x = self.in_proj.forward(x)?;
        let score = heads(&x, 0, h, QUERY, false)?.matmul(&heads(&x, q, h, QUERY, true)?)?;
        let p = x
            .narrow(1, 2 * q, h * POS)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let pos = self
            .linear_pos
            .forward(pos_emb)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        edit(score, |s| {
            kernel::add_rel_pos(s, &p, &pos, t, h);
            kernel::softmax(s, t);
        })
    }
}

/// Relative position codes for offsets -(t-1)..=t-1: (2t-1, POS_EMB).
pub fn pos_encoding(t: usize) -> Result<Tensor> {
    let c = (POS_EMB as f32).sqrt();
    let scale = POS_EMB as f32 / (2.0 * std::f32::consts::PI);
    let mut pe = Vec::with_capacity((2 * t - 1) * POS_EMB);
    for i in 0..2 * t - 1 {
        let x = i as f32 - (t - 1) as f32;
        let sign = if x == 0.0 { 0.0 } else { x.signum() };
        let a = (c * sign * ((x.abs() + c).ln() - c.ln()) / scale).atan();
        for f in 1..=POS_EMB / 2 {
            let (s, c) = (a * f as f32).sin_cos();
            pe.extend([c, s]);
        }
        *pe.last_mut().expect("POS_EMB > 0") = 1.0;
    }
    Ok(Tensor::from_vec(pe, (2 * t - 1, POS_EMB), &Device::Cpu)?)
}

struct Layer {
    attn: AttentionWeights,
    ff: [FeedForward; 3],
    nonlin: NonlinAttention,
    self_attn: [SelfAttention; 2],
    conv: [ConvModule; 2],
    norm: BiasNorm,
    mid: Vec<f32>,
    end: Vec<f32>,
}
/// Receives each block's output, only used when comparing with PyTorch.
pub type Probe<'a> = &'a mut dyn FnMut(&str, &Tensor) -> Result<()>;

impl Layer {
    fn load(w: &Weights, p: &str, heads: usize, k: usize) -> Result<Self> {
        let l = |n: &str| w.linear(&format!("{p}.{n}"));
        let pair = |n: &str| {
            Ok::<_, anyhow::Error>((l(&format!("{n}.in_proj"))?, l(&format!("{n}.out_proj"))?))
        };
        let ff = |i: usize| pair(&format!("feed_forward{i}")).map(|(a, b)| FeedForward(a, b));
        let sa = |i: usize| pair(&format!("self_attn{i}")).map(|(a, b)| SelfAttention(a, b));
        let cv = |i: usize| -> Result<_> {
            let (in_proj, out_proj) = pair(&format!("conv_module{i}"))?;
            let conv = w.depthwise(&format!("{p}.conv_module{i}.depthwise_conv"), (k, 1))?;
            Ok(ConvModule {
                in_proj,
                conv,
                out_proj,
            })
        };
        let (a, b) = pair("nonlin_attention")?;
        Ok(Self {
            attn: AttentionWeights {
                in_proj: l("self_attn_weights.in_proj")?,
                linear_pos: l("self_attn_weights.linear_pos")?,
                heads,
            },
            ff: [ff(1)?, ff(2)?, ff(3)?],
            nonlin: NonlinAttention(a, b),
            self_attn: [sa(1)?, sa(2)?],
            conv: [cv(1)?, cv(2)?],
            norm: w.norm(&format!("{p}.norm"))?,
            mid: w.vec(&format!("{p}.bypass_mid.bypass_scale"))?,
            end: w.vec(&format!("{p}.bypass.bypass_scale"))?,
        })
    }

    fn forward(&self, orig: &Tensor, pos: &Tensor, probe: Probe) -> Result<Tensor> {
        let mut step = |x: &Tensor, n: &str, y: Tensor| -> Result<Tensor> {
            probe(n, &y)?;
            add(y, x)
        };
        let attn = self.attn.forward(orig, pos)?;
        let x = step(orig, "feed_forward1", self.ff[0].forward(orig)?)?;
        let x = step(&x, "nonlin_attention", self.nonlin.forward(&x, &attn)?)?;
        let x = step(&x, "self_attn1", self.self_attn[0].forward(&x, &attn)?)?;
        let x = step(&x, "conv_module1", self.conv[0].forward(&x)?)?;
        let x = step(&x, "feed_forward2", self.ff[1].forward(&x)?)?;
        let x = bypass(orig, x, &self.mid)?;
        probe("self_attn_weights", &attn)?;
        probe("bypass_mid", &x)?;
        let x = add(self.self_attn[1].forward(&x, &attn)?, &x)?;
        let x = add(self.conv[1].forward(&x)?, &x)?;
        let x = add(self.ff[2].forward(&x)?, &x)?;
        let x = self.norm.forward(x)?;
        probe("norm", &x)?;
        bypass(orig, x, &self.end)
    }
}

/// Weighted mean of every `w.len()` frames, repeating the last frame to fill.
fn downsample(x: &Tensor, w: &[f32]) -> Result<Tensor> {
    let ((t, c), n) = (x.dims2()?, w.len());
    kernel(x, &[t.div_ceil(n), c], |a, b| {
        for (i, o) in b.chunks_exact_mut(c).enumerate() {
            for (j, w) in w.iter().enumerate() {
                let r = &a[(i * n + j).min(t - 1) * c..][..c];
                o.iter_mut().zip(r).for_each(|(o, v)| *o += w * v);
            }
        }
    })
}

/// Repeats each frame `n` times, cut to `t` frames.
fn upsample(x: &Tensor, n: usize, t: usize) -> Result<Tensor> {
    let c = x.dim(1)?;
    kernel(x, &[t, c], |a, b| {
        for (i, o) in b.chunks_exact_mut(c).enumerate() {
            o.copy_from_slice(&a[i / n * c..][..c]);
        }
    })
}

/// Truncates or zero pads to `c` channels.
fn channels(x: &Tensor, c: usize) -> Result<Tensor> {
    let have = x.dim(1)?;
    Ok(if have >= c {
        x.narrow(1, 0, c)?.contiguous()?
    } else {
        x.pad_with_zeros(1, 0, c - have)?.contiguous()?
    })
}

struct Stack {
    layers: Vec<Layer>,
    /// (frame reduction weights, output mix ratio); the first stack keeps all frames.
    down: Option<(Vec<f32>, Vec<f32>)>,
    dim: usize,
}

/// conv 3x3 x3 + ConvNeXt, computed on the (frame, freq, channel) layout.
struct Embed {
    conv: [Linear; 3],
    depthwise: Depthwise,
    point: [Linear; 2],
    out: Linear,
    norm: BiasNorm,
}
impl Embed {
    fn forward(&self, f: &[f32], mels: usize) -> Result<Tensor> {
        // 3x3 conv = unfold windows then matmul; (frame stride, freq stride, freq pad).
        const BLOCK: usize = 16;
        const STEP: [((usize, usize), usize); 3] = [((1, 1), 1), ((2, 2), 0), ((1, 2), 0)];
        let (mut t, mut w, mut c, mut x) = (f.len() / mels, mels, 1, f.to_vec());
        for (conv, (step, pad)) in self.conv.iter().zip(STEP) {
            let (h2, w2, u) = kernel::unfold3(&x, (t, w, c), step, pad);
            let y = conv.forward_act(
                &Tensor::from_vec(u, (h2 * w2, 9 * c), &Device::Cpu)?,
                kernel::swoosh_r,
            )?;
            (t, w, c) = (h2, w2, y.dim(1)?);
            x = y.flatten_all()?.to_vec1()?;
        }
        let x = Tensor::from_vec(x, (t * w, c), &Device::Cpu)?;
        let y = self.depthwise.forward(&x, (t, w))?;
        // The middle layer is 3x wider; split by frames to fit in cache.
        let y = (0..t).step_by(BLOCK).map(|i| {
            let y = y.narrow(0, i * w, BLOCK.min(t - i) * w)?;
            self.point[1].forward(&self.point[0].forward_act(&y, kernel::swoosh_l)?)
        });
        let x = add(Tensor::cat(&y.collect::<Result<Vec<_>>>()?, 0)?, &x)?;
        self.norm
            .forward(self.out.forward(&x.reshape((t, w * c))?)?)
    }
}

pub struct Model {
    embed: Embed,
    stacks: Vec<Stack>,
    down_out: Vec<f32>,
    embedding: Tensor,
    dec_conv: Vec<f32>,
    pub encoder_proj: Linear,
    decoder_proj: Linear,
    output: Linear,
}

impl Model {
    pub fn load(path: &str) -> Result<Self> {
        // SAFETY: no one modifies the model file while loading; the mapping is unused after this returns.
        let w = Weights(
            unsafe { MmapedSafetensors::new(path) }.with_context(|| format!("reading {path}"))?,
        );
        let e = |n: &str| w.linear(&format!("encoder_embed.{n}"));
        let stacks = STACKS.iter().enumerate().map(|(i, &(n, ds, dim, heads))| {
            let p = format!("encoder.encoders.{i}");
            let (inner, down) = if ds == 1 {
                (p, None)
            } else {
                let mix = w.vec(&format!("{p}.out_combiner.bypass_scale"))?;
                (
                    format!("{p}.encoder"),
                    Some((w.down(&format!("{p}.downsample"))?, mix)),
                )
            };
            let k = if ds <= 2 { 31 } else { 15 };
            let layers = (0..n).map(|j| Layer::load(&w, &format!("{inner}.layers.{j}"), heads, k));
            Ok(Stack {
                layers: layers.collect::<Result<_>>()?,
                down,
                dim,
            })
        });
        // PyTorch orders (channel, freq) before this layer, here (freq, channel): reorder the weights once.
        let mut out = e("out")?;
        let ((n, dim), c) = (out.wt.dims2()?, w.get("encoder_embed.conv.7.bias")?.dim(0)?);
        out.wt = out
            .wt
            .reshape((c, n / c, dim))?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((n, dim))?;
        Ok(Self {
            stacks: stacks.collect::<Result<_>>()?,
            embed: Embed {
                conv: [e("conv.0")?, e("conv.4")?, e("conv.7")?],
                depthwise: w.depthwise("encoder_embed.convnext.depthwise_conv", (7, 7))?,
                point: [
                    e("convnext.pointwise_conv1")?,
                    e("convnext.pointwise_conv2")?,
                ],
                out,
                norm: w.norm("encoder_embed.out_norm")?,
            },
            down_out: w.down("encoder.downsample_output")?,
            embedding: w.get("decoder.embedding.weight")?,
            dec_conv: w.vec("decoder.conv.weight")?,
            encoder_proj: w.linear("joiner.encoder_proj")?,
            decoder_proj: w.linear("joiner.decoder_proj")?,
            output: w.linear("joiner.output_linear")?,
        })
    }

    /// fbank (frames, mels) row-major -> (frames', 512). `probe` receives each block's output.
    pub fn encode(&self, f: &[f32], mels: usize, probe: Probe) -> Result<Tensor> {
        ensure!(
            f.len() / mels >= MIN_FRAMES,
            "piece too short: {} frames",
            f.len() / mels
        );
        let mut x = self.embed.forward(f, mels)?;
        probe("embed", &x)?;
        let t = x.dim(0)?;
        let mut outs = vec![];
        for (i, s) in self.stacks.iter().enumerate() {
            let orig = channels(&x, s.dim)?;
            x = match &s.down {
                Some((w, _)) => downsample(&orig, w)?,
                None => orig.clone(),
            };
            let pos = pos_encoding(x.dim(0)?)?;
            for (j, l) in s.layers.iter().enumerate() {
                let first = i == 0 && j == 0;
                x = l.forward(&x, &pos, &mut |n, v| {
                    if first {
                        probe(&format!("layer0.{n}"), v)
                    } else {
                        Ok(())
                    }
                })?;
                if first {
                    probe("layer0", &x)?;
                }
            }
            if let Some((w, mix)) = &s.down {
                x = bypass(&orig, upsample(&x, w.len(), t)?, mix)?;
            }
            probe(&format!("stack{i}"), &x)?;
            outs.push(x.clone());
        }
        // Channels 0-255 from stack 5, 256-383 from stack 4, 384-511 from stack 3.
        let x = Tensor::cat(
            &[
                &outs[5],
                &outs[4].narrow(1, 256, 128)?,
                &outs[3].narrow(1, 384, 128)?,
            ],
            1,
        )?;
        let x = downsample(&x, &self.down_out)?;
        probe("encoder_out", &x)?;
        Ok(x)
    }

    /// Decoder vector (past decoder_proj) for 2 context tokens; negative token = none yet.
    pub fn decode(&self, ctx: [i64; 2]) -> Result<Tensor> {
        let c = self.embedding.dim(1)?;
        let mut e = [vec![0f32; c], vec![0f32; c]];
        for (e, y) in e.iter_mut().zip(ctx) {
            if y >= 0 {
                *e = self.embedding.get(y as usize)?.to_vec1()?;
            }
        }
        // 1D conv kernel 2, groups of 4 channels, weights (c, 4, 2).
        let out: Vec<f32> = (0..c)
            .map(|o| {
                (0..8)
                    .map(|n| self.dec_conv[o * 8 + n] * e[n % 2][o / 4 * 4 + n / 2])
                    .sum::<f32>()
                    .max(0.0)
            })
            .collect();
        self.decoder_proj
            .forward(&Tensor::from_vec(out, (1, c), &Device::Cpu)?)
    }

    /// Score of each token; `x` = encoder_proj + decoder_proj, one (frame, context) pair per row.
    pub fn join(&self, x: &Tensor) -> Result<Tensor> {
        self.output.forward(&x.tanh()?)
    }
}
