//! Hand-written kernels. Fixed-width loops so LLVM emits NEON / AVX2; wrapped in `simd!` for AVX2 on x86.
use gipformer_core::{
    math::{exp_neg, max},
    simd,
};

/// ln(1 + e^y) = max(y, 0) + ln(1 + e^-|y|); ln(1+u)/u is a degree-7 minimax polynomial on [0, 1].
#[inline(always)]
fn softplus(y: f32) -> f32 {
    let u = exp_neg(-y.abs());
    let l = (-8.783_189e-3f32)
        .mul_add(u, 4.494_407e-2)
        .mul_add(u, -1.088_574e-1)
        .mul_add(u, 1.782_547_1e-1)
        .mul_add(u, -2.452_357_3e-1)
        .mul_add(u, 3.328_017e-1)
        .mul_add(u, -4.999_77e-1)
        .mul_add(u, 0.999_999_8);
    l.mul_add(u, if y > 0.0 { y } else { 0.0 })
}

#[inline(always)]
fn swoosh(x: &mut [f32], shift: f32, bias: f32) {
    let (chunks, rest) = x.as_chunks_mut::<16>();
    for c in chunks {
        for v in c {
            *v = swoosh1(*v, shift, bias);
        }
    }
    for v in rest {
        *v = swoosh1(*v, shift, bias);
    }
}
#[inline(always)]
fn swoosh1(v: f32, shift: f32, bias: f32) -> f32 {
    v.mul_add(-0.08, softplus(v - shift) - bias)
}
simd! {
/// ln(1 + e^(x-4)) - 0.08x - 0.035
pub fn swoosh_l(x: &mut [f32]) {
    swoosh(x, 4.0, 0.035)
}
}
simd! {
/// ln(1 + e^(x-1)) - 0.08x - 0.313261687
pub fn swoosh_r(x: &mut [f32]) {
    swoosh(x, 1.0, 0.313_261_7)
}
}

simd! {
/// orig + (x - orig) * scale, written to `x`; `scale` repeats on each row.
pub fn bypass(x: &mut [f32], orig: &[f32], scale: &[f32]) {
    let c = scale.len();
    for (x, orig) in x.chunks_exact_mut(c).zip(orig.chunks_exact(c)) {
        for ((x, o), s) in x.iter_mut().zip(orig).zip(scale) {
            *x = (*x - o).mul_add(*s, *o);
        }
    }
}
}

simd! {
/// First half times sigmoid of the second half.
pub fn glu(x: &[f32], s: &[f32], out: &mut [f32]) {
    for ((o, x), s) in out.iter_mut().zip(x).zip(s) {
        let e = exp_neg(-s.abs());
        *o = x * (if *s > 0.0 { 1.0 } else { e }) / (1.0 + e);
    }
}
}

simd! {
/// x * tanh(s)
pub fn mul_tanh(x: &[f32], s: &[f32], out: &mut [f32]) {
    for ((o, x), s) in out.iter_mut().zip(x).zip(s) {
        let e = exp_neg(-2.0 * s.abs());
        *o = x * ((1.0 - e) / (1.0 + e)).copysign(*s);
    }
}
}

simd! {
/// In-place softmax on each row of length `n`.
pub fn softmax(x: &mut [f32], n: usize) {
    for row in x.chunks_exact_mut(n) {
        let max = max(row);
        let mut acc = [0f32; 16];
        let (chunks, rest) = row.as_chunks_mut::<16>();
        for c in chunks {
            for (a, v) in acc.iter_mut().zip(c) {
                *v = exp_neg(*v - max);
                *a += *v;
            }
        }
        let mut sum = acc.iter().sum::<f32>();
        for v in rest {
            *v = exp_neg(*v - max);
            sum += *v;
        }
        let k = 1.0 / sum;
        row.iter_mut().for_each(|v| *v *= k);
    }
}
}

simd! {
/// BiasNorm of one row: x / rms(x - bias) * scale.
pub fn bias_norm(x: &mut [f32], bias: &[f32], scale: f32) {
    let mut acc = [0f32; 16];
    for (x, b) in x.chunks(16).zip(bias.chunks(16)) {
        for ((a, x), b) in acc.iter_mut().zip(x).zip(b) {
            *a = (x - b).mul_add(x - b, *a);
        }
    }
    let k = scale / (acc.iter().sum::<f32>() / x.len() as f32).sqrt();
    x.iter_mut().for_each(|v| *v *= k);
}
}

simd! {
/// Adds relative position scores to `score` (head, t, t). `p`: (t, head * d); `pos`: (2t-1, head * d).
/// Cell (target i, source j) takes offset j - i, i.e. row t-1-i+j of `pos`.
pub fn add_rel_pos(score: &mut [f32], p: &[f32], pos: &[f32], t: usize, heads: usize) {
    let (hd, n) = (p.len() / t, 2 * t - 1);
    let d = hd / heads;
    // Rotate `pos` so the innermost loop runs contiguously over j.
    let mut by_dim = vec![0f32; hd * n];
    for (r, row) in pos.chunks_exact(hd).enumerate() {
        for (c, v) in row.iter().enumerate() {
            by_dim[c * n + r] = *v;
        }
    }
    for h in 0..heads {
        for i in 0..t {
            let out = &mut score[(h * t + i) * t..][..t];
            for c in h * d..(h + 1) * d {
                let (a, src) = (p[i * hd + c], &by_dim[c * n + t - 1 - i..][..t]);
                for (o, v) in out.iter_mut().zip(src) {
                    *o = a.mul_add(*v, *o);
                }
            }
        }
    }
}
}

simd! {
/// 2D depthwise conv, zero pad to keep size. `x`: (h, w, c); `k`: (kh, kw, c); `bias`: c.
/// 1D conv is the case w = kw = 1. Channels must be a multiple of 32 (this model: 192-512).
pub fn depthwise(
    x: &[f32],
    hw: (usize, usize),
    k: &[f32],
    khw: (usize, usize),
    bias: &[f32],
    out: &mut [f32],
) {
    let ((h, w), (kh, kw)) = (hw, khw);
    /// Channels kept in registers while sweeping the whole window.
    const B: usize = 32;
    let c = bias.len();
    assert!(c.is_multiple_of(B) && x.len() == h * w * c && k.len() == kh * kw * c);
    for (n, o) in out.chunks_exact_mut(c).enumerate() {
        let (i, j) = (n / w, n % w);
        // Part of the window inside the bounds; row y of x pairs with row y + kh/2 - i of the kernel.
        let ys = i.saturating_sub(kh / 2)..(i + kh / 2 + 1).min(h);
        let (z0, z1) = (j.saturating_sub(kw / 2), (j + kw / 2 + 1).min(w));
        for ((at, o), bias) in (0..c).step_by(B).zip(o.as_chunks_mut::<B>().0).zip(bias.as_chunks::<B>().0) {
            let mut acc = *bias;
            for y in ys.clone() {
                let xs = &x[(y * w + z0) * c..(y * w + z1) * c];
                let a = (y + kh / 2 - i) * kw + z0 + kw / 2 - j;
                for (xs, ks) in xs.chunks_exact(c).zip(k[a * c..].chunks_exact(c)) {
                    let (xs, ks) = (&xs[at..at + B], &ks[at..at + B]);
                    for q in 0..B {
                        acc[q] = xs[q].mul_add(ks[q], acc[q]);
                    }
                }
            }
            *o = acc;
        }
    }
}
}

simd! {
/// Unfolds 3x3 windows into rows, so 3x3 conv is a matmul. `x`: (h, w, c), zero pad on w.
/// Returns (h', w', rows of 9c ordered [channel][3][3] like PyTorch weights).
pub fn unfold3(
    x: &[f32],
    hwc: (usize, usize, usize),
    step: (usize, usize),
    pad: usize,
) -> (usize, usize, Vec<f32>) {
    let ((h, w, c), (sh, sw)) = (hwc, step);
    let (oh, ow) = ((h - 3) / sh + 1, (w + 2 * pad - 3) / sw + 1);
    let mut out = vec![0f32; oh * ow * c * 9];
    for (n, row) in out.chunks_exact_mut(c * 9).enumerate() {
        let (i, j) = (n / ow * sh, n % ow * sw);
        for a in 0..3 {
            for b in 0..3 {
                let Some(z) = (j + b).checked_sub(pad).filter(|&z| z < w) else { continue };
                for (q, v) in x[((i + a) * w + z) * c..][..c].iter().enumerate() {
                    row[q * 9 + a * 3 + b] = *v;
                }
            }
        }
    }
    (oh, ow, out)
}
}

#[test]
fn swoosh_matches_f64() {
    for i in -4000..4000 {
        let x = i as f32 / 100.0;
        let mut v = [x; 17];
        swoosh_l(&mut v);
        let w = (1.0 + (x as f64 - 4.0).exp()).ln() - 0.08 * x as f64 - 0.035;
        assert!(
            (v[0] as f64 - w).abs() < 1e-5 && v[0] == v[16],
            "{x}: {} {w}",
            v[0]
        );
    }
}

#[test]
fn softmax_sums_to_one() {
    let mut x: Vec<f32> = (0..99).map(|i| (i as f32 * 0.7).sin() * 30.0).collect();
    let y = x.clone();
    softmax(&mut x, 33);
    for (a, b) in x.chunks(33).zip(y.chunks(33)) {
        assert!((a.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        let s: f64 = b.iter().map(|v| (*v as f64).exp()).sum();
        assert!(
            a.iter()
                .zip(b)
                .all(|(p, v)| (*p as f64 - (*v as f64).exp() / s).abs() < 1e-5)
        );
    }
}

#[test]
fn glu_and_tanh_match_f64() {
    for i in -900..900 {
        let s = i as f32 / 30.0;
        let (mut g, mut t) = ([0f32], [0f32]);
        glu(&[2.0], &[s], &mut g);
        mul_tanh(&[2.0], &[s], &mut t);
        assert!(
            (g[0] as f64 - 2.0 / (1.0 + (-s as f64).exp())).abs() < 1e-6,
            "glu {s}"
        );
        assert!(
            (t[0] as f64 - 2.0 * (s as f64).tanh()).abs() < 1e-6,
            "tanh {s}"
        );
    }
}

/// Compares with the element-wise definition at all edges, including inputs shorter than the window.
#[test]
fn depthwise_matches_naive() {
    let c = 32;
    for (h, w, kh, kw) in [(3, 1, 31, 1), (40, 1, 15, 1), (5, 19, 7, 7)] {
        let x: Vec<f32> = (0..h * w * c).map(|i| (i as f32 * 0.37).sin()).collect();
        let k: Vec<f32> = (0..kh * kw * c).map(|i| (i as f32 * 0.71).cos()).collect();
        let bias = vec![0.5; c];
        let mut out = vec![0f32; x.len()];
        depthwise(&x, (h, w), &k, (kh, kw), &bias, &mut out);
        for (n, o) in out.iter().enumerate() {
            let (i, j, q) = (n / c / w, n / c % w, n % c);
            let mut sum = 0.5f64;
            for (a, b) in (0..kh).flat_map(|a| (0..kw).map(move |b| (a, b))) {
                let (y, z) = ((i + a).wrapping_sub(kh / 2), (j + b).wrapping_sub(kw / 2));
                if y < h && z < w {
                    sum += x[(y * w + z) * c + q] as f64 * k[(a * kw + b) * c + q] as f64;
                }
            }
            assert!((*o as f64 - sum).abs() < 1e-4, "{h}x{w} cell {n}");
        }
    }
}
