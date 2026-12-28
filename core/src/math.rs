//! Fast math functions. Fixed-width loops so LLVM emits NEON / AVX2.

/// Compiles the body twice on x86: plain and AVX2 + FMA, chosen by CPU at run time.
/// So one build runs on any x86-64 machine. Helpers used in the body must be `inline(always)`.
// NOTE: no AVX-512 path yet; add when there is a machine to measure on.
#[macro_export]
macro_rules! simd {
    ($(#[$m:meta])* pub fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$m])*
        pub fn $name($($a: $t),*) $(-> $r)? {
            #[inline(always)]
            fn body($($a: $t),*) $(-> $r)? $body
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                fn wide($($a: $t),*) $(-> $r)? {
                    body($($a),*)
                }
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    // SAFETY: just checked the CPU has both feature sets.
                    return unsafe { wide($($a),*) };
                }
            }
            body($($a),*)
        }
    };
}

/// e^x for x <= 0, relative error ~1e-7. Degree-5 minimax polynomial on [-ln2/2, ln2/2].
#[inline(always)]
pub fn exp_neg(x: f32) -> f32 {
    /// 1.5 * 2^23: adding it puts the integer part in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let x = if x > -87.0 { x } else { -87.0 };
    let t = x.mul_add(std::f32::consts::LOG2_E, ROUND);
    let r = (t - ROUND).mul_add(-std::f32::consts::LN_2, x);
    let p = 8.297_65e-3f32
        .mul_add(r, 4.191_539e-2)
        .mul_add(r, 1.666_757_5e-1)
        .mul_add(r, 4.999_889_5e-1)
        .mul_add(r, 0.999_999_7)
        .mul_add(r, 1.0);
    p * f32::from_bits(t.to_bits().wrapping_add(127) << 23)
}

#[inline(always)]
pub fn max(row: &[f32]) -> f32 {
    let (chunks, rest) = row.as_chunks::<16>();
    let mut m = [f32::NEG_INFINITY; 16];
    for c in chunks {
        for (m, v) in m.iter_mut().zip(c) {
            *m = if *v > *m { *v } else { *m };
        }
    }
    m.iter()
        .chain(rest)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max)
}

simd! {
/// ln(sum(exp(row)))
pub fn log_sum_exp(row: &[f32]) -> f32 {
    let max = max(row);
    let (chunks, rest) = row.as_chunks::<16>();
    let mut acc = [0f32; 16];
    for c in chunks {
        for (a, v) in acc.iter_mut().zip(c) {
            *a += exp_neg(v - max);
        }
    }
    let sum = acc.iter().sum::<f32>() + rest.iter().map(|v| exp_neg(v - max)).sum::<f32>();
    max + sum.ln()
}
}

#[test]
fn matches_f64() {
    for i in 0..8700 {
        let x = -(i as f32) / 100.0;
        assert!(
            (exp_neg(x) as f64 / (x as f64).exp() - 1.0).abs() < 1e-5,
            "exp({x})"
        );
    }
    let row: Vec<f32> = (0..2003).map(|i| (i as f32 * 0.37).sin() * 20.0).collect();
    let want = row.iter().map(|&v| (v as f64).exp()).sum::<f64>().ln() as f32;
    assert!((log_sum_exp(&row) - want).abs() < 1e-4);
}
