//! Token table and modified beam search (at most 1 token per frame) on CPU.
use crate::math::log_sum_exp;
use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, ops::Range, path::Path};

const BLANK: usize = 0;
/// Max decoder contexts the recogniser should cache, ~2 KB each.
pub const CACHE: usize = 8192;

/// Every this many frames, commit the common prefix and forget scores of past frames (~10 s audio).
const SETTLE: usize = 256;

/// The last 2 tokens, all the decoder sees; -1 = none yet.
pub type Ctx = [i64; 2];

pub struct Tokens {
    list: Vec<String>,
    pub unk: Option<usize>,
}
impl Tokens {
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        let list = std::fs::read_to_string(dir.as_ref().join("tokens.txt"))
            .context("reading tokens.txt")?;
        let list: Vec<String> = list
            .lines()
            .map(|l| l.rsplit_once(' ').map(|(t, _)| t.to_string()))
            .collect::<Option<_>>()
            .context("malformed tokens.txt")?;
        Ok(Self {
            unk: list.iter().position(|t| t == "<unk>"),
            list,
        })
    }
    pub fn text(&self, ys: &[i64]) -> Result<String> {
        let text: String = ys
            .iter()
            .map(|&t| self.list.get(t as usize).map(String::as_str))
            .collect::<Option<_>>()
            .context("tokens.txt has fewer tokens than the model")?;
        Ok(text.replace('▁', " ").trim().to_lowercase())
    }
}

/// Log probabilities (frames x vocab) of one context over frames starting at `from`.
struct Scores {
    from: usize,
    logp: Vec<f32>,
}

struct Hyp {
    ys: Vec<i64>,
    logp: f32,
}
impl Hyp {
    fn ctx(&self) -> Ctx {
        [self.ys[self.ys.len() - 2], self.ys[self.ys.len() - 1]]
    }
}

fn log_add(a: f32, b: f32) -> f32 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Returns the tokens of the best hypothesis over `frames` frames.
/// `join(frames, contexts)` returns logits ordered (context, frame, vocab); each call asks at most `ahead` frames,
/// unused ones are cached since a context usually lives for many frames.
pub fn beam_search(
    frames: usize,
    ahead: usize,
    beam: usize,
    unk: Option<usize>,
    join: impl FnMut(Range<usize>, &[Ctx]) -> Result<Vec<f32>>,
) -> Result<Vec<i64>> {
    Ok(search(frames, ahead, beam, unk, SETTLE, join)?.0)
}

/// Returns the tokens and the sequence length still carried at the end.
fn search(
    frames: usize,
    ahead: usize,
    beam: usize,
    unk: Option<usize>,
    settle: usize,
    mut join: impl FnMut(Range<usize>, &[Ctx]) -> Result<Vec<f32>>,
) -> Result<(Vec<i64>, usize)> {
    // Prefix shared by all hypotheses: it never changes again, so no need to copy it each frame.
    let mut done: Vec<i64> = vec![];
    let mut hyps = vec![Hyp {
        ys: vec![-1, BLANK as i64],
        logp: 0.0,
    }];
    let mut scores = HashMap::<Ctx, Scores>::new();
    let mut vocab = 0;
    for i in 0..frames {
        if i % settle == settle - 1 {
            scores.retain(|_, s| (i - s.from) * vocab < s.logp.len());
            let first = &hyps[0].ys;
            let same = hyps
                .iter()
                .map(|h| h.ys.iter().zip(first).take_while(|(a, b)| a == b).count())
                .min()
                .unwrap_or(0);
            // Keep the last 2 tokens for context.
            let short = hyps.iter().map(|h| h.ys.len()).min().unwrap_or(0);
            let n = same.min(short - 2);
            done.extend_from_slice(&first[..n]);
            hyps.iter_mut().for_each(|h| drop(h.ys.drain(..n)));
        }
        let mut need: Vec<Ctx> = hyps.iter().map(Hyp::ctx).collect();
        need.retain(|c| {
            scores
                .get(c)
                .is_none_or(|s| (i - s.from) * vocab >= s.logp.len())
        });
        need.sort_unstable();
        need.dedup();
        if !need.is_empty() {
            let n = ahead.min(frames - i);
            let mut logit = join(i..i + n, &need)?;
            vocab = logit.len() / (n * need.len());
            ensure!(
                vocab > 0 && logit.len() == vocab * n * need.len(),
                "joiner returned the wrong size"
            );
            for row in logit.chunks_exact_mut(vocab) {
                let l = log_sum_exp(row);
                row.iter_mut().for_each(|v| *v -= l);
            }
            for (ctx, logp) in need.into_iter().zip(logit.chunks_exact(vocab * n)) {
                scores.insert(
                    ctx,
                    Scores {
                        from: i,
                        logp: logp.to_vec(),
                    },
                );
            }
        }
        hyps = step(i, vocab, beam, unk, hyps, &scores);
    }
    let best = hyps
        .iter()
        .max_by(|a, b| {
            (a.logp / (done.len() + a.ys.len()) as f32)
                .total_cmp(&(b.logp / (done.len() + b.ys.len()) as f32))
        })
        .context("BEAM must be greater than 0")?;
    let tail = best.ys.len();
    done.extend_from_slice(&best.ys);
    Ok((done.split_off(2), tail))
}

/// One frame, merging hypotheses with the same token sequence.
fn step(
    i: usize,
    vocab: usize,
    beam: usize,
    unk: Option<usize>,
    hyps: Vec<Hyp>,
    scores: &HashMap<Ctx, Scores>,
) -> Vec<Hyp> {
    // The best `beam` candidates, descending.
    let mut top: Vec<(f32, usize, usize)> = Vec::with_capacity(beam + 1);
    for (n, h) in hyps.iter().enumerate() {
        let s = &scores[&h.ctx()];
        for (tok, v) in s.logp[(i - s.from) * vocab..][..vocab].iter().enumerate() {
            let lp = h.logp + v;
            if top.len() < beam || lp > top[beam - 1].0 {
                top.insert(top.partition_point(|c| c.0 >= lp), (lp, n, tok));
                top.truncate(beam);
            }
        }
    }
    let mut next: Vec<Hyp> = Vec::with_capacity(beam);
    for &(logp, n, tok) in &top {
        let mut ys = hyps[n].ys.clone();
        if tok != BLANK && Some(tok) != unk {
            ys.push(tok as i64);
        }
        match next.iter_mut().find(|h| h.ys == ys) {
            Some(h) => h.logp = log_add(h.logp, logp),
            None => next.push(Hyp { ys, logp }),
        }
    }
    next
}

#[test]
fn log_add_matches_ln() {
    assert!((log_add(0.5f32.ln(), 0.25f32.ln()) - 0.75f32.ln()).abs() < 1e-6);
}

#[test]
fn text_is_lower_case_with_vietnamese_marks() {
    let tokens = Tokens {
        list: ["▁ĐƯỜNG", "▁NG", "UYỄN", "▁HUỆ"].map(String::from).to_vec(),
        unk: None,
    };
    assert_eq!(tokens.text(&[0, 1, 2, 3]).unwrap(), "đường nguyễn huệ");
}

/// Frames asked per call must not change the result, and must match exhaustive search over all paths.
#[test]
fn beam_matches_brute_force_for_any_ahead() {
    const V: usize = 4;
    const T: usize = 5;
    let logit = |t: usize, c: Ctx, v: usize| {
        ((t * 31 + (c[0] + 1) as usize * 17 + c[1] as usize * 7 + v * 13) as f32 * 1.7).sin() * 3.0
    };
    // Sum probabilities of all paths 0..V^T by token sequence; token 3 is <unk>.
    let mut sum = HashMap::<Vec<i64>, f64>::new();
    for path in 0..V.pow(T as u32) {
        let (mut ys, mut lp, mut p) = (vec![-1, 0], 0f64, path);
        for t in 0..T {
            let c = [ys[ys.len() - 2], ys[ys.len() - 1]];
            let z = (0..V)
                .map(|v| (logit(t, c, v) as f64).exp())
                .sum::<f64>()
                .ln();
            let v = p % V;
            p /= V;
            lp += logit(t, c, v) as f64 - z;
            if v != 0 && v != 3 {
                ys.push(v as i64);
            }
        }
        *sum.entry(ys).or_default() += lp.exp();
    }
    let want = sum
        .iter()
        .max_by(|a, b| (a.1.ln() / a.0.len() as f64).total_cmp(&(b.1.ln() / b.0.len() as f64)))
        .unwrap()
        .0;
    for ahead in [1, 2, 8] {
        let got = beam_search(T, ahead, 1000, Some(3), |f, ctx| {
            Ok(ctx
                .iter()
                .flat_map(|&c| {
                    f.clone()
                        .flat_map(move |t| (0..V).map(move |v| logit(t, c, v)))
                })
                .collect())
        });
        assert_eq!(got.unwrap(), want[2..], "ahead {ahead}");
    }
}

/// Long audio: committing the prefix and forgetting old scores must not change results, and commits must happen.
#[test]
fn settling_keeps_the_result() {
    const V: usize = 6;
    const T: usize = 1200;
    let logit = |t: usize, c: Ctx, v: usize| {
        ((t * 31 + (c[0] + 1) as usize * 17 + c[1] as usize * 7 + v * 13) as f32 * 1.7).sin() * 6.0
    };
    let run = |settle| {
        search(T, 8, 4, Some(5), settle, |f, ctx| {
            Ok(ctx
                .iter()
                .flat_map(|&c| {
                    f.clone()
                        .flat_map(move |t| (0..V).map(move |v| logit(t, c, v)))
                })
                .collect())
        })
        .unwrap()
    };
    let (long, tail) = run(64);
    let (want, all) = run(usize::MAX);
    assert!(
        want.len() > 100 && long == want,
        "{} {}",
        long.len(),
        want.len()
    );
    assert!(
        tail < 200 && all == want.len() + 2,
        "tail {tail}, full {all}"
    );
}
