//! Perplexity with llama-perplexity's protocol, so the numbers are directly comparable: the text is
//! cut into chunks of CTX tokens, each chunk starts with an empty context, and only its second half
//! is scored.
//!
//! Usage: perplexity [--trials] MODEL.gguf TEXT [CHUNKS=all] [CTX=512] [BASE]
//!
//! With --trials the scored half goes through the path for guessed tokens: 1 to 5 tokens of the text
//! at a time, followed by up to 3 wrong ones, which are then rejected.
//!
//! BASE is a file written by `llama-perplexity --save-all-logits`. Its token ids and log-probabilities
//! then serve as the reference for KL divergence and top-1 agreement. Prints one JSON line.
use rayon::prelude::*;
use serde_json::json;
use std::{fs::File, time::Instant};
use turing_infer::{engine::Engine, gguf::Gguf, gpu, tokenizer::Tokenizer};

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Base {
    map: memmap2::Mmap,
    tokens: Vec<u32>,
    chunks: usize,
    data: usize,
}

impl Base {
    fn open(path: &str, ctx: usize, vocab: usize) -> Res<Self> {
        // SAFETY: the file is not modified while this program runs.
        let map = unsafe { memmap2::Mmap::map(&File::open(path)?)? };
        let int = |at: usize| u32::from_le_bytes(map[at..at + 4].try_into().unwrap()) as usize;
        if &map[..8] != b"_logits_" || (int(8), int(12)) != (ctx, vocab) {
            return Err("the base file does not match this model and context".into());
        }
        let chunks = int(16);
        let tokens = (0..chunks * ctx).map(|i| int(20 + i * 4) as u32).collect();
        Ok(Self {
            tokens,
            chunks,
            data: 20 + chunks * ctx * 4,
            map,
        })
    }

    /// (scale, offset, quantized log-probabilities) of one scored position.
    fn row(&self, i: usize, vocab: usize) -> (f32, f32, &[[u8; 2]]) {
        let size = (vocab.next_multiple_of(2) + 4) * 2;
        let r = &self.map[self.data + i * size..][..size];
        let f = |at: usize| f32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        (f(0), f(4), &r[8..].as_chunks().0[..vocab])
    }
}

fn mean_and_error(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn main() -> Res<()> {
    let mut a: Vec<String> = std::env::args().skip(1).collect();
    let trials = a.first().is_some_and(|f| f == "--trials");
    a.drain(..trials as usize);
    let [model, text, rest @ ..] = &a[..] else {
        return Err("usage: perplexity [--trials] MODEL.gguf TEXT [CHUNKS] [CTX] [BASE]".into());
    };
    let ctx: usize = rest.get(1).map_or(Ok(512), |s| s.parse())?;
    let g = Gguf::open(model)?;
    let mut e = Engine::load(&gpu::open()?, &g, ctx.next_multiple_of(256))?;
    let vocab = e.cfg.vocab;
    let tokens = Tokenizer::load(&g)?.encode(&std::fs::read_to_string(text)?, true)?;
    let base = rest.get(2).map(|p| Base::open(p, ctx, vocab)).transpose()?;
    let limit = base.as_ref().map_or(usize::MAX, |b| b.chunks);
    let asked: usize = rest.first().map_or(Ok(usize::MAX), |s| s.parse())?;
    let chunks = (tokens.len() / ctx).min(limit).min(asked);
    if let Some(b) = &base
        && b.tokens[..chunks * ctx] != tokens[..chunks * ctx]
    {
        return Err("the base file was made from different tokens".into());
    }

    let first = ctx / 2;
    let per_chunk = ctx - 1 - first;
    let (mut nll, mut kld, mut same) = (vec![], vec![], 0usize);
    let start = Instant::now();
    for (c, chunk) in tokens.chunks_exact(ctx).take(chunks).enumerate() {
        e.reset()?;
        let mut rows: Vec<(usize, Vec<f32>)> = vec![];
        if trials {
            e.prompt(&chunk[..first])?;
            let mut at = first;
            while at < ctx - 1 {
                let right = (at % 5 + 1).min(ctx - 1 - at);
                let mut tokens = chunk[at..at + right].to_vec();
                tokens.extend(
                    (0..at % 4)
                        .map(|i| chunk[at - 1 - i])
                        .take(ctx - at - right),
                );
                let l = e.try_tokens(&tokens, true)?.logits;
                rows.extend(
                    l.chunks(vocab)
                        .take(right)
                        .enumerate()
                        .map(|(i, l)| (at + i, l.to_vec())),
                );
                e.accept(right)?;
                at += right;
            }
        } else {
            e.score(chunk, |i, l| {
                if (first..ctx - 1).contains(&i) {
                    rows.push((i, l.to_vec()));
                }
            })?;
        }
        let r: Vec<(f64, f64, bool)> = rows
            .par_iter()
            .map(|(i, l)| {
                let (top, max) = (0..vocab)
                    .map(|j| (j, l[j]))
                    .fold((0, f32::MIN), |m, x| if x.1 > m.1 { x } else { m });
                let sum: f64 = l.iter().map(|v| (v - max).exp() as f64).sum();
                let log = |j: usize| (l[j] - max) as f64 - sum.ln();
                let (mut kl, mut agree) = (0.0, false);
                if let Some(b) = &base {
                    let (scale, offset, q) = b.row(c * per_chunk + i - first, vocab);
                    let value = |j: usize| u16::from_le_bytes(q[j]);
                    kl = (0..vocab)
                        .map(|j| (scale * value(j) as f32 + offset, j))
                        .filter(|(lp, _)| *lp > -16.0)
                        .map(|(lp, j)| (lp as f64).exp() * (lp as f64 - log(j)))
                        .sum();
                    agree = (0..vocab).all(|j| value(j) <= value(top));
                }
                (-log(chunk[i + 1] as usize), kl, agree)
            })
            .collect();
        nll.extend(r.iter().map(|x| x.0));
        kld.extend(r.iter().map(|x| x.1));
        same += r.iter().filter(|x| x.2).count();
    }
    let (mean, err) = mean_and_error(&nll);
    let mut out = json!({"model": model, "text": text, "ctx": ctx, "chunks": chunks, "trials": trials,
        "scored_tokens": nll.len(), "nll": mean, "nll_error": err, "perplexity": mean.exp(),
        "perplexity_error": err * mean.exp(), "seconds": start.elapsed().as_secs_f64()});
    if base.is_some() {
        let (k, ke) = mean_and_error(&kld);
        kld.sort_by(f64::total_cmp);
        out["kl_divergence"] = k.into();
        out["kl_divergence_error"] = ke.into();
        out["kl_divergence_median"] = kld[kld.len() / 2].into();
        out["kl_divergence_p99"] = kld[kld.len() * 99 / 100].into();
        out["top1_agreement"] = (same as f64 / nll.len() as f64).into();
    }
    println!("{out}");
    Ok(())
}
