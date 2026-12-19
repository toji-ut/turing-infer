//! Time of a step that guesses and checks tokens (src/engine/draft.rs), without regard to whether
//! the guesses are right.
//!
//! Usage: trybench MODEL.gguf [POSITION=256] [REPS=30] [GUESS_VOCAB=all]. Prints one JSON line.
//! `step` is a plain decode step, `check[n]` processes n given tokens, and `step_guessing[n]`
//! guesses n tokens and processes n + 1. All in ms, medians.
use serde_json::json;
use std::time::Instant;
use turing_infer::engine::{Engine, MAX_TRY, Tuning};
use turing_infer::gguf::Gguf;
use turing_infer::gpu;

type Res<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn median(reps: usize, mut f: impl FnMut() -> Res<()>) -> Res<f64> {
    let mut ms = vec![];
    for _ in 0..=reps {
        let t = Instant::now();
        f()?;
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut ms = ms.split_off(1);
    ms.sort_by(f64::total_cmp);
    Ok((ms[reps / 2] * 1e3).round() / 1e3)
}

fn main() -> Res<()> {
    let mut a = std::env::args().skip(1);
    let path = a.next().ok_or("no model given")?;
    let mut number = |or| a.next().map_or(Ok(or), |s| s.parse::<usize>());
    let (at, reps, vocab) = (number(256)?, number(30)?, number(usize::MAX)?);
    let g = Gguf::open(&path)?;
    let ctx = gpu::open()?;
    let size = (at + (reps + 1) * 2 * MAX_TRY + 256).next_multiple_of(256);
    let prompt: Vec<u32> = (0..at as u32).map(|i| 1000 + i * 37 % 5000).collect();
    let step = {
        let plain = Tuning {
            no_drafts: true,
            ..Tuning::DEFAULT
        };
        let mut e = Engine::load_tuned(&ctx, &g, size, plain)?;
        e.prompt(&prompt)?;
        e.greedy_token()?;
        median(reps, || {
            e.step()?;
            e.greedy_token()?;
            Ok(())
        })?
    };
    let mut e = Engine::load(&ctx, &g, size)?;
    e.limit_guesses(vocab);
    let (mut check, mut guess) = (vec![], vec![]);
    for n in 1..=MAX_TRY {
        e.reset()?;
        e.prompt(&prompt)?;
        e.greedy_token()?;
        check.push(median(reps, || {
            e.try_tokens(&prompt[..n], false)?;
            e.accept(n.div_ceil(2))
        })?);
    }
    for n in 0..MAX_TRY {
        e.reset()?;
        e.prompt(&prompt)?;
        e.greedy_token()?;
        guess.push(median(reps, || {
            e.speculate(1000, n, 0.0, false)?;
            e.accept(n / 2 + 1)
        })?);
    }
    println!(
        "{}",
        json!({"model": path, "position": at, "step": step, "check": check, "step_guessing": guess})
    );
    Ok(())
}
