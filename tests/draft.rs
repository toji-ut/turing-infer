//! Guessing and checking several tokens at once. Needs the Qwen3.5 files with a drafting layer, see
//! scripts/get_qwen35_mtp.sh.
mod common;

use common::{argmax, model};
use turing_infer::engine::{Engine, Tuning};
use turing_infer::gpu;
use turing_infer::reference::Reference;
use turing_infer::tokenizer::Tokenizer;

const SMALL: &str = "qwen35-mtp/Qwen3.5-0.8B-Q8_0.gguf";
const FOUR_BITS: &str = "qwen35-mtp/Qwen3.5-0.8B-Q4_0.gguf";
const TEXT: &str = "The first computers filled whole rooms and were programmed with switches and \
    punched cards. Over the following decades they became smaller, faster and cheaper, until most \
    people carried one in their pocket. This change was possible because engineers learned to put \
    more and more transistors on a single chip.";

/// Median difference relative to the spread of `want`.
fn error(got: &[f32], want: &[f32]) -> f64 {
    let mean = want.iter().map(|v| *v as f64).sum::<f64>() / want.len() as f64;
    let var = want.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / want.len() as f64;
    let mut d: Vec<f64> = (got.iter().zip(want))
        .map(|(a, b)| (a - b).abs() as f64)
        .collect();
    d.sort_by(f64::total_cmp);
    d[d.len() / 2] / var.sqrt()
}

/// The GPU's guesses are those of the plain CPU implementation, from any mix of accepted tokens.
#[test]
fn guesses_match_reference() {
    let g = model(SMALL);
    let tokens = Tokenizer::load(&g).unwrap().encode(TEXT, false).unwrap();
    let mut e = Engine::load(&gpu::open().unwrap(), &g, 256).unwrap();
    let mut r = Reference::load(&g).unwrap();
    r.gpu_rounding = true;
    let mut hidden = vec![0.0; r.cfg.embd];
    let feed = |r: &mut Reference, hidden: &mut Vec<f32>, t: u32| {
        r.draft(hidden, t as usize, 0);
        let mut h = r.embed(t as usize);
        (0..r.cfg.layers).for_each(|i| r.layer(i, &mut h));
        *hidden = r.normalized(&h);
        r.finish(&h);
    };
    const START: usize = 12;
    e.prompt(&tokens[..START]).unwrap();
    (tokens[..START].iter()).for_each(|&t| feed(&mut r, &mut hidden, t));
    let (mut at, mut same, mut total) = (START, 0, 0);
    // Pretend that the text's next tokens were right, however many, so that all paths are used.
    for keep in [1, 4, 2, 1, 3, 4, 4, 1, 2, 3] {
        let mut want = vec![tokens[at]];
        let mut own = hidden.clone();
        let mut rows = vec![];
        for ahead in 0..3 {
            let (logits, h) = r.draft(&own, want[ahead] as usize, ahead);
            want.push(argmax(&logits) as u32);
            rows.push(logits);
            own = h;
        }
        let got = e.speculate(tokens[at], 3, 0.0, false).unwrap().tokens;
        // Rounding may flip a guess between two nearly equal candidates, after which the guesses
        // follow different texts.
        let flip = (0..3).find(|&i| got[i + 1] != want[i + 1]);
        if let Some(i) = flip {
            let l = &rows[i];
            let spread = (l.iter().map(|v| v * v).sum::<f32>() / l.len() as f32).sqrt();
            let gap = (l[want[i + 1] as usize] - l[got[i + 1] as usize]) / spread;
            assert!(
                gap < 0.04,
                "guess {i} at {at} is wrong by {gap} of the spread"
            );
        }
        same += flip.unwrap_or(3);
        total += flip.map_or(3, |i| i + 1);
        // Replace the trial by the true text and keep part of it.
        e.accept(1).unwrap();
        if keep > 1 {
            e.try_tokens(&tokens[at + 1..at + keep], false).unwrap();
            e.accept(keep - 1).unwrap();
        }
        (tokens[at..at + keep].iter()).for_each(|&t| feed(&mut r, &mut hidden, t));
        at += keep;
    }
    assert!(same * 10 >= total * 8, "{same} of {total} guesses agree");
}

/// Wrong tokens on trial must not influence anything that follows.
fn rejected_tokens_leave_no_trace(path: &str) {
    let g = model(path);
    let tokens = Tokenizer::load(&g).unwrap().encode(TEXT, false).unwrap();
    let ctx = gpu::open().unwrap();
    let mut e = Engine::load(&ctx, &g, 256).unwrap();
    let plain = Tuning {
        no_drafts: true,
        ..Tuning::DEFAULT
    };
    let mut p = Engine::load_tuned(&ctx, &g, 256, plain).unwrap();
    e.prompt(&tokens[..9]).unwrap();
    p.prompt(&tokens[..9]).unwrap();
    let (vocab, mut at, mut worst) = (e.cfg.vocab, 9, 0.0f64);
    for (keep, junk) in [
        (1, 7),
        (3, 2),
        (8, 0),
        (2, 5),
        (1, 0),
        (5, 3),
        (1, 3),
        (4, 4),
    ] {
        let mut trial = tokens[at..at + keep].to_vec();
        trial.extend((0..junk).map(|i| 1000 + 37 * i));
        let logits = e.try_tokens(&trial, true).unwrap().logits.to_vec();
        for i in 0..keep {
            p.set_token(tokens[at + i]).unwrap();
            p.step().unwrap();
            let want = p.logits().unwrap();
            let got = &logits[i * vocab..][..vocab];
            worst = worst.max(error(got, &want));
        }
        e.accept(keep).unwrap();
        at += keep;
    }
    // A prompt after a trial has to include the accepted tokens too.
    e.prompt(&tokens[at..at + 6]).unwrap();
    p.prompt(&tokens[at..at + 6]).unwrap();
    worst = worst.max(error(&e.logits().unwrap(), &p.logits().unwrap()));
    // Rounding alone makes about 2-3%, see `tests/qwen35.rs`.
    assert!(worst < 0.06, "median error {worst}");
}

#[test]
fn rejected_tokens_leave_no_trace_q8() {
    rejected_tokens_leave_no_trace(SMALL);
}

#[test]
fn rejected_tokens_leave_no_trace_q4() {
    rejected_tokens_leave_no_trace(FOUR_BITS);
}

/// Returning to a checkpoint also restores what the drafting layer needs.
#[test]
fn checkpoint_restores_guesses() {
    let g = model(SMALL);
    let tokens = Tokenizer::load(&g).unwrap().encode(TEXT, false).unwrap();
    let mut e = Engine::load(&gpu::open().unwrap(), &g, 256).unwrap();
    e.prompt(&tokens[..10]).unwrap();
    e.speculate(tokens[10], 3, 0.0, false).unwrap();
    e.accept(1).unwrap();
    e.checkpoint().unwrap();
    let run = |e: &mut Engine| {
        let c = e.speculate(tokens[11], 4, 0.0, true).unwrap();
        (c.tokens, c.best, c.logits.to_vec())
    };
    let first = run(&mut e);
    e.accept(3).unwrap();
    e.speculate(tokens[14], 2, 0.0, false).unwrap();
    e.accept(3).unwrap();
    e.truncate(11).unwrap();
    assert!(run(&mut e) == first);
}
