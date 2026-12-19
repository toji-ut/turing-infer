//! Checks for Qwen3.5: the CPU reference against llama.cpp, then the GPU engine against the
//! reference, layer by layer on identical inputs and as a whole.
mod common;

use common::{argmax, f32s, median, model, rel_rms, u32s};
use half::f16;
use turing_infer::{
    engine::{Engine, Tuning},
    gpu,
    reference::{CONV, DELTA_DIM, DeltaState, Reference},
    tokenizer::Tokenizer,
};

const SMALL: &str = "qwen35-mtp/Qwen3.5-0.8B-Q8_0.gguf";

/// A prompt about the first Moon landing, 57 tokens.
fn tokens() -> Vec<u32> {
    u32s(include_bytes!("fixtures/qwen3.5-0.8b-tokens.bin"))
}

#[test]
fn reference_matches_llama_cpp() {
    let want = f32s(include_bytes!("fixtures/qwen3.5-0.8b-f32-logits.bin"));
    let mut r = Reference::load(&model(SMALL)).unwrap();
    let mut got = vec![];
    for t in tokens() {
        got = r.step(t as usize);
    }
    let error = rel_rms(&got, &want);
    println!("CPU reference vs llama.cpp in F32: {error:.1e}");
    assert!(error < 3e-5 && argmax(&got) == argmax(&want));
}

#[test]
fn tokenizer_matches_llama_cpp() {
    let t = Tokenizer::load(&model(SMALL)).unwrap();
    let text = "The quick brown fox jumps over the lazy dog. In 1969, humans first walked on the Moon, \
                and the astronauts Neil Armstrong and Buzz Aldrin spent about two and a half hours \
                outside the spacecraft. The third member of the crew, who stayed in orbit, was";
    assert_eq!(t.encode(text, true).unwrap(), tokens());
}

/// The reference's convolution history in the engine's layout.
fn gpu_past(st: &DeltaState, heads: usize, key_heads: usize) -> Vec<f32> {
    let width = (2 * key_heads + heads) * DELTA_DIM;
    let mut out = vec![];
    for head in 0..heads {
        for token in 0..CONV - 1 {
            for at in [
                head % key_heads,
                key_heads + head % key_heads,
                2 * key_heads + head,
            ] {
                out.extend(&st.conv[token * width + at * DELTA_DIM..][..DELTA_DIM]);
            }
        }
    }
    out
}

/// The reference runs `past + n` tokens through the first layers. For each layer the GPU gets the
/// reference's input and memory after `past` tokens and processes the other `n`, as one batch or
/// with the decode kernels.
fn layers_match(name: &str, past: usize, n: usize, layers: usize, decode: bool) {
    const CTX: usize = 256;
    let g = model(name);
    let mut r = Reference::load_layers(&g, layers).unwrap();
    r.gpu_rounding = true;
    let c = r.cfg;
    // Several attention blocks per head even in this short context.
    let tune = Tuning {
        split_size: 4,
        ..Tuning::DEFAULT
    };
    let mut e = Engine::load_tuned(&gpu::open().unwrap(), &g, CTX, tune).unwrap();
    let mut inputs = vec![vec![]; layers + 1];
    let mut before = None;
    let text = tokens();
    for i in 0..past + n {
        if i == past {
            before = Some(r.clone());
        }
        let token = text[i % text.len()] as usize;
        let mut h = g.f32_row("token_embd.weight", token).unwrap();
        for (i, input) in inputs.iter_mut().enumerate() {
            input.push(h.clone());
            if i < layers {
                r.layer(i, &mut h);
            }
        }
        r.advance();
    }
    let before = before.unwrap();
    let at = |kv: usize, pos: usize| (kv * CTX + pos) * c.head_dim;
    let src = |kv: usize, pos: usize| (pos * c.kv_heads + kv) * c.head_dim;
    let (mut updates, mut states, mut caches) = (vec![], vec![], vec![]);
    for i in 0..layers {
        match c.delta_layer(i) {
            Some(d) => {
                let st = before.delta_state(i);
                e.set_delta_memory(i, &st.s, &gpu_past(st, d.heads, d.key_heads))
                    .unwrap();
            }
            None => {
                let size = c.kv_heads * CTX * c.head_dim;
                let (mut k, mut v) = (vec![0u16; size], vec![0u16; size]);
                let (rk, rv) = before.cache(i);
                for (pos, kv) in (0..past).flat_map(|p| (0..c.kv_heads).map(move |kv| (p, kv))) {
                    for d in 0..c.head_dim {
                        k[at(kv, pos) + d] = f16::from_f32(rk[src(kv, pos) + d]).to_bits();
                        v[at(kv, pos) + d] = f16::from_f32(rv[src(kv, pos) + d]).to_bits();
                    }
                }
                e.set_cache(i, &k, &v).unwrap();
            }
        }
        let got: Vec<f32> = match decode {
            true => (past..past + n)
                .flat_map(|t| e.run_layer(i, t as u32, &inputs[i][t]).unwrap())
                .collect(),
            false => e
                .run_layer_batch(i, past, &inputs[i][past..].concat())
                .unwrap(),
        };
        for t in 0..n {
            let (from, want) = (&inputs[i][past + t], &inputs[i + 1][past + t]);
            let update: Vec<f32> = want.iter().zip(from).map(|(a, b)| a - b).collect();
            let ours = got[t * c.embd..][..c.embd].iter().zip(from);
            updates.push(rel_rms(
                &ours.map(|(a, b)| a - b).collect::<Vec<_>>(),
                &update,
            ));
        }
        match c.delta_layer(i) {
            Some(d) => {
                let (s, p) = e.delta_memory(i).unwrap();
                let st = r.delta_state(i);
                states.push(rel_rms(&s, &st.s));
                states.push(rel_rms(&p, &gpu_past(st, d.heads, d.key_heads)));
            }
            None => {
                let (k, v) = e.cache(i).unwrap();
                for (got, want) in [(k, r.cache(i).0), (v, r.cache(i).1)] {
                    for (pos, kv) in (0..n).flat_map(|p| (0..c.kv_heads).map(move |kv| (p, kv))) {
                        let got = &got[at(kv, past + pos)..][..c.head_dim];
                        let got: Vec<f32> =
                            got.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                        caches.push(rel_rms(&got, &want[src(kv, past + pos)..][..c.head_dim]));
                    }
                }
            }
        }
    }
    let worst = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
    let (u, u_max) = (median(&mut updates), worst(&updates));
    let (s, s_max) = (median(&mut states), worst(&states));
    let (k, k_max) = (median(&mut caches), worst(&caches));
    let kind = if decode { "decode" } else { "batch" };
    println!(
        "{name} past {past}, {kind} {n}: median (worst) error of layer update {u:.1e} ({u_max:.1e}), \
         DeltaNet memory {s:.1e} ({s_max:.1e}), KV rows {k:.1e} ({k_max:.1e})"
    );
    // A value within float error of a rounding boundary may round the other way. One such 8-bit
    // step changes a row by about 1e-3, and nothing else may differ noticeably.
    assert!(u < 5e-3 && u_max < 3e-2);
    assert!(s < 1e-3 && s_max < 5e-3);
    assert!(k < 1e-3 && k_max < 1e-2);
}

#[test]
fn decode_layers_match_reference() {
    layers_match(SMALL, 0, 5, 24, true);
    layers_match(SMALL, 40, 5, 24, true);
}

#[test]
fn batched_layers_match_reference() {
    for (past, n) in [(0, 1), (0, 37), (2, 20), (5, 130)] {
        layers_match(SMALL, past, n, 8, false);
    }
}

#[test]
fn q4_layers_match_reference() {
    layers_match("qwen35-mtp/Qwen3.5-2B-Q4_0.gguf", 10, 3, 4, true);
    layers_match("qwen35-mtp/Qwen3.5-2B-Q4_0.gguf", 10, 40, 4, false);
}

/// More value heads than key heads.
#[test]
fn larger_models_layers_match_reference() {
    for name in [
        "qwen35-mtp/Qwen3.5-4B-Q4_0.gguf",
        "qwen35-mtp/Qwen3.5-9B-Q4_0.gguf",
    ] {
        layers_match(name, 10, 3, 4, true);
        // Wide matrices get taller blocks than the small models.
        layers_match(name, 10, 30, 4, false);
        layers_match(name, 10, 60, 4, false);
    }
}

/// The engine's error against exact arithmetic must not exceed what the same rounding causes in the
/// CPU reference; see tests/engine.rs.
#[test]
fn error_is_only_rounding() {
    let g = model(SMALL);
    let mut text = tokens();
    let mut exact = Reference::load(&g).unwrap();
    let mut rounded = exact.clone();
    rounded.gpu_rounding = true;
    let mut e = Engine::load(&gpu::open().unwrap(), &g, 256).unwrap();
    let (mut single, mut cpu, mut want, mut agree) = (vec![], vec![], vec![], 0);
    for i in 0..120 {
        let t = text[i];
        e.set_token(t).unwrap();
        e.step().unwrap();
        let got = e.logits().unwrap();
        let w = exact.step(t as usize);
        single.push(rel_rms(&got, &w));
        cpu.push(rel_rms(&rounded.step(t as usize), &w));
        agree += (argmax(&got) == argmax(&w)) as usize;
        if text.len() == i + 1 {
            text.push(argmax(&w) as u32);
        }
        want.push(w);
    }
    text.truncate(120);
    // The same tokens in batches, then a prompt in two parts followed by single steps.
    let mut batched = vec![];
    e.reset().unwrap();
    e.score(&text, |i, l| batched.push(rel_rms(l, &want[i])))
        .unwrap();
    let mut mixed = vec![];
    e.reset().unwrap();
    e.prompt(&text[..71]).unwrap();
    e.prompt(&text[71..100]).unwrap();
    mixed.push(rel_rms(&e.logits().unwrap(), &want[99]));
    for i in 100..120 {
        e.set_token(text[i]).unwrap();
        e.step().unwrap();
        mixed.push(rel_rms(&e.logits().unwrap(), &want[i]));
    }
    let late = median(&mut single[99..].to_vec());
    let [s, c, b, m] = [&mut single, &mut cpu, &mut batched, &mut mixed].map(|v| median(v));
    println!(
        "median error vs exact: single steps {s:.2e}, batched {b:.2e}, CPU with the same rounding \
         {c:.2e}; from token 100: single {late:.2e}, after prompt {m:.2e}; top-1 {agree}/120"
    );
    assert!(s < 1.3 * c && b < 1.3 * c && m < 1.5 * late);
    assert!(agree >= 102);
}

/// Returning to a checkpoint and repeating the same work gives the same logits, bit for bit.
#[test]
fn checkpoint_restores_everything() {
    let g = model(SMALL);
    let text = tokens();
    let mut e = Engine::load(&gpu::open().unwrap(), &g, 256).unwrap();
    e.prompt(&text[..30]).unwrap();
    e.checkpoint().unwrap();
    let run = |e: &mut Engine| {
        e.prompt(&text[30..]).unwrap();
        (0..5).for_each(|_| e.step().unwrap());
        e.logits().unwrap()
    };
    let first = run(&mut e);
    assert!(e.truncate(31).is_err(), "there is no checkpoint at 31");
    e.truncate(30).unwrap();
    assert_eq!(first, run(&mut e));
    e.truncate(0).unwrap();
    e.prompt(&text[..30]).unwrap();
    assert_eq!(first, run(&mut e));
    assert!(e.truncate(30).is_err(), "a reset forgets the checkpoint");
}
