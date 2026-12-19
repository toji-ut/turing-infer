//! Checks batched prompt processing: each layer against the CPU reference on identical inputs, and
//! the whole path against the one-token-at-a-time path.
mod common;

use common::{argmax, model, qwen3_tokens, rel_rms};
use half::f16;
use turing_infer::{
    engine::{Engine, Tuning},
    gpu,
    reference::{Reference, quant_round_trip, rms_norm},
};

fn tokens(n: usize) -> Vec<u32> {
    (0..n as u64)
        .map(|i| ((i * i * 2654435761 + i * 40503) >> 7) as u32 % 150_000)
        .collect()
}

/// The reference runs `past + n` tokens through layer 0..LAYERS. The GPU gets the reference's
/// hidden states and past cache for each layer and processes the last `n` tokens as one batch.
fn layers_match(name: &str, past: usize, n: usize, layers: usize) {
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
    // inputs[layer][token], with the layer's output as the next entry.
    let mut inputs = vec![vec![]; layers + 1];
    for &t in &tokens(past + n) {
        let mut h = g.f32_row("token_embd.weight", t as usize).unwrap();
        for (i, input) in inputs.iter_mut().enumerate() {
            input.push(h.clone());
            if i < layers {
                r.layer(i, &mut h);
            }
        }
        r.advance();
    }
    let (mut kv_off, mut kv_big, mut kv_n, mut flipped) = (0, 0, 0, 0);
    let mut errors = vec![];
    for i in 0..layers {
        let (rk, rv) = r.cache(i);
        let size = c.kv_heads * CTX * c.head_dim;
        let (mut k, mut v) = (vec![0u16; size], vec![0u16; size]);
        let at = |kv: usize, pos: usize| (kv * CTX + pos) * c.head_dim;
        let src = |kv: usize, pos: usize| (pos * c.kv_heads + kv) * c.head_dim;
        for pos in 0..past {
            for kv in 0..c.kv_heads {
                for d in 0..c.head_dim {
                    k[at(kv, pos) + d] = f16::from_f32(rk[src(kv, pos) + d]).to_bits();
                    v[at(kv, pos) + d] = f16::from_f32(rv[src(kv, pos) + d]).to_bits();
                }
            }
        }
        e.set_cache(i, &k, &v).unwrap();
        let got = e
            .run_layer_batch(i, past, &inputs[i][past..].concat())
            .unwrap();
        let (k, v) = e.cache(i).unwrap();
        let norm = g.f32s(&format!("blk.{i}.attn_norm.weight")).unwrap();
        for t in 0..n {
            let (before, want) = (&inputs[i][past + t], &inputs[i + 1][past + t]);
            let change: f64 = (want.iter().zip(before))
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum();
            let diff: f64 = (want.iter().zip(&got[t * c.embd..]))
                .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                .sum();
            errors.push((diff / change).sqrt());
            // A normalized input within float error of a rounding boundary moves a whole KV row.
            let x = rms_norm(before, &norm, c.rms_eps);
            let mut q = x.clone();
            quant_round_trip(&mut q);
            let near_tie = x.chunks(32).any(|b| {
                let inv = 127.0 / b.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                b.iter()
                    .any(|v| ((v * inv).abs().fract() - 0.5).abs() < 2e-5)
            });
            if near_tie {
                flipped += 1;
                continue;
            }
            for (got, want) in [(&k, rk), (&v, rv)] {
                for kv in 0..c.kv_heads {
                    // Near zero, f32 cancellation exceeds one f16 unit; allow 1e-5 of the row's RMS.
                    let row = &want[src(kv, past + t)..][..c.head_dim];
                    let rms = (row.iter().map(|v| v * v).sum::<f32>() / c.head_dim as f32).sqrt();
                    for d in 0..c.head_dim {
                        let a = f16::from_bits(got[at(kv, past + t) + d]);
                        let b = f16::from_f32(want[src(kv, past + t) + d]);
                        let ulps = (a.to_bits() as i32 - b.to_bits() as i32).abs();
                        kv_n += 1;
                        kv_off += (ulps == 1) as usize;
                        let diff = (a.to_f32() - b.to_f32()).abs();
                        kv_big += (ulps > 1 && diff > 1e-5 * rms.max(1.0)) as usize;
                    }
                }
            }
        }
    }
    errors.sort_by(f64::total_cmp);
    let (median, max) = (errors[errors.len() / 2], errors[errors.len() - 1]);
    println!(
        "{name} past {past} batch {n}: KV {kv_off} of {kv_n} off by one unit, {kv_big} by more; \
         {flipped} near-tie rows skipped; layer update error median {median:.1e}, max {max:.1e}"
    );
    assert!(kv_n > 0 && kv_big == 0);
    assert!(kv_off * 100 < kv_n);
    // tests/layers.rs sees up to 8e-3 from single 8-bit values that round the other way.
    assert!(median < 5e-3 && max < 2e-2);
}

#[test]
fn batched_layers_match_reference() {
    for (past, n) in [(0, 1), (0, 37), (5, 130), (70, 64)] {
        layers_match("Qwen3-0.6B-Q8_0.gguf", past, n, 4);
    }
    layers_match("Qwen3-1.7B-Q8_0.gguf", 11, 50, 3);
}

#[test]
fn q4_batched_layers_match_reference() {
    // Covers blocks of every size, alone and after a full one.
    for (past, n) in [(0, 20), (0, 60), (1, 100), (3, 140)] {
        layers_match("Qwen3-0.6B-Q4_0-bf16.gguf", past, n, 4);
    }
}

#[test]
fn qwen3_4b_batched_layers_match_reference() {
    layers_match("Qwen3-4B-Q8_0.gguf", 9, 45, 2);
}

/// The GPU reads embeddings in every weight format exactly as the GGUF defines them.
#[test]
fn embeddings_match_the_file() {
    let ctx = gpu::open().unwrap();
    for name in ["Qwen3-0.6B-Q8_0.gguf", "Qwen3-0.6B-Q4_0-bf16.gguf"] {
        let g = model(name);
        let mut e = Engine::load(&ctx, &g, 256).unwrap();
        let (all, d) = (g.f32s("token_embd.weight").unwrap(), e.cfg.embd);
        let ids = [0, 1, 77_777, e.cfg.vocab as u32 - 1];
        let want = ids.map(|t| all[t as usize * d..][..d].to_vec()).concat();
        let got = e.embed(&ids).unwrap();
        let worst = (got.iter().zip(&want))
            .map(|(a, b)| (a - b).abs() / b.abs().max(1e-9))
            .fold(0.0, f32::max);
        // Q6_K multiplies three factors, whose order may change the last bit.
        assert!(worst < 2e-7, "{name}: relative difference {worst:e}");
    }
}

/// Batched and sequential processing round differently, so their logits differ slightly. Both must
/// be equally close to exact arithmetic.
#[test]
fn prompt_is_as_accurate_as_single_steps() {
    let g = model("Qwen3-0.6B-Q8_0.gguf");
    let text = qwen3_tokens();
    let mut exact = Reference::load(&g).unwrap();
    let mut want = vec![exact.step(text[0] as usize)];
    let mut all = text.clone();
    while want.len() < 120 {
        if want.len() >= all.len() {
            all.push(argmax(want.last().unwrap()) as u32);
        }
        want.push(exact.step(all[want.len()] as usize));
    }
    let ctx = gpu::open().unwrap();
    let mut e = Engine::load(&ctx, &g, 256).unwrap();
    let (mut single, mut batched) = (vec![], vec![]);
    for (t, w) in all.iter().zip(&want) {
        e.set_token(*t).unwrap();
        e.step().unwrap();
        single.push(rel_rms(&e.logits().unwrap(), w));
    }
    e.reset().unwrap();
    let mut agree = 0;
    e.score(&all, |i, l| {
        batched.push(rel_rms(l, &want[i]));
        agree += (argmax(l) == argmax(&want[i])) as usize;
    })
    .unwrap();
    assert_eq!((batched.len(), e.position()), (all.len(), all.len()));

    // A prompt split at an awkward place, then single steps, continues the same context.
    e.reset().unwrap();
    e.prompt(&all[..71]).unwrap();
    e.prompt(&all[71..100]).unwrap();
    let after_prompt = rel_rms(&e.logits().unwrap(), &want[99]);
    assert_eq!(
        e.greedy_tokens().unwrap()[99] as usize,
        argmax(&e.logits().unwrap())
    );
    let mut continued = vec![];
    for i in 100..all.len() {
        e.set_token(all[i]).unwrap();
        e.step().unwrap();
        continued.push(rel_rms(&e.logits().unwrap(), &want[i]));
    }
    for v in [&mut single, &mut batched, &mut continued] {
        v.sort_by(f64::total_cmp);
    }
    let (s, b, c) = (single[60], batched[60], continued[10]);
    println!(
        "median error vs exact: single steps {s:.2e}, batched {b:.2e}, steps after prompt {c:.2e}; prompt end {after_prompt:.2e}; batched top-1 agreement {agree}/120"
    );
    assert!(b < 1.3 * s && c < 2.0 * s && after_prompt < 4.0 * s);
    assert!(agree >= 102);
}
