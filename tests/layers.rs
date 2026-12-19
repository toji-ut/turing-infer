//! Checks every layer of the GPU engine on real hidden states, with the CPU reference supplying
//! identical inputs (hidden state and KV cache) each time.
//!
//! Rounding to 8 bits or f16 is discontinuous: a value within float error of a rounding boundary
//! may round either way. So the test allows isolated one-unit differences and nothing larger. If
//! such a flip hits the layer's quantized input, every KV entry of that layer moves slightly; those
//! rare cases are counted and left out of the KV comparison.
mod common;

use common::{model, qwen3_tokens};
use half::f16;
use turing_infer::{
    engine::{Engine, Tuning},
    gpu,
    reference::{Reference, rms_norm},
};

const CTX: usize = 64;
/// Reaches several attention blocks per head within the short test prompt.
const SPLIT_OFTEN: Tuning = Tuning {
    max_splits: 12,
    split_size: 2,
    ..Tuning::DEFAULT
};

fn layers_match(name: &str, layers: usize) {
    let g = model(name);
    let tokens = qwen3_tokens();
    let mut r = Reference::load_layers(&g, layers).unwrap();
    r.gpu_rounding = true;
    let mut e = Engine::load_tuned(&gpu::open().unwrap(), &g, CTX, SPLIT_OFTEN).unwrap();
    let (heads, hd) = (r.cfg.kv_heads, r.cfg.head_dim);
    let at = |kv: usize, pos: usize| (kv * CTX + pos) * hd;

    let (mut z_off, mut z_total, mut kv_off, mut kv_total) = (0usize, 0usize, 0usize, 0usize);
    let (mut z_big, mut kv_big) = (0usize, 0usize);
    // Without and with a KV entry of this layer that rounded the other way.
    let mut scale_err = [0.0f64; 2];
    let (mut flipped, mut layers_run) = (0usize, 0usize);
    for (pos, &t) in tokens.iter().enumerate() {
        let mut h = g.f32_row("token_embd.weight", t as usize).unwrap();
        for i in 0..r.cfg.layers {
            // Past positions come from the reference, so earlier differences cannot accumulate.
            let (mut k, mut v) = (vec![0u16; heads * CTX * hd], vec![0u16; heads * CTX * hd]);
            let (rk, rv) = r.cache(i);
            for q in 0..pos {
                for kv in 0..heads {
                    let src = (q * heads + kv) * hd;
                    for d in 0..hd {
                        k[at(kv, q) + d] = f16::from_f32(rk[src + d]).to_bits();
                        v[at(kv, q) + d] = f16::from_f32(rv[src + d]).to_bits();
                    }
                }
            }
            let before = h.clone();
            e.set_cache(i, &k, &v).unwrap();
            e.run_layer(i, pos as u32, &h).unwrap();
            let w = g.f32s(&format!("blk.{i}.attn_norm.weight")).unwrap();
            let x = rms_norm(&h, &w, r.cfg.rms_eps);
            let trace = r.layer_traced(i, &mut h);

            let (k, v) = e.cache(i).unwrap();
            let (rk, rv) = r.cache(i);
            let (zq, zs, _, _) = e.activations().unwrap();
            let (xq, _) = e.quantized_norm(i, false, &before).unwrap();
            let mut flips = 0;
            for (b, c) in x.chunks(32).enumerate() {
                // The same expression as the reference uses, because some inputs are exact ties.
                let inv = 1.0 / (c.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0);
                for (j, v) in c.iter().enumerate() {
                    let d = (xq[b * 32 + j] as f32 - v * inv).abs();
                    assert!(
                        d < 0.501,
                        "quantized input {} vs {}",
                        xq[b * 32 + j],
                        v * inv
                    );
                    flips += (xq[b * 32 + j] as f32 != (v * inv).round_ties_even()) as usize;
                }
            }
            let kv_off_before = kv_off;
            // Layer 0 sees plain embeddings, whose products with a norm weight are often exact ties.
            if i > 0 {
                flipped += (flips > 0) as usize;
                layers_run += 1;
            }
            for (got, want) in [(&k, rk), (&v, rv)]
                .into_iter()
                .take(if flips == 0 { 2 } else { 0 })
            {
                for kv in 0..heads {
                    for d in 0..hd {
                        let a = f16::from_bits(got[at(kv, pos) + d]);
                        let b = f16::from_f32(want[(pos * heads + kv) * hd + d]);
                        let ulps = (a.to_bits() as i32 - b.to_bits() as i32).abs();
                        kv_total += 1;
                        kv_off += (ulps == 1) as usize;
                        // Near zero, cancellation in the dot product exceeds one f16 unit.
                        kv_big += (ulps > 1 && (a.to_f32() - b.to_f32()).abs() > 2e-5) as usize;
                    }
                }
            }
            for (b, w) in trace.z.chunks(32).enumerate() {
                let want = w.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
                if flips == 0 {
                    let e = &mut scale_err[(kv_off > kv_off_before) as usize];
                    *e = e.max((zs[b] as f64 / want as f64 - 1.0).abs());
                }
                for (j, v) in w.iter().enumerate() {
                    let d = (zq[b * 32 + j] as i32 - (v / want).round() as i32).abs();
                    z_total += 1;
                    z_off += (d == 1) as usize;
                    z_big += (d > 1) as usize;
                }
            }
        }
        r.advance();
    }
    println!("{name}, KV entries: {kv_off} of {kv_total} off by one f16 unit, {kv_big} by more");
    println!(
        "attention output: {z_off} of {z_total} off by one, {z_big} by more; worst scale error for equal inputs: {:.1e}, {:.1e} with an f16 entry off by one",
        scale_err[0], scale_err[1]
    );
    println!("layer runs with a flipped input value: {flipped} of {layers_run}");
    assert!(flipped * 50 < layers_run);
    assert_eq!((kv_big, z_big), (0, 0));
    // f32 summation error is about 0.1-0.5% of an f16 unit here, so roughly that share of entries
    // rounds differently. The check on size above is the strict one.
    assert!(
        kv_off * 100 < kv_total,
        "{kv_off} of {kv_total} KV entries differ"
    );
    assert!(
        z_off * 1000 < z_total,
        "{z_off} of {z_total} attention outputs differ"
    );
    // Adjacent f16 values differ by up to 2^-10 = 9.8e-4. Such a step in the new value can dominate
    // the output, and steps in the new key add a smaller change of the attention weights.
    assert!(
        scale_err[0] < 2e-5 && scale_err[1] < 1.5e-3,
        "{scale_err:?}"
    );
}

#[test]
fn layers_match_reference_on_identical_inputs() {
    layers_match("Qwen3-0.6B-Q8_0.gguf", 28);
}

/// 4-bit weights.
#[test]
fn q4_layers_match_reference_on_identical_inputs() {
    layers_match("Qwen3-0.6B-Q4_0-bf16.gguf", 28);
    layers_match("Qwen3-1.7B-Q4_0-bf16.gguf", 6);
}

/// 4 query heads per KV head and a width that is not a multiple of 1024.
#[test]
fn qwen3_4b_layers_match_reference_on_identical_inputs() {
    layers_match("Qwen3-4B-Q8_0.gguf", 6);
}
