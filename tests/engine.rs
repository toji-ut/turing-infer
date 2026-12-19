//! End-to-end checks of the GPU engine.
//!
//! Rounding activations to 8 bits makes logits differ from exact arithmetic, and a single value
//! rounding the other way changes all later layers. So the engine is not compared value by value
//! here (tests/layers.rs does that). Instead its error against exact arithmetic must not exceed
//! the error that the same rounding causes in the CPU reference.
mod common;

use common::{argmax, f32s, median, model, qwen3_tokens, rel_rms};
use turing_infer::{
    engine::{Engine, Tuning},
    gpu,
    reference::Reference,
};

fn check(name: &str, steps: usize, tune: Tuning) {
    let g = model(name);
    let tokens = qwen3_tokens();
    let mut exact = Reference::load(&g).unwrap();
    let mut rounded = exact.clone();
    rounded.gpu_rounding = true;
    let mut e = Engine::load_tuned(&gpu::open().unwrap(), &g, 256, tune).unwrap();
    let (mut gpu_err, mut cpu_err, mut agree, mut next) = (vec![], vec![], 0, 0);
    for i in 0..steps {
        // The prompt first, then the exact model's greedy choices.
        let t = tokens.get(i).copied().unwrap_or(next);
        e.set_token(t).unwrap();
        e.step().unwrap();
        let got = e.logits().unwrap();
        let want = exact.step(t as usize);
        gpu_err.push(rel_rms(&got, &want));
        cpu_err.push(rel_rms(&rounded.step(t as usize), &want));
        next = argmax(&want) as u32;
        agree += (argmax(&got) == next as usize) as usize;
        assert_eq!(
            e.greedy_tokens().unwrap()[i] as usize,
            argmax(&got),
            "device argmax, step {i}"
        );
        if name.contains("0.6B-Q8_0") && i + 1 == tokens.len() {
            let fixture = f32s(include_bytes!("fixtures/qwen3-0.6b-f32-logits.bin"));
            let q8 = f32s(include_bytes!("fixtures/qwen3-0.6b-q8-cuda-logits.bin"));
            println!(
                "prompt logits vs llama.cpp F32: engine {:.2e}, llama.cpp Q8_0 CUDA {:.2e}",
                rel_rms(&got, &fixture),
                rel_rms(&q8, &fixture)
            );
        }
    }
    let (a, b) = (median(&mut gpu_err), median(&mut cpu_err));
    println!(
        "{name}, {steps} steps: median error vs exact: GPU {a:.2e}, CPU with same rounding {b:.2e}; top-1 agreement {agree}/{steps}"
    );
    assert!(a < 1.3 * b, "GPU error {a:e} exceeds rounding error {b:e}");
    assert!(agree * 100 >= steps * 85);
}

#[test]
fn qwen3_0_6b_error_is_only_rounding() {
    check(
        "Qwen3-0.6B-Q8_0.gguf",
        100,
        Tuning {
            max_splits: 12,
            split_size: 4,
            ..Tuning::DEFAULT
        },
    );
}

#[test]
fn qwen3_1_7b_error_is_only_rounding() {
    check("Qwen3-1.7B-Q8_0.gguf", 40, Tuning::DEFAULT);
}

/// 4-bit layers with a 6-bit output matrix.
#[test]
fn qwen3_0_6b_q4_error_is_only_rounding() {
    check("Qwen3-0.6B-Q4_0-bf16.gguf", 100, Tuning::DEFAULT);
}
