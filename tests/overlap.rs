//! Results must not depend on how the GPU schedules the work. Two engines with queued work share the
//! GPU here, which shifts the timing of every block and once exposed a data race between the
//! threads of the `advance` kernel that never showed on an idle GPU.
mod common;

use common::model;
use turing_infer::{engine::Engine, gpu};

#[test]
fn overlapping_work_does_not_change_results() {
    let g = model("Qwen3-0.6B-Q8_0.gguf");
    let ctx = gpu::open().unwrap();
    let mut engines = [0; 2].map(|_| Engine::load(&ctx, &g, 1024).unwrap());
    let long: Vec<u32> = (0..600).map(|i| 1000 + i * 37 % 5000).collect();
    // Decoding alone, and a prompt followed by decoding past several attention splits.
    for prompt in [&long[..1], &long[..40], &long[..]] {
        let queue = |e: &mut Engine| {
            e.reset().unwrap();
            e.prompt(prompt).unwrap();
            (0..60).for_each(|_| e.step().unwrap());
        };
        queue(&mut engines[0]);
        let want = (
            engines[0].greedy_tokens().unwrap(),
            engines[0].logits().unwrap(),
        );
        for round in 0..8 {
            engines.iter_mut().for_each(queue);
            for (i, e) in engines.iter().enumerate() {
                let n = prompt.len() - 1;
                assert_eq!(
                    e.greedy_tokens().unwrap()[n..],
                    want.0[n..],
                    "engine {i}, round {round}"
                );
                assert!(
                    e.logits().unwrap() == want.1,
                    "logits of engine {i}, round {round}"
                );
            }
        }
    }
}
