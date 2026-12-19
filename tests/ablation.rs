//! Every ablation variant must compute the same function as the normal engine, or its timing would
//! say nothing. Variants differ only in summation order, so most layers agree to float precision
//! and the rest by single values that round the other way (see tests/layers.rs).
mod common;

use common::{model, qwen3_tokens};
use turing_infer::{
    engine::{Engine, Tuning},
    gpu,
};

#[test]
fn variants_match_the_normal_engine() {
    let g = model("Qwen3-0.6B-Q8_0.gguf");
    let ctx = gpu::open().unwrap();
    let tokens = qwen3_tokens();
    // Inputs of every layer in a real context, from the normal engine.
    let mut normal = Engine::load(&ctx, &g, 256).unwrap();
    let n = normal.cfg.layers;
    for t in &tokens[..12] {
        normal.set_token(*t).unwrap();
        normal.step().unwrap();
    }
    let caches: Vec<_> = (0..n).map(|i| normal.cache(i).unwrap()).collect();
    let d = normal.cfg.embd;
    let mut h: Vec<f32> =
        g.f32s("token_embd.weight").unwrap()[tokens[12] as usize * d..][..d].to_vec();
    let mut runs = vec![];
    for i in 0..n {
        let out = normal.run_layer(i, 12, &h).unwrap();
        runs.push((h, out.clone()));
        h = out;
    }
    for bits in 0..8 {
        let tune = Tuning {
            interleaved: bits & 1 != 0,
            separate_matrices: bits & 2 != 0,
            separate_ops: bits & 4 != 0,
            no_graph: bits == 7,
            max_splits: if bits == 7 { 1 } else { 8 },
            ..Tuning::DEFAULT
        };
        let mut e = Engine::load_tuned(&ctx, &g, 256, tune).unwrap();
        let mut errors = vec![];
        for (i, (input, want)) in runs.iter().enumerate() {
            e.set_cache(i, &caches[i].0, &caches[i].1).unwrap();
            let got = e.run_layer(i, 12, input).unwrap();
            let sum = |f: &dyn Fn(usize) -> f32| (0..d).map(|j| (f(j) as f64).powi(2)).sum::<f64>();
            errors.push((sum(&|j| got[j] - want[j]) / sum(&|j| want[j] - input[j])).sqrt());
        }
        errors.sort_by(f64::total_cmp);
        let exact = errors.iter().filter(|e| **e < 1e-5).count();
        println!(
            "{bits:03b}: {} kernels, {exact}/{n} layers equal to 1e-5, worst {:.1e}",
            e.kernels_per_step,
            errors[n - 1]
        );
        assert!(exact * 2 >= n && errors[n - 1] < 2e-2);
        // The captured graph, the embedding and the output matrix also follow the variant.
        e.reset().unwrap();
        e.set_token(tokens[0]).unwrap();
        (0..30).for_each(|_| e.step().unwrap());
        normal.reset().unwrap();
        normal.set_token(tokens[0]).unwrap();
        (0..30).for_each(|_| normal.step().unwrap());
        let (a, b) = (e.greedy_tokens().unwrap(), normal.greedy_tokens().unwrap());
        let same = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
        println!("     first {same} of 30 greedy tokens equal");
        assert!(same >= 5);
    }
}
