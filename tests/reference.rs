//! Checks the CPU reference against logits exported from llama.cpp (see tests/fixtures/README.md).
mod common;

use common::{argmax, f32s, model, qwen3_tokens, rel_rms};
use turing_infer::reference::Reference;

#[test]
fn logits_match_llama_cpp() {
    let want = f32s(include_bytes!("fixtures/qwen3-0.6b-f32-logits.bin"));
    let q8 = f32s(include_bytes!("fixtures/qwen3-0.6b-q8-cuda-logits.bin"));
    let mut r = Reference::load(&model("Qwen3-0.6B-Q8_0.gguf")).unwrap();
    let mut got = vec![];
    for t in qwen3_tokens() {
        got = r.step(t as usize);
    }
    assert_eq!(got.len(), want.len());
    let err = rel_rms(&got, &want);
    println!(
        "reference vs llama.cpp F32: relative rms {err:.2e}, top-1 {} {}",
        argmax(&got),
        argmax(&want)
    );
    println!(
        "llama.cpp Q8_0 CUDA vs llama.cpp F32: relative rms {:.2e}",
        rel_rms(&q8, &want)
    );
    assert_eq!(argmax(&got), argmax(&want));
    assert!(err < 1e-3, "relative rms error {err:e}");
}
