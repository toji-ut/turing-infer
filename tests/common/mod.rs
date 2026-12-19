//! Helpers shared by the tests.
#![allow(dead_code)] // Every test file uses only some of them.
use turing_infer::gguf::Gguf;

/// Opens a file below models/.
pub fn model(name: &str) -> Gguf {
    Gguf::open(format!("{}/models/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

pub fn f32s(b: &[u8]) -> Vec<f32> {
    let values = b.as_chunks().0.iter();
    values.map(|&x| f32::from_le_bytes(x)).collect()
}

pub fn u32s(b: &[u8]) -> Vec<u32> {
    let values = b.as_chunks().0.iter();
    values.map(|&x| u32::from_le_bytes(x)).collect()
}

/// The 19-token prompt of the Qwen3 fixtures.
pub fn qwen3_tokens() -> Vec<u32> {
    u32s(include_bytes!("../fixtures/qwen3-0.6b-tokens.bin"))
}

pub fn argmax(v: &[f32]) -> usize {
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap()
}

/// Root-mean-square difference relative to the standard deviation of `want`.
pub fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mean = want.iter().map(|&v| v as f64).sum::<f64>() / want.len() as f64;
    let var = want.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>();
    let pairs = got.iter().zip(want);
    let diff = pairs.map(|(a, b)| (*a as f64 - *b as f64).powi(2));
    (diff.sum::<f64>() / var).sqrt()
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}
