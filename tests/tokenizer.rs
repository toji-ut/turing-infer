//! Compares the tokenizer with ids written by llama.cpp's llama-tokenize.
mod common;

use common::model;
use turing_infer::tokenizer::{TextStream, Tokenizer};

const TEXT: &str = include_str!("fixtures/tokenizer.txt");

fn check(t: &Tokenizer, text: &str, ids: &str, control: bool) {
    let want: Vec<u32> = serde_json::from_str(ids).unwrap();
    let got = t.encode(text, control).unwrap();
    if let Some(i) = (0..want.len().max(got.len())).find(|&i| want.get(i) != got.get(i)) {
        let show = |v: &[u32]| t.decode(&v[i.saturating_sub(5).min(v.len())..(i + 5).min(v.len())]);
        panic!(
            "token {i}: {:?} {:?}, expected {:?} {:?}",
            got.get(i),
            show(&got),
            want.get(i),
            show(&want)
        );
    }
    if control {
        assert_eq!(t.decode(&got), text);
    }
    let mut s = TextStream::default();
    let streamed: String = got.iter().map(|&i| s.push(t.bytes(i))).collect();
    assert_eq!(streamed, text);
    println!("{} tokens match", want.len());
}

#[test]
fn ids_match_llama_cpp() {
    let t = Tokenizer::load(&model("Qwen3-0.6B-Q8_0.gguf")).unwrap();
    check(
        &t,
        TEXT,
        include_str!("fixtures/tokenizer.special.json"),
        true,
    );
    check(
        &t,
        TEXT,
        include_str!("fixtures/tokenizer.plain.json"),
        false,
    );
    // Long pieces must not take quadratic time.
    assert!(t.encode(&"a".repeat(1_000_000), true).unwrap().len() < 200_000);
    assert!(t.encode("", true).unwrap().is_empty());
}

/// Qwen3.5 splits text differently around combining marks.
#[test]
fn qwen35_ids_match_llama_cpp() {
    let t = Tokenizer::load(&model("qwen35-mtp/Qwen3.5-0.8B-Q8_0.gguf")).unwrap();
    let (special, plain) = (
        include_str!("fixtures/tokenizer35.special.json"),
        include_str!("fixtures/tokenizer35.plain.json"),
    );
    check(&t, TEXT, special, true);
    check(&t, TEXT, plain, false);
}

#[test]
fn incomplete_characters_are_held_back() {
    let mut s = TextStream::default();
    assert_eq!(s.push(&"é".as_bytes()[..1]), "");
    assert_eq!(s.push(&"é".as_bytes()[1..]), "é");
    assert_eq!(s.push(b"a\xffb"), "a\u{fffd}b");
}
