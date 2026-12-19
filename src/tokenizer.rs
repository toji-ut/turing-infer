//! Byte-level BPE tokenizer for Qwen models, read from GGUF metadata.
use crate::gguf::{Error, Gguf, Value};
use fancy_regex::Regex;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

/// Qwen2's split pattern, from its tokenizer.json.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5's pattern: combining marks belong to words.
const PATTERN_35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

const CONTROL: i64 = 3;
const USER_DEFINED: i64 = 4;

pub struct Tokenizer {
    /// Bytes of each token. Empty for unused ids.
    bytes: Vec<Vec<u8>>,
    /// Token of each single byte.
    byte_ids: [u32; 256],
    /// (left, right) -> (rank, merged token)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// Tokens matched as whole strings: (text, id, control).
    special: Vec<(String, u32, bool)>,
    split: Regex,
    pub eos: u32,
}

/// GPT-2's printable stand-in for each byte.
fn byte_chars() -> [char; 256] {
    let mut next = 256;
    std::array::from_fn(|b| match b {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => b as u8 as char,
        _ => {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    })
}

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Self, Error> {
        let pattern = match (
            g.meta.get("tokenizer.ggml.model"),
            g.meta.get("tokenizer.ggml.pre"),
        ) {
            (Some(Value::Str(m)), Some(Value::Str(p))) if m == "gpt2" && p == "qwen2" => PATTERN,
            (Some(Value::Str(m)), Some(Value::Str(p))) if m == "gpt2" && p == "qwen35" => {
                PATTERN_35
            }
            other => return Err(format!("unsupported tokenizer {other:?}").into()),
        };
        let array = |key: &str| match g.meta.get(key) {
            Some(Value::Array(v)) => Ok(v),
            _ => Err(format!("missing array {key}")),
        };
        let chars = byte_chars();
        let to_byte: HashMap<char, u8> = chars
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        let types = array("tokenizer.ggml.token_type")?;
        let (mut bytes, mut special, mut ids) = (vec![], vec![], HashMap::new());
        for (id, (text, ty)) in array("tokenizer.ggml.tokens")?
            .iter()
            .zip(types)
            .enumerate()
        {
            let (Value::Str(text), Value::Int(ty)) = (text, ty) else {
                return Err("malformed token list".into());
            };
            let id = id as u32;
            bytes.push(match *ty {
                1 => {
                    ids.insert(text.as_str(), id);
                    text.chars()
                        .map(|c| to_byte.get(&c).copied().ok_or("bad character in token"))
                        .collect::<Result<_, _>>()?
                }
                CONTROL | USER_DEFINED => {
                    special.push((text.clone(), id, *ty == CONTROL));
                    text.clone().into_bytes()
                }
                _ => vec![],
            });
        }
        let id = |s: &str| {
            ids.get(s)
                .copied()
                .ok_or_else(|| format!("token {s:?} is missing"))
        };
        let mut merges = HashMap::new();
        for (rank, m) in array("tokenizer.ggml.merges")?.iter().enumerate() {
            let Value::Str(m) = m else {
                return Err("malformed merge list".into());
            };
            let (a, b) = m.split_once(' ').ok_or("malformed merge")?;
            merges.insert((id(a)?, id(b)?), (rank as u32, id(&format!("{a}{b}"))?));
        }
        let mut byte_ids = [0; 256];
        for (slot, c) in byte_ids.iter_mut().zip(chars) {
            *slot = id(&c.to_string())?;
        }
        // Longest first, so that no special token hides a longer one starting at the same place.
        special.sort_by_key(|(t, ..)| Reverse(t.len()));
        Ok(Self {
            bytes,
            byte_ids,
            merges,
            special,
            split: Regex::new(pattern)?,
            eos: g.int("tokenizer.ggml.eos_token_id")? as u32,
        })
    }

    /// Token ids of `text`. With `control` unset, control tokens such as `<|im_end|>` in the text are
    /// treated as ordinary characters, so user input cannot change the conversation structure.
    /// Unlike llama.cpp, `</s>` is an ordinary token here, as the Qwen files say.
    pub fn encode(&self, text: &str, control: bool) -> Result<Vec<u32>, Error> {
        let mut out = vec![];
        let mut rest = text;
        loop {
            let next = (self.special.iter())
                .filter(|(_, _, is_control)| control || !is_control)
                .filter_map(|(t, id, _)| {
                    rest.find(t.as_str()).map(|at| (at, Reverse(t.len()), *id))
                })
                .min();
            let (end, skip) = next.map_or((rest.len(), 0), |(at, len, _)| (at, len.0));
            for m in self.split.find_iter(&rest[..end]) {
                self.merge(m?.as_str().as_bytes(), &mut out);
            }
            match next {
                Some((_, _, id)) => out.push(id),
                None => return Ok(out),
            }
            rest = &rest[end + skip..];
        }
    }

    /// Applies the merges to one piece, always the lowest rank first and leftmost among equals.
    fn merge(&self, piece: &[u8], out: &mut Vec<u32>) {
        const GONE: u32 = u32::MAX;
        let n = piece.len();
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_ids[b as usize]).collect();
        // Doubly linked list over the remaining symbols; n means none.
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| if i == 0 { n } else { i - 1 }).collect();
        let mut heap = BinaryHeap::new();
        let candidate = |ids: &[u32], a: usize, b: usize| {
            let (rank, _) = *self.merges.get(&(ids[a], ids[b]))?;
            Some(Reverse((rank, a, b, ids[a], ids[b])))
        };
        heap.extend((1..n).filter_map(|b| candidate(&ids, b - 1, b)));
        while let Some(Reverse((_, a, b, left, right))) = heap.pop() {
            // Skip candidates whose symbols have merged since.
            if ids[a] != left || ids[b] != right || next[a] != b {
                continue;
            }
            ids[a] = self.merges[&(left, right)].1;
            ids[b] = GONE;
            next[a] = next[b];
            if next[a] < n {
                prev[next[a]] = a;
                heap.extend(candidate(&ids, a, next[a]));
            }
            if prev[a] < n {
                heap.extend(candidate(&ids, prev[a], a));
            }
        }
        out.extend(ids.into_iter().filter(|&i| i != GONE));
    }

    /// Bytes of a token. May be part of a UTF-8 character.
    pub fn bytes(&self, id: u32) -> &[u8] {
        self.bytes.get(id as usize).map_or(&[], |b| b)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let b: Vec<u8> = ids.iter().flat_map(|&i| self.bytes(i)).copied().collect();
        String::from_utf8_lossy(&b).into_owned()
    }

    /// Id of a special token.
    pub fn special(&self, text: &str) -> Result<u32, Error> {
        (self.special.iter().find(|(t, ..)| t == text))
            .map(|s| s.1)
            .ok_or_else(|| format!("no special token {text}").into())
    }
}

/// Turns a stream of token bytes into text, holding back incomplete UTF-8 characters.
#[derive(Default)]
pub struct TextStream(Vec<u8>);

impl TextStream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.0.extend(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.0) {
                Ok(s) => {
                    out.push_str(s);
                    self.0.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.0[..good]).unwrap());
                    let Some(bad) = e.error_len() else {
                        self.0.drain(..good);
                        return out;
                    };
                    out.push(char::REPLACEMENT_CHARACTER);
                    self.0.drain(..good + bad);
                }
            }
        }
    }
}
