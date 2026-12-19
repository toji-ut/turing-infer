Last-token logits from llama.cpp v1.2.0 `llama-debug --save-logits` for the prompt
"The quick brown fox jumps over the lazy dog. In 1969, humans first" on Qwen3-0.6B.

- `qwen3-0.6b-f32-logits.bin`: the official Q8_0 file expanded to F32 with `llama-quantize
  --allow-requantize`, CPU, F32 KV cache, no flash attention. Same weights as Q8_0, without 8-bit
  rounding of activations.
- `qwen3-0.6b-q8-cuda-logits.bin`: the Q8_0 file on CUDA (Pascal build, flash attention).
- `qwen3-0.6b-tokens.bin`: the 19 token ids (i32).

Qwen3.5-0.8B, same tools:

- `qwen3.5-0.8b-f32-logits.bin`: last-token logits for the Moon landing prompt in tests/qwen35.rs, from
  the Q8_0 file expanded to F32, CPU, F32 KV cache, no flash attention.
- `qwen3.5-0.8b-tokens.bin`: the 57 token ids of that prompt (i32).

`tokenizer*.json` are the ids of `tokenizer.txt` from `llama-tokenize --ids`, `plain` with
`--no-parse-special`; the `35` files use Qwen3.5's tokenizer.
