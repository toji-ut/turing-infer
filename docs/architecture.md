# Architecture

The design follows from the measurements in [experiments.md](experiments.md): decoding on a GTX 1660 Ti Mobile is limited by memory bandwidth, prompt processing by arithmetic, and small kernels cost 2–3 µs each.

## Code map

| File | Role |
|---|---|
| `src/main.rs` | Command line: single answers and chat |
| `src/tokenizer.rs`, `src/sampler.rs` | Byte-level BPE from GGUF metadata; temperature, top-k, top-p, min-p, penalties |
| `src/gguf.rs` | Memory-mapped GGUF v3 reader (F32, F16, Q8_0, Q4_0, Q6_K) |
| `src/reference.rs` | Plain CPU version of Qwen3 and Qwen3.5 for checking. Can also apply the GPU's rounding |
| `src/engine.rs` | GPU engine: weight conversion, device state, decode graph, checkpoints |
| `src/engine/prompt.rs` | Batched prompts and scoring, up to 512 tokens at a time |
| `src/engine/draft.rs` | Speculative decoding: guessing and checking tokens |
| `src/engine/ablation.rs` | Less optimized variants for E8 |
| `src/gpu.rs`, `build.rs` | Kernel compilation, loading and launches with checked argument types |
| `kernels/decode.cuh`, `attention_step.cu` | Decode kernels |
| `kernels/prompt.cu`, `gemm.cuh`, `attention.cu` | Prompt kernels |
| `kernels/several.cu`, `held.cuh`, `draft.cu` | Matrix kernels for up to 16 tokens, and the small kernels for guessing |
| `kernels/delta.cu` | Gated DeltaNet, for both |
| `kernels/format.cuh`, `heads.cuh`, `common.cuh` | Weight formats and attention shapes, chosen at compile time; shared helpers |
| `src/bin/` | Benchmarks, and perplexity |
| `src/gemv.rs`, `kernels/gemv.cu`, `gemmbench.cu`, `several.cuh`, `microbench.cu`, `ablation.cu` | Used only by benchmarks and tests |
| `tests/` | Checks against llama.cpp and the CPU version; shared helpers in `tests/common` |
| `tools/cupti_trace.cpp` | Records kernel times of any CUDA program |

## Decode step

One CUDA graph per step. Token id, position and greedy choice live on the GPU, so the graph never changes. Each layer is five kernels:

| Kernel | Work |
|---|---|
| `gemv_norm` | RMS norm, quantize, then all projections of the input as one matrix |
| `attention_step` or `delta_net` | Combine with earlier tokens, quantize the result |
| `gemv_residual` | Output matrix, added to the hidden state |
| `gemv_swiglu` | RMS norm, quantize, gate and up as one matrix, SwiGLU, quantize |
| `gemv_residual` | Down matrix, added to the hidden state |

`embed`, `final_norm`, `lm_head` and `advance` run once per step. Qwen3-0.6B takes 144 kernels against llama.cpp's 425.

## Speculative decoding

Qwen3.5 files can include a drafting layer (multi-token prediction). If it is there, generation repeats three steps:

1. **Guess.** The drafting layer gets the embedding of the last token and the model's hidden state before it, and picks the next token, then the one after its own guess, up to 7. It stops when, by its own logits, all guesses together are right with less than 40% probability. It only considers the first 32,000 tokens of the vocabulary, the most common ones, because reading the whole output matrix costs more than the rest of a guess.
2. **Check.** The model processes the last token and all guesses in one pass. Each weight is read once, while the activations of all tokens stay in registers (E11).
3. **Accept.** The caller picks tokens from the model's logits as usual, greedily or by sampling, and keeps guesses as long as they equal its picks. So guesses affect the speed but not the distribution of the text.

Rejected tokens must leave no trace. Cache entries are overwritten. A DeltaNet state cannot be rewound, and a copy per token would take 50 MB on the 9B, so a check leaves the stored state alone and logs its inputs; the next one first repeats the accepted tokens from the log. NVIDIA's [ReplaySSM](https://arxiv.org/abs/2610.13778) published this principle first.

These passes are launched from the host rather than as a CUDA graph, since their sizes vary.

## Choices and reasons

- **Weights and scales are stored separately.** GGUF blocks are 34 or 18 bytes, so weights are misaligned. After separating them, each warp reads 512 contiguous bytes with aligned loads. This is the largest single gain (E8).
- **Normalization is repeated in every block** of the matrix kernels that need it. That wastes arithmetic, which is plentiful in decoding, and saves kernels.
- **Activations use 8 bits per value**, in groups of 32, as in llama.cpp. The multiplication is `dp4a`. 4-bit weights are unpacked to bytes first.
- **Attention splits a head's positions over up to 8 blocks**, one more per 32 positions. The block that finishes last combines the partial results, so nothing waits. Softmax runs in one pass with a running maximum.
- **Prompt matrix products** keep up to 48 results per thread in registers. Blocks cover 128, 64 or 32 tokens, because a short prompt in a large block pays for tokens that do not exist, and the last 16 use the kernels that read weights once. Block height matters too, since only one block fits on an SM; a small cost table picks the cheapest split for each matrix (E12).
- **DeltaNet keeps its 128 × 128 matrix in registers** while it loops over the tokens, 64 values per thread. Decoding is the same kernel with one token.
- **A recurrent state cannot be rewound.** Chat drops the model's reasoning from the history, so the engine saves the state before each answer and returns to it.

## Verification

1. The CPU reference is checked against llama.cpp on the same weights in F32, for both architectures.
2. Guesses are checked against the reference, and rejected tokens must not change anything that follows (`tests/draft.rs`).
3. Each GPU layer is checked against the reference with identical inputs and memory. The reference adds up in f64, because f32 sums were less accurate than the GPU's.
4. Whole-model logits are compared with exact arithmetic. The GPU's error must not exceed what 8-bit rounding causes on the CPU.

Logits are not compared value by value with the rounded reference: one activation within float error of a rounding boundary can round either way, and that changes every later layer.

## Limits

- Qwen3 and text-only Qwen3.5, dense models only, up to 4096-wide. All layers Q8_0 or all Q4_0; the output matrix may be Q6_K. Files that mix in other formats, as many published "Q4_0" files do, are refused.
- The whole model must fit into GPU memory. One conversation at a time.
- Kernels are compiled for compute capability 7.5 (GTX 16 and RTX 20 series). Only a GTX 1660 Ti Mobile has been tested.
