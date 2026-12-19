# Experiments

All numbers were measured on the system below in December 2026. File names in brackets refer to `results/raw/`, indexed in [results/README.md](../results/README.md).

| | |
|---|---|
| GPU | GTX 1660 Ti Mobile (TU116, compute capability 7.5), 24 SMs, 6 GB GDDR6, 1536 KB L2 |
| RAM, CPU | 14 GiB usable, 6 cores |
| Software | Linux, NVIDIA driver 620.73.04, CUDA 12.4, g++ 13.4, Rust 1.100.1, llama.cpp v1.2.0 |
| Models | Qwen3 Q8_0 files published by Qwen. Other files quantized with `llama-quantize` from 16-bit weights, except Q4_0 in E2, made from Q8_0 |

**Method.** One program uses the GPU at a time. In comparisons both engines get the same files, prompts and settings, and alternate in changing order. The GPU drew up to 82 W under load. Clocks were not locked, and a desktop ran on the same GPU.

**Notation.** `ppN` is a prompt of N tokens, `tgN` generation of N tokens, `@N` after N tokens of context. Factors above 1 mean that this engine is faster; bold factors in later tables mark losses.

**Questions**

- **H1** Is synchronizing inside a kernel cheaper than starting the next kernel of a CUDA graph?
- **H2** Does llama.cpp's decoding fall well short of the memory bandwidth on small models?
- **H3** Do llama.cpp's tensor-core code paths slow it down on GTX 16 cards?
- **H4** Do its matrix-vector kernels leave bandwidth unused?

## E1. Hardware limits

`microbench`, three runs (`microbench-{1,2,3}.json`).

| Quantity | Result |
|---|---|
| Read bandwidth, 512 MiB | **282 GB/s** (98% of the theoretical 288) |
| Starting an empty kernel (96 blocks) from a stream | 1.02–1.03 µs |
| The same in a CUDA graph | **0.74–0.75 µs** |
| Synchronizing all blocks inside a kernel | **0.88–1.12 µs** |
| Launch and wait, round trip | 4.7–5.0 µs |
| FP32 multiply-add | 2.9 × 10¹² instructions/s |
| `dp4a` | 2.8 × 10¹² instructions/s |

**H1: no.** One kernel for the whole model has no synchronization advantage on this GPU. Only one barrier design was tested.

## E2. llama.cpp baseline

`bench_llama.py`, 5 repetitions (`llama-q8_0.json`, `llama-q4_0.json`). "Turing" is the default build for this GPU, "Pascal" the build llama.cpp recommends for GTX 16 cards, FA flash attention. CUDA graphs are on. Tokens/s:

| Model | Build | pp512 | tg128 | pp512@2048 | tg128@2048 |
|---|---|---|---|---|---|
| 0.6B Q8_0 | Turing, FA | 1886 | 219.8 | 1039 | 152.2 |
| | **Pascal, FA** | **5322** | **255.6** | **2644** | **206.5** |
| | Pascal, no FA | 3593 | 223.1 | 1183 | 115.7 |
| 1.7B Q8_0 | Turing, FA | 731 | 111.9 | 554 | 90.5 |
| | **Pascal, FA** | **2304** | **120.8** | **1611** | **108.3** |
| | Pascal, no FA | 1931 | 113.3 | 930 | 76.8 |
| 0.6B Q4_0 | Pascal, FA | 6163 | 318.4 | 2803 | 244.7 |
| 1.7B Q4_0 | Pascal, FA | 2888 | 163.5 | 1842 | 141.6 |

**H3: yes.** In Q8_0 the default build needs 2.5–3.2 times as long for prompts and up to 36% longer per generated token. All later comparisons use **Pascal, FA** with CUDA graphs, which add at most 2%.

## E3. Where a llama.cpp decode step goes

Traces with `tools/cupti_trace.cpp`, analysed by `analyze_trace.py`. Median of 96 steps; tracing cost at most 2.4% of speed.

| Per token | 0.6B | 1.7B |
|---|---|---|
| Whole step | 3994 µs | 8286 µs |
| Matrix-vector products (169 kernels) | 2951 µs (74%) | 7175 µs (87%) |
| Other kernels (256) | 770 µs (19%) | 824 µs (10%) |
| Gaps between kernels | 141 µs (3.5%) | 151 µs (1.8%) |
| Copying logits | 54 µs | 54 µs |
| Host and other | 70 µs | 74 µs |

Small kernels are expensive for what they do: an RMS norm over 1024 values takes 2.8 µs, and there are 57 per token.

## E4. Limit for matrix-vector products

`gemvbench`, three runs (`gemvbench-{1,2,3}.json`), runs only the products of one step in Q8_0, with weights and scales stored separately so that all reads are aligned.

| Per token | 0.6B | 1.7B |
|---|---|---|
| Limit from the bandwidth | 2.24 ms | 6.48 ms |
| One kernel per matrix (197) | 2.68 ms | 7.12 ms |
| **q, k, v merged and gate, up merged (113)** | **2.52 ms** | **6.92 ms** |
| llama.cpp's kernels, without gaps | 2.95 ms | 7.18 ms |

**H2: yes.** llama.cpp's whole step takes 3.99 and 8.29 ms. **H4: partly.** About 15% can be gained on the 0.6B and 4% on the 1.7B.

**Decision.** No single kernel for the whole model, since it could save at most the 2–4% spent in gaps. Instead a CUDA graph with merged matrices, aligned weights and fused small kernels. The projection was 320–340 tokens/s on the 0.6B and 133–137 on the 1.7B.

## E5. Decoding

The first complete version decoded 1.19–1.28 times as fast as llama.cpp on the 0.6B and 1.07–1.08 times on the 1.7B (`engine-q8_0-split8.json`). With empty context it reached 321 tokens/s on the 0.6B, the low end of the projection, and 130 on the 1.7B, **below the projection**. E7 has the final comparison.

**Attention.** With one block per key-value head, the 0.6B reached only 148 tokens/s at 2048 tokens, slower than llama.cpp. Sharing a head's positions among up to 8 blocks raised that to 246.

**Accuracy.** Median logit error against exact arithmetic is 2.87% on the 0.6B and 4.54% on the 1.7B. The same 8-bit rounding on the CPU gives 2.77% and 4.61%.

**A data race, found and fixed.** The kernel that advances the position let all 256 threads increment it. On an idle GPU the result was still right, but with other work on the GPU the output diverged. Now one thread does it, and `tests/overlap.rs` runs two engines at once to catch such errors.

## E6. Batched prompts

**Where llama.cpp spends its time** on 512 tokens, in GPU-busy ms (`results/profiles/llama-pp512-*`, `analyze_prompt_trace.py`):

| | Total | Matrix products | Attention | Quantization |
|---|---|---|---|---|
| 0.6B | 91.2 | 53.9 | 26.5 | 3.2 |
| 1.7B | 210.8 | 166.1 | 26.9 | 5.6 |

Unlike decoding, this is limited by arithmetic.

**Matrix products.** The first version took 71 ms for the 0.6B, slower than llama.cpp, and a prototype of the final one 44.5 ms. None of the causes was the arithmetic itself:

- Copies into shared memory whose lanes hit the same bank run one after another, up to 32 times slower. Each warp now touches neighbouring values.
- Scattered writes of results left gaps of 17,000 to 40,000 cycles between blocks. They are now contiguous as well.
- Blocks waited for weights. The next piece is now loaded into registers while the current one is multiplied.

The result (`kernels/gemm.cuh`) keeps 6 rows × 8 tokens per thread in registers.

**What fits next to `dp4a`.** Time relative to `dp4a` alone (`microbench-4.json`, one run):

| Extra instructions per 8 `dp4a` | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Float multiply-add | | 1.27 | 1.49 | 1.95 |
| Shared-memory load, 4 bytes | 1.11 | 1.16 | 2.01 | |
| Shuffle | 1.06 | 1.12 | 1.97 | |

Float operations share their throughput with `dp4a`, while up to two loads or shuffles per 8 `dp4a` cost little.

**Attention.** Each warp keeps 8 query vectors in registers and streams the cache past them. In the prototype this cut attention for 512 tokens from 24 to 15.7 ms, and from 188 to 121 ms after 2048 tokens.

**Accuracy.** Median logit error against exact arithmetic is 2.83% for batches and 2.72% for single steps.

## E7. Speed on Qwen3

`bench_e2e.py`, 5 rounds. Tokens/s, llama.cpp → turing-infer.

Q8_0 (`e2e-q8_0.json`):

| Test | 0.6B | 1.7B |
|---|---|---|
| pp128 | 5152 → 6275 (1.22×) | 2114 → 2757 (1.30×) |
| pp512 | 5436 → 7157 (1.32×) | 2361 → 2857 (1.21×) |
| pp2048 | 3887 → 4619 (1.19×) | 2015 → 2342 (1.16×) |
| pp512@2048 | 2621 → 2861 (1.09×) | 1610 → 1782 (1.11×) |
| tg128 | 253 → 321 (1.27×) | 121 → 130 (1.08×) |
| tg128@512 | 238 → 298 (1.25×) | 117 → 126 (1.08×) |
| tg128@2048 | 207 → 247 (1.19×) | 108 → 116 (1.07×) |

Q4_0 (`e2e-q4_0.json`):

| Test | 0.6B | 1.7B | 4B |
|---|---|---|---|
| pp512 | 6251 → 7410 (1.19×) | 2874 → 2964 (1.03×) | 1175 → 1211 (1.03×) |
| tg128 | 314 → 469 (1.49×) | 164 → 211 (1.29×) | 80 → 93 (1.16×) |
| tg128@2048 | 246 → 325 (1.32×) | 142 → 176 (1.24×) | 71 → 80 (1.12×) |

Prompts of 32 tokens were slower than llama.cpp in these versions, down to 0.59×. E12 solves that.

**In the command-line programs** (`bench_chat.py`, Q8_0, 8 rounds, `chat-q8_0.json`), with sampling and printing, generation is 239 → 307 tokens/s on the 0.6B and 119 → 128 on the 1.7B. The time from starting the program to the first text falls from 0.77 to 0.52 s on the 0.6B, but rises from 0.93 to 0.97 s on the 1.7B.

## E8. What each optimization contributes

`ablation.py`, 5 rounds, Q8_0 (`ablation-q8_0.json`). Each row removes one optimization from the complete engine. `tests/ablation.rs` checks that all variants compute the same.

| Extra time per token without | 0.6B | 0.6B @2048 | 1.7B | 1.7B @2048 |
|---|---|---|---|---|
| Aligned weights | +31.7% | +26.8% | +32.9% | +30.9% |
| Merged matrices | +6.0% | +4.6% | +4.6% | +4.2% |
| Fused small kernels | +6.5% | +4.9% | +3.2% | +2.9% |
| Split attention | +0.6% | +72.9% | +0.1% | +34.6% |
| CUDA graph | +1.3% | +1.2% | +0.4% | +0.4% |
| All five | +66.0% | +123.1% | +61.8% | +88.4% |

## E9. Output quality on Qwen3

Q8_0, turing-infer against llama.cpp:

- **Perplexity** on the WikiText-2 test set, 512-token windows: 21.942 against 21.947 (± 0.192) on the 0.6B, 17.265 against 17.269 (± 0.162) on the 1.7B.
- **KL divergence** from the F32 model (0.6B, 60 windows): 0.001493 against 0.001477.
- **GSM8K**, 200 questions, greedy, no reasoning: 123 against 117 right on the 0.6B (exact McNemar p = 0.26), 161 against 158 on the 1.7B (p = 0.51).

No significant difference.

## E10. Qwen3.5

Qwen3.5 replaces three of every four attention layers by Gated DeltaNet, whose memory is a 128 × 128 matrix per head instead of a growing cache.

**Correctness.** The CPU reference matches llama.cpp's F32 logits to 3 × 10⁻⁶ (0.8B). GPU layers match the reference on all four sizes, with a median error of the DeltaNet memory of about 10⁻⁶. Median logit error against exact arithmetic on the 0.8B is 2.03%, against 2.09% for the same rounding on the CPU.

**DeltaNet kernel.** One block per head loops over the tokens with the matrix in registers, so a prompt of any length reads and writes it once. Time for 512 tokens:

| Version | 0.8B Q8_0 | 9B Q4_0 | Change |
|---|---|---|---|
| First | 34.8 ms | 68.3 ms | |
| Unrolled sums | 17.6 ms | 36.6 ms | The compiler had left a loop over a register array, which became chains of compare and move |
| 8 × 8 tiles, lazy decay | 14.7 ms | 31.5 ms | Half the shuffles, and one running decay factor instead of 64 multiplications |

**Quality.** Perplexity on WikiText-2, 100 windows of 512 tokens (`quality_qwen35.sh`):

| Model | turing-infer | llama.cpp | Sampling error |
|---|---|---|---|
| 0.8B Q8_0 | 18.6612 | 18.6615 | ± 0.357 |
| 2B Q4_0 | 13.5556 | 13.5557 | ± 0.240 |
| 4B Q4_0 | 10.1428 | 10.1391 | ± 0.174 |
| 9B Q4_0 | 8.4920 | 8.4906 | ± 0.137 |

**Speed** without speculation, 5 rounds (`e2e-q35-q8_0.json`, `e2e-q35-q4_0.json`). Tokens/s, llama.cpp / turing-infer. These runs used files without the drafting layer, whose other tensors are identical. llama.cpp's fastest build is the same as in E2 (`llama-q35-builds.json`, 0.8B and 2B).

| Test | 0.8B Q8_0 | 2B Q8_0 | 2B Q4_0 | 4B Q4_0 | 9B Q4_0 |
|---|---|---|---|---|---|
| pp512 | 4574 / 6644 (1.45×) | 2308 / 2953 (1.28×) | 2781 / 3044 (1.09×) | 1155 / 1234 (1.07×) | 679 / 674 (**0.99×**) |
| pp2048 | 4259 / 6097 (1.43×) | 2233 / 2844 (1.27×) | 2672 / 2928 (1.10×) | 1096 / 1179 (1.08×) | 659 / 657 (1.00×) |
| tg128 | 217 / 265 (1.22×) | 111.8 / 118.9 (1.06×) | 145 / 187 (1.29×) | 73.7 / 86.6 (1.18×) | 43.5 / 52.9 (1.21×) |
| tg128@2048 | 212 / 249 (1.18×) | 110.1 / 115.6 (1.05×) | 143 / 179 (1.25×) | 71.9 / 81.7 (1.14×) | 42.9 / 50.9 (1.19×) |

Peak GPU memory on the 9B is 5393 MiB, against 5253 MiB in llama.cpp. Prompts of 32 tokens in Q4_0 were 5–17% slower here; see E12.

## E11. Speculative decoding

An extra layer of the model guesses the next tokens (multi-token prediction), the model processes them in one pass, and only those it would have chosen itself are kept. This pays off if a pass over several tokens costs little more than over one.

**Cost of the matrix products.** Milliseconds on the 9B in Q4_0 (`gemmbench`, `gemm-held.jsonl`), the fastest variant of each kind:

| Tokens | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| Prompt kernels | 29.0 | 31.7 | 34.6 | 37.2 | 41.1 | 43.6 | 50.2 |
| Activations read again for every row | 14.4 | 16.1 | 21.9 | 26.9 | 34.8 | 39.2 | 48.8 |
| **Activations held in registers** | 14.6 | 14.9 | 15.3 | 14.9 | 15.6 | 17.2 | 19.9 |

Reading the activations again for every row takes longer than reading the 4-bit weights from about 3 tokens on, and copying them to shared memory first has the same limit. Holding them in registers while 3 to 16 rows pass by avoids this: **4 tokens cost 4% more than 1.**

**A complete pass** on the 9B at 256 tokens of context takes 18.9 ms for a plain step, 21.3 ms for checking 4 tokens and 26.5 ms for 8. Each guess adds 1.4 ms when choosing among 64,000 tokens of the vocabulary.

### Speed

`bench_spec.py`, Qwen3.5 Q4_0, greedy, 12 chat prompts that were not used to choose settings (those runs are `spec-dev-*`), 256 tokens each, 3 rounds (`spec-final-greedy.json`). Harmonic mean in tokens/s:

| | llama.cpp | 1 guess | 2 guesses | 3 guesses | up to 7 | turing-infer | up to 7 |
|---|---|---|---|---|---|---|---|
| 2B | 140.1 | **146.2** | 132.7 | 116.1 | 110.7 | 189.5 | **310.4** (2.12×) |
| 4B | 71.9 | **86.7** | 83.0 | 75.2 | 70.5 | 86.8 | **170.3** (1.96×) |
| 9B | 42.9 | **54.9** | 53.2 | 48.3 | 42.6 | 53.0 | **108.7** (1.98×) |

"Up to 7" stops guessing below 40% confidence. Factors compare with llama.cpp's best setting. Both engines guess about equally well (54–58% right in that setting), so the difference is the cost of guessing and checking.

- **Repeated** 11 hours later, every setting was within 0.8% (`spec-session2-greedy.json`).
- **It depends on the text.** On the 9B the factor over llama.cpp's best setting for the same prompt ranges from 1.48 (Spanish) to 2.48 (algebra).
- **With sampling** at temperature 0.7 it is 1.88 on the 4B and 1.99 on the 9B (`spec-final-sampling.json`, 2 rounds).
- **Control.** This engine starts anew for each prompt, llama-server does not. Restarting it as well does not change its result (`spec-final-fresh-server.json`).
- **Costs.** Peak GPU memory on the 9B is 5617 MiB, against 5097 MiB in llama.cpp. Filling the drafting layer's cache makes prompts of 512 and 2048 tokens 1–2% slower (`pp-drafting-layer.txt`).

### Quality

**Perplexity** when all scored tokens pass through this path, with wrong guesses mixed in and rejected (WikiText-2, 40 windows, `perplexity-trials.jsonl`):

| | 0.8B Q8_0 | 2B Q4_0 | 4B Q4_0 | 9B Q4_0 |
|---|---|---|---|---|
| Normal | 16.618 | 12.190 | 9.031 | 7.663 |
| As guesses | 16.607 | 12.178 | 9.028 | 7.659 |
| Sampling error | ± 0.49 | ± 0.34 | ± 0.24 | ± 0.19 |

**GSM8K**, all 1319 questions, 4B Q4_0, greedy, no reasoning (`gsm8k-guessing-4b.json`, `gsm8k-guessing-4b-rest.json`): 1206 right with speculation (91.4%) and 1212 without (91.9%), exact McNemar p = 0.39. The 95% interval of the difference is −1.3 to +0.4 percentage points, so a loss of more than about 1.3 points is unlikely. The test began with 200 questions and was extended to all of them because 200 could not exclude a small loss. On those 200, llama.cpp got 183 right, this engine 183 with speculation and 186 without.

Greedy texts with and without speculation can still differ, because the kernels add in a different order and rounding then decides between nearly equal tokens. The same happens in llama.cpp.

## E12. Short prompts

With 4-bit weights, prompts of 32 tokens were up to 22% slower than in llama.cpp. `gemmbench` timed more block shapes (`gemm-short.jsonl`).

**Only one block fits on an SM, so blocks run in waves of 24**, and a partly filled last wave costs as much as a full one. The time per wave and 1000 columns is nearly the same for every matrix:

| Block, tokens × rows | 128 × 96 | 64 × 96 | 64 × 128 | 64 × 192 | 32 × 128 | 32 × 192 |
|---|---|---|---|---|---|---|
| µs | 55 | 35 | 43 | 61 | 30 | 38 |

The engine uses this table to split each product into the cheapest combination of blocks. For 9 to 16 tokens the kernel from E11 is better than any block: 37 ms for 16 tokens on the 9B, against 67 ms for the best block.

**Result**, Q4_0, 3 rounds, ms per prompt as llama.cpp / turing-infer (`e2e-short-q35-q4_0.json`, `e2e-short-q4_0.json`):

| Tokens | Qwen3 0.6B | Qwen3 1.7B | Qwen3 4B | Qwen3.5 2B | Qwen3.5 4B | Qwen3.5 9B |
|---|---|---|---|---|---|---|
| 8 | 6.3 / 3.5 (1.81×) | 13.6 / 6.6 (2.05×) | 30.6 / 14.1 (2.18×) | 14.5 / 7.1 (2.05×) | 32.6 / 14.8 (2.20×) | 58.0 / 24.2 (2.40×) |
| 16 | 7.1 / 4.4 (1.61×) | 14.6 / 9.9 (1.48×) | 32.0 / 23.2 (1.38×) | 15.7 / 10.6 (1.49×) | 34.0 / 24.1 (1.42×) | 58.5 / 41.2 (1.42×) |
| 32 | 9.3 / 6.7 (1.38×) | 19.6 / 17.0 (1.15×) | 44.2 / 41.2 (1.07×) | 21.0 / 17.9 (1.17×) | 46.7 / 41.2 (1.13×) | 80.0 / 74.7 (1.07×) |
| 64 | 15.7 / 11.2 (1.41×) | 29.6 / 25.6 (1.15×) | 68.5 / 61.6 (1.11×) | 31.8 / 26.6 (1.20×) | 70.1 / 63.6 (1.10×) | 121.0 / 113.4 (1.07×) |
| 96 | 18.3 / 17.2 (1.07×) | 42.4 / 40.4 (1.05×) | 104.6 / 101.6 (1.03×) | 46.6 / 41.5 (1.12×) | 112.9 / 102.1 (1.11×) | 195.8 / 184.5 (1.06×) |
| 512 | 81.6 / 69.0 (1.18×) | 177.6 / 172.5 (1.03×) | 435.2 / 422.4 (1.03×) | 183.3 / 168.0 (1.09×) | 442.0 / 414.6 (1.07×) | 753.5 / 761.0 (**0.99×**) |

In Q8_0, 16 to 160 tokens are 1.11 to 1.60 times as fast on the 0.6B and 1.7B (`e2e-short-q8_0.json`). A repeat with Qwen3.5 in Q4_0, 11 hours later, gave the same factors within 0.01 (`e2e-session2-q4_0.json`).

## E13. Magnitude

[Magnitude](https://github.com/magnitudedev/magnitude) 0.3.36, `bench_magnitude.py`, the prompts of E11, greedy, 3 rounds (`magnitude-final.json`).

**The result holds for this GPU only.** Magnitude's CUDA kernels need compute capability 8.0, so it runs on Vulkan here.

Magnitude tunes its kernels when it first loads a model, and the release stops after 60 seconds, too soon for most kernels on this GPU. It was therefore also built from source with 30 minutes of tuning per setup. That was enough for all kernels except those whose trial did not fit in GPU memory and at most seven that ran out of time. It rejects trailing dimensions of size 1 in GGUF headers, so it got copies without them, with identical tensor data.

Harmonic mean in tokens/s:

| | Magnitude, release | Magnitude, 30 min tuning | turing-infer |
|---|---|---|---|
| 2B | 93.6 | **96.9** | 189.8 (1.96×) |
| 2B, speculative | 93.0 | 95.7 | **307.8** (3.18×) |
| 4B | 46.9 | 51.4 | 86.9 (1.69×) |
| 4B, speculative | 52.6 | **56.3** | **170.3** (3.02×) |
| 4B, DFlash drafter | 50.1 | 52.6 | |

The speculative factors compare with Magnitude's best setting, in bold. Why speculation gains it little here was not examined.

**Prompts** of 471 and 1801 tokens reach the first token 2.6 to 2.8 times as fast in turing-infer (`magnitude-long.json`). **The 9B** does not load in Magnitude: it asks for at least 6.29 GB of GPU memory, and 6.03 GB are available.
