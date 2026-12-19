# Prior work

What existed before this project, and how it shaped the design. Compiled in December 2026. Speed figures are the sources' own and were not reproduced, unless an experiment (E) is named. Statements about llama.cpp were read in the source of v1.2.0.

Nothing used here is new: quantized `dp4a` matrix products, kernel fusion, CUDA graphs, single-kernel decoding and speculative decoding all existed. No published results for such kernels on GPUs without tensor cores were found.

## llama.cpp

- **Matrix-vector products** quantize activations to 8 bits and multiply with `dp4a`, with a table of launch shapes for Turing (`mmvq.cu`, `vecdotq.cuh`).
- **CUDA graphs** are compiled in only with `-DGGML_CUDA_GRAPHS=ON` (`ggml-cuda.cu`, `graph.cuh`).
- **Fusion** covers RMS norm with RoPE, and gate, up and SwiGLU in one product (`fusion.cu`).
- **GTX 16 cards:** a build for architecture 75 chooses kernels for tensor cores, which these cards lack. It prints a warning and recommends `61-virtual;80-virtual` with `GGML_CUDA_FORCE_MMQ` (`ggml-cuda.cu`, `fattn.cu`). E2 measures the difference.

So most of the launch overhead is already solved there. What remains is the efficiency of the kernels themselves.

## One kernel for the whole model

- **[MegaQwen](https://github.com/Infatoshi/MegaQwen)** runs a decode step of Qwen3 0.6B (bf16, RTX 3090) as one cooperative kernel: 531 tokens/s, against 355 for TensorRT-LLM. Its [log](https://raw.githubusercontent.com/Infatoshi/MegaQwen/main/DEVLOG.md) puts a synchronization at 0.73 µs and a CUDA graph kernel at 0.83 µs, so little is saved, and calls the result limited by synchronization.
- **[A port to the RTX 5090](https://blog.alpindale.net/posts/5090_decode_optimization)** still spends about a third of the time per layer on synchronization.
- **[Mirage Persistent Kernel](https://arxiv.org/html/2512.22219v1)** compiles models into one persistent kernel, and reports 1.0 to 1.7 times the speed of vLLM and SGLang on A100, H100 and B200.

E1 repeats the comparison on this GPU. There a synchronization costs more than a graph kernel, which rules this approach out.

## Speculative decoding

- **Multi-token prediction.** Qwen3.5 includes a layer that predicts the token after next. A [study](https://arxiv.org/pdf/2609.35188) measured a median acceptance of 74% for the first guess and 63% for the second on plain text, with smaller speedups than that suggests.
- **More guesses are not always better.** On an RTX 3080 with Qwen3.5 9B, [one measurement](https://gist.github.com/sabriguenes/43ecb28e520a9fbf1e0e58d838a7b3dc) of llama.cpp gives 93.6 tokens/s without guesses, 133.3 with two and 119.6 with four.
- **Reading weights once.** [Magnitude's notes](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/docs/kernels/drafting-and-verification.md) explain that checking several tokens can cost about as much as one step, if every weight is read once. E11 builds on this.
- **Smaller vocabulary.** [VocabTrim](https://arxiv.org/abs/2506.22694) guesses among part of the vocabulary. Qwen's common tokens come first, so this engine simply uses the first 32,000.
- **Recurrent state.** The state of a DeltaNet layer cannot be rewound after a wrong guess. This engine logs the inputs and replays the accepted ones, a principle first published in NVIDIA's [ReplaySSM](https://arxiv.org/abs/2610.13778).
- **[DFlash](https://arxiv.org/abs/2602.06036)** guesses a whole block in one pass and reports higher gains than multi-token prediction on a B200. Its drafter for the 9B would not fit next to the model in 6 GB.

## Other engines

| Engine | Relation to this project |
|---|---|
| [Magnitude](https://github.com/magnitudedev/magnitude) | The closest: Rust, own GPU kernels, automatic tuning, speculative decoding. Its CUDA kernels [need](https://github.com/magnitudedev/magnitude/blob/HEAD/inference/docs/compatibility.md) compute capability 8.0. Compared in E13 |
| [Candle](https://github.com/huggingface/candle), [mistral.rs](https://github.com/EricLBuehler/mistral.rs) | Rust engines with CUDA support and GGUF types. No results for Turing GPUs found |
| [vLLM](https://docs.vllm.ai), SGLang | Built for many users at once. Their snapshots of recurrent state are used here too, for returning to an earlier point in a chat |
| [colibrì](https://github.com/JustVugg/colibri) | Streams large mixture-of-experts models from SSD, which dense models of this size do not need |

## CUDA and hardware

- [cudarc](https://github.com/chelsea0x3b/cudarc) was chosen to call CUDA from Rust, with kernels in CUDA C++ compiled ahead of time. Writing kernels in Rust needs a nightly compiler ([`nvptx64`](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html)) or a project that calls itself early-stage ([Rust-CUDA](https://github.com/Rust-GPU/Rust-CUDA), [cuda-oxide](https://github.com/NVlabs/cuda-oxide)).
- CUDA 12.4 supports GCC up to 13.2 ([installation guide](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-installation-guide-linux/index.html)).
- Compute capability 7.5 allows at most 16 blocks per SM and has no `cp.async` ([programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)).
- Compiled kernels load only on GPUs of the same major compute capability ([programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html)), so newer generations would need another build target.
