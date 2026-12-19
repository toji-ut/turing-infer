# turing-infer

An LLM inference engine in Rust and CUDA for NVIDIA GPUs without tensor cores, such as the GTX 16 series. On a GTX 1660 Ti Mobile it generates text about twice as fast as llama.cpp on Qwen3.5 2B, 4B and 9B in 4 bits, with speculative decoding in both engines.

![Tokens per second on a GTX 1660 Ti Mobile: turing-infer 310, 170 and 109 on Qwen3.5 2B, 4B and 9B, llama.cpp 146, 87 and 55](docs/speed.svg)

- Runs Qwen3 (0.6B to 4B) and Qwen3.5 (0.8B to 9B) from GGUF files in Q8_0 and Q4_0
- Own CUDA kernels, GGUF reader, tokenizer, sampling and terminal chat
- Speculative decoding: a small extra layer of Qwen3.5 guesses the next few tokens, and the model checks them all in one pass. Right guesses are kept, wrong ones are thrown away
- GPU layers are checked against a simple CPU implementation, and that against llama.cpp

## Why I built this

My GPU is pretty old, and llama.cpp was running models too slowly on it. So I figured I'd try building my own inference engine that's faster and made for exactly what I need.

## Results

Tested on a GTX 1660 Ti Mobile with 6 GB of VRAM and 14 GiB of usable RAM, under Linux with CUDA 12.4.

**Generation**, tokens per second. Qwen3.5 in Q4_0, 12 chat prompts, 256 tokens each, 3 rounds:

| | llama.cpp | llama.cpp, speculative | turing-infer | turing-infer, speculative |
|---|---|---|---|---|
| 2B | 140 | 146 | 190 | **310** |
| 4B | 72 | 87 | 87 | **170** |
| 9B | 43 | 55 | 53 | **109** |

llama.cpp v1.2.0 is shown with its fastest build for this GPU and the best of four speculative settings. Both engines get the same files, prompts and settings, in alternating order. The gain depends on the text: on the 9B it ranges from 1.5 times (Spanish) to 2.5 times (algebra).

**Without speculative decoding**, generation is 1.05 to 1.5 times as fast as llama.cpp on every model tested.

**Prompts** of 8 to 96 tokens in Q4_0 are processed 1.03 to 2.4 times as fast, and prompts of 512 tokens or more 0.99 to 1.45 times. Long prompts on the 9B are the one case without a lead.

**Quality** is the same. Perplexity agrees with llama.cpp within 0.05%. On all 1319 GSM8K questions, Qwen3.5 4B answers 91.4% correctly with speculative decoding and 91.9% without, which is within chance.

**Magnitude**: turing-infer is about three times as fast as [this similar Rust engine](https://github.com/magnitudedev/magnitude) on the 2B and 4B. Magnitude's CUDA kernels do not support this GPU, so it runs on Vulkan here, and the result says nothing about newer GPUs.

Method, all measurements and failed ideas: [docs/experiments.md](docs/experiments.md). Raw data: [results/](results/README.md).

## What makes it fast

1. **Aligned weights.** GGUF stores a scale next to every 32 weights, which misaligns them. Storing the two separately allows long aligned reads. Without this, a token takes 27 to 33% longer.
2. **Fewer, larger kernels.** Matrices with the same input are merged, and small operations are built into their neighbours. A token of Qwen3 0.6B takes 144 kernels instead of llama.cpp's 425.
3. **Attention split over more blocks.** Without it, a token takes 35 to 73% longer after 2048 tokens of context.
4. **Cheap checking of guesses.** The kernels hold the values of several tokens in registers and read each weight once for all of them. On the 9B, the matrix products for 4 tokens cost 4% more than for 1.
5. **Prompt blocks chosen by cost.** A small table of measured costs picks the cheapest split of each matrix product.

**What did not help:** one large kernel for the whole model, because synchronizing inside a kernel costs more on this GPU than starting a new one; and CUDA graphs, which add only about 1%.

## Getting started

Requirements: Linux, a GPU of compute capability 7.5 (GTX 16 or RTX 20 series; only the GTX 1660 Ti Mobile has been tested), CUDA Toolkit 12.4, GCC 13 (`g++-13`), Rust 1.100 and CMake. The scripts also use Python 3, curl and unzip, and some need systemd.

**Why llama.cpp?** The engine itself does not use it. It is only needed to make the 4-bit model files, and for the comparisons. Many published "Q4_0" files mix in other formats (Q4_1, Q5_K) for some layers, and this engine needs all layers in the same format. The download script therefore fetches the 16-bit weights and converts them with llama.cpp's quantizer.

If you already have a GGUF file with all layers in Q4_0 or all in Q8_0, you can skip llama.cpp and pass that file with `-m`. Speculative decoding also needs the drafting layer in the file, often marked "MTP". Only files made by the scripts here and Qwen's own Qwen3 Q8_0 files have been tested.

To build llama.cpp:

```sh
mkdir -p third_party/llama.cpp
curl -L https://github.com/ggml-org/llama.cpp/archive/refs/tags/v1.2.0.tar.gz | tar xz -C third_party/llama.cpp --strip-components=1
cmake -S third_party/llama.cpp -B third_party/llama.cpp-build-pascal -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="61-virtual;80-virtual" -DGGML_CUDA_FORCE_MMQ=ON \
  -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_HOST_COMPILER=g++-13 -DLLAMA_BUILD_SERVER=ON
cmake --build third_party/llama.cpp-build-pascal -j 4
```

Then download a model and chat. The script fetches the 16-bit file, about 2 GB per billion parameters, and deletes it after the conversion:

```sh
scripts/get_qwen35_mtp.sh 4B
cargo build --release
target/release/turing-infer -m models/qwen35-mtp/Qwen3.5-4B-Q4_0.gguf
```

`/clear` forgets the conversation and Ctrl-D quits. `-p "TEXT"` answers a single message, `--guesses 0` turns speculative decoding off, and `--help` lists all options.

## Tests and benchmarks

```sh
scripts/get_models.sh && scripts/get_qwen35_mtp.sh                     # all models for tests and benchmarks
scripts/check.sh                                                       # format, lints, tests, a real answer
target/release/bench MODEL.gguf pp512 tg128 tg128@2048                 # speed of this engine
python3 scripts/bench_e2e.py --models 3.5-4B --quant Q4_0 --tag NAME   # against llama.cpp
python3 scripts/bench_spec.py --models 4B --tag NAME                   # the same with speculative decoding
scripts/get_wikitext.sh && scripts/quality.sh                          # perplexity
scripts/get_gsm8k.sh && python3 scripts/gsm8k.py --tag NAME            # GSM8K
```

## Limits

- Text-only Qwen3 and Qwen3.5, one conversation at a time.
- The whole model has to fit into GPU memory. The 9B with speculative decoding needs 5.6 GB at 4096 tokens of context.
- All layers have to be in the same format, Q4_0 or Q8_0. Files that mix in others, such as Q4_1 or Q5_K, are refused.

## Documentation

- [Architecture](docs/architecture.md): code map, design and reasons
- [Experiments](docs/experiments.md): method, measurements and conclusions
- [Prior work](docs/research.md): what exists already, with sources

## Credits

The techniques used here are known. This project contributes an implementation for this kind of GPU, and the measurements. It builds on:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) and ggml: the GGUF and weight formats, the 8-bit activation scheme, and the main engine to compare with
- [Magnitude](https://github.com/magnitudedev/magnitude): its notes on the cost of checking several tokens
- [MegaQwen](https://github.com/Infatoshi/MegaQwen): the single-kernel approach tested here, and repeating the normalization in every block
- [ReplaySSM](https://arxiv.org/abs/2610.13778): undoing rejected tokens in a recurrent state
- [Speculative decoding](https://arxiv.org/abs/2211.17192), [multi-token prediction](https://arxiv.org/abs/2404.19737) and [VocabTrim](https://arxiv.org/abs/2506.22694)
- [Gated DeltaNet](https://arxiv.org/abs/2412.06464): the recurrent layers of Qwen3.5
- Models by [Qwen](https://huggingface.co/Qwen), partly from files by [Unsloth](https://huggingface.co/unsloth); test data from [WikiText-2](https://arxiv.org/abs/1609.07843) and [GSM8K](https://arxiv.org/abs/2110.14168)
- [cudarc](https://github.com/chelsea0x3b/cudarc) for calling CUDA from Rust, and the other crates in `Cargo.toml`

## License

[MIT](LICENSE). The models have their own licenses.
