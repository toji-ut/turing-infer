# Raw results

The data behind [docs/experiments.md](../docs/experiments.md). Scripts write it to `raw/`, usually as `<script>-<tag>.json` with date, clocks, power, temperature and memory use. `profiles/` holds kernel traces of llama.cpp. Paths inside the files are relative to the project folder.

| Files, in `raw/` unless `profiles/` is named | Content | Experiment |
|---|---|---|
| `microbench-*` | Bandwidth, launch, barrier and arithmetic limits | E1, E6 |
| `llama-q8_0`, `llama-q4_0` | llama.cpp builds and settings on Qwen3 | E2 |
| `profiles/*-graph.csv.gz` | llama.cpp decode steps, kernel by kernel | E3 |
| `gemvbench-*` | Matrix-vector products of a step | E4 |
| `engine-q8_0-split8` | Decoding against llama.cpp | E5 |
| `profiles/llama-pp512-*` | llama.cpp prompt processing, kernel by kernel | E6 |
| `e2e-q8_0`, `e2e-q4_0`, `chat-q8_0` | Prompts and generation on Qwen3 | E7 |
| `ablation-q8_0` | The engine without each optimization | E8 |
| `perplexity-0.6B*`, `perplexity-1.7B*`, `perplexity-llama-0.6B*`, `perplexity-llama-1.7B*`, `kld-*`, `gsm8k-q8_0` | Output quality on Qwen3 | E9 |
| `llama-q35-builds`, `e2e-q35-*`, `perplexity-*3.5-*` | Qwen3.5: llama.cpp builds, speed, quality | E10 |
| `gemm-held`, `perplexity-trials`, `gsm8k-guessing-4b*`, `pp-drafting-layer` | Cost and quality of speculative decoding | E11 |
| `spec-final-*`, `spec-session2-greedy` | Speculative decoding against llama.cpp, and the repeat | E11 |
| `spec-dev-*` | Single runs on other prompts, used only to choose the number of guesses, confidence and vocabulary | E11 |
| `gemm-short`, `e2e-short-*`, `e2e-session2-q4_0` | Short prompts, and the repeat | E12 |
| `magnitude-final`, `magnitude-long` | Against Magnitude | E13 |
