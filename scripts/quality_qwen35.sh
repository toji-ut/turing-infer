#!/bin/sh
# Perplexity of Qwen3.5 on WikiText-2 (test) for this engine and llama.cpp. Not timed.
# Usage: scripts/quality_qwen35.sh [CHUNKS=100]
# Needs data/wikitext (scripts/get_wikitext.sh) and `cargo build --release`.
set -eu
cd "$(dirname "$0")/.."
chunks=${1:-100}
text=data/wikitext/wikitext-2-raw/wiki.test.raw
for m in 0.8B-Q8_0 2B-Q4_0 4B-Q4_0 9B-Q4_0; do
    target/release/perplexity models/qwen35-mtp/Qwen3.5-$m.gguf $text "$chunks" > results/raw/perplexity-3.5-$m.json
    third_party/llama.cpp-build-pascal/bin/llama-perplexity -m models/qwen35-mtp/Qwen3.5-$m.gguf -f $text \
        -ngl 99 -fa on -c 512 --chunks "$chunks" > results/raw/perplexity-llama-3.5-$m.txt 2>&1
    echo "$m: $(cat results/raw/perplexity-3.5-$m.json | cut -c1-300)"
    grep "Final estimate" results/raw/perplexity-llama-3.5-$m.txt
done
