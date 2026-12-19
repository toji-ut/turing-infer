#!/bin/sh
# Perplexity on WikiText-2 (test) for this engine and llama.cpp, and KL divergence of both from the
# F32 model on the first 60 chunks. Not timed. Needs data/wikitext (scripts/get_wikitext.sh), about
# 5 GB of disk for the F32 log-probabilities, and `cargo build --release`.
set -eu
cd "$(dirname "$0")/.."
text=data/wikitext/wikitext-2-raw/wiki.test.raw
llama=third_party/llama.cpp-build-pascal/bin/llama-perplexity
base=data/wikitext/qwen3-0.6b-f32.logits
out=results/raw
for m in 0.6B 1.7B; do
    target/release/perplexity models/Qwen3-$m-Q8_0.gguf $text > $out/perplexity-$m-q8_0.json
    $llama -m models/Qwen3-$m-Q8_0.gguf -f $text -ngl 99 -fa on -c 512 > $out/perplexity-llama-$m-q8_0.txt 2>&1
done
f32=models/Qwen3-0.6B-F32.gguf
[ -f $base ] || [ -f $f32 ] || third_party/llama.cpp-build-pascal/bin/llama-quantize --allow-requantize \
    models/Qwen3-0.6B-Q8_0.gguf $f32 F32
[ -f $base ] || $llama -m $f32 -f $text -ngl 99 -fa on -c 512 --chunks 60 \
    --save-all-logits $base > $out/perplexity-llama-0.6B-f32-60chunks.txt 2>&1
target/release/perplexity models/Qwen3-0.6B-Q8_0.gguf $text 60 512 $base > $out/kld-0.6B-q8_0.json
$llama -m models/Qwen3-0.6B-Q8_0.gguf -ngl 99 -fa on -c 512 --kl-divergence-base $base \
    --kl-divergence > $out/kld-llama-0.6B-q8_0.txt 2>&1
