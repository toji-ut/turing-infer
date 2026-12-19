#!/bin/sh
# Downloads the official Q8_0 files and makes Q4_0 files from the 16-bit weights with llama.cpp's
# quantizer. Many published Q4_0 files mix in other formats, such as Q4_1 or Q5_K, which this engine
# does not read. The 16-bit files are deleted afterwards unless KEEP=1.
# Usage: scripts/get_models.sh [0.6B 1.7B 4B]
set -eu
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- 0.6B 1.7B 4B
mkdir -p models
get() {
    [ ! -f "$2" ] || return 0
    curl -fL -o "$2.part" "https://huggingface.co/$1/resolve/main/$(basename "$2")"
    mv "$2.part" "$2"
}
for m in "$@"; do
    f16=models/Qwen3-$m-BF16.gguf q4=models/Qwen3-$m-Q4_0-bf16.gguf
    get "Qwen/Qwen3-$m-GGUF" "models/Qwen3-$m-Q8_0.gguf"
    [ ! -f "$q4" ] || continue
    get "unsloth/Qwen3-$m-GGUF" "$f16"
    third_party/llama.cpp-build-pascal/bin/llama-quantize "$f16" "$q4.part" Q4_0
    mv "$q4.part" "$q4"
    [ "${KEEP:-0}" = 1 ] || rm -f "$f16"
done
