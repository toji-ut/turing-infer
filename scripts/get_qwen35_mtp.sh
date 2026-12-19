#!/bin/sh
# Downloads Qwen3.5 in 16 bits, with the layer for multi-token prediction, and makes Q8_0 and Q4_0 files
# with llama.cpp's quantizer, for the reason given in get_models.sh. Only Q4_0 for 9B: its Q8_0 file would
# not fit on a 6 GB card. The 16-bit files are deleted afterwards unless KEEP=1.
# Usage: scripts/get_qwen35_mtp.sh [0.8B 2B 4B 9B]
set -eu
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- 0.8B 2B 4B 9B
mkdir -p models/qwen35-mtp
for m in "$@"; do
    base=models/qwen35-mtp/Qwen3.5-$m
    types="Q8_0 Q4_0"
    [ "$m" != 9B ] || types=Q4_0
    for t in $types; do
        [ ! -f "$base-$t.gguf" ] || continue
        if [ ! -f "$base-BF16.gguf" ]; then
            curl -fL -o "$base-BF16.gguf.part" \
                "https://huggingface.co/unsloth/Qwen3.5-$m-MTP-GGUF/resolve/main/Qwen3.5-$m-BF16.gguf"
            mv "$base-BF16.gguf.part" "$base-BF16.gguf"
        fi
        third_party/llama.cpp-build-pascal/bin/llama-quantize "$base-BF16.gguf" "$base-$t.gguf.part" "$t"
        mv "$base-$t.gguf.part" "$base-$t.gguf"
    done
    [ "${KEEP:-0}" = 1 ] || rm -f "$base-BF16.gguf"
done
