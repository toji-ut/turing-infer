#!/bin/sh
# Downloads the test part of the WikiText-2 raw text that llama.cpp's own scripts use.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data/wikitext && cd data/wikitext
curl -sSLf -o w.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
echo "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11  w.zip" | sha256sum -c -
unzip -qo w.zip wikitext-2-raw/wiki.test.raw
rm w.zip
