#!/bin/sh
# Runs every check: format, lints, all tests on the GPU, and a real answer with and without guessing.
# Needs the models and a free GPU. Usage: scripts/check.sh [MODEL.gguf]
set -e
cd "$(dirname "$0")/.."
model=${1:-models/qwen35-mtp/Qwen3.5-2B-Q4_0.gguf}
echo "== format";  cargo fmt --check
echo "== lints";   scripts/capped.sh cargo clippy --release --all-targets -- -D warnings
echo "== tests";   scripts/capped.sh cargo test --release
cargo build --release
for guessing in "" "--guesses 0"; do
    echo "== answer ${guessing:-with guessing}"
    # shellcheck disable=SC2086
    answer=$(target/release/turing-infer -m "$model" $guessing -t 0 -n 60 -p "What is the capital of France?")
    echo "$answer"
    case $answer in *Paris*) ;; *) echo "FAILED: the answer does not name Paris"; exit 1 ;; esac
done
echo "== all checks passed"
