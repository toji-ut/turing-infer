#!/bin/sh
# Downloads the test questions of GSM8K (OpenAI, grade-school-math) for gsm8k.py.
set -eu
cd "$(dirname "$0")/.."
mkdir -p data/gsm8k && cd data/gsm8k
curl -sSfL -o test.part \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
echo "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  test.part" | sha256sum -c -
mv test.part test.jsonl
