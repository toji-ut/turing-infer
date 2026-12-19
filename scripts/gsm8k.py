#!/usr/bin/env python3
"""Accuracy on GSM8K math word problems with greedy decoding, for this engine and llama.cpp.

Usage: scripts/gsm8k.py [--models 0.6B 1.7B] [--n 200] [--skip 0] [--tokens 400]
           [--engines turing-infer no-guessing llama.cpp] [--tag NAME]
Both engines get the same prompt text in Qwen3's chat format without reasoning. An answer counts if
the last number in it equals the reference. Needs the questions (scripts/get_gsm8k.sh).
"turing-infer" guesses ahead if the model file has a drafting layer; "no-guessing" is the same engine
with --guesses 0. A model can also be a path below models/. Writes every answer to
results/raw/gsm8k-<tag>.json.
"""
import argparse, json, re, subprocess, time
from itertools import combinations
from math import comb

from bench_llama import ROOT

ASK = ("{q}\n\nSolve the problem step by step. End with a line of the form \"Answer: <number>\".")
CHAT = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("$", ""))
    return float(found[-1].replace(",", "")) if found else None


def generate(engine, model, prompt, tokens):
    path = ROOT / "models" / (model if model.endswith(".gguf") else f"Qwen3-{model}-Q8_0.gguf")
    if engine in ("turing-infer", "no-guessing"):
        cmd = [ROOT / "target/release/turing-infer", "-m", path, "--raw", "-t", 0, "-n", tokens,
               "-c", tokens + 624, "-p", prompt]
        cmd += ["--guesses", 0] if engine == "no-guessing" else []
    else:
        cmd = [ROOT / "third_party/llama.cpp-build-pascal/bin/llama-completion", "-m", path, "-ngl", 99,
               "-fa", "on", "--temp", 0, "-n", tokens, "-c", tokens + 624, "-no-cnv", "--no-display-prompt",
               "--no-escape", "-p", prompt]
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=True,
                       stdin=subprocess.DEVNULL)
    return r.stdout.replace("[end of text]", "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.6B", "1.7B"])
    ap.add_argument("--engines", nargs="+", choices=["turing-infer", "no-guessing", "llama.cpp"],
                    default=["turing-infer", "llama.cpp"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--skip", type=int, default=0, help="questions to leave out at the start")
    ap.add_argument("--tokens", type=int, default=400, help="longest answer")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    items = [json.loads(l) for l in open(ROOT / "data/gsm8k/test.jsonl")][a.skip : a.skip + a.n]
    out = ROOT / f"results/raw/gsm8k-{a.tag}.json"
    save = lambda: out.write_text(json.dumps({"date": time.strftime("%F %T"), "rows": rows}, indent=1))
    rows = []
    for model in a.models:
        for i, x in enumerate(items):
            want = number(x["answer"].split("####")[1])
            row = {"model": model, "index": a.skip + i, "want": want}
            for e in a.engines:
                text = generate(e, model, CHAT.format(ASK.format(q=x["question"])), a.tokens)
                row[e] = {"text": text, "ok": number(text) == want}
            rows.append(row)
            if i % 50 == 49:
                save()
        sel = [r for r in rows if r["model"] == model]
        for e in a.engines:
            print(f"{model} {e}: {sum(r[e]['ok'] for r in sel)}/{len(sel)} correct", flush=True)
        for p, q in combinations(a.engines, 2):
            same = sum(r[p]["text"] == r[q]["text"] for r in sel)
            only = [sum(r[u]["ok"] and not r[v]["ok"] for r in sel) for u, v in ((p, q), (q, p))]
            n, k = sum(only), min(only)
            pv = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0
            print(f"{model}, {p} and {q}: {same} identical answers; only {p} right {only[0]}, only {q} right "
                  f"{only[1]}, exact McNemar p = {pv:.2f}", flush=True)
    save()
    print("wrote", out)


if __name__ == "__main__":
    main()
