#!/usr/bin/env python3
"""Generation speed with speculative decoding (multi-token prediction) for this engine and
llama.cpp's server, on real chat prompts.

Usage: scripts/bench_spec.py --models 9B [--quant Q4_0] [--engines turing-infer llama.cpp]
           [--guesses 0 7.4 llama.cpp:2] [--prompts held-out|tuning] [--temp 0] [--rounds 2] [--vocab N] [--tag NAME]
       scripts/bench_spec.py --show results/raw/spec-NAME.json

Both engines get the same file (models/qwen35-mtp), the same token-identical prompts and settings,
and generate 256 tokens, ignoring the end of the answer. Speed is the time from the first generated
token to the last, as measured inside each program. The engines' texts can differ by rounding, so
each prompt's acceptance rate is stored too. One engine uses the GPU at a time, and each
configuration is a new process; for this engine each prompt is too, which leaves the GPU cooler, and
--fresh does the same for llama.cpp. Order alternates between rounds.
"""
import argparse, json, socket, statistics, subprocess, sys, time, urllib.request
from collections import defaultdict

from bench_llama import ROOT, Telemetry, require_idle

TOKENS, CTX = 256, 4096
# The defaults of this engine's --confidence and --guess-vocab were chosen on TUNING only.
TUNING = {
    "explain": "Explain how a bicycle stays upright, in detail.",
    "story": "Write a short story about a lighthouse keeper who finds a strange letter.",
    "code": "Write a Python class for a binary search tree with insert, delete, search and in-order "
            "traversal. Include type hints and docstrings.",
    "math": "A train leaves at 9:40 and travels 210 km at 84 km/h, then waits 15 minutes and travels "
            "another 96 km at 64 km/h. When does it arrive? Show every step.",
    "edit": "Rewrite this code with clearer names and comments:\n\ndef f(a, b):\n    r = []\n    i = j = 0"
            "\n    while i < len(a) and j < len(b):\n        if a[i] < b[j]:\n            r.append(a[i])\n"
            "            i += 1\n        else:\n            r.append(b[j])\n            j += 1\n"
            "    return r + a[i:] + b[j:]",
    "german": "Erkläre einem Anfänger, wie eine Wärmepumpe funktioniert und wann sie sich lohnt.",
}
HELD_OUT = {
    "sky": "Why is the sky blue, and why are sunsets red?",
    "letter": "Write a polite email to a landlord asking for a broken heater to be repaired this week.",
    "poem": "Write a poem about the first snow in a big city.",
    "rust": "Write a Rust function that parses a string like '3h15m20s' into seconds, with error handling "
            "and unit tests.",
    "sql": "Given tables customers(id, name, city) and orders(id, customer_id, total, created_at), write SQL "
           "queries for the top 5 customers by revenue in 2024, and for customers without any orders. "
           "Explain both.",
    "javascript": "Write a JavaScript function that debounces another function, and show how to use it for a "
                  "search box.",
    "algebra": "Solve the system 3x + 2y = 16 and 5x - y = 9. Show every step and check the result.",
    "probability": "A bag holds 5 red, 4 blue and 3 green marbles. Two are drawn without replacement. What is "
                   "the probability that both have the same colour?",
    "compare": "Compare solar, wind and nuclear power in a table with cost, reliability and land use, then "
               "summarize it.",
    "history": "Summarize the causes of the First World War in about 200 words.",
    "recipe": "Give me a recipe for vegetable lasagne for four people, with quantities and times.",
    "spanish": "Explica qué es la inflación y cómo afecta a los ahorros de una familia.",
}


def chat(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def ours(path, guesses, a, prompts):
    for name, text in prompts.items():
        cmd = [ROOT / "target/release/turing-infer", "-m", path, "--raw", "-p", chat(text), "-n", TOKENS,
               "-c", CTX, "--ignore-eos", "-t", a.temp, "--top-k", 20, "--top-p", 0.8, "--json",
               "--guesses", int(guesses)]
        cmd += ["--confidence", round(guesses % 1, 2)] + (["--guess-vocab", a.vocab] if a.vocab else [])
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=True)
        s = json.loads(r.stderr.strip().splitlines()[-1])
        yield {"prompt": name, "tokens_per_s": s["decode_tokens_per_s"], "guessed": s["guessed_tokens"],
               "right": s["right_guesses"], "first_token_ms": s["first_token_ms"], "text": r.stdout}


def theirs(path, guesses, a, prompts):
    if a.fresh and len(prompts) > 1:
        for name, text in prompts.items():
            yield from theirs(path, guesses, a, {name: text})
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [ROOT / "third_party/llama.cpp-build-pascal/bin/llama-server", "-m", path, "-ngl", 99, "-fa", "on",
           "-c", CTX, "--parallel", 1, "--host", "127.0.0.1", "--port", port, "--no-webui"]
    if guesses:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", int(guesses),
                "--spec-draft-p-min", round(guesses % 1, 2)]
    with open(ROOT / "target/llama-server.log", "w") as log:
        p = subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=log)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(600):
            try:
                if urllib.request.urlopen(url + "/health", timeout=2).status == 200:
                    break
            except OSError:
                pass
            if p.poll() is not None:
                sys.exit("llama-server stopped; see target/llama-server.log")
            time.sleep(0.2)
        for name, text in prompts.items():
            body = {"prompt": chat(text), "n_predict": TOKENS, "temperature": a.temp, "top_k": 20,
                    "top_p": 0.8, "min_p": 0, "ignore_eos": True, "cache_prompt": False, "seed": 1}
            req = urllib.request.Request(url + "/completion", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(req, timeout=600))
            t = d["timings"]
            yield {"prompt": name, "tokens_per_s": (t["predicted_n"] - 1) / t["predicted_ms"] * 1e3,
                   "guessed": t.get("draft_n", 0), "right": t.get("draft_n_accepted", 0),
                   "first_token_ms": t["prompt_ms"], "text": d["content"], "timings": t}
    finally:
        p.terminate()
        p.wait()


def show(d):
    rows = defaultdict(list)
    for r in d["runs"]:
        rows[r["model"], r["engine"], r["guesses"]].append(r)
    for (model, engine, guesses), runs in rows.items():
        per = defaultdict(list)
        for r in runs:
            per[r["prompt"]].append(r["tokens_per_s"])
        # Every prompt counts the same amount of text, hence the harmonic mean.
        total = statistics.harmonic_mean([statistics.mean(v) for v in per.values()])
        guessed, right = sum(r["guessed"] for r in runs), sum(r["right"] for r in runs)
        cells = " ".join(f"{k} {statistics.mean(v):.1f}" for k, v in per.items())
        print(f"{model} {engine:12} guesses {guesses:g}: {total:6.1f} tokens/s, "
              f"{right / guessed if guessed else 0:4.0%} right, {runs[0]['gpu']['memory.used.peak']:.0f} MiB | {cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["9B"])
    ap.add_argument("--quant", default="Q4_0")
    ap.add_argument("--engines", nargs="+", default=["turing-infer", "llama.cpp"])
    ap.add_argument("--guesses", nargs="+", default=["0", "7.4", "llama.cpp:1", "llama.cpp:2", "llama.cpp:3"],
                    help="most guesses per step, and after the point the lowest confidence to go on. "
                         "ENGINE:N is for one engine only")
    ap.add_argument("--temp", type=float, default=0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--prompts", choices=["tuning", "held-out"], default="held-out")
    ap.add_argument("--fresh", action="store_true", help="a new llama-server for every prompt, like our CLI")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--show")
    a = ap.parse_args()
    if a.show:
        return show(json.load(open(a.show)))
    a.prompts = {"tuning": TUNING, "held-out": HELD_OUT}[a.prompts]
    out, runs = ROOT / "results/raw" / f"spec-{a.tag}.json", []
    configs = [(e, float(g.split(":")[-1])) for g in a.guesses for e in a.engines
               if ":" not in g or g.startswith(e + ":")]
    for i in range(a.rounds):
        for model in a.models:
            path = ROOT / f"models/qwen35-mtp/Qwen3.5-{model}-{a.quant}.gguf"
            for engine, guesses in configs if i % 2 == 0 else configs[::-1]:
                require_idle()
                time.sleep(3)
                with Telemetry() as t:
                    part = list((ours if engine == "turing-infer" else theirs)(path, guesses, a, a.prompts))
                gpu = t.summary()
                runs += [{"model": model, "engine": engine, "guesses": guesses, "round": i, "gpu": gpu, **r}
                         for r in part]
                out.write_text(json.dumps({"date": time.strftime("%F %T"), "args": vars(a), "runs": runs}))
        print(f"round {i + 1}/{a.rounds} done", flush=True)
    show({"runs": runs})
    print("wrote", out)


if __name__ == "__main__":
    main()
