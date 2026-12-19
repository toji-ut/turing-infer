#!/usr/bin/env python3
"""What a user of the command line sees, for this engine and llama.cpp: time from starting the
program to the first text, and generation speed with sampling and printing included.

Usage: scripts/bench_chat.py [--models 0.6B 1.7B] [--quant Q8_0] [--rounds 8] [--tag NAME]
       scripts/bench_chat.py --show results/raw/chat-NAME.json

Both engines get the same short chat prompt and the same sampling settings (temperature 0.7, top-k
20, top-p 0.8) and generate 256 tokens, ignoring the end of the answer. Times are taken by this
script from the output pipe, so they do not depend on what either program counts. Model files are in
the page cache. Engines alternate, each start is a new process, and the GPU idles 5 s before it.
"""
import argparse, json, os, statistics, subprocess, time

from bench_e2e import interval
from bench_llama import ROOT, model_path, require_idle

TOKENS = 256
PROMPT = ("<|im_start|>user\nExplain how a bicycle stays upright, in detail.<|im_end|>\n"
          "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def command(engine, path):
    if engine == "turing-infer":
        return [ROOT / "target/release/turing-infer", "-m", path, "--raw", "-p", PROMPT, "-n", TOKENS,
                "-c", 1024, "--ignore-eos", "-t", 0.7, "--top-k", 20, "--top-p", 0.8]
    return [ROOT / "third_party/llama.cpp-build-pascal/bin/llama-completion", "-m", path, "-p", PROMPT,
            "-n", TOKENS, "-c", 1024, "--ignore-eos", "--temp", 0.7, "--top-k", 20, "--top-p", 0.8,
            "--min-p", 0, "-ngl", 99, "-fa", "on", "-no-cnv", "--no-display-prompt", "--no-escape",
            "--seed", 1]


def run(engine, model, quant):
    require_idle()
    time.sleep(5)
    cmd = [str(c) for c in command(engine, model_path(model, quant))]
    start = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    stamps, text = [], b""
    while chunk := os.read(p.stdout.fileno(), 65536):
        stamps.append(time.perf_counter() - start)
        text += chunk
    assert p.wait() == 0, cmd
    # The first chunk is the first token. The last one may be a trailing newline printed at exit,
    # so the speed uses the last chunk that arrived within 50 ms of its predecessor.
    last = next(b for a, b in reversed(list(zip(stamps, stamps[1:]))) if b - a < 0.05)
    return {"engine": engine, "model": model, "first_text_s": stamps[0], "chunks": len(stamps),
            "tokens_per_s": (TOKENS - 1) / (last - stamps[0]), "text": text.decode(errors="replace")}


def show(d):
    for model in dict.fromkeys(r["model"] for r in d["runs"]):
        for key, name, unit in (("first_text_s", "start to first text", "s"),
                                ("tokens_per_s", "generation", "tokens/s")):
            v = {e: [r[key] for r in d["runs"] if (r["engine"], r["model"]) == (e, model)]
                 for e in ("llama.cpp", "turing-infer")}
            cells = "   ".join(f"{e} {m:.3f} ±{h:.3f}" if unit == "s" else f"{e} {m:.1f} ±{h:.1f}"
                               for e, x in v.items() for m, h in [interval(x)])
            m, h = interval([b / a for a, b in zip(*v.values())])
            print(f"{model} {name:20} [{unit}]  {cells}   x{m:.3f} ±{h:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.6B", "1.7B"])
    ap.add_argument("--quant", default="Q8_0")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--show")
    a = ap.parse_args()
    if a.show:
        return show(json.load(open(a.show)))
    runs = []
    for model in a.models:
        for e in ("llama.cpp", "turing-infer"):
            run(e, model, a.quant)  # fills the page cache
        for rnd in range(a.rounds):
            order = ["llama.cpp", "turing-infer"]
            for e in order if rnd % 2 == 0 else order[::-1]:
                runs.append({"round": rnd, **run(e, model, a.quant)})
    d = {"date": time.strftime("%F %T"), "quant": a.quant, "runs": runs}
    out = ROOT / f"results/raw/chat-{a.tag}.json"
    out.write_text(json.dumps(d))
    show(d)
    print("wrote", out)


if __name__ == "__main__":
    main()
