#!/usr/bin/env python3
"""What each decode optimization contributes.

Usage: scripts/ablation.py [--models 0.6B 1.7B] [--rounds 5] [--reps 3] [--tag NAME]
       scripts/ablation.py --show results/raw/ablation-NAME.json

Leave-one-out: the full engine with one optimization removed. Cumulative: all removed, then added
one by one in the order align, merge, fuse, split, graph. Every variant runs once per round in its
own process, and the order rotates. tests/ablation.rs checks that the variants compute the same.
  align  weights and scales in separate aligned arrays, instead of GGUF's 34-byte blocks
  merge  q, k, v and gate, up as single mat-vecs
  fuse   norm, quantization, SwiGLU and residual inside the mat-vec kernels
  split  up to 8 blocks per KV head in attention, instead of 1
  graph  one CUDA graph per step, instead of one launch call per kernel
Writes results/raw/ablation-<tag>.json.
"""
import argparse, json, platform, statistics, subprocess, time

from bench_e2e import OURS, interval
from bench_llama import FIELDS, ROOT, Telemetry, require_idle

ALL = ["align", "merge", "fuse", "split", "graph"]
VARIANTS = [()] + [(o,) for o in ALL] + [tuple(ALL[i:]) for i in range(4)]
TESTS = ["tg128", "tg128@2048"]


def run(model, off, reps):
    require_idle()
    cmd = [OURS, ROOT / f"models/Qwen3-{model}-Q8_0.gguf", *TESTS, "--reps", reps]
    for o in off:
        cmd += ["--off", o]
    with Telemetry() as t:
        out = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, check=True).stdout
    time.sleep(3)
    res = [json.loads(l) for l in out.splitlines()]
    return {"model": model, "off": list(off), "kernels": res[0]["kernels_per_step"],
            "samples": {r["test"]: r["tokens_per_s"] for r in res},
            "telemetry_busy": [r for r in t.rows if r[5] >= 50]}


def show(d):
    for model in dict.fromkeys(r["model"] for r in d["runs"]):
        for test in TESTS:
            def ms(off):
                return [1e3 / statistics.mean(r["samples"][test]) for r in d["runs"]
                        if r["model"] == model and r["off"] == list(off)]
            base = ms(())
            print(f"\n{model} {test}: full engine {interval(base)[0]:.3f} ms per token")
            for off in VARIANTS[1:]:
                m, h = interval([a - b for a, b in zip(ms(off), base)])
                k = next(r["kernels"] for r in d["runs"] if r["off"] == list(off) and r["model"] == model)
                print(f"  without {'+'.join(off):30} {k:4} kernels  {m:+7.3f} ±{h:.3f} ms  "
                      f"{100 * m / interval(base)[0]:+6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.6B", "1.7B"])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--show")
    a = ap.parse_args()
    if a.show:
        return show(json.load(open(a.show)))
    runs = []
    for rnd in range(a.rounds):
        for model in a.models:
            k = 2 * rnd % len(VARIANTS)
            for off in VARIANTS[k:] + VARIANTS[:k]:
                runs.append({"round": rnd, **run(model, off, a.reps)})
        print(f"round {rnd + 1}/{a.rounds} done", flush=True)
    d = {"date": time.strftime("%F %T"), "kernel": platform.release(), "telemetry_fields": FIELDS,
         "runs": runs}
    out = ROOT / f"results/raw/ablation-{a.tag}.json"
    out.write_text(json.dumps(d))
    show(d)
    print("wrote", out)


if __name__ == "__main__":
    main()
