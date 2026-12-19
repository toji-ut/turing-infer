#!/usr/bin/env python3
"""End-to-end speed comparison with llama.cpp's best build (Pascal paths, flash attention, graphs).

Usage: scripts/bench_e2e.py [--models 0.6B 1.7B] [--quant Q8_0] [--rounds 5] [--reps N] [--tag NAME]
       scripts/bench_e2e.py --show results/raw/e2e-NAME.json

Every test runs in its own process. Within a round the engines alternate, and their order flips from
round to round. Both get random tokens, batch size 1 and the same context size. Records clocks,
power, temperature and memory every 100 ms. Writes results/raw/e2e-<tag>.json.
"""
import argparse, json, math, platform, statistics, subprocess, time

from bench_llama import FIELDS, ROOT, Telemetry, model_path, require_idle

LLAMA = ROOT / "third_party/llama.cpp-build-pascal/bin/llama-bench"
OURS = ROOT / "target/release/bench"
TESTS = ["pp8", "pp32", "pp64", "pp128", "pp160", "pp512", "pp2048", "pp512@2048", "tg128", "tg128@512", "tg128@2048", "pg512+128"]
# Repetitions per process: enough for the clocks to settle and for telemetry to catch short tests.
REPS = {"pp8": 200, "pp16": 150, "pp32": 120, "pp64": 100, "pp96": 80, "pp128": 120, "pp160": 100, "pp512": 40, "pp2048": 10, "pp512@2048": 10}
# Two-sided 95% Student t quantiles by degrees of freedom.
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}


def command(engine, model, quant, test, reps):
    path = model_path(model, quant)
    if engine == "turing-infer":
        return [OURS, path, test, "--reps", reps]
    name, _, depth = test.partition("@")
    cmd = [LLAMA, "-m", path, "-ngl", 99, "-fa", "on", "-d", depth or 0, "-r", reps, "-o", "json"]
    if name.startswith("pg"):
        return cmd + ["-p", 0, "-n", 0, "-pg", name[2:].replace("+", ",")]
    return cmd + (["-p", name[2:], "-n", 0] if name.startswith("pp") else ["-p", 0, "-n", name[2:]])


def run(engine, model, quant, test, reps):
    require_idle()
    with Telemetry() as t:
        out = subprocess.run([str(c) for c in command(engine, model, quant, test, reps)],
                             capture_output=True, text=True, check=True).stdout
    if engine == "turing-infer":
        samples = json.loads(out)["tokens_per_s"]
    else:
        (rec,) = json.loads(out)
        samples = rec["samples_ts"]
    busy = [r for r in t.rows if r[5] >= 50]
    time.sleep(3)
    return {"engine": engine, "model": model, "test": test, "samples": samples,
            "telemetry_busy": busy, "peak_mib": max(r[4] for r in t.rows)}


def interval(v):
    """Mean and 95% confidence half-width, treating rounds as the independent unit."""
    n = len(v)
    half = T95.get(n - 1, 2.0) * statistics.stdev(v) / math.sqrt(n) if n > 1 else float("nan")
    return statistics.mean(v), half


def show(d):
    runs = d["runs"]
    for model, test in dict.fromkeys((r["model"], r["test"]) for r in runs):
        sel = {e: [r for r in runs if (r["engine"], r["model"], r["test"]) == (e, model, test)]
               for e in ("llama.cpp", "turing-infer")}
        means = {e: [statistics.mean(r["samples"]) for r in v] for e, v in sel.items()}
        ratio = interval([b / a for a, b in zip(means["llama.cpp"], means["turing-infer"])])
        line = f"{model} {test:11}"
        for e, v in sel.items():
            m, h = interval(means[e])
            rows = [x for r in v for x in r["telemetry_busy"]]
            clock = statistics.median(x[0] for x in rows) if rows else float("nan")
            watts = statistics.median(x[2] for x in rows) if rows else float("nan")
            all_s = [s for r in v for s in r["samples"]]
            n = sum(int(x) for x in test[2:].partition("@")[0].split("+"))
            ttft = f" {n / m * 1e3:6.1f} ms" if test.startswith("pp") else ""
            line += (f" | {e}: {m:7.1f} ±{h:5.1f} [{min(all_s):.0f}-{max(all_s):.0f}]{ttft} "
                     f"{clock:.0f} MHz {watts:.0f} W {max(r['peak_mib'] for r in v):.0f} MiB")
        print(line + f" | x{ratio[0]:.3f} ±{ratio[1]:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.6B", "1.7B"])
    ap.add_argument("--tests", nargs="+", default=TESTS)
    ap.add_argument("--quant", default="Q8_0", help="end of the model file name")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, help="override the repetitions of every test")
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--show")
    a = ap.parse_args()
    if a.show:
        return show(json.load(open(a.show)))
    runs = []
    for rnd in range(a.rounds):
        for model in a.models:
            for test in a.tests:
                order = ["llama.cpp", "turing-infer"]
                for engine in order if rnd % 2 == 0 else order[::-1]:
                    runs.append({"round": rnd, **run(engine, model, a.quant, test, a.reps or REPS.get(test, 4))})
        print(f"round {rnd + 1}/{a.rounds} done", flush=True)
    d = {"date": time.strftime("%F %T"), "kernel": platform.release(), "telemetry_fields": FIELDS,
         "quant": a.quant, "runs": runs}
    out = ROOT / f"results/raw/e2e-{a.tag}.json"
    out.write_text(json.dumps(d))
    show(d)
    print("wrote", out)


if __name__ == "__main__":
    main()
