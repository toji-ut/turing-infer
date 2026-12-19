#!/usr/bin/env python3
"""Benchmark llama.cpp builds and settings one after another on an otherwise idle GPU.

Usage: scripts/bench_llama.py [--models 0.6B 1.7B] [--quant Q8_0] [--reps 5] [--tag NAME]
The "turing" settings need a second build in third_party/llama.cpp-build: the command in README.md with
-DCMAKE_CUDA_ARCHITECTURES=75 and without -DGGML_CUDA_FORCE_MMQ=ON.
Writes results/raw/llama-<tag>.json, with the raw llama-bench records and GPU telemetry.
"""
import argparse, json, os, platform, statistics, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDS = {"turing": "llama.cpp-build", "pascal": "llama.cpp-build-pascal"}
# name -> (build, flash attention, environment)
CONFIGS = {
    "turing-fa":          ("turing", "on", {}),
    "turing-nofa":        ("turing", "off", {}),
    "pascal-fa":          ("pascal", "on", {}),
    "pascal-nofa":        ("pascal", "off", {}),
    "turing-fa-nograph":  ("turing", "on", {"GGML_CUDA_DISABLE_GRAPHS": "1"}),
    "pascal-fa-nograph":  ("pascal", "on", {"GGML_CUDA_DISABLE_GRAPHS": "1"}),
}
FIELDS = ["clocks.sm", "clocks.mem", "power.draw", "temperature.gpu", "memory.used", "utilization.gpu"]


def model_path(model, quant):
    """"0.6B" means Qwen3-0.6B, "3.5-2B" means Qwen3.5-2B."""
    if model.startswith("3.5-"):
        return ROOT / f"models/qwen35-mtp/Qwen{model}-{quant}.gguf"
    return ROOT / f"models/Qwen3-{model}-{quant}.gguf"


def require_idle():
    for name in ("nvcc", "cicc", "ptxas", "cc1plus", "rustc"):
        if subprocess.run(["pgrep", "-x", name], stdout=subprocess.DEVNULL).returncode == 0:
            sys.exit(f"refusing to benchmark: {name} is running")
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,name", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    if out:
        sys.exit(f"refusing to benchmark: GPU in use by {out}")


class Telemetry:
    def __enter__(self):
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS),
                                   "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        self.rows = []
        self.t = threading.Thread(target=self._read)
        self.t.start()
        return self

    def _read(self):
        for line in self.p.stdout:
            try:
                self.rows.append([float(x) for x in line.split(",")])
            except ValueError:
                pass

    def __exit__(self, *exc):
        self.p.terminate()
        self.t.join()

    def summary(self):
        # Samples under load only; the process also spends time loading the model.
        busy = [r for r in self.rows if r[5] >= 50]
        out = {f: statistics.median(c) for f, c in zip(FIELDS, zip(*busy))} if busy else {}
        out["memory.used.peak"] = max((r[4] for r in self.rows), default=None)
        out["busy_samples"] = len(busy)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["0.6B", "1.7B"])
    ap.add_argument("--quant", default="Q8_0")
    built = [c for c, (b, _, _) in CONFIGS.items() if (ROOT / "third_party" / BUILDS[b]).exists()]
    ap.add_argument("--configs", nargs="+", default=built, choices=list(CONFIGS),
                    help="default: all whose llama.cpp build exists")
    ap.add_argument("--depths", default="0,2048")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()

    results = []
    for model in a.models:
        path = model_path(model, a.quant)
        for name in a.configs:
            build, fa, env = CONFIGS[name]
            require_idle()
            cmd = [str(ROOT / "third_party" / BUILDS[build] / "bin/llama-bench"), "-m", str(path),
                   "-ngl", "99", "-fa", fa, "-p", "512", "-n", "128", "-d", a.depths,
                   "-r", str(a.reps), "-o", "json"]
            with Telemetry() as t:
                r = subprocess.run(cmd, env={**os.environ, **env}, capture_output=True, text=True)
            if r.returncode:
                print(f"FAILED {model} {name}:\n{r.stderr[-2000:]}", file=sys.stderr)
                results.append({"model": model, "config": name, "error": r.stderr[-2000:]})
                continue
            recs = json.loads(r.stdout)
            results.append({"model": model, "config": name, "env": env, "cmd": cmd[1:],
                            "gpu": t.summary(), "records": recs, "stderr": r.stderr[-4000:]})
            for x in recs:
                kind = f"pp{x['n_prompt']}" if x["n_prompt"] else f"tg{x['n_gen']}"
                print(f"{model} {a.quant} {name:18} {kind:6} d={x['n_depth']:<5} "
                      f"{x['avg_ts']:9.2f} ± {x['stddev_ts']:.2f} t/s", flush=True)
            time.sleep(5)
    smi = subprocess.run(["nvidia-smi", "-q", "-d", "POWER,CLOCK"], capture_output=True, text=True).stdout
    out = ROOT / "results/raw" / f"llama-{a.tag}.json"
    text = json.dumps({"date": time.strftime("%F %T"), "kernel": platform.release(),
                       "results": results, "nvidia_smi": smi}, indent=1)
    out.write_text(text.replace(f"{ROOT}/", ""))
    print("wrote", out)


if __name__ == "__main__":
    main()
