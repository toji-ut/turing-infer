#!/usr/bin/env python3
"""Generation and prompt speed of Magnitude 0.3.36 against this engine, on the prompts of
bench_spec.py.

Usage: scripts/bench_magnitude.py --models 4B [--drafters none built-in dflash] [--prompts held-out|long]
           [--budgets 60 1800] [--rounds 3] [--temp 0] [--tag NAME]
       scripts/bench_magnitude.py --show results/raw/magnitude-NAME.json

Magnitude runs in a sandbox (bwrap) without network that only sees its own folder and the models.
Setup, in third_party/magnitude-0.3.36:
  - engine/: magnitude-icn-base-linux-x64-gnu.tar.gz from the release @magnitudedev/cli@0.3.36 on GitHub,
    unpacked (sha256 56fdfa5014f29127e75c5999bee06b3fb2354575073b8c4054ec9c5d9a0b566e)
  - engine/installation.json: {"schemaVersion": 1, "nativeBuild": "0.1.0+src.7c0ecf91e911f173f971c2e6"}
  - home/store and home/cache: empty folders
  - models/qwen35-mtp-2d: the files of models/qwen35-mtp, copied with trim_gguf_dims.py
  - models/dflash: Qwen3.5-4B-DFlash-Q8_0.gguf from huggingface.co/magnitudedev/Qwen3.5-4B-DFlash-GGUF

So both engines get the same weights, and a context of 4096 tokens. Prompts are token-identical and
generate 256 tokens, ignoring the end of the answer. Each engine reports its own times; the order
alternates between rounds.

When Magnitude first loads a model with a drafter, it tunes its kernels and stores the result. The
release stops after 60 seconds, which is not enough on this GPU to try alternatives for most kernels,
and cannot be told otherwise. Budget 60 is that release. Any other budget uses the engine's own program,
built by build_magnitude.sh from the source of the same version, with --tuning-budget.
"""
import argparse, json, os, statistics, subprocess, sys, time, urllib.error, urllib.request
from collections import defaultdict
from types import SimpleNamespace

from bench_llama import ROOT, Telemetry, require_idle
from bench_spec import HELD_OUT, TOKENS, ours

M, SRC = ROOT / "third_party/magnitude-0.3.36", ROOT / "third_party/magnitude-src"
METHODS = {"none": "plain", "built-in": "mtp", "dflash": "dflash"}
MODELS, DFLASH = ROOT / "models/qwen35-mtp-2d", ROOT / "models/dflash"
URL = "http://127.0.0.1:8080"
DRAFTERS = {
    "none": {"_tag": "None"},
    "built-in": {"_tag": "Reference", "reference": {"_tag": "Embedded"}},
    "dflash": {"_tag": "Reference", "reference": {"_tag": "Local", "path": str(DFLASH / "Qwen3.5-4B-DFlash-Q8_0.gguf")}},
}


def long_prompts():
    text = (ROOT / "data/wikitext/wikitext-2-raw/wiki.test.raw").read_text()
    return {f"long{n}": "Summarize this text.\n\n" + text[5000:5000 + n] for n in (2000, 8000)}


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"}, method=method)
    try:
        return json.loads(urllib.request.urlopen(req, timeout=900).read() or b"null")
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.code} {e.read().decode()[:1000]}")


def wait_for_server(p, seconds):
    """Waits until /health answers and returns its content."""
    for _ in range(int(seconds * 2)):
        try:
            return json.loads(urllib.request.urlopen(URL + "/health", timeout=2).read())
        except (OSError, ValueError):
            if p.poll() is not None:
                sys.exit("engine stopped: " + (M / "home/engine.log").read_text()[-1500:])
            time.sleep(0.5)
    sys.exit("engine did not start")


def release(a, start):
    """Starts the released service and loads the model. Returns the process and the model's name."""
    p = start([M / "engine/bin/magnitude-inference", "serve", "--bind", "127.0.0.1:8080", "--installation",
               M / "engine/installation.json", "--model-store", M / "home/store", "--cache-root",
               M / "home/cache", "--model-idle-timeout-minutes", "never"])
    wait_for_server(p, 120)
    roots = [{"kind": "Folder", "path": str(d), "enabled": True} for d in (MODELS, DFLASH)]
    conf = {"roots": roots, "added": [], "hidden": [], "drafters": [], "contexts": []}
    path, name = "/api/v1/local-models/configuration", f"/Qwen3.5-{a.models[0]}-Q4_0.gguf"
    call("PUT", path, conf)
    for _ in range(60):
        found = [m["modelId"] for m in call("GET", "/api/v1/local-models")["models"]
                 if m["files"][0]["path"].endswith(name)]
        if found:
            break
        time.sleep(1)
    model = found[0]
    conf["drafters"] = [{"modelId": model, "drafter": DRAFTERS[a.drafters[0]]}]
    conf["contexts"] = [{"modelId": model, "context": {"_tag": "Fixed", "tokens": 4096}}]
    call("PUT", path, conf)
    for _ in range(1500):
        state = call("POST", "/api/v1/instances", {"modelId": model})["lifecycle"]
        if state["_tag"] == "Ready":
            assert state["device"]["backend"] == "vulkan"
            return p, model
        if "ail" in state["_tag"]:
            break
        time.sleep(1)
    sys.exit(json.dumps(state)[:1500])


def built(a, start):
    """The same for the engine built from source, with a longer tuning budget."""
    cmd = [SRC / "target/release/magnitude-engine", "--model", MODELS / f"Qwen3.5-{a.models[0]}-Q4_0.gguf",
           "--no-projector", "--host", "127.0.0.1", "--port", 8080, "--served-model", "model",
           "--context-tokens", 4096, "--device", "vulkan", "--cache-dir", M / "home/cache-built",
           "--method", METHODS[a.drafters[0]], "--tuning-budget", a.budgets[0]]
    if a.drafters[0] == "dflash":
        cmd += ["--draft", DFLASH / "Qwen3.5-4B-DFlash-Q8_0.gguf"]
    p = start(cmd)
    health = wait_for_server(p, a.budgets[0] + 900)
    assert health["drafting"]["method"] == METHODS[a.drafters[0]], health
    return p, "model"


def inside(a):
    """The part in the sandbox: one server, one model, one drafter, all prompts."""
    env = {**os.environ, "LD_LIBRARY_PATH": str(M / "engine/runtime")}
    processes = []

    def start(cmd):
        with open(M / "home/engine.log", "w") as log:
            processes.append(subprocess.Popen([str(c) for c in cmd], stdout=log, stderr=log, env=env))
        return processes[0]

    begin = time.time()
    try:
        p, model = (release if a.budgets[0] == 60 else built)(a, start)
        load = time.time() - begin
        # One answer before measuring: the first one is slower.
        for prompt, text in [("warm-up", "Say hello."), *a.texts.items()]:
            r = call("POST", "/v1/chat/completions", {
                "model": model, "messages": [{"role": "user", "content": text}], "max_tokens": TOKENS,
                "temperature": a.temp, "top_k": 20, "top_p": 0.8, "seed": 1, "cache_prompt": False,
                "ignore_eos": True, "enable_thinking": False})
            t = r["timings"]
            if prompt != "warm-up":
                print(json.dumps({
                    "prompt": prompt, "tokens_per_s": (t["predicted_n"] - 1) / t["predicted_ms"] * 1e3,
                    "guessed": t.get("draft_n", 0), "right": t.get("draft_n_accepted", 0),
                    "prompt_tokens": t["prompt_n"], "first_token_ms": t["time_to_first_token_ms"],
                    "load_s": load, "text": r["choices"][0]["message"]["content"]}), flush=True)
    finally:
        for p in processes:
            p.terminate()
            p.wait()


def magnitude(model, drafter, budget, a):
    box = ["bwrap", "--ro-bind", "/", "/", "--tmpfs", "/home", "--tmpfs", "/run/user", "--tmpfs", "/tmp",
           "--dev-bind", "/dev", "/dev", "--proc", "/proc", "--bind", M, M, "--setenv", "HOME", M / "home"]
    for d in (MODELS, DFLASH, ROOT / "scripts", ROOT / "data/wikitext"):
        box += ["--ro-bind", d, d]
    if SRC.exists():
        box += ["--ro-bind", SRC, SRC]
    box += ["--unshare-net", "--unshare-pid", "--die-with-parent", "python3", ROOT / "scripts/bench_magnitude.py",
            "--inside", "--models", model, "--drafters", drafter, "--budgets", budget, "--prompts", a.prompts, "--temp", a.temp]
    r = subprocess.run([ROOT / "scripts/capped.sh", *map(str, box)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return [json.loads(l) for l in r.stdout.splitlines()]


def show(d):
    rows = defaultdict(list)
    for r in d["runs"]:
        rows[r["model"], r["engine"], r["setup"]].append(r)
    for (model, engine, setup), runs in rows.items():
        mean = lambda key: {p: statistics.mean(r[key] for r in runs if r["prompt"] == p)
                            for p in dict.fromkeys(r["prompt"] for r in runs)}
        speed, first = mean("tokens_per_s"), mean("first_token_ms")
        per_round = [statistics.harmonic_mean([r["tokens_per_s"] for r in runs if r["round"] == i])
                     for i in sorted({r["round"] for r in runs})]
        guessed, right = sum(r["guessed"] for r in runs), sum(r["right"] for r in runs)
        print(f"{model} {engine:12} {setup:16} {statistics.harmonic_mean(speed.values()):6.1f} tokens/s "
              f"(rounds {min(per_round):.1f}-{max(per_round):.1f}), {right}/{guessed} guesses right, "
              f"{max(r['gpu']['memory.used.peak'] for r in runs):.0f} MiB, {runs[0]['gpu'].get('clocks.sm')} MHz | "
              + " ".join(f"{p} {v:.0f}" for p, v in speed.items()) + " | first token ms "
              + " ".join(f"{p} {v:.0f}" for p, v in first.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["4B"])
    ap.add_argument("--drafters", nargs="+", choices=DRAFTERS, default=["none", "built-in"])
    ap.add_argument("--budgets", nargs="+", type=int, default=[60], help="seconds of tuning; 60 is the release")
    ap.add_argument("--prompts", choices=["held-out", "long"], default="held-out")
    ap.add_argument("--temp", type=float, default=0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", default=time.strftime("%Y%m%d-%H%M%S"))
    ap.add_argument("--show")
    ap.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.show:
        return show(json.load(open(a.show)))
    a.texts = HELD_OUT if a.prompts == "held-out" else long_prompts()
    if a.inside:
        return inside(a)
    out, runs, failed = ROOT / "results/raw" / f"magnitude-{a.tag}.json", [], []
    mine = SimpleNamespace(temp=a.temp, vocab=0)
    for i in range(a.rounds):
        for model in a.models:
            file = ROOT / f"models/qwen35-mtp/Qwen3.5-{model}-Q4_0.gguf"
            configs = [("Magnitude", d, b) for b in a.budgets for d in a.drafters if d != "dflash" or model == "4B"]
            configs += [("turing-infer", 0, None), ("turing-infer", 7.4, None)]
            for engine, setup, budget in configs if i % 2 == 0 else configs[::-1]:
                require_idle()
                time.sleep(3)
                with Telemetry() as t:
                    if engine == "Magnitude":
                        try:
                            part = magnitude(model, setup, budget, a)
                        except RuntimeError as e:
                            part = []
                            failed.append({"model": model, "setup": f"{setup}, {budget} s", "round": i, "error": str(e)})
                            print(f"{model} {setup}, {budget} s failed: {str(e)[-600:]}", flush=True)
                    else:
                        part = list(ours(file, setup, mine, a.texts))
                gpu = t.summary()
                runs += [{"model": model, "engine": engine, "setup": f"{setup}" + (f", {budget} s" if budget else ""), "round": i, "gpu": gpu, **r} for r in part]
                out.write_text(json.dumps({"date": time.strftime("%F %T"), "args": {**vars(a), "texts": None}, "failed": failed, "runs": runs}))
        print(f"round {i + 1}/{a.rounds} done", flush=True)
    show({"runs": runs})
    print("wrote", out)


if __name__ == "__main__":
    main()
