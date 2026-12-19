#!/usr/bin/env python3
"""Draws docs/speed.svg, the chart in the README, from results/raw/spec-final-greedy.json.

Each engine is shown with its best of the measured settings, as in E11: harmonic mean over the prompts of
the mean speed over the rounds. Uses only the standard library.
"""
import json, statistics
from collections import defaultdict

from bench_llama import ROOT

INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
COLORS = {"turing-infer": "#257de0", "llama.cpp": "#f47230"}
LEFT, TOP, BAR, GAP, GROUP, WIDTH, SCALE = 150, 92, 22, 2, 70, 760, 1.65


def best_speeds():
    runs = json.load(open(ROOT / "results/raw/spec-final-greedy.json"))["runs"]
    speeds = defaultdict(lambda: defaultdict(list))
    for r in runs:
        speeds[r["model"], r["engine"], r["guesses"]][r["prompt"]].append(r["tokens_per_s"])
    best = {}
    for (model, engine, _), prompts in speeds.items():
        mean = statistics.harmonic_mean([statistics.mean(v) for v in prompts.values()])
        best[model, engine] = max(mean, best.get((model, engine), 0))
    return best


def bar(x, y, width, color):
    """A bar with a square start and a rounded end."""
    return (f'<path d="M{x} {y}h{width - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4h{4 - width:.1f}z" '
            f'fill="{color}"/>')


def main():
    best = best_speeds()
    models = [m for m in ("2B", "4B", "9B") if (m, "turing-infer") in best]
    engines = {"turing-infer": "turing-infer", "llama.cpp": next(e for _, e in best if e != "turing-infer")}
    height = TOP + GROUP * len(models) + 34
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" '
           f'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img">',
           "<title>Generation speed on a GTX 1660 Ti Mobile, tokens per second</title>",
           f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
           f'<text x="24" y="34" font-size="18" font-weight="600" fill="{INK}">Tokens per second on a GTX 1660 Ti Mobile</text>']
    x = 24
    for name, color in COLORS.items():
        out += [f'<rect x="{x}" y="53" width="12" height="12" rx="2" fill="{color}"/>',
                f'<text x="{x + 18}" y="64" font-size="13" fill="{MUTED}">{name}</text>']
        x += 120
    for i, model in enumerate(models):
        y = TOP + i * GROUP
        ours, theirs = (best[model, engines[e]] for e in COLORS)
        out += [f'<text x="24" y="{y + 18}" font-size="14" font-weight="600" fill="{INK}">Qwen3.5 {model}</text>',
                f'<text x="24" y="{y + 38}" font-size="13" fill="{MUTED}">{ours / theirs:.1f}× as fast</text>']
        for j, (speed, color) in enumerate(zip((ours, theirs), COLORS.values())):
            top, width = y + j * (BAR + GAP), speed * SCALE
            out += [bar(LEFT, top, width, color),
                    f'<text x="{LEFT + width + 8:.1f}" y="{top + 16}" font-size="13" fill="{INK}">{speed:.0f}</text>']
    out += [f'<text x="24" y="{height - 16}" font-size="12" fill="{MUTED}">4-bit weights, 12 chat prompts, 256 tokens '
            "each, 3 rounds. Both engines guess ahead, each with its best setting.</text>", "</svg>"]
    (ROOT / "docs/speed.svg").write_text("\n".join(out) + "\n")
    print({k: round(v, 1) for k, v in best.items()})


if __name__ == "__main__":
    main()
