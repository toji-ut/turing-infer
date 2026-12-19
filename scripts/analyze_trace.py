#!/usr/bin/env python3
"""Break steady-state decode steps of a tools/cupti_trace.cpp CSV into kernels, gaps and copies.

Usage: scripts/analyze_trace.py TRACE.csv[.gz] [--kernels N]
A step runs from the end of one logits copy (the largest repeated device-to-host copy) to the next.
"""
import argparse, collections, gzip, re, statistics, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--kernels", type=int, default=14)
a = ap.parse_args()

kern, d2h = [], []
for line in (gzip.open if a.trace.endswith(".gz") else open)(a.trace, "rt"):
    kind, s, e, size, ck, _, name = line.rstrip("\n").split(",", 6)
    if kind == "K":
        kern.append((int(s), int(e), name))
    elif ck == "2":
        d2h.append((int(s), int(e), int(size)))
kern.sort()
d2h.sort()
size = collections.Counter(c[2] for c in d2h if c[2] > 100_000).most_common(1)[0][0]
ends = [c for c in d2h if c[2] == size]
ends = ends[len(ends) // 4:]  # skip warm-up and graph capture

mangled = sorted({k[2] for k in kern})
plain = subprocess.run(["c++filt"], input="\n".join(mangled), capture_output=True, text=True).stdout.split("\n")
short = {m: re.sub(r"^(static )?void ", "", p)[:100] for m, p in zip(mangled, plain)}

cols = collections.defaultdict(list)
by = collections.defaultdict(lambda: [0, 0])
i = 0
for x, y in zip(ends, ends[1:]):
    while i < len(kern) and kern[i][0] < x[1]:
        i += 1
    ks = []
    while i < len(kern) and kern[i][0] < y[0]:
        ks.append(kern[i])
        i += 1
    busy = sum(e - s for s, e, _ in ks)
    span = ks[-1][1] - ks[0][0]
    cols["step"].append(y[1] - x[1])
    cols["kernels busy"].append(busy)
    cols["gaps between kernels"].append(span - busy)
    cols["logits copy"].append(y[1] - y[0])
    cols["host and other"].append(y[1] - x[1] - span - (y[1] - y[0]))
    cols["n"].append(len(ks))
    for s, e, n in ks:
        by[short[n]][0] += 1
        by[short[n]][1] += e - s
steps = len(cols["n"])
print(f"{steps} steps, {statistics.median(cols['n']):.0f} kernels per step, logits copy {size} bytes")
print(" | ".join(f"{k} {statistics.median(v) / 1e3:.0f} us" for k, v in cols.items() if k != "n"))
for name, (c, t) in sorted(by.items(), key=lambda kv: -kv[1][1])[: a.kernels]:
    print(f"{t / steps / 1e3:8.1f} us/step {c / steps:6.1f}x {t / c / 1e3:7.2f} us  {name}")
