#!/usr/bin/env python3
"""Kernel breakdown of prompt processing from a tools/cupti_trace.cpp CSV.

Usage: scripts/analyze_prompt_trace.py TRACE.csv[.gz] [--runs 5]
Splits the trace at idle gaps over 1 ms and keeps the last `--runs` segments of the usual length.
"""
import argparse, collections, gzip, re, statistics, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("trace")
ap.add_argument("--runs", type=int, default=5)
a = ap.parse_args()
k = []
for line in (gzip.open if a.trace.endswith(".gz") else open)(a.trace, "rt"):
    kind, s, e, size, ck, _, name = line.rstrip("\n").split(",", 6)
    if kind == "K":
        k.append((int(s), int(e), name))
k.sort()
segs = [[k[0]]]
for prev, cur in zip(k, k[1:]):
    if cur[0] - prev[1] > 1_000_000:
        segs.append([])
    segs[-1].append(cur)
size = collections.Counter(len(s) for s in segs if len(s) > 50).most_common(1)[0][0]
segs = [s for s in segs if len(s) == size][-a.runs:]
names = sorted({x[2] for s in segs for x in s})
plain = subprocess.run(["c++filt"], input="\n".join(names), capture_output=True, text=True).stdout.split("\n")
short = {m: re.sub(r"^(static )?void ", "", p)[:110] for m, p in zip(names, plain)}
span = statistics.median(s[-1][1] - s[0][0] for s in segs)
busy = statistics.median(sum(e - b for b, e, _ in s) for s in segs)
print(f"{len(segs)} runs, {size} kernels, span {span/1e3:.0f} us, kernels busy {busy/1e3:.0f} us")
by = collections.defaultdict(lambda: [0, 0])
for s in segs:
    for b, e, n in s:
        by[short[n]][0] += 1
        by[short[n]][1] += e - b
for n, (c, t) in sorted(by.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"{t/len(segs)/1e3:9.0f} us {100*t/len(segs)/busy:5.1f}% {c/len(segs):6.0f}x  {n}")
