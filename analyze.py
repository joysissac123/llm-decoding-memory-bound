"""Recompute Table 1 and the derived figures of the paper from the CSV files.

Usage:  python analysis/analyze.py
Only the Python standard library is needed.
"""
import csv, statistics as st
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# Qwen2.5-0.5B-Instruct: 24 layers, 2 KV heads, head dim 64, FP16 cache (2 bytes)
L, H_KV, D, S = 24, 2, 64, 2
KV_BYTES_PER_POSITION = 2 * L * H_KV * D * S      # = 12,288 bytes
TIMED_STEPS = 32
MIDPOINT = (TIMED_STEPS - 1) / 2                  # = 15.5 positions

def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))

# STREAM reference: median of three runs at two threads, decimal GB/s -> bytes/s
stream = defaultdict(list)
for r in read("stream_runs.csv"):
    stream[int(r["threads"])].append(float(r["triad_gb_per_s"]))
B = st.median(stream[2]) * 1e9

# decode rates
rates = defaultdict(list)
for r in read("decode_runs.csv"):
    rates[(r["format"], int(r["start_depth"]))].append(float(r["tokens_per_second"]))

consts = {r["format"]: r for r in read("model_constants.csv")}
formats, depths = ["FP16", "Q8_0", "Q4_K_M"], [128, 2048, 8192]

def ref_rate(fmt, depth):
    w = float(consts[fmt]["weight_bytes_per_token_MB"]) * 1e6
    k = KV_BYTES_PER_POSITION * (depth + MIDPOINT)
    return B / (w + k)

print("STREAM medians (GB/s): " + ", ".join(f"{t} thr = {st.median(v):.2f}" for t, v in sorted(stream.items())))
print(f"B = {B/1e9:.2f} GB/s\n")
print(f"{'Format':8}{'Depth':>7}{'Rate (tok/s)':>16}{'Peak RSS':>10}{'Ref':>9}{'Rate/ref':>10}")
means = {}
for f in formats:
    for d in depths:
        v = rates[(f, d)]
        m, sd = st.mean(v), st.stdev(v)
        means[(f, d)] = m
        ref = ref_rate(f, d)
        rss = consts[f][f"peak_rss_MiB_depth_{d}"]
        print(f"{f:8}{d:>7}{m:>9.2f} ± {sd:<5.2f}{int(rss):>10,}{ref:>9.2f}{100*m/ref:>9.1f}%")

print("\nSpeedup over FP16 at 128 tokens (measured vs predicted):")
for f in ["Q8_0", "Q4_K_M"]:
    print(f"  {f}: {means[(f,128)]/means[('FP16',128)]:.2f}x measured, {ref_rate(f,128)/ref_rate('FP16',128):.2f}x predicted")

print("\nThroughput drop from 128 to 8,192 tokens (measured vs predicted from cache reads):")
for f in formats:
    meas = 100 * (1 - means[(f, 8192)] / means[(f, 128)])
    pred = 100 * (1 - ref_rate(f, 8192) / ref_rate(f, 128))
    print(f"  {f}: {meas:.1f}% measured, {pred:.1f}% predicted")
