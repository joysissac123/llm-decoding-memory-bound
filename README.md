# Is LLM Decoding Memory-Bound? An Empirical Reproduction on Commodity Hardware

Supporting material for the research paper by Joys Issac (Student Research Challenge, Architecture of Computers, Group 1).

The study tests whether a simple memory-bandwidth model, `T = B / (W + K(d))`, predicts the decode speed of
Qwen2.5-0.5B-Instruct in three weight formats (FP16, Q8_0, Q4_K_M) at starting contexts of 128, 2,048 and 8,192 tokens,
using llama.cpp on two threads of a CPU. `B` is the STREAM Triad bandwidth, `W` the weight bytes read per token and
`K(d)` the KV-cache bytes read.

## Contents

| Path | What it holds |
|---|---|
| `data/decode_runs.csv` | Tokens per second for every timed run (paper Table 2) |
| `data/stream_runs.csv` | Best STREAM Triad bandwidth per run, in decimal GB/s (paper Table 3) |
| `data/model_constants.csv` | Weight bytes read per token and peak RSS for each format (paper Table 1) |
| `analysis/analyze.py` | Recomputes paper Table 1 and the derived numbers from the CSV files |
| `scripts/run_benchmarks.sh` | The benchmark and STREAM commands from Appendix A of the paper |
| `data/raw/` | Raw `llama-bench` JSON, GNU `time` and STREAM output of the runs |

## Reproduce the analysis

```
python analysis/analyze.py
```

This needs only Python 3 and prints the mean and sample standard deviation of each condition, the STREAM-based
reference rate, the measured share of the reference, the speedups over FP16, and the throughput drops with context length.

## Repeat the measurements

1. Build llama.cpp at build **b12732** (commit `62d6c8cb3`).
2. Download the three GGUF files from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision `9217f5db79a29953eb74d5343926648285ec7e67`.
3. Download `stream.c` from https://www.cs.virginia.edu/stream/.
4. Edit the paths at the top of `scripts/run_benchmarks.sh` and run `bash scripts/run_benchmarks.sh`.
5. Put the new decode rates and STREAM results into the CSV files and run `analysis/analyze.py`.

For the weight bytes, read the stored size of `token_embd.weight` with `GGUFReader` and subtract it from the
`model_size` in the benchmark JSON (see Appendix A of the paper).

## Data notes

- The CSV files contain the per-run values as printed in the paper (two decimals). Recomputing from these rounded values can
  differ from the paper's Table 1 in the last digit (for example 18.25 instead of 18.26 tokens/s for Q8_0 at 8,192 tokens).
- The measurements come from a hosted Linux system (nine logical CPUs, AMD EPYC 9V74, about 9.7 GiB RAM), not from a laptop.
  A laptop replication is described in the paper as future work.

## AI use

AI tools were used for this project. See the declaration in the paper for details.
