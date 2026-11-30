#!/usr/bin/env bash
# Commands from Appendix A of the paper. Set the paths below, then run: bash scripts/run_benchmarks.sh
# Requires llama.cpp build b12732 (commit 62d6c8cb3) and the three GGUF files from
# Qwen/Qwen2.5-0.5B-Instruct-GGUF at revision 9217f5db79a29953eb74d5343926648285ec7e67.
set -euo pipefail

LLAMA_BENCH=./llama-bench                       # path to llama-bench
MODELS=(qwen2.5-0.5b-instruct-fp16.gguf qwen2.5-0.5b-instruct-q8_0.gguf qwen2.5-0.5b-instruct-q4_k_m.gguf)
DEPTHS=(128 2048 8192)
OUT=data/raw
mkdir -p "$OUT"

# 1) Decode benchmark: 3 repetitions, 32 generated tokens, 2 threads, CPU only.
#    GNU time (-v) also records the peak resident set size of each condition.
for MODEL in "${MODELS[@]}"; do
  for DEPTH in "${DEPTHS[@]}"; do
    /usr/bin/time -v "$LLAMA_BENCH" -m "$MODEL" -ngl 0 -t 2 -p 0 -n 32 -d "$DEPTH" \
      -b 512 -ub 512 -ctk f16 -ctv f16 -fa off -r 3 -o json \
      > "$OUT/${MODEL%.gguf}_d${DEPTH}.json" 2> "$OUT/${MODEL%.gguf}_d${DEPTH}.time.txt"
  done
done

# 2) STREAM Triad (download stream.c from https://www.cs.virginia.edu/stream/).
gcc -O3 -march=native -fopenmp -DSTREAM_ARRAY_SIZE=25000000 -DNTIMES=12 stream.c -o stream
for THREADS in 1 2 4; do
  for RUN in 1 2 3; do
    OMP_NUM_THREADS=$THREADS ./stream > "$OUT/stream_t${THREADS}_run${RUN}.txt"
  done
done
