#!/usr/bin/env bash
set -euo pipefail

cd /Users/devansh/Documents/Personal/retardGPT
mkdir -p runs/stage2_5_overnight runs/bench

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

echo "=== Starting Stage 2.5 overnight pretraining at $(date) ==="
.venv/bin/python src/train.py --config configs/stage2_5_overnight.yaml

echo "=== Starting winning sft_chaos recipe on overnight base at $(date) ==="
.venv/bin/python src/sft.py --config configs/sft_chaos_overnight.yaml

echo "=== Running benchmark on sft_chaos_overnight at $(date) ==="
.venv/bin/python src/eval_bench.py \
  --run runs/sft_chaos_overnight \
  --weights best.safetensors \
  --out runs/bench/sft_chaos_overnight.json \
  --temperature 0.7

echo "=== Comparing against preserved v1 baseline at $(date) ==="
.venv/bin/python src/eval_bench.py \
  --compare runs/bench/sft_chaos.json runs/bench/sft_chaos_overnight.json

echo "=== Overnight pipeline finished cleanly at $(date) ==="
