#!/usr/bin/env bash
set -euo pipefail

cd /Users/devansh/Documents/Personal/retardGPT
mkdir -p runs/stage2_6_cont runs/bench

export PYTHONPATH=src
export PYTHONUNBUFFERED=1

echo "=== Apples-to-apples base eval on stage2_6 val shard at $(date) ==="
.venv/bin/python -c '
import json, mlx.core as mx, mlx.nn as nn, numpy as np
from pathlib import Path
from model import ModelConfig, RetardGPT
from train import ShardDataset

val_ds = ShardDataset("data/shards_stage2_6/val.bin", 1024, seed=1337)
for run in ("runs/stage2_long", "runs/stage2_5_overnight"):
    cfg = ModelConfig(**json.loads((Path(run) / "config.json").read_text())["model"])
    m = RetardGPT(cfg)
    m.load_weights(f"{run}/best.safetensors")
    m.set_dtype(mx.bfloat16)
    m.eval()
    val_ds.rng = np.random.default_rng(1337)
    losses = []
    for _ in range(25):
        x, y = val_ds.next_batch(8)
        l = nn.losses.cross_entropy(m(x), y, reduction="mean")
        mx.eval(l)
        losses.append(float(l.item()))
    print(f"  {run}/best on stage2_6 val: {np.mean(losses):.4f}", flush=True)
'

echo "=== Starting Stage 2.6 continued pretraining at $(date) ==="
.venv/bin/python src/train.py --config configs/stage2_6_cont.yaml

echo "=== Running sft_chaos recipe on Stage 2.6 base at $(date) ==="
.venv/bin/python src/sft.py --config configs/sft_chaos_2_6.yaml

echo "=== Running sft_v5 recipe on Stage 2.6 base at $(date) ==="
.venv/bin/python src/sft.py --config configs/sft_v5_2_6.yaml

echo "=== Benchmarking both Stage 2.6 SFT runs at $(date) ==="
.venv/bin/python src/eval_bench.py --run runs/sft_chaos_2_6 --weights best.safetensors --out runs/bench/sft_chaos_2_6.json --temperature 0.7
.venv/bin/python src/eval_bench.py --run runs/sft_v5_2_6 --weights best.safetensors --out runs/bench/sft_v5_2_6.json --temperature 0.7

echo "=== Comparing against preserved v1 and Stage 2.5 runs at $(date) ==="
.venv/bin/python src/eval_bench.py --compare runs/bench/sft_chaos.json runs/bench/sft_chaos_overnight.json runs/bench/sft_chaos_2_6.json runs/bench/sft_v5_2_6.json

echo "=== Stage 2.6 pipeline finished cleanly at $(date) ==="
