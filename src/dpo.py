"""Lightweight MLX DPO trainer for preference pairs.

Reads JSONL rows of the form:
  {"messages": [{"role": "user", "content": "..."}], "chosen": "...", "rejected": "..."}

Precomputes reference log-probabilities once so only one model stays in memory.
"""

import argparse
import json
import math
from pathlib import Path
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import yaml

from model import ModelConfig, RetardGPT, count_parameters
from tokenizer import load_tokenizer


def encode_pair(messages: list[dict], response: str, tokenizer, max_seq_len: int) -> tuple[list[int], list[int], list[int]]:
    prompt_parts = []
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if not content:
            continue
        if role == "user":
            prompt_parts.append(f"<|user|>\n{content}\n")
        else:
            prompt_parts.append(f"<|assistant|>\n{content}<|end|>\n")
    prompt_parts.append("<|assistant|>\n")
    prompt_ids = tokenizer.encode("".join(prompt_parts)).ids
    resp_ids = tokenizer.encode(f"{response.strip()}<|end|>\n").ids
    if not resp_ids:
        return [], [], []
    if len(prompt_ids) + len(resp_ids) > max_seq_len + 1:
        keep_prompt = max(32, max_seq_len + 1 - len(resp_ids))
        prompt_ids = prompt_ids[-keep_prompt:]
    tokens = prompt_ids + resp_ids
    mask = [0] * len(prompt_ids) + [1] * len(resp_ids)
    return tokens[:-1], tokens[1:], mask[1:]


def seq_logprob(model: RetardGPT, x: mx.array, y: mx.array, mask: mx.array) -> mx.array:
    logits = model(x).astype(mx.float32)
    log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    tok_lp = mx.take_along_axis(log_probs, y[..., None], axis=-1).squeeze(-1)
    return mx.sum(tok_lp * mask, axis=-1)


def pad_single(item: tuple[list[int], list[int], list[int]], pad_id: int, pad_mult: int = 16):
    x, y, m = item
    tlen = ((len(x) + pad_mult - 1) // pad_mult) * pad_mult
    xs = np.full((1, tlen), pad_id, dtype=np.int32)
    ys = np.full((1, tlen), pad_id, dtype=np.int32)
    ms = np.zeros((1, tlen), dtype=np.float32)
    xs[0, : len(x)] = x
    ys[0, : len(y)] = y
    ms[0, : len(m)] = m
    return mx.array(xs), mx.array(ys), mx.array(ms)


def cosine_lr(step: int, max_steps: int, warmup: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * float(step + 1) / float(max(1, warmup))
    if step >= max_steps:
        return min_lr
    p = float(step - warmup) / float(max(1, max_steps - warmup))
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = ModelConfig(**cfg["model"])
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]

    run_dir = Path("runs") / train_cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    tok = load_tokenizer(data_cfg["tokenizer_path"])
    pad_id = tok.token_to_id("<|pad|>") or 0

    pairs = []
    for line in Path(data_cfg["pairs_jsonl"]).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        c = encode_pair(row["messages"], row["chosen"], tok, model_cfg.max_seq_len)
        r = encode_pair(row["messages"], row["rejected"], tok, model_cfg.max_seq_len)
        if c[0] and r[0]:
            pairs.append((c, r))
    print(f"Loaded {len(pairs):,} DPO preference pairs", flush=True)
    if not pairs:
        raise SystemExit("No valid DPO pairs found.")

    dtype = mx.bfloat16 if train_cfg.get("dtype", "bfloat16") == "bfloat16" else mx.float32
    model = RetardGPT(model_cfg)
    model.load_weights(str(train_cfg["init_from"]))
    model.set_dtype(dtype)
    model.eval()
    mx.eval(model.parameters())
    print(f"Initialized from {train_cfg['init_from']} ({count_parameters(model)/1e6:.2f}M params)", flush=True)

    # Precompute reference log-probs once and drop reference overhead.
    print("Precomputing reference log-probs...", flush=True)
    cached = []
    for idx, (c_item, r_item) in enumerate(pairs):
        cx, cy, cm = pad_single(c_item, pad_id)
        rx, ry, rm = pad_single(r_item, pad_id)
        ref_c = seq_logprob(model, cx, cy, cm)[0]
        ref_r = seq_logprob(model, rx, ry, rm)[0]
        mx.eval(ref_c, ref_r)
        cached.append((c_item, r_item, float(ref_c.item()), float(ref_r.item())))
        if (idx + 1) % 200 == 0 or idx + 1 == len(pairs):
            print(f"  ref {idx+1}/{len(pairs)}", flush=True)

    model.train()
    beta = float(train_cfg.get("beta", 0.1))
    max_steps = int(train_cfg.get("max_steps", len(cached) * 2))
    warmup = int(train_cfg.get("warmup_steps", max(5, max_steps // 10)))
    max_lr = float(train_cfg.get("max_lr", 1.5e-5))
    min_lr = float(train_cfg.get("min_lr", 2.0e-6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = optim.AdamW(
        learning_rate=max_lr,
        betas=[0.9, 0.95],
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )

    def dpo_loss(m, cx, cy, cm, rx, ry, rm, ref_c, ref_r):
        pi_c = seq_logprob(m, cx, cy, cm)[0]
        pi_r = seq_logprob(m, rx, ry, rm)[0]
        margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
        return -nn.log_sigmoid(margin)

    loss_and_grad = nn.value_and_grad(model, dpo_loss)
    rng = random.Random(int(train_cfg.get("seed", 42)))
    order = []
    t0 = time.perf_counter()
    losses = []

    for step in range(max_steps):
        if not order:
            order = list(range(len(cached)))
            rng.shuffle(order)
        idx = order.pop()
        c_item, r_item, ref_c, ref_r = cached[idx]
        cx, cy, cm = pad_single(c_item, pad_id)
        rx, ry, rm = pad_single(r_item, pad_id)
        lr = cosine_lr(step, max_steps, warmup, max_lr, min_lr)
        optimizer.learning_rate = lr
        l, g = loss_and_grad(model, cx, cy, cm, rx, ry, rm, mx.array(ref_c), mx.array(ref_r))
        g, gnorm = optim.clip_grad_norm(g, grad_clip)
        optimizer.update(model, g)
        mx.eval(l, gnorm, model.parameters(), optimizer.state)
        losses.append(float(l.item()))
        nxt = step + 1
        if nxt == 1 or nxt % int(train_cfg.get("log_every", 25)) == 0 or nxt == max_steps:
            avg_l = sum(losses[-25:]) / len(losses[-25:])
            print(
                f"dpo {nxt:5d}/{max_steps} | loss={avg_l:.4f} | lr={lr:.2e} | "
                f"gnorm={float(gnorm.item()):.2f} | elapsed={time.perf_counter()-t0:.0f}s",
                flush=True,
            )

    model.save_weights(str(run_dir / "best.safetensors"))
    model.save_weights(str(run_dir / "latest.safetensors"))
    print(f"DPO complete -> {run_dir / 'best.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
