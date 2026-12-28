"""Supervised fine tuning in MLX with assistant only cross entropy loss masking."""

import argparse
import json
import math
from pathlib import Path
import random
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
import yaml

from model import ModelConfig, RetardGPT, count_parameters
from tokenizer import load_tokenizer


def encode_conversation(
    messages: list[dict],
    tokenizer,
    max_seq_len: int,
    pad_id: int,
) -> tuple[list[int], list[int], list[int]]:
    """Return input_ids, target_ids, and loss_mask with 1 only on assistant tokens."""
    tokens: list[int] = []
    mask: list[int] = []
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if role == "user":
            piece = f"<|user|>\n{content}\n"
            ids = tokenizer.encode(piece).ids
            tokens.extend(ids)
            mask.extend([0] * len(ids))
        elif role == "assistant":
            prefix_ids = tokenizer.encode("<|assistant|>\n").ids
            reply_ids = tokenizer.encode(f"{content}<|end|>\n").ids
            tokens.extend(prefix_ids)
            mask.extend([0] * len(prefix_ids))
            tokens.extend(reply_ids)
            mask.extend([1] * len(reply_ids))

    if len(tokens) > max_seq_len + 1:
        tokens = tokens[: max_seq_len + 1]
        mask = mask[: max_seq_len + 1]

    if sum(mask[1:]) == 0:
        return [], [], []

    x = tokens[:-1]
    y = tokens[1:]
    m = mask[1:]
    pad_len = max_seq_len - len(x)
    if pad_len > 0:
        x = x + [pad_id] * pad_len
        y = y + [pad_id] * pad_len
        m = m + [0] * pad_len
    return x, y, m


def load_sft_examples(path: Path, tokenizer, max_seq_len: int, pad_id: int):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            x, y, m = encode_conversation(row["messages"], tokenizer, max_seq_len, pad_id)
            if x:
                items.append((x, y, m))
    return items


def batch_to_mx(batch: list[tuple[list[int], list[int], list[int]]]):
    xs = np.asarray([b[0] for b in batch], dtype=np.int32)
    ys = np.asarray([b[1] for b in batch], dtype=np.int32)
    ms = np.asarray([b[2] for b in batch], dtype=np.float32)
    return mx.array(xs), mx.array(ys), mx.array(ms)


def cosine_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    p = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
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

    tokenizer = load_tokenizer(data_cfg["tokenizer_path"])
    pad_id = tokenizer.token_to_id("<|pad|>") or 0

    print("Encoding SFT datasets...", flush=True)
    train_items = load_sft_examples(Path(data_cfg["sft_jsonl"]), tokenizer, model_cfg.max_seq_len, pad_id)
    val_items = load_sft_examples(Path(data_cfg["val_jsonl"]), tokenizer, model_cfg.max_seq_len, pad_id)
    print(f"Loaded {len(train_items):,} train and {len(val_items):,} val SFT examples", flush=True)

    dtype = mx.bfloat16 if train_cfg.get("dtype", "bfloat16") == "bfloat16" else mx.float32
    model = RetardGPT(model_cfg)
    model.load_weights(str(train_cfg["init_from"]))
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    print(f"Initialized from {train_cfg['init_from']} ({count_parameters(model)/1e6:.2f}M params)", flush=True)

    bs = int(train_cfg["batch_size"])
    ga = int(train_cfg["grad_accum"])
    max_steps = int(train_cfg["max_steps"])
    warmup = int(train_cfg["warmup_steps"])
    max_lr = float(train_cfg["max_lr"])
    min_lr = float(train_cfg["min_lr"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    optimizer = optim.AdamW(
        learning_rate=max_lr,
        betas=[float(train_cfg.get("beta1", 0.9)), float(train_cfg.get("beta2", 0.95))],
        weight_decay=float(train_cfg.get("weight_decay", 0.05)),
    )

    def loss_fn(m, x, y, mask):
        logits = m(x)
        per_tok = nn.losses.cross_entropy(logits, y, reduction="none")
        denom = mx.maximum(mx.sum(mask), 1.0)
        return mx.sum(per_tok * mask) / denom

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = random.Random(int(train_cfg.get("seed", 42)))
    best_val = float("inf")
    t0 = time.perf_counter()

    def run_eval() -> float:
        model.eval()
        losses = []
        for i in range(0, min(len(val_items), 160), bs):
            x, y, m = batch_to_mx(val_items[i : i + bs])
            l = loss_fn(model, x, y, m)
            mx.eval(l)
            losses.append(float(l.item()))
        model.train()
        return float(np.mean(losses)) if losses else float("inf")

    for step in range(max_steps):
        lr = cosine_lr(step, max_steps, warmup, max_lr, min_lr)
        optimizer.learning_rate = lr
        acc_loss = mx.array(0.0)
        acc_grads = None
        scale = 1.0 / ga
        for _ in range(ga):
            batch = [rng.choice(train_items) for _ in range(bs)]
            x, y, m = batch_to_mx(batch)
            l, g = loss_and_grad(model, x, y, m)
            sg = tree_map(lambda a: a * scale, g)
            acc_loss = acc_loss + l * scale
            acc_grads = sg if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, sg)
            mx.eval(acc_loss, acc_grads)
        acc_grads, gnorm = optim.clip_grad_norm(acc_grads, grad_clip)
        optimizer.update(model, acc_grads)
        mx.eval(acc_loss, gnorm, model.parameters(), optimizer.state)

        nxt = step + 1
        if nxt == 1 or nxt % int(train_cfg.get("log_every", 20)) == 0 or nxt == max_steps:
            elapsed = time.perf_counter() - t0
            print(
                f"sft {nxt:5d}/{max_steps} | loss={float(acc_loss.item()):.4f} | lr={lr:.2e} | "
                f"gnorm={float(gnorm.item()):.2f} | elapsed={elapsed:.0f}s",
                flush=True,
            )

        if nxt % int(train_cfg.get("eval_every", 100)) == 0 or nxt == max_steps:
            val_loss = run_eval()
            print(f"  sft val {nxt:5d} | val_loss={val_loss:.4f} | best={min(best_val, val_loss):.4f}", flush=True)
            if val_loss < best_val:
                best_val = val_loss
                model.save_weights(str(run_dir / "best.safetensors"))
            model.save_weights(str(run_dir / "latest.safetensors"))

    print("SFT complete.", flush=True)


if __name__ == "__main__":
    main()
