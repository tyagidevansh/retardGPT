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
) -> tuple[list[int], list[int], list[int]]:
    tokens: list[int] = []
    mask: list[int] = []
    for m in messages:
        role = m["role"]
        content = m["content"].strip()
        if not content:
            continue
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

    return tokens[:-1], tokens[1:], mask[1:]


def load_sft_examples(path: Path, tokenizer, max_seq_len: int):
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            x, y, m = encode_conversation(row["messages"], tokenizer, max_seq_len)
            if x:
                items.append((x, y, m))
    return items


def batch_to_mx(
    batch: list[tuple[list[int], list[int], list[int]]],
    pad_id: int,
    max_seq_len: int,
    dynamic_pad: bool = True,
    pad_mult: int = 16,
):
    if dynamic_pad:
        raw_len = max(len(b[0]) for b in batch)
        target_len = min(max_seq_len, ((raw_len + pad_mult - 1) // pad_mult) * pad_mult)
    else:
        target_len = max_seq_len

    bsz = len(batch)
    xs = np.full((bsz, target_len), pad_id, dtype=np.int32)
    ys = np.full((bsz, target_len), pad_id, dtype=np.int32)
    ms = np.zeros((bsz, target_len), dtype=np.float32)
    for i, (x, y, m) in enumerate(batch):
        n = min(len(x), target_len)
        xs[i, :n] = x[:n]
        ys[i, :n] = y[:n]
        ms[i, :n] = m[:n]
    return mx.array(xs), mx.array(ys), mx.array(ms)


def cosine_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    p = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * p))


class EpochBatcher:
    def __init__(self, items: list, batch_size: int, seed: int, length_bucket: bool = True):
        self.items = items
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.length_bucket = length_bucket
        self._buf: list = []
        self.epoch = 0

    def _refill(self) -> None:
        pool = list(self.items)
        self.rng.shuffle(pool)
        if self.length_bucket and len(pool) >= self.batch_size * 8:
            # Sort inside mega-batches to reduce pad waste while keeping epochs random.
            mega = self.batch_size * 16
            bucketed: list = []
            for i in range(0, len(pool), mega):
                chunk = pool[i : i + mega]
                chunk.sort(key=lambda b: len(b[0]))
                batches = [chunk[j : j + self.batch_size] for j in range(0, len(chunk), self.batch_size)]
                self.rng.shuffle(batches)
                for b in batches:
                    bucketed.extend(b)
            pool = bucketed
        self._buf = pool
        self.epoch += 1

    def next_batch(self) -> list:
        if len(self._buf) < self.batch_size:
            self._refill()
        batch = self._buf[: self.batch_size]
        self._buf = self._buf[self.batch_size :]
        return batch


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
    metrics_path = run_dir / "metrics.jsonl"

    tokenizer = load_tokenizer(data_cfg["tokenizer_path"])
    pad_id = tokenizer.token_to_id("<|pad|>") or 0

    print("Encoding SFT datasets...", flush=True)
    train_items = load_sft_examples(Path(data_cfg["sft_jsonl"]), tokenizer, model_cfg.max_seq_len)
    val_items = load_sft_examples(Path(data_cfg["val_jsonl"]), tokenizer, model_cfg.max_seq_len)
    avg_train_len = sum(len(x[0]) for x in train_items) / max(1, len(train_items))
    avg_val_len = sum(len(x[0]) for x in val_items) / max(1, len(val_items))
    print(
        f"Loaded {len(train_items):,} train (avg {avg_train_len:.1f} tok) "
        f"and {len(val_items):,} val (avg {avg_val_len:.1f} tok) SFT examples",
        flush=True,
    )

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
    dynamic_pad = bool(train_cfg.get("dynamic_pad", True))
    pad_mult = int(train_cfg.get("pad_mult", 16))
    val_cap = int(train_cfg.get("val_cap", 240))
    save_every = int(train_cfg.get("save_every", 0))
    eval_every = int(train_cfg.get("eval_every", 100))
    log_every = int(train_cfg.get("log_every", 20))
    seed = int(train_cfg.get("seed", 42))

    # Fixed sorted val subset minimizes padding during eval without changing loss.
    val_eval = sorted(val_items[:val_cap], key=lambda b: len(b[0]))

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
    batcher = EpochBatcher(train_items, bs, seed=seed, length_bucket=dynamic_pad)
    best_val = float("inf")
    t0 = time.perf_counter()
    total_active_tok = 0
    total_padded_tok = 0

    def run_eval() -> float:
        model.eval()
        total_loss = 0.0
        total_w = 0.0
        for i in range(0, len(val_eval), bs):
            chunk = val_eval[i : i + bs]
            x, y, m = batch_to_mx(chunk, pad_id, model_cfg.max_seq_len, dynamic_pad=dynamic_pad, pad_mult=pad_mult)
            w = mx.sum(m)
            l = loss_fn(model, x, y, m)
            mx.eval(l, w)
            wv = float(w.item())
            if wv > 0:
                total_loss += float(l.item()) * wv
                total_w += wv
        model.train()
        return (total_loss / total_w) if total_w > 0 else float("inf")

    def log_metric(record: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    for step in range(max_steps):
        lr = cosine_lr(step, max_steps, warmup, max_lr, min_lr)
        optimizer.learning_rate = lr
        acc_loss = mx.array(0.0)
        acc_grads = None
        scale = 1.0 / ga
        for _ in range(ga):
            batch = batcher.next_batch()
            x, y, m = batch_to_mx(batch, pad_id, model_cfg.max_seq_len, dynamic_pad=dynamic_pad, pad_mult=pad_mult)
            total_active_tok += int(sum(len(b[0]) for b in batch))
            total_padded_tok += int(x.shape[0] * x.shape[1])
            l, g = loss_and_grad(model, x, y, m)
            sg = tree_map(lambda a: a * scale, g)
            acc_loss = acc_loss + l * scale
            acc_grads = sg if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, sg)
            mx.eval(acc_loss, acc_grads)
        acc_grads, gnorm = optim.clip_grad_norm(acc_grads, grad_clip)
        optimizer.update(model, acc_grads)
        mx.eval(acc_loss, gnorm, model.parameters(), optimizer.state)

        nxt = step + 1
        if nxt == 1 or nxt % log_every == 0 or nxt == max_steps:
            elapsed = time.perf_counter() - t0
            loss_val = float(acc_loss.item())
            gn_val = float(gnorm.item())
            pad_eff = (100.0 * total_active_tok / max(1, total_padded_tok))
            print(
                f"sft {nxt:5d}/{max_steps} | ep={batcher.epoch} | loss={loss_val:.4f} | lr={lr:.2e} | "
                f"gnorm={gn_val:.2f} | pad_eff={pad_eff:.0f}% | elapsed={elapsed:.0f}s",
                flush=True,
            )
            log_metric({
                "type": "train",
                "step": nxt,
                "epoch": batcher.epoch,
                "loss": round(loss_val, 5),
                "lr": lr,
                "gnorm": round(gn_val, 4),
                "pad_eff": round(pad_eff, 1),
                "elapsed_s": round(elapsed, 1),
            })

        if nxt % eval_every == 0 or nxt == max_steps:
            val_loss = run_eval()
            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss
                model.save_weights(str(run_dir / "best.tmp.safetensors"))
                (run_dir / "best.tmp.safetensors").replace(run_dir / "best.safetensors")
            model.save_weights(str(run_dir / "latest.tmp.safetensors"))
            (run_dir / "latest.tmp.safetensors").replace(run_dir / "latest.safetensors")
            print(f"  sft val {nxt:5d} | val_loss={val_loss:.4f} | best={best_val:.4f}", flush=True)
            log_metric({"type": "val", "step": nxt, "val_loss": round(val_loss, 5), "best_val": round(best_val, 5)})

        if save_every > 0 and nxt % save_every == 0 and nxt != max_steps:
            snap = run_dir / f"step_{nxt}.safetensors"
            model.save_weights(str(snap))

    print(f"SFT complete. best_val={best_val:.4f} -> {run_dir / 'best.safetensors'}", flush=True)


if __name__ == "__main__":
    main()
