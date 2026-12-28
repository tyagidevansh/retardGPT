"""MLX pretraining loop with gradient accumulation, checkpointing, and live sampling."""

import argparse
import json
import math
from pathlib import Path
import signal
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
import numpy as np
import yaml

from model import ModelConfig, RetardGPT, count_parameters, generate
from tokenizer import load_tokenizer

DEFAULT_PROMPTS = [
    "bro i swear to god",
    "ngl the funniest thing about",
    "nobody told me that",
    ">be me\n>",
    "hot take:",
    "<|user|>\nexplain taxes like i am sleep deprived\n<|assistant|>\n",
]


class ShardDataset:
    def __init__(self, path: str | Path, seq_len: int, seed: int = 42):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Missing shard file: {self.path}")
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"Shard {self.path} is too small for seq_len={seq_len}")
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(len(self.data))

    def next_batch(self, batch_size: int) -> tuple[mx.array, mx.array]:
        max_start = len(self.data) - self.seq_len - 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        x = np.stack([self.data[s : s + self.seq_len] for s in starts]).astype(np.int32)
        y = np.stack([self.data[s + 1 : s + self.seq_len + 1] for s in starts]).astype(np.int32)
        return mx.array(x), mx.array(y)


def get_lr(
    step: int,
    max_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
    schedule: str = "cosine",
    decay_steps: int = 0,
) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if schedule == "wsd":
        # Hold steady so the run can stop cleanly or extend past the initial token target.
        if decay_steps <= 0 or step < max_steps - decay_steps:
            return max_lr
        if step >= max_steps:
            return min_lr
        progress = float(step - (max_steps - decay_steps)) / float(max(1, decay_steps))
        return max_lr + (min_lr - max_lr) * progress
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (max_lr - min_lr) * cosine


def save_checkpoint(
    run_dir: Path,
    model: RetardGPT,
    optimizer: optim.Optimizer,
    step: int,
    tokens_seen: int,
    elapsed_sec: float,
    best_val_loss: float,
    is_best: bool = False,
    save_snapshot: bool = False,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_weights = run_dir / "latest.tmp.safetensors"
    final_weights = run_dir / "latest.safetensors"
    model.save_weights(str(tmp_weights))
    tmp_weights.replace(final_weights)

    flat_opt = dict(tree_flatten(optimizer.state))
    opt_arrays = {k: v for k, v in flat_opt.items() if isinstance(v, mx.array)}
    if opt_arrays:
        tmp_opt = run_dir / "latest_opt.tmp.safetensors"
        final_opt = run_dir / "latest_opt.safetensors"
        mx.save_safetensors(str(tmp_opt), opt_arrays)
        tmp_opt.replace(final_opt)

    if is_best:
        model.save_weights(str(run_dir / "best.safetensors"))

    if save_snapshot:
        model.save_weights(str(run_dir / f"step_{step:06d}.safetensors"))

    state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed_sec,
        "best_val_loss": best_val_loss,
    }
    tmp_state = run_dir / "state.json.tmp"
    tmp_state.write_text(json.dumps(state, indent=2))
    tmp_state.replace(run_dir / "state.json")


def try_resume(
    run_dir: Path,
    model: RetardGPT,
    optimizer: optim.Optimizer,
    model_dtype: mx.Dtype,
) -> tuple[int, int, float, float]:
    state_path = run_dir / "state.json"
    weights_path = run_dir / "latest.safetensors"
    opt_path = run_dir / "latest_opt.safetensors"
    if not (state_path.exists() and weights_path.exists()):
        return 0, 0, 0.0, float("inf")

    model.load_weights(str(weights_path))
    model.set_dtype(model_dtype)
    state = json.loads(state_path.read_text())

    if opt_path.exists():
        # Run a dummy optimizer initialization shape check by loading saved arrays.
        saved_opt = mx.load(str(opt_path))
        optimizer.init(model.parameters())
        current_flat = dict(tree_flatten(optimizer.state))
        merged = []
        for k, v in current_flat.items():
            if k in saved_opt and isinstance(v, mx.array):
                merged.append((k, saved_opt[k]))
            else:
                merged.append((k, v))
        optimizer.state = tree_unflatten(merged)
        mx.eval(optimizer.state)

    return (
        int(state["step"]),
        int(state.get("tokens_seen", 0)),
        float(state.get("elapsed_sec", 0.0)),
        float(state.get("best_val_loss", float("inf"))),
    )


def evaluate(
    model: RetardGPT,
    val_ds: ShardDataset,
    batch_size: int,
    eval_steps: int,
) -> float:
    model.eval()
    losses = []
    # Reset RNG for consistent validation slices across eval intervals.
    val_ds.rng = np.random.default_rng(1337)
    for _ in range(eval_steps):
        x, y = val_ds.next_batch(batch_size)
        logits = model(x)
        loss = nn.losses.cross_entropy(logits, y, reduction="mean")
        mx.eval(loss)
        losses.append(float(loss.item()))
    model.train()
    return float(np.mean(losses))


def run_samples(
    model: RetardGPT,
    tokenizer,
    prompts: list[str],
    step: int,
    out_path: Path,
    max_new_tokens: int = 80,
) -> None:
    model.eval()
    eos_id = tokenizer.token_to_id("<|eos|>")
    end_id = tokenizer.token_to_id("<|end|>")
    stop_ids = {i for i in (eos_id, end_id) if i is not None}

    lines = [f"\n=== step {step} ==="]
    for prompt in prompts:
        ids = tokenizer.encode(prompt).ids
        out_ids = list(
            generate(
                model,
                ids,
                max_new_tokens=max_new_tokens,
                temperature=0.88,
                top_p=0.92,
                top_k=50,
                repetition_penalty=1.08,
                stop_token_ids=stop_ids,
            )
        )
        text = tokenizer.decode(out_ids).replace("\n", "\\n")
        clean_prompt = prompt.replace("\n", "\\n")
        line = f"[{clean_prompt}] -> {text}"
        lines.append(line)

    block = "\n".join(lines) + "\n"
    print(block, flush=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(block)
    model.train()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max_steps from config")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    model_cfg = ModelConfig(**cfg["model"])
    train_cfg = cfg["train"]
    data_cfg = cfg["data"]

    run_dir = Path("runs") / train_cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    seed = int(train_cfg.get("seed", 42))
    mx.random.seed(seed)

    dtype_name = train_cfg.get("dtype", "bfloat16")
    model_dtype = mx.bfloat16 if dtype_name == "bfloat16" else mx.float32

    model = RetardGPT(model_cfg)
    model.set_dtype(model_dtype)
    mx.eval(model.parameters())
    n_params = count_parameters(model)

    max_lr = float(train_cfg["max_lr"])
    min_lr = float(train_cfg.get("min_lr", max_lr * 0.1))
    warmup_steps = int(train_cfg.get("warmup_steps", 200))
    lr_schedule = str(train_cfg.get("schedule", "cosine"))
    decay_steps = int(train_cfg.get("decay_steps", 0))
    max_steps = int(args.max_steps if args.max_steps is not None else train_cfg["max_steps"])
    weight_decay = float(train_cfg.get("weight_decay", 0.1))
    beta1 = float(train_cfg.get("beta1", 0.9))
    beta2 = float(train_cfg.get("beta2", 0.95))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    batch_size = int(train_cfg["batch_size"])
    grad_accum = int(train_cfg.get("grad_accum", 1))
    log_every = int(train_cfg.get("log_every", 20))
    eval_every = int(train_cfg.get("eval_every", 250))
    eval_steps = int(train_cfg.get("eval_steps", 20))
    sample_every = int(train_cfg.get("sample_every", 500))
    save_every = int(train_cfg.get("save_every", 500))
    snapshot_every = int(train_cfg.get("snapshot_every", 0))
    use_compile = bool(train_cfg.get("compile", False))

    optimizer = optim.AdamW(
        learning_rate=max_lr,
        betas=[beta1, beta2],
        weight_decay=weight_decay,
    )

    start_step = 0
    tokens_seen = 0
    prior_elapsed = 0.0
    best_val_loss = float("inf")
    if args.resume:
        start_step, tokens_seen, prior_elapsed, best_val_loss = try_resume(
            run_dir, model, optimizer, model_dtype
        )
        print(f"Resumed {run_dir} from step {start_step} (tokens={tokens_seen:,}, best_val={best_val_loss:.4f})")
    elif train_cfg.get("init_from"):
        init_path = str(train_cfg["init_from"])
        model.load_weights(init_path)
        model.set_dtype(model_dtype)
        mx.eval(model.parameters())
        print(f"Initialized weights from {init_path}", flush=True)

    train_ds = ShardDataset(data_cfg["train_shard"], model_cfg.max_seq_len, seed=seed + start_step)
    val_ds = ShardDataset(data_cfg["val_shard"], model_cfg.max_seq_len, seed=1337)
    tokenizer = load_tokenizer(data_cfg["tokenizer_path"])
    prompts = train_cfg.get("prompts", DEFAULT_PROMPTS)

    toks_per_step = batch_size * grad_accum * model_cfg.max_seq_len
    print(
        f"Run: {train_cfg['run_name']} | params={n_params/1e6:.2f}M | dtype={dtype_name} | "
        f"compile={use_compile} | seq={model_cfg.max_seq_len} | bs={batch_size}x{grad_accum} "
        f"({toks_per_step:,} tok/step) | steps={start_step}->{max_steps} | "
        f"train_tokens={len(train_ds):,} | val_tokens={len(val_ds):,}",
        flush=True,
    )

    stop_requested = False

    def handle_sigint(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True
        print("\nInterrupt received. Saving checkpoint after current step.", flush=True)

    signal.signal(signal.SIGINT, handle_sigint)

    def loss_fn(m, x, y):
        logits = m(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    def raw_single_step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        grads, grad_norm = optim.clip_grad_norm(grads, grad_clip)
        optimizer.update(model, grads)
        return loss, grad_norm

    compiled_single_step = mx.compile(raw_single_step, inputs=state, outputs=state) if use_compile else raw_single_step

    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.txt"
    t_run_start = time.perf_counter()
    t_window = t_run_start
    window_loss = 0.0
    window_steps = 0

    for step in range(start_step, max_steps):
        lr = get_lr(
            step,
            max_steps,
            warmup_steps,
            max_lr,
            min_lr,
            schedule=lr_schedule,
            decay_steps=decay_steps,
        )
        optimizer.learning_rate = lr

        if grad_accum == 1:
            x, y = train_ds.next_batch(batch_size)
            loss, grad_norm = compiled_single_step(x, y)
            mx.eval(loss, grad_norm, model.parameters(), optimizer.state)
            step_loss = float(loss.item())
            step_gnorm = float(grad_norm.item())
        else:
            acc_loss = mx.array(0.0)
            acc_grads = None
            scale = 1.0 / grad_accum
            for _ in range(grad_accum):
                x, y = train_ds.next_batch(batch_size)
                l, g = loss_and_grad(model, x, y)
                scaled_g = tree_map(lambda a: a * scale, g)
                acc_loss = acc_loss + l * scale
                acc_grads = scaled_g if acc_grads is None else tree_map(lambda a, b: a + b, acc_grads, scaled_g)
                mx.eval(acc_loss, acc_grads)
            acc_grads, grad_norm = optim.clip_grad_norm(acc_grads, grad_clip)
            optimizer.update(model, acc_grads)
            mx.eval(acc_loss, grad_norm, model.parameters(), optimizer.state)
            step_loss = float(acc_loss.item())
            step_gnorm = float(grad_norm.item())

        tokens_seen += toks_per_step
        window_loss += step_loss
        window_steps += 1
        next_step = step + 1

        if next_step == 1 or next_step % log_every == 0 or next_step == max_steps:
            now = time.perf_counter()
            dt = max(1e-6, now - t_window)
            avg_loss = window_loss / window_steps
            toks_per_sec = (window_steps * toks_per_step) / dt
            peak_gb = mx.get_peak_memory() / (1024 ** 3)
            rec = {
                "step": next_step,
                "loss": round(avg_loss, 4),
                "lr": round(lr, 7),
                "grad_norm": round(step_gnorm, 4),
                "tok_per_s": round(toks_per_sec, 1),
                "tokens_seen": tokens_seen,
                "peak_gb": round(peak_gb, 2),
                "elapsed_sec": round(prior_elapsed + (now - t_run_start), 1),
            }
            print(
                f"step {next_step:6d}/{max_steps} | loss={avg_loss:.4f} | lr={lr:.2e} | "
                f"gnorm={step_gnorm:.2f} | {toks_per_sec:7.0f} tok/s | tok={tokens_seen/1e6:7.2f}M | "
                f"peak={peak_gb:.2f} GiB",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            window_loss = 0.0
            window_steps = 0
            t_window = now

        val_loss = None
        if next_step % eval_every == 0 or next_step == max_steps:
            val_loss = evaluate(model, val_ds, batch_size, eval_steps)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss
            print(f"  val step {next_step:6d} | val_loss={val_loss:.4f} | best={best_val_loss:.4f}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"step": next_step, "val_loss": round(val_loss, 4)}) + "\n")
            save_checkpoint(
                run_dir,
                model,
                optimizer,
                next_step,
                tokens_seen,
                prior_elapsed + (time.perf_counter() - t_run_start),
                best_val_loss,
                is_best=is_best,
                save_snapshot=bool(snapshot_every and next_step % snapshot_every == 0),
            )
        elif next_step % save_every == 0:
            save_checkpoint(
                run_dir,
                model,
                optimizer,
                next_step,
                tokens_seen,
                prior_elapsed + (time.perf_counter() - t_run_start),
                best_val_loss,
                is_best=False,
                save_snapshot=bool(snapshot_every and next_step % snapshot_every == 0),
            )

        if next_step % sample_every == 0 or next_step == max_steps:
            run_samples(model, tokenizer, prompts, next_step, samples_path)

        if stop_requested:
            save_checkpoint(
                run_dir,
                model,
                optimizer,
                next_step,
                tokens_seen,
                prior_elapsed + (time.perf_counter() - t_run_start),
                best_val_loss,
                is_best=False,
            )
            print(f"Saved checkpoint at step {next_step} and exited cleanly.", flush=True)
            return

    print("Training complete.", flush=True)


if __name__ == "__main__":
    main()
