"""Quick MLX throughput and memory benchmark for Apple Silicon."""

import argparse
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from model import ModelConfig, RetardGPT, count_parameters


def bench_config(
    name: str,
    cfg: ModelConfig,
    batch_size: int,
    warmup: int = 3,
    iters: int = 10,
    dtype_str: str = "bfloat16",
    use_compile: bool = False,
) -> None:
    dtype = mx.bfloat16 if dtype_str == "bfloat16" else mx.float32
    model = RetardGPT(cfg)
    model.set_dtype(dtype)
    optimizer = optim.AdamW(learning_rate=3e-4, weight_decay=0.1)
    mx.eval(model.parameters())
    n_params = count_parameters(model)

    def loss_fn(m, x, y):
        logits = m(x)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, optimizer.state]

    def raw_step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(model, grads)
        return loss

    step_fn = mx.compile(raw_step, inputs=state, outputs=state) if use_compile else raw_step

    x = mx.random.randint(0, cfg.vocab_size, (batch_size, cfg.max_seq_len), dtype=mx.int32)
    y = mx.random.randint(0, cfg.vocab_size, (batch_size, cfg.max_seq_len), dtype=mx.int32)
    mx.reset_peak_memory()

    for _ in range(warmup):
        loss = step_fn(x, y)
        mx.eval(loss, model.parameters(), optimizer.state)

    t0 = time.perf_counter()
    for _ in range(iters):
        loss = step_fn(x, y)
        mx.eval(loss, model.parameters(), optimizer.state)
    dt = time.perf_counter() - t0

    toks_per_sec = (batch_size * cfg.max_seq_len * iters) / dt
    peak_gb = mx.get_peak_memory() / (1024 ** 3)
    print(
        f"{name:14s} | params={n_params/1e6:6.1f}M | bs={batch_size:2d} | seq={cfg.max_seq_len:4d} "
        f"| {dtype_str:8s} | compile={str(use_compile):5s} | {toks_per_sec:8.0f} tok/s "
        f"| {dt/iters*1000:6.1f} ms/step | peak={peak_gb:5.2f} GiB"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    print(f"Device: {mx.device_info()['device_name']}")
    presets = [
        ("pilot_20m", ModelConfig(vocab_size=16384, dim=384, n_layers=8, n_heads=6, n_kv_heads=2, max_seq_len=512), 16),
        ("main_50m", ModelConfig(vocab_size=16384, dim=512, n_layers=12, n_heads=8, n_kv_heads=4, max_seq_len=1024), 8),
        ("main_100m", ModelConfig(vocab_size=16384, dim=768, n_layers=12, n_heads=12, n_kv_heads=4, max_seq_len=1024), 8),
        ("main_130m", ModelConfig(vocab_size=16384, dim=768, n_layers=16, n_heads=12, n_kv_heads=4, max_seq_len=1024), 4),
    ]
    for name, cfg, bs in presets:
        bench_config(name, cfg, bs, dtype_str=args.dtype, use_compile=args.compile)


if __name__ == "__main__":
    main()
