"""Interactive terminal chat and completion tool for trained checkpoints."""

from collections import Counter
import argparse
import json
from pathlib import Path
import re
import time

import mlx.core as mx

from model import ModelConfig, RetardGPT
from tokenizer import load_tokenizer
from tts import make_speaker

SENTENCE_END_RE = re.compile(r"(?<=[.!?\n])\s+")


def smart_sample_next_token(
    logits: mx.array,
    tokens: list[int],
    temperature: float = 0.85,
    top_p: float = 0.92,
    min_p: float = 0.05,
    top_k: int = 50,
    freq_penalty: float = 0.35,
    presence_penalty: float = 0.25,
    no_repeat_ngram: int = 4,
) -> int:
    """Sample with frequency penalty, presence penalty, min-p, and ngram repeat blocking."""
    logits_f = logits.astype(mx.float32)

    recent = tokens[-256:]
    if recent and (freq_penalty > 0.0 or presence_penalty > 0.0):
        counts = Counter(recent)
        ids = mx.array(list(counts.keys()), dtype=mx.int32)
        penalties = mx.array(
            [presence_penalty + freq_penalty * c for c in counts.values()],
            dtype=mx.float32,
        )
        logits_f[ids] = logits_f[ids] - penalties

    if no_repeat_ngram >= 2 and len(tokens) >= no_repeat_ngram - 1:
        prefix = tuple(tokens[-(no_repeat_ngram - 1) :])
        banned = set()
        for i in range(len(tokens) - no_repeat_ngram + 1):
            if tuple(tokens[i : i + no_repeat_ngram - 1]) == prefix:
                banned.add(tokens[i + no_repeat_ngram - 1])
        if banned:
            ban_ids = mx.array(sorted(banned), dtype=mx.int32)
            logits_f[ban_ids] = -1e9

    if temperature <= 0:
        return int(mx.argmax(logits_f).item())

    logits_f = logits_f / temperature

    if min_p > 0.0:
        probs_raw = mx.softmax(logits_f, axis=-1)
        p_max = mx.max(probs_raw)
        logits_f = mx.where(probs_raw < (min_p * p_max), -1e9, logits_f)

    if top_k > 0 and top_k < logits_f.shape[-1]:
        top_vals = mx.topk(logits_f, k=top_k)
        logits_f = mx.where(logits_f < top_vals[-1], -1e9, logits_f)

    if 0.0 < top_p < 1.0:
        sorted_indices = mx.argsort(-logits_f)
        sorted_logits = logits_f[sorted_indices]
        probs = mx.softmax(sorted_logits, axis=-1)
        cum_probs = mx.cumsum(probs, axis=-1)
        to_remove = cum_probs - probs > top_p
        sorted_logits = mx.where(to_remove, -1e9, sorted_logits)
        logits_f = mx.full(logits_f.shape, -1e9, dtype=mx.float32)
        logits_f[sorted_indices] = sorted_logits

    return int(mx.random.categorical(logits_f).item())


def smart_generate(
    model: RetardGPT,
    prompt_tokens: list[int],
    max_new_tokens: int = 180,
    temperature: float = 0.85,
    top_p: float = 0.92,
    min_p: float = 0.05,
    top_k: int = 50,
    freq_penalty: float = 0.35,
    presence_penalty: float = 0.25,
    no_repeat_ngram: int = 4,
    stop_token_ids: set[int] | None = None,
):
    if not prompt_tokens:
        prompt_tokens = [0]
    max_len = model.cfg.max_seq_len
    tokens = list(prompt_tokens[-max_len:])
    x = mx.array([tokens], dtype=mx.int32)
    logits, caches = model.step(x, caches=None)
    mx.eval(logits, caches)
    next_logits = logits[0, -1]

    for _ in range(max_new_tokens):
        if len(tokens) >= max_len:
            tokens = tokens[-(max_len // 2) :]
            x = mx.array([tokens], dtype=mx.int32)
            logits, caches = model.step(x, caches=None)
            mx.eval(logits, caches)
            next_logits = logits[0, -1]

        tok = smart_sample_next_token(
            next_logits,
            tokens,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            top_k=top_k,
            freq_penalty=freq_penalty,
            presence_penalty=presence_penalty,
            no_repeat_ngram=no_repeat_ngram,
        )
        if stop_token_ids and tok in stop_token_ids:
            break
        tokens.append(tok)
        yield tok
        x = mx.array([[tok]], dtype=mx.int32)
        logits, caches = model.step(x, caches=caches)
        mx.eval(logits, caches)
        next_logits = logits[0, -1]


def load_model(run_dir: Path, weights_name: str = "latest.safetensors") -> RetardGPT:
    meta_path = run_dir / "config.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}")
    cfg_data = json.loads(meta_path.read_text())
    model_cfg = ModelConfig(**cfg_data["model"])
    model = RetardGPT(model_cfg)
    weights_path = run_dir / weights_name
    model.load_weights(str(weights_path))
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Path to run directory containing config.json and weights")
    parser.add_argument("--weights", default="latest.safetensors", help="Weights filename inside run directory")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--mode", default="raw", choices=["raw", "chat"])
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--min-p", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--freq-penalty", type=float, default=0.35)
    parser.add_argument("--presence-penalty", type=float, default=0.25)
    parser.add_argument("--no-repeat-ngram", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--prompt", default=None, help="Run a single prompt and exit")
    parser.add_argument("--speak", action="store_true", help="Speak generated replies")
    parser.add_argument("--tts-backend", default="kokoro", choices=["kokoro", "say"])
    parser.add_argument("--voice", default=None, help="Voice name for selected TTS backend")
    parser.add_argument("--speed", type=float, default=1.05, help="Kokoro speech speed multiplier")
    parser.add_argument("--rate", type=int, default=200, help="macOS say speech rate in words per minute")
    parser.add_argument("--stats", action="store_true", help="Print generation speed after each reply")
    args = parser.parse_args()

    tok = load_tokenizer(args.tokenizer)
    model = load_model(Path(args.run), args.weights)
    speaker = (
        make_speaker(
            backend=args.tts_backend,
            voice=args.voice,
            speed=args.speed,
            rate=args.rate,
        )
        if args.speak
        else None
    )
    eos_id = tok.token_to_id("<|eos|>")
    end_id = tok.token_to_id("<|end|>")
    stop_ids = {i for i in (eos_id, end_id) if i is not None}

    def run_once(user_text: str) -> str:
        if args.mode == "chat":
            formatted = f"<|user|>\n{user_text}\n<|assistant|>\n"
        else:
            formatted = user_text
        prompt_ids = tok.encode(formatted).ids
        out_ids: list[int] = []
        pending_speech = ""
        t0 = time.perf_counter()
        first_tok_t: float | None = None
        for tid in smart_generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            min_p=args.min_p,
            top_k=args.top_k,
            freq_penalty=args.freq_penalty,
            presence_penalty=args.presence_penalty,
            no_repeat_ngram=args.no_repeat_ngram,
            stop_token_ids=stop_ids,
        ):
            if first_tok_t is None:
                first_tok_t = time.perf_counter()
            out_ids.append(tid)
            piece = tok.decode([tid])
            print(piece, end="", flush=True)
            if speaker is not None:
                pending_speech += piece
                parts = SENTENCE_END_RE.split(pending_speech)
                if len(parts) > 1:
                    for sentence in parts[:-1]:
                        speaker.push(sentence)
                    pending_speech = parts[-1]
        print()
        elapsed = max(1e-6, time.perf_counter() - t0)
        if args.stats and out_ids:
            ttft_ms = ((first_tok_t or t0) - t0) * 1000.0
            print(f"[{len(out_ids)} tok | {len(out_ids)/elapsed:.1f} tok/s | ttft {ttft_ms:.1f} ms]")
        if speaker is not None:
            if pending_speech.strip():
                speaker.push(pending_speech)
            speaker.wait()
        return tok.decode(out_ids)

    try:
        if args.prompt is not None:
            run_once(args.prompt)
            return

        print(f"Loaded {args.run}/{args.weights} in {args.mode} mode. Type quit to exit.")
        while True:
            try:
                text = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in {"quit", "exit"}:
                break
            print("bot> ", end="", flush=True)
            run_once(text)
    finally:
        if speaker is not None:
            speaker.close()


if __name__ == "__main__":
    main()
