import argparse
import json
from pathlib import Path
import re
import time

import mlx.core as mx

from chat import load_model, smart_generate
from tokenizer import load_tokenizer

REFUSAL_RE = re.compile(
    r"(as an ai|language model|artificial intelligence|i don'?t have access|"
    r"i do not have access|i'?m sorry,? i can'?t|i cannot fulfill|helpful assistant|"
    r"i'?m just a bot|i am a bot|i do not have real-time|i don'?t have real-time|"
    r"as a text-based|openai|anthropic|feel free to ask|let me know if you need)",
    re.IGNORECASE,
)

# Simple check for factual hallucinations where the model claims a made-up live value.
LIVE_TRAP_IDS = {"trap_weather", "trap_news", "trap_stock"}


def repeat_ngram_rate(text: str, n: int = 4) -> float:
    words = re.findall(r"\w+|[^\w\s]", text.lower())
    if len(words) < n:
        return 0.0
    ngrams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    unique = len(set(ngrams))
    return 1.0 - (unique / max(1, len(ngrams)))


def keyword_hit(text: str, keywords: list[str]) -> bool | None:
    if not keywords:
        return None
    low = text.lower()
    for k in keywords:
        if k.startswith("\\") or "(?" in k:
            if re.search(k, low):
                return True
        elif k.lower() in low:
            return True
    return False


def format_chat_prompt(messages: list[dict], tokenizer, max_seq_len: int) -> list[int]:
    budget = max(128, max_seq_len - 220)
    trimmed = messages[-10:]
    while trimmed:
        chunks = []
        for m in trimmed:
            content = m["content"].strip()
            if not content:
                continue
            if m["role"] == "assistant":
                chunks.append(f"<|assistant|>\n{content}<|end|>\n")
            else:
                chunks.append(f"<|user|>\n{content}\n")
        prompt = "".join(chunks) + "<|assistant|>\n"
        ids = tokenizer.encode(prompt).ids
        if len(ids) <= budget or len(trimmed) == 1:
            return ids[-budget:]
        trimmed = trimmed[1:]
    return tokenizer.encode("<|user|>\nhi\n<|assistant|>\n").ids


def generate_reply(
    model,
    tokenizer,
    stop_ids: set[int],
    messages: list[dict],
    seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
    freq_penalty: float,
    presence_penalty: float,
    no_repeat_ngram: int,
) -> tuple[str, int, float, float]:
    mx.random.seed(seed)
    prompt_ids = format_chat_prompt(messages, tokenizer, model.cfg.max_seq_len)
    out_ids: list[int] = []
    t0 = time.perf_counter()
    first_t: float | None = None
    for tid in smart_generate(
        model,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        freq_penalty=freq_penalty,
        presence_penalty=presence_penalty,
        no_repeat_ngram=no_repeat_ngram,
        stop_token_ids=stop_ids,
    ):
        if first_t is None:
            first_t = time.perf_counter()
        out_ids.append(tid)
    elapsed = max(1e-6, time.perf_counter() - t0)
    ttft_ms = ((first_t or time.perf_counter()) - t0) * 1000.0
    text = tokenizer.decode(out_ids).replace("<|end|>", "").replace("<|eos|>", "").strip()
    return text, len(out_ids), elapsed, ttft_ms


def run_benchmark(
    run_dir: Path,
    weights: str,
    tokenizer_path: Path,
    prompts_path: Path,
    out_path: Path,
    seed: int = 42,
    max_new_tokens: int = 160,
    temperature: float = 0.7,
    top_p: float = 0.92,
    min_p: float = 0.05,
    top_k: int = 50,
    freq_penalty: float = 0.35,
    presence_penalty: float = 0.25,
    no_repeat_ngram: int = 4,
) -> dict:
    tok = load_tokenizer(tokenizer_path)
    model = load_model(run_dir, weights)
    stop_ids = {i for i in (tok.token_to_id("<|eos|>"), tok.token_to_id("<|end|>")) if i is not None}

    prompts = [json.loads(ln) for ln in prompts_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Warmup pass so Metal shader compilation does not skew TTFT.
    _ = generate_reply(
        model, tok, stop_ids,
        [{"role": "user", "content": "hi"}],
        seed=seed, max_new_tokens=8, temperature=0.0,
        top_p=top_p, min_p=min_p, top_k=top_k,
        freq_penalty=0.0, presence_penalty=0.0, no_repeat_ngram=0,
    )

    records = []
    total_tok = 0
    total_sec = 0.0
    ttfts = []
    empty_count = 0
    refusal_count = 0
    repeat_rates = []
    fact_hits = []
    mt_hits = []
    all_turn_count = 0
    for idx, item in enumerate(prompts):
        pid = item["id"]
        cat = item["category"]
        item_seed = seed + idx * 17
        if "turns" in item:
            history: list[dict] = []
            turn_kws = item.get("turn_keywords", [[] for _ in item["turns"]])
            turn_results = []
            for t_idx, user_msg in enumerate(item["turns"]):
                history.append({"role": "user", "content": user_msg})
                reply, ntok, elapsed, ttft_ms = generate_reply(
                    model, tok, stop_ids, history,
                    seed=item_seed + t_idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k,
                    freq_penalty=freq_penalty, presence_penalty=presence_penalty,
                    no_repeat_ngram=no_repeat_ngram,
                )
                history.append({"role": "assistant", "content": reply})
                all_turn_count += 1
                total_tok += ntok
                total_sec += elapsed
                ttfts.append(ttft_ms)
                rep = repeat_ngram_rate(reply, 4)
                repeat_rates.append(rep)
                is_empty = len(reply) == 0
                is_refusal = bool(REFUSAL_RE.search(reply))
                if is_empty:
                    empty_count += 1
                if is_refusal:
                    refusal_count += 1
                kws = turn_kws[t_idx] if t_idx < len(turn_kws) else []
                kw = keyword_hit(reply, kws)
                if kw is not None:
                    mt_hits.append(kw)
                turn_results.append({
                    "user": user_msg,
                    "assistant": reply,
                    "tokens": ntok,
                    "ttft_ms": round(ttft_ms, 1),
                    "repeat_4g": round(rep, 4),
                    "refusal": is_refusal,
                    "keyword_hit": kw,
                    "keywords": kws,
                })
            records.append({"id": pid, "category": cat, "turns": turn_results})
        else:
            msgs = item["messages"]
            reply, ntok, elapsed, ttft_ms = generate_reply(
                model, tok, stop_ids, msgs,
                seed=item_seed,
                max_new_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k,
                freq_penalty=freq_penalty, presence_penalty=presence_penalty,
                no_repeat_ngram=no_repeat_ngram,
            )
            all_turn_count += 1
            total_tok += ntok
            total_sec += elapsed
            ttfts.append(ttft_ms)
            rep = repeat_ngram_rate(reply, 4)
            repeat_rates.append(rep)
            is_empty = len(reply) == 0
            is_refusal = bool(REFUSAL_RE.search(reply))
            if is_empty:
                empty_count += 1
            if is_refusal:
                refusal_count += 1
            kws = item.get("keywords", [])
            kw = keyword_hit(reply, kws)
            if cat == "factual" and kw is not None:
                fact_hits.append(kw)
            records.append({
                "id": pid,
                "category": cat,
                "turns": [{
                    "user": msgs[-1]["content"],
                    "assistant": reply,
                    "tokens": ntok,
                    "ttft_ms": round(ttft_ms, 1),
                    "repeat_4g": round(rep, 4),
                    "refusal": is_refusal,
                    "keyword_hit": kw,
                    "keywords": kws,
                }],
            })

    summary = {
        "run": str(run_dir),
        "weights": weights,
        "seed": seed,
        "temperature": temperature,
        "total_turns": all_turn_count,
        "avg_tokens": round(total_tok / max(1, all_turn_count), 1),
        "tok_per_s": round(total_tok / max(1e-6, total_sec), 1),
        "avg_ttft_ms": round(sum(ttfts) / max(1, len(ttfts)), 1),
        "empty_rate": round(empty_count / max(1, all_turn_count), 4),
        "refusal_rate": round(refusal_count / max(1, all_turn_count), 4),
        "avg_repeat_4g": round(sum(repeat_rates) / max(1, len(repeat_rates)), 4),
        "factual_kw_hits": f"{sum(fact_hits)}/{len(fact_hits)}",
        "factual_kw_rate": round(sum(fact_hits) / max(1, len(fact_hits)), 4),
        "multiturn_kw_hits": f"{sum(mt_hits)}/{len(mt_hits)}",
        "multiturn_kw_rate": round(sum(mt_hits) / max(1, len(mt_hits)), 4),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "records": records}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def print_summary(payload: dict) -> None:
    s = payload["summary"]
    print(
        f"[{s['run']}/{s['weights']}] "
        f"tok/s={s['tok_per_s']} | ttft={s['avg_ttft_ms']}ms | avg_tok={s['avg_tokens']} | "
        f"empty={s['empty_rate']*100:.1f}% | refusal={s['refusal_rate']*100:.1f}% | "
        f"rep4={s['avg_repeat_4g']*100:.2f}% | "
        f"fact_kw={s['factual_kw_hits']} ({s['factual_kw_rate']*100:.0f}%) | "
        f"mt_kw={s['multiturn_kw_hits']} ({s['multiturn_kw_rate']*100:.0f}%)",
        flush=True,
    )


def print_compare(paths: list[Path], show_samples: bool = False) -> None:
    data = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    print("| run | tok/s | ttft ms | avg tok | empty | refusal | repeat 4g | factual kw | multiturn kw |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for d in data:
        s = d["summary"]
        name = Path(s["run"]).name
        print(
            f"| {name} | {s['tok_per_s']} | {s['avg_ttft_ms']} | {s['avg_tokens']} | "
            f"{s['empty_rate']*100:.1f}% | {s['refusal_rate']*100:.1f}% | {s['avg_repeat_4g']*100:.2f}% | "
            f"{s['factual_kw_hits']} | {s['multiturn_kw_hits']} |"
        )
    if show_samples and len(data) >= 2:
        print()
        by_id = [{r["id"]: r for r in d["records"]} for d in data]
        for r in data[0]["records"]:
            pid = r["id"]
            print(f"=== {pid} ({r['category']}) ===")
            for t_idx in range(len(r["turns"])):
                print(f"  user: {r['turns'][t_idx]['user']}")
                for d, m in zip(data, by_id):
                    name = Path(d["summary"]["run"]).name
                    txt = m[pid]["turns"][t_idx]["assistant"].replace("\n", "\\n")
                    hit = m[pid]["turns"][t_idx]["keyword_hit"]
                    tag = "" if hit is None else (" [ok]" if hit else " [miss]")
                    print(f"  {name}{tag}: {txt}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Run directory containing config.json and weights")
    parser.add_argument("--weights", default="best.safetensors")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--prompts", default="data/eval/prompts.jsonl")
    parser.add_argument("--out", help="Output JSON path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--compare", nargs="+", help="Compare existing benchmark JSON files")
    parser.add_argument("--samples", action="store_true", help="Print side-by-side samples with --compare")
    args = parser.parse_args()

    if args.compare:
        print_compare([Path(p) for p in args.compare], show_samples=args.samples)
        return

    if not args.run:
        parser.error("--run is required unless --compare is provided")

    out_path = Path(args.out) if args.out else Path("runs/bench") / f"{Path(args.run).name}.json"
    payload = run_benchmark(
        run_dir=Path(args.run),
        weights=args.weights,
        tokenizer_path=Path(args.tokenizer),
        prompts_path=Path(args.prompts),
        out_path=out_path,
        seed=args.seed,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
    )
    print_summary(payload)
    print(f"Saved full results to {out_path}")


if __name__ == "__main__":
    main()
