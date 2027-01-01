import argparse
import csv
import glob
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

TURN_RE = re.compile(r"<\|(user|assistant)\|>\n(.*?)<\|end\|>", re.DOTALL)

AI_SLOP_RE = re.compile(
    r"(as an ai|language model|artificial intelligence|i don'?t have access|i do not have access|"
    r"i'?m sorry,? i can|i cannot fulfill|helpful assistant|feel free to ask|let me know if|"
    r"i'?m just a bot|i am a bot|your homework|seek professional|it is important to note|"
    r"in conclusion|as a reminder|how can i help you today|certainly!|of course!|"
    r"i'?d be happy to|here are some|https?://|www\.|edit:|edit\s*:|\br/\w+|u/\w+|"
    r"deleted|\[removed\]|\[user\s*\d|\(user\s*\d|_URL_\d+_|\bURL_\d+\b)",
    re.IGNORECASE,
)

ELI5_BAD_Q_RE = re.compile(
    r"(^eli5:?\s*|\[.*?\]|\(.*?nsfw.*?\)|https?://)",
    re.IGNORECASE,
)

BAD_ALPACA_RE = re.compile(
    r"(email|essay|letter|poem|resume|cover letter|translate|summarize|rewrite|"
    r"paraphrase|following passage|given text|below sentence|python function|"
    r"javascript|sql|json|html|bullet point|numbered list|\n\s*1\.|\n\s*- )",
    re.IGNORECASE,
)

JOKE_PROMPTS = [
    "tell me a joke",
    "make me laugh",
    "hit me with a joke",
    "say something funny",
    "got any jokes",
]


def clean_text(text: str) -> str:
    t = text.strip()
    t = re.sub(r"\s+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


def is_clean_reply(text: str, min_len: int = 12, max_len: int = 420) -> bool:
    t = text.strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if AI_SLOP_RE.search(t):
        return False
    if t.count("*") >= 6 or t.count("```") >= 1:
        return False
    return True


def load_jsonl_upsampled(path: Path, upsample: int, label: str) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = rows * upsample
    print(f"[{label}] {len(rows)} base x{upsample} = {len(out):,}", flush=True)
    return out


def load_eli5(max_rows: int = 5500, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="sentence-transformers/eli5",
        filename="pair/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    candidates = []
    seen_q = set()
    for batch in pf.iter_batches(batch_size=8192):
        data = batch.to_pydict()
        qs = data.get("question") or []
        ans = data.get("answer") or []
        for q, a in zip(qs, ans):
            if not q or not a:
                continue
            qt = clean_text(ELI5_BAD_Q_RE.sub("", str(q)))
            at = clean_text(str(a))
            if not (14 <= len(qt) <= 150) or "_url_" in qt.lower():
                continue
            if not qt.endswith("?") and not qt.lower().startswith(("why ", "how ", "what ", "who ", "when ", "where ", "do ", "does ", "is ", "are ", "can ")):
                continue
            if not is_clean_reply(at, min_len=45, max_len=380):
                continue
            if at.startswith(">") or at.startswith("As someone"):
                continue
            # Unwrap markdown links like [word](_URL_0_) if not already caught.
            at = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", at)
            if "_URL_" in at or "URL_" in at:
                continue
            # Prefer complete sentences ending cleanly.
            if at[-1] not in ".!?":
                continue
            qk = qt.lower()
            if qk in seen_q:
                continue
            seen_q.add(qk)
            candidates.append({"messages": [{"role": "user", "content": qt.lower()}, {"role": "assistant", "content": at}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[eli5] kept {len(out):,} / {len(candidates):,} filtered candidates", flush=True)
    return out


def parse_persona_chat_conv(raw: str) -> list[dict]:
    msgs = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("User 1:"):
            role = "user"
            content = line[len("User 1:"):].strip()
        elif line.startswith("User 2:"):
            role = "assistant"
            content = line[len("User 2:"):].strip()
        else:
            continue
        if not content:
            continue
        if msgs and msgs[-1]["role"] == role:
            msgs[-1]["content"] += " " + content
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def load_persona_chat(max_rows: int = 1600, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="google/Synthetic-Persona-Chat",
        filename="data/Synthetic-Persona-Chat_train.csv",
        repo_type="dataset",
    )
    candidates = []
    with open(local, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            raw = row.get("Best Generated Conversation") or ""
            if not raw or "[" in raw or "]" in raw or "(user" in raw.lower():
                continue
            msgs = parse_persona_chat_conv(raw)
            if any("user 1" in m["content"].lower() or "user 2" in m["content"].lower() for m in msgs):
                continue
            if len(msgs) < 4 or msgs[0]["role"] != "user":
                continue
            # Keep compact 4-6 turn windows so context stays punchy.
            if len(msgs) > 6:
                msgs = msgs[:6]
            if msgs[-1]["role"] != "assistant":
                msgs = msgs[:-1]
            if len(msgs) < 4:
                continue
            if any(AI_SLOP_RE.search(m["content"]) for m in msgs):
                continue
            if any(len(m["content"]) < 8 or len(m["content"]) > 240 for m in msgs):
                continue
            # Drop bland generic greetings that teach robotic chatter.
            joined = " ".join(m["content"].lower() for m in msgs)
            if "my name is" in joined and "nice to meet you" in joined and len(msgs) <= 4:
                continue
            candidates.append({"messages": msgs})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[synthetic_persona_chat] kept {len(out):,} / {len(candidates):,} multi-turn convs", flush=True)
    return out


def load_multiturn_discord(max_rows: int = 2600, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    candidates = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["source"] != "discord":
                    continue
                matches = TURN_RE.findall(r["text"])
                # Prioritize real multi-turn chats (4 to 8 turns).
                if len(matches) < 4 or len(matches) > 8 or matches[0][0] != "user":
                    continue
                msgs = [{"role": role, "content": clean_text(content)} for role, content in matches if content.strip()]
                if len(msgs) < 4 or msgs[0]["role"] != "user":
                    continue
                if msgs[-1]["role"] != "assistant":
                    msgs = msgs[:-1]
                if len(msgs) < 4:
                    continue
                assts = [m["content"] for m in msgs if m["role"] == "assistant"]
                if any(not is_clean_reply(a, min_len=14, max_len=240) for a in assts):
                    continue
                if any(AI_SLOP_RE.search(m["content"]) for m in msgs):
                    continue
                # Require some actual substance across assistant replies.
                if sum(len(a) for a in assts) / len(assts) < 28:
                    continue
                candidates.append({"messages": msgs})
                if len(candidates) >= max_rows * 4:
                    break
        if len(candidates) >= max_rows * 4:
            break
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[discord_multiturn] kept {len(out):,} multi-turn convs", flush=True)
    return out


def load_short_alpaca_facts(max_rows: int = 1200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="yahma/alpaca-cleaned",
        filename="alpaca_data_cleaned.json",
        repo_type="dataset",
    )
    data = json.loads(Path(local).read_text(encoding="utf-8"))
    candidates = []
    for row in data:
        inst = clean_text(row.get("instruction") or "")
        inp = clean_text(row.get("input") or "")
        resp = clean_text(row.get("output") or "")
        if inp or not inst or not resp:
            continue
        if not (12 <= len(inst) <= 120):
            continue
        if not is_clean_reply(resp, min_len=10, max_len=240):
            continue
        if BAD_ALPACA_RE.search(inst) or BAD_ALPACA_RE.search(resp):
            continue
        # Only keep factual/conceptual question prompts.
        il = inst.lower()
        if not (il.endswith("?") or il.startswith(("what ", "why ", "how ", "who ", "where ", "when ", "explain ", "define ", "name "))):
            continue
        candidates.append({"messages": [{"role": "user", "content": il}, {"role": "assistant", "content": resp}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[alpaca_short_facts] kept {len(out):,} / {len(candidates):,} candidates", flush=True)
    return out


def load_reddit_jokes(max_rows: int = 900, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="corbt/reddit_jokes",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    candidates = []
    for batch in pf.iter_batches(batch_size=4096):
        data = batch.to_pydict()
        titles = data.get("title") or []
        bodies = data.get("selftext") or data.get("body") or []
        scores = data.get("score") or [10] * len(titles)
        for t, b, s in zip(titles, bodies, scores):
            if not t or not b:
                continue
            try:
                if s is not None and int(s) < 25:
                    continue
            except (ValueError, TypeError):
                pass
            joke = f"{str(t).strip()} {str(b).strip()}".strip()
            if is_clean_reply(joke, min_len=24, max_len=260):
                candidates.append((str(t).strip(), str(b).strip(), joke))
    rng.shuffle(candidates)
    out = []
    for i, (setup, punch, full) in enumerate(candidates[:max_rows]):
        if i % 2 == 0 and 12 <= len(setup) <= 120 and len(punch) <= 160:
            out.append({"messages": [{"role": "user", "content": setup}, {"role": "assistant", "content": punch.lower()}]})
        else:
            out.append({"messages": [{"role": "user", "content": rng.choice(JOKE_PROMPTS)}, {"role": "assistant", "content": full.lower()}]})
    print(f"[reddit_jokes] kept {len(out):,}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona-seed", default="data/sft/persona_seed.jsonl")
    parser.add_argument("--persona-mt", default="data/sft_v2/persona_multiturn.jsonl")
    parser.add_argument("--out-dir", default="data/sft_v2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    # Lower upsample than v1 (15x caused template regurgitation).
    all_rows.extend(load_jsonl_upsampled(Path(args.persona_seed), upsample=4, label="persona_seed"))
    all_rows.extend(load_jsonl_upsampled(Path(args.persona_mt), upsample=6, label="persona_multiturn"))
    all_rows.extend(load_eli5(max_rows=5500, seed=args.seed))
    all_rows.extend(load_persona_chat(max_rows=1600, seed=args.seed))
    all_rows.extend(load_multiturn_discord(max_rows=2600, seed=args.seed))
    all_rows.extend(load_short_alpaca_facts(max_rows=1200, seed=args.seed))
    all_rows.extend(load_reddit_jokes(max_rows=900, seed=args.seed))

    rng.shuffle(all_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(240, int(len(all_rows) * 0.03))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    mt_count = sum(1 for r in train_rows if len(r["messages"]) >= 4)
    print(
        f"Saved {len(train_rows):,} train ({mt_count:,} multi-turn, {100*mt_count/max(1,len(train_rows)):.1f}%) "
        f"and {len(val_rows):,} val examples to {out_dir}"
    )


if __name__ == "__main__":
    main()
