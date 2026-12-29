"""Build personality first chaos SFT dataset with zero formal assistant slop."""

import argparse
import glob
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

TURN_RE = re.compile(r"<\|(user|assistant)\|>\n(.*?)<\|end\|>", re.DOTALL)

AI_SLOP_RE = re.compile(
    r"(as an ai|language model|artificial intelligence|i don't have access|i do not have access|"
    r"i'm sorry, i cannot|i cannot fulfill|helpful assistant|feel free to ask|let me know if|"
    r"i'm just a bot|i am a bot|your homework|30 minutes of sleep|seek professional|"
    r"it is important to note|in conclusion|as a reminder|https?://)",
    re.IGNORECASE,
)

JOKE_PROMPTS = [
    "tell me a joke",
    "make me laugh",
    "hit me with a joke",
    "say something funny",
    "got any jokes",
    "entertain me",
]

SLANG_PROMPTS = [
    "what does {w} mean",
    "define {w}",
    "explain {w} to me",
    "whats {w}",
]


def is_fun_reply(text: str, min_len: int = 12, max_len: int = 280) -> bool:
    t = text.strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if AI_SLOP_RE.search(t):
        return False
    return True


def load_persona_seed(path: Path, upsample: int = 15) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"[persona_seed] {len(rows)} base rows x{upsample} = {len(rows) * upsample:,}", flush=True)
    return rows * upsample


def load_reddit_jokes(max_rows: int = 1200, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="corbt/reddit_jokes",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    cols = pf.schema_arrow.names
    print(f"[reddit_jokes] schema: {cols}", flush=True)
    candidates = []
    for batch in pf.iter_batches(batch_size=4096):
        data = batch.to_pydict()
        titles = data.get("title") or data.get("setup") or []
        bodies = data.get("selftext") or data.get("body") or data.get("punchline") or []
        scores = data.get("score") or [10] * len(titles)
        for t, b, s in zip(titles, bodies, scores):
            if not t or not b:
                continue
            try:
                if s is not None and int(s) < 15:
                    continue
            except (ValueError, TypeError):
                pass
            joke = f"{t.strip()} {b.strip()}".strip()
            if is_fun_reply(joke, min_len=24, max_len=260):
                candidates.append((t.strip(), b.strip(), joke))
    rng.shuffle(candidates)
    out = []
    for i, (setup, punch, full) in enumerate(candidates[:max_rows]):
        if i % 2 == 0 and 12 <= len(setup) <= 120 and len(punch) <= 160:
            out.append({"messages": [{"role": "user", "content": setup}, {"role": "assistant", "content": punch.lower()}]})
        else:
            out.append({"messages": [{"role": "user", "content": rng.choice(JOKE_PROMPTS)}, {"role": "assistant", "content": full.lower()}]})
    print(f"[reddit_jokes] kept {len(out):,} examples", flush=True)
    return out


def load_showerthoughts(max_rows: int = 900, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="dmvaldman/showerthought_sft",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    cols = pf.schema_arrow.names
    print(f"[showerthoughts] schema: {cols}", flush=True)
    candidates = []
    for batch in pf.iter_batches(batch_size=4096):
        data = batch.to_pydict()
        if "messages" in data:
            for msgs in data["messages"]:
                if isinstance(msgs, list) and len(msgs) >= 2:
                    u = (msgs[0].get("content") or "").strip()
                    a = (msgs[1].get("content") or "").strip()
                    if u and is_fun_reply(a, min_len=20, max_len=260):
                        candidates.append((u, a))
        elif "problem" in data and "output" in data:
            for u, a in zip(data["problem"], data["output"]):
                if u and a and is_fun_reply(str(a), min_len=20, max_len=260):
                    candidates.append((str(u).strip(), str(a).strip()))
        elif "prompt" in data and "completion" in data:
            for u, a in zip(data["prompt"], data["completion"]):
                if u and a and is_fun_reply(str(a), min_len=20, max_len=260):
                    candidates.append((str(u).strip(), str(a).strip()))
        else:
            # Handle generic 2-column schemas gracefully.
            keys = list(data.keys())
            if len(keys) >= 2:
                for u, a in zip(data[keys[0]], data[keys[1]]):
                    if u and a and is_fun_reply(str(a), min_len=20, max_len=260):
                        candidates.append((str(u).strip(), str(a).strip()))
    rng.shuffle(candidates)
    out = [{"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]} for u, a in candidates[:max_rows]]
    print(f"[showerthoughts] kept {len(out):,} examples", flush=True)
    return out


def load_punchy_discord(max_rows: int = 2000, seed: int = 42) -> list[dict]:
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
                if len(matches) < 2 or matches[0][0] != "user":
                    continue
                msgs = [{"role": role, "content": content.strip()} for role, content in matches if content.strip()]
                assts = [m["content"] for m in msgs if m["role"] == "assistant"]
                if not assts:
                    continue
                # Favor snappy, informal friend banter with no corporate AI boilerplate.
                if any(not is_fun_reply(a, min_len=14, max_len=220) for a in assts):
                    continue
                if any(AI_SLOP_RE.search(m["content"]) for m in msgs):
                    continue
                joined = " ".join(assts)
                # Prefer casual lowercase or slang-flavored replies.
                low_chars = sum(c.islower() for c in joined)
                alpha_chars = max(1, sum(c.isalpha() for c in joined))
                if (low_chars / alpha_chars) < 0.85:
                    continue
                candidates.append({"messages": msgs})
                if len(candidates) >= max_rows * 4:
                    break
        if len(candidates) >= max_rows * 4:
            break
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[discord_chaos] kept {len(out):,} examples", flush=True)
    return out


def load_urban_slang(max_rows: int = 650, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    candidates = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["source"] != "urbandictionary":
                    continue
                txt = r["text"].strip()
                if ": " not in txt:
                    continue
                word, rest = txt.split(": ", 1)
                word = word.strip()
                defn = rest.split("\nexample:")[0].strip()
                if not (2 <= len(word) <= 24) or not is_fun_reply(defn, min_len=20, max_len=200):
                    continue
                prompt = rng.choice(SLANG_PROMPTS).format(w=word.lower())
                candidates.append({"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": defn.lower()}]})
                if len(candidates) >= max_rows * 5:
                    break
        if len(candidates) >= max_rows * 5:
            break
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[urban_slang] kept {len(out):,} examples", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona-seed", default="data/sft/persona_seed.jsonl")
    parser.add_argument("--out-dir", default="data/sft_chaos")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    all_rows.extend(load_persona_seed(Path(args.persona_seed), upsample=15))
    all_rows.extend(load_reddit_jokes(max_rows=1200, seed=args.seed))
    all_rows.extend(load_showerthoughts(max_rows=900, seed=args.seed))
    all_rows.extend(load_punchy_discord(max_rows=2000, seed=args.seed))
    all_rows.extend(load_urban_slang(max_rows=650, seed=args.seed))

    rng.shuffle(all_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(120, int(len(all_rows) * 0.03))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    print(f"Saved {len(train_rows):,} train and {len(val_rows):,} val chaos SFT examples to {out_dir}")


if __name__ == "__main__":
    main()
