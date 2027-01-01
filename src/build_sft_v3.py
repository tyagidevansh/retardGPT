"""Build high-signal SFT v3 dataset.

Drops noisy random Discord chats, bland Synthetic-Persona-Chat, and Urban Dictionary.
Balances punchy persona + multi-turn follow-ups (~32%), concise ELI5 (~44%),
short factual Q&A (~11%), and high-score Reddit jokes (~13%).
"""

import argparse
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

AI_SLOP_RE = re.compile(
    r"(as an ai|language model|artificial intelligence|i don'?t have access|i do not have access|"
    r"i'?m sorry,? i can|i cannot fulfill|helpful assistant|feel free to ask|let me know if|"
    r"i'?m just a bot|i am a bot|your homework|seek professional|it is important to note|"
    r"in conclusion|as a reminder|certainly!|of course!|i'?d be happy to|https?://|www\.|"
    r"edit:|edit\s*:|\br/\w+|u/\w+|_url_\d+|deleted|\[removed\]|here are some)",
    re.IGNORECASE,
)

ELI5_BAD_Q_RE = re.compile(r"(^eli5:?\s*|\[.*?\]|\(.*?nsfw.*?\))", re.IGNORECASE)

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


def is_clean(text: str, min_len: int = 12, max_len: int = 280) -> bool:
    t = text.strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if AI_SLOP_RE.search(t):
        return False
    if t.count("*") >= 4 or t.count("```") >= 1 or "[" in t or "]" in t:
        return False
    return True


def load_jsonl_upsampled(path: Path, upsample: int, label: str) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = rows * upsample
    print(f"[{label}] {len(rows)} base x{upsample} = {len(out):,}", flush=True)
    return out


def load_clean_eli5(max_rows: int = 2200, seed: int = 42) -> list[dict]:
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
        d = batch.to_pydict()
        for q, a in zip(d.get("question") or [], d.get("answer") or []):
            if not q or not a:
                continue
            qt = clean_text(ELI5_BAD_Q_RE.sub("", str(q)))
            at = clean_text(str(a))
            if not (14 <= len(qt) <= 130) or "_url_" in qt.lower() or "http" in qt.lower():
                continue
            if not qt.endswith("?") and not qt.lower().startswith(("why ", "how ", "what ", "who ", "when ", "where ", "do ", "does ", "is ", "are ", "can ")):
                continue
            if not is_clean(at, min_len=45, max_len=260):
                continue
            if at.startswith((">", "As someone", "Well,", "Actually,")):
                continue
            if at[-1] not in ".!?":
                continue
            qk = qt.lower()
            if qk in seen_q:
                continue
            seen_q.add(qk)
            candidates.append({"messages": [{"role": "user", "content": qk}, {"role": "assistant", "content": at}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[eli5_short] kept {len(out):,} / {len(candidates):,}", flush=True)
    return out


def load_short_alpaca(max_rows: int = 550, seed: int = 42) -> list[dict]:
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
        if inp or not inst or not resp or not (12 <= len(inst) <= 110):
            continue
        if not is_clean(resp, min_len=8, max_len=190):
            continue
        if BAD_ALPACA_RE.search(inst) or BAD_ALPACA_RE.search(resp):
            continue
        il = inst.lower()
        if not (il.endswith("?") or il.startswith(("what ", "why ", "how ", "who ", "where ", "when ", "explain ", "define "))):
            continue
        candidates.append({"messages": [{"role": "user", "content": il}, {"role": "assistant", "content": resp}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[alpaca_short] kept {len(out):,} / {len(candidates):,}", flush=True)
    return out


def load_reddit_jokes(max_rows: int = 600, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="corbt/reddit_jokes",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    candidates = []
    for batch in pf.iter_batches(batch_size=4096):
        d = batch.to_pydict()
        for t, b, s in zip(d.get("title") or [], d.get("selftext") or [], d.get("score") or []):
            if not t or not b:
                continue
            try:
                if s is not None and int(s) < 30:
                    continue
            except (ValueError, TypeError):
                pass
            joke = f"{str(t).strip()} {str(b).strip()}".strip()
            if is_clean(joke, min_len=24, max_len=220):
                candidates.append((str(t).strip(), str(b).strip(), joke))
    rng.shuffle(candidates)
    out = []
    for i, (setup, punch, full) in enumerate(candidates[:max_rows]):
        if i % 2 == 0 and 12 <= len(setup) <= 100 and len(punch) <= 140:
            out.append({"messages": [{"role": "user", "content": setup}, {"role": "assistant", "content": punch.lower()}]})
        else:
            out.append({"messages": [{"role": "user", "content": rng.choice(JOKE_PROMPTS)}, {"role": "assistant", "content": full.lower()}]})
    print(f"[reddit_jokes] kept {len(out):,}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/sft_v3")
    parser.add_argument("--seed", type=int, default=77)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    all_rows.extend(load_jsonl_upsampled(Path("data/sft/persona_seed.jsonl"), upsample=5, label="persona_seed"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v2/persona_multiturn.jsonl"), upsample=10, label="persona_mt"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v3/extra_persona_mt.jsonl"), upsample=10, label="extra_persona_mt"))
    all_rows.extend(load_clean_eli5(max_rows=2200, seed=args.seed))
    all_rows.extend(load_short_alpaca(max_rows=550, seed=args.seed))
    all_rows.extend(load_reddit_jokes(max_rows=600, seed=args.seed))

    rng.shuffle(all_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(160, int(len(all_rows) * 0.04))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    mt_n = sum(1 for r in train_rows if len(r["messages"]) >= 4)
    print(f"Saved {len(train_rows):,} train ({mt_n:,} multi-turn, {100*mt_n/max(1,len(train_rows)):.1f}%) and {len(val_rows):,} val to {out_dir}")


if __name__ == "__main__":
    main()
