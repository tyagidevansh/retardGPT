"""Build Stage 2 cooldown dataset mixing smart prose with scrubbed internet speak."""

import argparse
import glob
import html
import json
from pathlib import Path
import random
import re
import time

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
import xxhash

from tokenizer import load_tokenizer

QRESEARCH_RE = re.compile(r">>>/\w+/\d+|notable:\s*(?:,\s*){3,}", re.IGNORECASE)
COMMA_SPAM_RE = re.compile(r"(?:,\s*){6,}")
REPLY_ID_ECHO_RE = re.compile(r"(?m)^>>\d{4,}\s*")


def is_clean_internet_doc(text: str) -> bool:
    if len(text) < 40 or len(text) > 3500:
        return False
    if QRESEARCH_RE.search(text) or COMMA_SPAM_RE.search(text):
        return False
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 3:
        # Drop heavily self-repeating docs that teach looping.
        unique_ratio = len(set(lines)) / len(lines)
        if unique_ratio < 0.72:
            return False
    words = text.lower().split()
    if len(words) >= 12:
        # Reject repetitive word walls.
        if len(set(words)) / len(words) < 0.35:
            return False
    return True


def scrub_internet_doc(text: str) -> str:
    text = REPLY_ID_ECHO_RE.sub("", text)
    lines = [ln.strip() for ln in text.split("\n")]
    deduped: list[str] = []
    for ln in lines:
        if ln and deduped and ln.lower() == deduped[-1].lower():
            continue
        deduped.append(ln)
    return "\n".join(deduped).strip()


def load_fineweb_edu(max_docs: int = 120000) -> list[str]:
    repo = "HuggingFaceFW/fineweb-edu"
    rel = "sample/10BT/000_00000.parquet"
    print(f"[fineweb-edu] downloading {rel}", flush=True)
    local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
    pf = pq.ParquetFile(local)
    out: list[str] = []
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        for txt in batch.to_pydict()["text"]:
            if not txt or len(txt) < 200:
                continue
            out.append(txt[:4500].strip())
            if len(out) >= max_docs:
                print(f"[fineweb-edu] kept {len(out):,} docs", flush=True)
                return out
    print(f"[fineweb-edu] kept {len(out):,} docs", flush=True)
    return out


def load_cosmopedia(max_docs: int = 60000) -> list[str]:
    repo = "HuggingFaceTB/smollm-corpus"
    rel = "cosmopedia-v2/train-00000-of-00104.parquet"
    print(f"[cosmopedia] downloading {rel}", flush=True)
    local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
    pf = pq.ParquetFile(local)
    out: list[str] = []
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        for txt in batch.to_pydict()["text"]:
            if not txt or len(txt) < 200:
                continue
            out.append(txt[:4500].strip())
            if len(out) >= max_docs:
                print(f"[cosmopedia] kept {len(out):,} docs", flush=True)
                return out
    print(f"[cosmopedia] kept {len(out):,} docs", flush=True)
    return out


def load_hackernews(max_docs: int = 120000) -> list[str]:
    repo = "OpenPipe/hacker-news"
    rel = "data/train-00000-of-00039.parquet"
    print(f"[hacker-news] downloading {rel}", flush=True)
    local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
    pf = pq.ParquetFile(local)
    col = "text" if "text" in pf.schema_arrow.names else pf.schema_arrow.names[0]
    out: list[str] = []
    for batch in pf.iter_batches(batch_size=8192, columns=[col]):
        for raw in batch.to_pydict()[col]:
            if not raw or not isinstance(raw, str):
                continue
            txt = html.unescape(raw).replace("<p>", "\n\n").strip()
            txt = re.sub(r"<[^>]+>", "", txt).strip()
            if 80 <= len(txt) <= 3500:
                out.append(txt)
                if len(out) >= max_docs:
                    print(f"[hacker-news] kept {len(out):,} docs", flush=True)
                    return out
    print(f"[hacker-news] kept {len(out):,} docs", flush=True)
    return out


def load_scrubbed_internet(max_docs: int = 500000, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    if not paths:
        raise FileNotFoundError("Missing data/raw/buckets_mega/b*.jsonl")
    # Downweight repetitive greentext_simple and overly raw chan quote echoes slightly.
    caps = {
        "reddit_bestof": 140000,
        "reddit_Showerthoughts": 90000,
        "reddit_tifu": 100000,
        "reddit_gaming": 80000,
        "reddit_mildlyinteresting": 70000,
        "reddit_WritingPrompts": 110000,
        "reddit_todayilearned": 90000,
        "tumblr": 140000,
        "bluesky": 80000,
        "twitter": 80000,
        "discord": 90000,
        "urbandictionary": 40000,
        "chan_25": 45000,
        "chan_3": 60000,
        "greentext_anon": 35000,
        "irc": 30000,
    }
    counts: dict[str, int] = {}
    out: list[str] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                src = r["source"]
                cap = caps.get(src, 0)
                if cap <= 0 or counts.get(src, 0) >= cap:
                    continue
                cleaned = scrub_internet_doc(r["text"])
                if not is_clean_internet_doc(cleaned):
                    continue
                out.append(cleaned)
                counts[src] = counts.get(src, 0) + 1
    rng.shuffle(out)
    out = out[:max_docs]
    print(f"[scrubbed_internet] kept {len(out):,} docs", flush=True)
    for k in sorted(counts):
        print(f"  {k:28s}: {counts[k]:,}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-path", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--shards-dir", default="data/shards_stage2")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--val-ratio", type=float, default=0.015)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)

    docs = []
    docs.extend(load_fineweb_edu(max_docs=240000))
    docs.extend(load_cosmopedia(max_docs=120000))
    docs.extend(load_hackernews(max_docs=240000))
    docs.extend(load_scrubbed_internet(max_docs=850000, seed=args.seed))

    # Deduplicate exact matches across sources.
    seen: set[int] = set()
    unique_docs: list[str] = []
    for d in docs:
        h = xxhash.xxh64_intdigest(d.lower().encode("utf-8"))
        if h in seen:
            continue
        seen.add(h)
        unique_docs.append(d)
    del docs, seen
    rng.shuffle(unique_docs)
    print(f"Total unique Stage 2 docs: {len(unique_docs):,}", flush=True)

    tokenizer = load_tokenizer(args.tokenizer_path)
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None

    shards_dir = Path(args.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    val_count = max(2000, int(len(unique_docs) * args.val_ratio))
    val_docs = unique_docs[:val_count]
    train_docs = unique_docs[val_count:]

    def write_shard(items: list[str], path: Path, label: str) -> int:
        toks = 0
        chunk = 4096
        with path.open("wb") as fout:
            for i in tqdm(range(0, len(items), chunk), desc=f"Tokenizing {label}"):
                encs = tokenizer.encode_batch(items[i : i + chunk])
                buf = []
                for e in encs:
                    buf.extend(e.ids)
                    buf.append(eos_id)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(fout)
                toks += len(arr)
        return toks

    tr_toks = write_shard(train_docs, shards_dir / "train.bin", "stage2_train")
    va_toks = write_shard(val_docs, shards_dir / "val.bin", "stage2_val")

    meta = {
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": tr_toks,
        "val_tokens": va_toks,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (shards_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done in {meta['elapsed_sec']:.1f}s | train={tr_toks:,} tokens | val={va_toks:,} tokens")


if __name__ == "__main__":
    main()
