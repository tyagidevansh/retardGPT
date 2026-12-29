"""Build large ~850M token Stage 2 shard using unseen smart prose and scrubbed internet text."""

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
HYPHEN_LOOP_RE = re.compile(r"([a-z0-9]+-)\1{3,}", re.IGNORECASE)


def is_clean_doc(text: str, min_len: int = 40, max_len: int = 4200) -> bool:
    if len(text) < min_len or len(text) > max_len:
        return False
    if QRESEARCH_RE.search(text) or COMMA_SPAM_RE.search(text) or HYPHEN_LOOP_RE.search(text):
        return False
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 3 and (len(set(lines)) / len(lines)) < 0.72:
        return False
    words = text.lower().split()
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.35:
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


def write_doc(bucket_files, seen: set[int], counts: dict[str, int], source: str, text: str) -> bool:
    h = xxhash.xxh64_intdigest(text.lower().encode("utf-8"))
    if h in seen:
        return False
    seen.add(h)
    bucket_files[h & 15].write(json.dumps({"source": source, "text": text}) + "\n")
    counts[source] = counts.get(source, 0) + 1
    return True


def load_fineweb_edu_shards(bucket_files, seen, counts, shards: list[str], max_per_shard: int) -> None:
    repo = "HuggingFaceFW/fineweb-edu"
    for rel in shards:
        print(f"[fineweb-edu] downloading {rel}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        pf = pq.ParquetFile(local)
        kept = 0
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.to_pydict()["text"]:
                if not txt or len(txt) < 200:
                    continue
                cleaned = txt[:4200].strip()
                if is_clean_doc(cleaned, min_len=200, max_len=4200):
                    if write_doc(bucket_files, seen, counts, "fineweb_edu", cleaned):
                        kept += 1
                        if kept >= max_per_shard:
                            break
            if kept >= max_per_shard:
                break
        print(f"[fineweb-edu] {rel} kept {kept:,} docs", flush=True)


def load_cosmopedia_shards(bucket_files, seen, counts, shards: list[str], max_per_shard: int) -> None:
    repo = "HuggingFaceTB/smollm-corpus"
    for rel in shards:
        print(f"[cosmopedia] downloading {rel}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        pf = pq.ParquetFile(local)
        kept = 0
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.to_pydict()["text"]:
                if not txt or len(txt) < 200:
                    continue
                cleaned = txt[:4200].strip()
                if is_clean_doc(cleaned, min_len=200, max_len=4200):
                    if write_doc(bucket_files, seen, counts, "cosmopedia", cleaned):
                        kept += 1
                        if kept >= max_per_shard:
                            break
            if kept >= max_per_shard:
                break
        print(f"[cosmopedia] {rel} kept {kept:,} docs", flush=True)


def load_hackernews_shards(bucket_files, seen, counts, shards: list[str], max_per_shard: int) -> None:
    repo = "OpenPipe/hacker-news"
    for rel in shards:
        print(f"[hacker-news] downloading {rel}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        pf = pq.ParquetFile(local)
        col = "text" if "text" in pf.schema_arrow.names else pf.schema_arrow.names[0]
        kept = 0
        for batch in pf.iter_batches(batch_size=8192, columns=[col]):
            for raw in batch.to_pydict()[col]:
                if not raw or not isinstance(raw, str):
                    continue
                txt = html.unescape(raw).replace("<p>", "\n\n").strip()
                txt = re.sub(r"<[^>]+>", "", txt).strip()
                if is_clean_doc(txt, min_len=70, max_len=3500):
                    if write_doc(bucket_files, seen, counts, "hacker_news", txt):
                        kept += 1
                        if kept >= max_per_shard:
                            break
            if kept >= max_per_shard:
                break
        print(f"[hacker-news] {rel} kept {kept:,} docs", flush=True)


def load_scrubbed_internet(bucket_files, seen, counts) -> None:
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    if not paths:
        raise FileNotFoundError("Missing data/raw/buckets_mega/b*.jsonl")
    caps = {
        "reddit_bestof": 260000,
        "reddit_WritingPrompts": 240000,
        "reddit_todayilearned": 200000,
        "reddit_tifu": 200000,
        "reddit_Showerthoughts": 160000,
        "reddit_gaming": 160000,
        "reddit_mildlyinteresting": 140000,
        "tumblr": 320000,
        "bluesky": 180000,
        "twitter": 180000,
        "discord": 180000,
        "urbandictionary": 60000,
        "chan_25": 75000,
        "chan_3": 95000,
        "greentext_anon": 55000,
        "irc": 55000,
    }
    src_counts: dict[str, int] = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                src = r["source"]
                cap = caps.get(src, 0)
                if cap <= 0 or src_counts.get(src, 0) >= cap:
                    continue
                cleaned = scrub_internet_doc(r["text"])
                if not is_clean_doc(cleaned, min_len=35, max_len=3500):
                    continue
                if write_doc(bucket_files, seen, counts, f"inet_{src}", cleaned):
                    src_counts[src] = src_counts.get(src, 0) + 1
    print(f"[scrubbed_internet] kept {sum(src_counts.values()):,} docs", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-path", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--shards-dir", default="data/shards_stage2_big")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    buckets_dir = Path("data/raw/buckets_stage2_big")
    buckets_dir.mkdir(parents=True, exist_ok=True)
    bucket_paths = [buckets_dir / f"b{i:02d}.jsonl" for i in range(16)]
    bucket_files = [p.open("w", encoding="utf-8") for p in bucket_paths]

    seen: set[int] = set()
    counts: dict[str, int] = {}
    try:
        # Use fresh unseen parquet shards alongside a broad scrubbed internet pass.
        load_fineweb_edu_shards(
            bucket_files,
            seen,
            counts,
            ["sample/10BT/001_00000.parquet"],
            max_per_shard=450000,
        )
        load_cosmopedia_shards(
            bucket_files,
            seen,
            counts,
            ["cosmopedia-v2/train-00001-of-00104.parquet"],
            max_per_shard=220000,
        )
        load_hackernews_shards(
            bucket_files,
            seen,
            counts,
            [
                "data/train-00001-of-00039.parquet",
                "data/train-00002-of-00039.parquet",
                "data/train-00003-of-00039.parquet",
            ],
            max_per_shard=220000,
        )
        load_scrubbed_internet(bucket_files, seen, counts)
    finally:
        for bf in bucket_files:
            bf.close()

    total_docs = len(seen)
    del seen
    print(f"\nTotal unique Stage 2 long docs: {total_docs:,}", flush=True)
    for k in sorted(counts):
        print(f"  {k:32s}: {counts[k]:,}")

    tokenizer = load_tokenizer(args.tokenizer_path)
    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None

    shards_dir = Path(args.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    train_path = shards_dir / "train.bin"
    val_path = shards_dir / "val.bin"
    val_mod = max(10, int(round(1.0 / max(args.val_ratio, 0.001))))
    chunk = 4096

    tr_toks = 0
    va_toks = 0
    tr_docs = 0
    va_docs = 0
    with train_path.open("wb") as f_tr, val_path.open("wb") as f_va:
        for b_idx, bp in enumerate(bucket_paths):
            texts = [json.loads(ln)["text"] for ln in bp.open("r", encoding="utf-8")]
            rng.shuffle(texts)
            t_items, v_items = [], []
            for t in texts:
                if (xxhash.xxh64_intdigest(t.encode("utf-8")) % val_mod) == 0:
                    v_items.append(t)
                else:
                    t_items.append(t)
            del texts

            for i in tqdm(range(0, len(t_items), chunk), desc=f"Tokenizing bucket {b_idx+1}/16"):
                encs = tokenizer.encode_batch(t_items[i : i + chunk])
                buf = []
                for e in encs:
                    buf.extend(e.ids)
                    buf.append(eos_id)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_tr)
                tr_toks += len(arr)
            tr_docs += len(t_items)

            for i in range(0, len(v_items), chunk):
                encs = tokenizer.encode_batch(v_items[i : i + chunk])
                buf = []
                for e in encs:
                    buf.extend(e.ids)
                    buf.append(eos_id)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_va)
                va_toks += len(arr)
            va_docs += len(v_items)
            del t_items, v_items

    meta = {
        "total_docs": total_docs,
        "train_docs": tr_docs,
        "val_docs": va_docs,
        "train_tokens": tr_toks,
        "val_tokens": va_toks,
        "source_counts": counts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (shards_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done in {meta['elapsed_sec']:.1f}s | train={tr_toks:,} tokens | val={va_toks:,} tokens")


if __name__ == "__main__":
    main()
