"""Build fresh continued-pretraining shards (Stage 2.5 overnight) for retardGPT.

Mixes unseen fineweb-edu, cosmopedia-v2, hacker-news (HTML cleaned), ELI5 Q&A,
clean sarcastic Reddit comment pairs (keeping dark/edgy humor), Reddit jokes,
and a scrubbed replay slice of authentic internet docs so coherence rises
without losing the funny, non-corporate voice.
"""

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
import xxhash

from tokenizer import load_tokenizer

REPLY_ID_ECHO_RE = re.compile(r"(?m)^>>\d{4,}\s*")
COMMA_SPAM_RE = re.compile(r"(?:,\s*){6,}")
URL_PLACEHOLDER_RE = re.compile(r"_URL_\d+_", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]+>")
HYPHEN_LOOP_RE = re.compile(r"([a-z0-9]+-)\1{3,}", re.IGNORECASE)


def is_clean(text: str, min_len: int = 50, max_len: int = 4096) -> bool:
    if len(text) < min_len or len(text) > max_len:
        return False
    if COMMA_SPAM_RE.search(text) or URL_PLACEHOLDER_RE.search(text) or HYPHEN_LOOP_RE.search(text):
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) >= 3 and (len(set(lines)) / len(lines)) < 0.72:
        return False
    words = text.lower().split()
    if len(words) >= 12 and (len(set(words)) / len(words)) < 0.35:
        return False
    return True


def write_doc(bf, seen: set[int], counts: dict[str, int], source: str, text: str) -> bool:
    h = xxhash.xxh64_intdigest(text.lower().encode("utf-8"))
    if h in seen:
        return False
    seen.add(h)
    bf[h & 15].write(json.dumps({"source": source, "text": text}) + "\n")
    counts[source] = counts.get(source, 0) + 1
    return True


def load_parquet_text(bf, seen, counts, repo: str, shards: list[str], source: str, max_per_shard: int) -> None:
    for rel in shards:
        print(f"[{source}] downloading {rel}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        pf = pq.ParquetFile(local)
        kept = 0
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.to_pydict()["text"]:
                if not txt or len(txt) < 180:
                    continue
                cleaned = txt[:4096].strip()
                if is_clean(cleaned, min_len=180, max_len=4096):
                    if write_doc(bf, seen, counts, source, cleaned):
                        kept += 1
                        if kept >= max_per_shard:
                            break
            if kept >= max_per_shard:
                break
        print(f"[{source}] {rel} kept {kept:,}", flush=True)


def load_hn(bf, seen, counts, shards: list[str], max_per_shard: int) -> None:
    repo = "OpenPipe/hacker-news"
    for rel in shards:
        print(f"[hacker_news] downloading {rel}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        pf = pq.ParquetFile(local)
        kept = 0
        for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
            for raw in batch.to_pydict()["text"]:
                if not raw or not isinstance(raw, str):
                    continue
                txt = html.unescape(raw).replace("<p>", "\n\n").strip()
                txt = HTML_TAG_RE.sub("", txt).strip()
                if is_clean(txt, min_len=70, max_len=3500):
                    if write_doc(bf, seen, counts, "hacker_news", txt):
                        kept += 1
                        if kept >= max_per_shard:
                            break
            if kept >= max_per_shard:
                break
        print(f"[hacker_news] {rel} kept {kept:,}", flush=True)


def load_eli5_docs(bf, seen, counts, max_docs: int) -> None:
    local = hf_hub_download(
        repo_id="sentence-transformers/eli5",
        filename="pair/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    kept = 0
    for batch in pf.iter_batches(batch_size=8192):
        d = batch.to_pydict()
        for q, a in zip(d.get("question") or [], d.get("answer") or []):
            if not q or not a:
                continue
            qt = str(q).strip()
            at = str(a).strip()
            if "_url_" in qt.lower() or "_url_" in at.lower():
                continue
            doc = f"<|user|>\n{qt}\n<|assistant|>\n{at}<|end|>"
            if is_clean(doc, min_len=80, max_len=1800):
                if write_doc(bf, seen, counts, "eli5_qa", doc):
                    kept += 1
                    if kept >= max_docs:
                        break
        if kept >= max_docs:
            break
    print(f"[eli5_qa] kept {kept:,}", flush=True)


def load_sarcasm_docs(bf, seen, counts, max_docs: int) -> None:
    local = hf_hub_download(
        repo_id="marcbishara/sarcasm-on-reddit",
        filename="data/reward_train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    kept = 0
    for batch in pf.iter_batches(batch_size=16384):
        d = batch.to_pydict()
        for lbl, sc, par, com in zip(d["label"], d["score"], d["parent_comment"], d["comment"]):
            if lbl != 1 or (sc or 0) < 2 or not par or not com:
                continue
            pt = str(par).strip()
            ct = str(com).strip()
            if len(pt) < 12 or len(ct) < 8 or len(pt) > 400 or len(ct) > 400:
                continue
            doc = f"<|user|>\n{pt}\n<|assistant|>\n{ct}<|end|>"
            if is_clean(doc, min_len=50, max_len=900):
                if write_doc(bf, seen, counts, "sarcasm_reddit", doc):
                    kept += 1
                    if kept >= max_docs:
                        break
        if kept >= max_docs:
            break
    print(f"[sarcasm_reddit] kept {kept:,}", flush=True)


def load_jokes_docs(bf, seen, counts, max_docs: int) -> None:
    local = hf_hub_download(
        repo_id="corbt/reddit_jokes",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    kept = 0
    for batch in pf.iter_batches(batch_size=8192):
        d = batch.to_pydict()
        for t, b, s in zip(d.get("title") or [], d.get("selftext") or [], d.get("score") or []):
            if not t or not b:
                continue
            try:
                if s is not None and int(s) < 5:
                    continue
            except (ValueError, TypeError):
                pass
            doc = f"<|user|>\n{str(t).strip()}\n<|assistant|>\n{str(b).strip().lower()}<|end|>"
            if is_clean(doc, min_len=45, max_len=900):
                if write_doc(bf, seen, counts, "reddit_jokes", doc):
                    kept += 1
                    if kept >= max_docs:
                        break
        if kept >= max_docs:
            break
    print(f"[reddit_jokes] kept {kept:,}", flush=True)


def load_internet_replay(bf, seen, counts, seed: int) -> None:
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    caps = {
        "discord": 70000,
        "greentext_anon": 40000,
        "reddit_tifu": 35000,
        "reddit_bestof": 35000,
        "reddit_Showerthoughts": 25000,
        "tumblr": 30000,
        "twitter": 20000,
        "chan_3": 20000,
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
                txt = REPLY_ID_ECHO_RE.sub("", r["text"]).strip()
                if is_clean(txt, min_len=45, max_len=2400):
                    if write_doc(bf, seen, counts, f"replay_{src}", txt):
                        src_counts[src] = src_counts.get(src, 0) + 1
    print(f"[internet_replay] kept {sum(src_counts.values()):,}", flush=True)


def tokenize_buckets(bucket_dir: Path, out_dir: Path, tok_path: str, val_frac: float = 0.01, seed: int = 2027) -> None:
    tok = load_tokenizer(tok_path)
    eos_id = tok.token_to_id("<|eos|>")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    train_buf: list[int] = []
    val_buf: list[int] = []
    total_train = 0
    total_val = 0
    train_f = (out_dir / "train.bin").open("wb")
    val_f = (out_dir / "val.bin").open("wb")
    try:
        for p in sorted(bucket_dir.glob("b*.jsonl")):
            rows = [json.loads(ln)["text"] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rng.shuffle(rows)
            for txt in rows:
                ids = tok.encode(txt).ids
                if eos_id is not None:
                    ids.append(eos_id)
                if rng.random() < val_frac:
                    val_buf.extend(ids)
                else:
                    train_buf.extend(ids)
            if train_buf:
                arr = np.asarray(train_buf, dtype=np.uint16)
                arr.tofile(train_f)
                total_train += arr.size
                train_buf.clear()
            if val_buf:
                arr = np.asarray(val_buf, dtype=np.uint16)
                arr.tofile(val_f)
                total_val += arr.size
                val_buf.clear()
            print(f"  tokenized {p.name} | train={total_train:,} | val={total_val:,}", flush=True)
    finally:
        train_f.close()
        val_f.close()
    (out_dir / "meta.json").write_text(json.dumps({
        "train_tokens": int(total_train),
        "val_tokens": int(total_val),
        "tokenizer_path": tok_path,
    }, indent=2))
    print(f"Done. train_tokens={total_train:,}, val_tokens={total_val:,} -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket-dir", default="data/raw/buckets_stage2_5")
    parser.add_argument("--out-dir", default="data/shards_stage2_5")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    t0 = time.perf_counter()
    bdir = Path(args.bucket_dir)
    bdir.mkdir(parents=True, exist_ok=True)
    bfs = [(bdir / f"b{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(16)]
    seen: set[int] = set()
    counts: dict[str, int] = {}
    try:
        load_parquet_text(
            bfs, seen, counts,
            "HuggingFaceFW/fineweb-edu",
            ["sample/10BT/002_00000.parquet"],
            "fineweb_edu",
            max_per_shard=220000,
        )
        load_parquet_text(
            bfs, seen, counts,
            "HuggingFaceTB/smollm-corpus",
            ["cosmopedia-v2/train-00002-of-00104.parquet"],
            "cosmopedia",
            max_per_shard=100000,
        )
        load_hn(
            bfs, seen, counts,
            [
                "data/train-00004-of-00039.parquet",
                "data/train-00005-of-00039.parquet",
                "data/train-00006-of-00039.parquet",
            ],
            max_per_shard=120000,
        )
        load_eli5_docs(bfs, seen, counts, max_docs=220000)
        load_sarcasm_docs(bfs, seen, counts, max_docs=60000)
        load_jokes_docs(bfs, seen, counts, max_docs=35000)
        load_internet_replay(bfs, seen, counts, seed=args.seed)
    finally:
        for f in bfs:
            f.close()

    print("Source counts:", json.dumps(counts, indent=2), flush=True)
    tokenize_buckets(bdir, Path(args.out_dir), args.tokenizer, val_frac=0.01, seed=args.seed)
    print(f"Total shard build time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
