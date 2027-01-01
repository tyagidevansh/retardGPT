"""Build fresh unseen continued-pretraining shards (Stage 2.6) for retardGPT.

Uses unseen shards:
- fineweb-edu sample/10BT/003_00000.parquet
- cosmopedia-v2 train-00003-of-00104.parquet
- OpenPipe/hacker-news data/train-00007..009-of-00039.parquet
- remaining ELI5 Q&A pairs (after row 220,000)
- additional sarcastic Reddit comment pairs (offset past Stage 2.5, dark humor kept)
- differently-sampled scrubbed internet replay from data/raw/buckets_mega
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

from build_stage2_5 import is_clean, load_hn, load_parquet_text, tokenize_buckets, write_doc

REPLY_ID_ECHO_RE = re.compile(r"(?m)^>>\d{4,}\s*")


def load_eli5_tail(bf, seen, counts, skip_docs: int = 220000, max_docs: int = 120000) -> None:
    local = hf_hub_download(
        repo_id="sentence-transformers/eli5",
        filename="pair/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    seen_clean = 0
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
                seen_clean += 1
                if seen_clean <= skip_docs:
                    continue
                if write_doc(bf, seen, counts, "eli5_qa_tail", doc):
                    kept += 1
                    if kept >= max_docs:
                        break
        if kept >= max_docs:
            break
    print(f"[eli5_qa_tail] kept {kept:,} (skipped first {skip_docs:,})", flush=True)


def load_sarcasm_tail(bf, seen, counts, skip_docs: int = 60000, max_docs: int = 80000) -> None:
    local = hf_hub_download(
        repo_id="marcbishara/sarcasm-on-reddit",
        filename="data/reward_train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    seen_clean = 0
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
                seen_clean += 1
                if seen_clean <= skip_docs:
                    continue
                if write_doc(bf, seen, counts, "sarcasm_reddit_tail", doc):
                    kept += 1
                    if kept >= max_docs:
                        break
        if kept >= max_docs:
            break
    print(f"[sarcasm_reddit_tail] kept {kept:,} (skipped first {skip_docs:,})", flush=True)


def load_internet_replay_tail(bf, seen, counts, seed: int) -> None:
    # Iterate buckets in reverse order so we pull mostly different internet docs than Stage 2.5.
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"), reverse=True)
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
    print(f"[internet_replay_tail] kept {sum(src_counts.values()):,}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket-dir", default="data/raw/buckets_stage2_6")
    parser.add_argument("--out-dir", default="data/shards_stage2_6")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--seed", type=int, default=2029)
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
            ["sample/10BT/003_00000.parquet"],
            "fineweb_edu",
            max_per_shard=220000,
        )
        load_parquet_text(
            bfs, seen, counts,
            "HuggingFaceTB/smollm-corpus",
            ["cosmopedia-v2/train-00003-of-00104.parquet"],
            "cosmopedia",
            max_per_shard=110000,
        )
        load_hn(
            bfs, seen, counts,
            [
                "data/train-00007-of-00039.parquet",
                "data/train-00008-of-00039.parquet",
                "data/train-00009-of-00039.parquet",
            ],
            max_per_shard=120000,
        )
        load_eli5_tail(bfs, seen, counts, skip_docs=220000, max_docs=120000)
        load_sarcasm_tail(bfs, seen, counts, skip_docs=60000, max_docs=80000)
        load_internet_replay_tail(bfs, seen, counts, seed=args.seed)
    finally:
        for f in bfs:
            f.close()

    print("Source counts:", json.dumps(counts, indent=2), flush=True)
    tokenize_buckets(bdir, Path(args.out_dir), args.tokenizer, val_frac=0.01, seed=args.seed)
    print(f"Total shard build time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
