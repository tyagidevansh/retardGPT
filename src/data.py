"""Download, clean, deduplicate, bucket shuffle, and tokenize internet speak datasets."""

import argparse
import ast
import csv
import gzip
import html
import json
from pathlib import Path
import random
import re
import time
from typing import Iterator

from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm
import xxhash

from tokenizer import load_tokenizer, train_tokenizer

DELETED_MARKERS = {"[deleted]", "[removed]", ""}
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]*)\)")
URL_ONLY_RE = re.compile(r"^\s*https?://\S+\s*$")
URL_RE = re.compile(r"https?://\S+")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTINEWLINE_RE = re.compile(r"\n{3,}")
GREENTEXT_HEADER_RE = re.compile(
    r"^(Anonymous\b.*No\.\d+.*|Anonymous\s+\d{2}/\d{2}/\d{2}.*|File:\s*\S+.*|\[image\]|>>\d+.*)$",
    re.MULTILINE | re.IGNORECASE,
)
IRC_TS_RE = re.compile(r"^\[\d{2}:\d{2}\]\s*", re.MULTILINE)
WHITESPACE_ONLY_RE = re.compile(r"^\s*$")

# Minimal filter for severe targeted slurs while leaving profanity, slang, and crude humor intact.
BLOCKLIST_RE = re.compile(
    r"\b(n[i1!|]gg[e3a@4]r|n[i1!|]gg[a@4]s?|f[a@4]gg[o0]t|f[a@4]gs?|k[i1]ke|ch[i1]nk|tr[a@4]nny)\b",
    re.IGNORECASE,
)

BOT_FRAGMENTS = (
    "i am a bot, and this action was performed automatically",
    "please contact the moderators of this subreddit",
    "your submission has been removed",
    "your post has been removed",
)

PROMO_SPAM_FRAGMENTS = (
    "#b2b",
    "#abm",
    "#nft",
    "#airdrop",
    "#web3",
    "#giveaway",
    "#followback",
    "link in bio",
    "dm for promo",
    "check out our new blog",
    "register now for our webinar",
    "subscribe to our newsletter",
)


def is_clean_text(
    text: str,
    min_len: int = 12,
    max_len: int = 4000,
    min_ascii_ratio: float = 0.88,
    drop_promo: bool = False,
) -> bool:
    if not text:
        return False
    stripped = text.strip()
    if len(stripped) < min_len or len(stripped) > max_len:
        return False
    low = stripped.lower()
    if low in DELETED_MARKERS:
        return False
    if URL_ONLY_RE.match(stripped):
        return False
    if any(frag in low for frag in BOT_FRAGMENTS):
        return False
    if drop_promo:
        if any(frag in low for frag in PROMO_SPAM_FRAGMENTS):
            return False
        if stripped.count("#") > 3:
            return False
    if BLOCKLIST_RE.search(stripped):
        return False
    alpha_count = sum(c.isalpha() for c in stripped)
    if alpha_count < max(6, int(0.35 * len(stripped))):
        return False
    ascii_letters = sum(("a" <= c <= "z") or ("A" <= c <= "Z") for c in stripped)
    if alpha_count > 0 and (ascii_letters / alpha_count) < min_ascii_ratio:
        return False
    return True


def normalize_text(text: str, strip_urls: bool = False) -> str:
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("<|end_of_text|>", "")
    if strip_urls:
        text = MD_LINK_RE.sub(r"\1", text)
        text = URL_RE.sub("", text)
    lines = [MULTISPACE_RE.sub(" ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    text = MULTINEWLINE_RE.sub("\n\n", text)
    return text


def iter_reddit_docs(
    subreddits: list[str],
    shards_per_sub: int = 1,
    min_score: int = 1,
    max_docs_per_sub: int | None = None,
) -> Iterator[tuple[str, str]]:
    api = HfApi()
    repo = "HuggingFaceGECLM/REDDIT_comments"
    info = api.dataset_info(repo)
    files_by_sub: dict[str, list[str]] = {}
    for s in info.siblings or []:
        if not s.rfilename.startswith("data/") or not s.rfilename.endswith(".parquet"):
            continue
        sub = s.rfilename.split("/")[1].split("-")[0]
        if sub in subreddits:
            files_by_sub.setdefault(sub, []).append(s.rfilename)

    for sub in subreddits:
        # Prefer newer shards at the tail of sorted filenames when taking a subset.
        all_files = sorted(files_by_sub.get(sub, []))
        candidates = all_files[-shards_per_sub:] if len(all_files) > shards_per_sub else all_files
        emitted = 0
        for rel_path in candidates:
            print(f"[reddit:{sub}] downloading {rel_path}", flush=True)
            local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
            pf = pq.ParquetFile(local)
            cols = [c for c in ("body", "score", "author") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=8192, columns=cols):
                data = batch.to_pydict()
                bodies = data["body"]
                scores = data.get("score")
                authors = data.get("author")
                for i, body in enumerate(bodies):
                    if not body or not isinstance(body, str):
                        continue
                    if authors and authors[i] in {"AutoModerator", "[deleted]"}:
                        continue
                    if scores is not None and scores[i] is not None:
                        try:
                            if int(scores[i]) < min_score:
                                continue
                        except (ValueError, TypeError):
                            pass
                    txt = normalize_text(body, strip_urls=True)
                    if is_clean_text(txt, min_len=20, max_len=2500):
                        yield (f"reddit_{sub}", txt)
                        emitted += 1
                        if max_docs_per_sub and emitted >= max_docs_per_sub:
                            break
                if max_docs_per_sub and emitted >= max_docs_per_sub:
                    break
            if max_docs_per_sub and emitted >= max_docs_per_sub:
                break
        print(f"[reddit:{sub}] kept {emitted:,} docs", flush=True)


def iter_reddit_funny_docs(min_score: int = 2, max_docs: int | None = 400000) -> Iterator[tuple[str, str]]:
    repo = "Binxk/pushshift-reddit"
    rel_path = "analyzed_subreddits/comments/RC_funny.parquet"
    print(f"[reddit:funny] downloading {rel_path}", flush=True)
    try:
        local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
        if Path(local).stat().st_size == 0:
            print(f"[reddit:funny] skipped empty file", flush=True)
            return
        pf = pq.ParquetFile(local)
    except Exception as e:
        print(f"[reddit:funny] skipped ({type(e).__name__}: {e})", flush=True)
        return
    cols = [c for c in ("body", "score", "author") if c in pf.schema_arrow.names]
    if "body" not in cols:
        print(f"[reddit:funny] missing body column: {pf.schema_arrow.names}", flush=True)
        return
    emitted = 0
    for batch in pf.iter_batches(batch_size=8192, columns=cols):
        data = batch.to_pydict()
        bodies = data["body"]
        scores = data.get("score")
        authors = data.get("author")
        for i, body in enumerate(bodies):
            if not body or not isinstance(body, str):
                continue
            if authors and authors[i] in {"AutoModerator", "[deleted]"}:
                continue
            if scores is not None and scores[i] is not None:
                try:
                    if int(scores[i]) < min_score:
                        continue
                except (ValueError, TypeError):
                    pass
            txt = normalize_text(body, strip_urls=True)
            if is_clean_text(txt, min_len=20, max_len=2000):
                yield ("reddit_funny", txt)
                emitted += 1
                if max_docs and emitted >= max_docs:
                    print(f"[reddit:funny] kept {emitted:,} docs", flush=True)
                    return
    print(f"[reddit:funny] kept {emitted:,} docs", flush=True)


def iter_tumblr_docs(
    num_recent_shards: int = 8,
    num_classic_shards: int = 2,
    max_docs: int | None = None,
) -> Iterator[tuple[str, str]]:
    api = HfApi()
    repo = "tiagozip/tumblr"
    info = api.dataset_info(repo)
    note_files = sorted(
        s.rfilename
        for s in (info.siblings or [])
        if s.rfilename.startswith("data/notes/") and s.rfilename.endswith(".parquet")
    )
    mid = len(note_files) // 3
    selected = note_files[mid : mid + num_classic_shards] + note_files[-num_recent_shards:]
    selected = list(dict.fromkeys(selected))
    emitted = 0
    for rel_path in selected:
        print(f"[tumblr] downloading {rel_path}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
        pf = pq.ParquetFile(local)
        cols = [c for c in ("added_text", "reply_text", "tags") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=16384, columns=cols):
            data = batch.to_pydict()
            added = data.get("added_text", [])
            replies = data.get("reply_text", [])
            tags_col = data.get("tags", [])
            n = len(added) if added else len(replies)
            for i in range(n):
                parts = []
                a = added[i] if added else None
                r = replies[i] if replies else None
                if a and isinstance(a, str) and a.strip():
                    parts.append(a.strip())
                if r and isinstance(r, str) and r.strip():
                    parts.append(r.strip())
                if not parts:
                    continue
                body = "\n".join(parts)
                if tags_col and tags_col[i]:
                    raw_tags = tags_col[i]
                    parsed_tags = None
                    if isinstance(raw_tags, list):
                        parsed_tags = raw_tags
                    elif isinstance(raw_tags, str) and raw_tags.startswith("[") and raw_tags != "[]":
                        try:
                            parsed_tags = ast.literal_eval(raw_tags)
                        except (ValueError, SyntaxError):
                            parsed_tags = None
                    if parsed_tags:
                        long_tags = [str(t).strip() for t in parsed_tags if isinstance(t, str) and len(t.strip()) >= 12]
                        if long_tags:
                            body = body + "\n" + " ".join(f"#{t}" for t in long_tags[:4])
                txt = normalize_text(body, strip_urls=True)
                if is_clean_text(txt, min_len=20, max_len=2000):
                    yield ("tumblr", txt)
                    emitted += 1
                    if max_docs and emitted >= max_docs:
                        print(f"[tumblr] kept {emitted:,} docs", flush=True)
                        return
    print(f"[tumblr] kept {emitted:,} docs", flush=True)


def iter_twitter_docs(num_shards: int = 4, min_likes: int = 2, max_docs: int | None = 800000) -> Iterator[tuple[str, str]]:
    api = HfApi()
    repo = "enryu43/twitter100m_tweets"
    info = api.dataset_info(repo)
    files = sorted(s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".parquet"))[:num_shards]
    emitted = 0
    for rel_path in files:
        print(f"[twitter] downloading {rel_path}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
        pf = pq.ParquetFile(local)
        cols = [c for c in ("tweet", "likes", "retweets") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=16384, columns=cols):
            data = batch.to_pydict()
            tweets = data["tweet"]
            likes = data.get("likes")
            rts = data.get("retweets")
            for i, raw in enumerate(tweets):
                if not raw or not isinstance(raw, str):
                    continue
                l_val = int(likes[i] or 0) if likes is not None else 0
                r_val = int(rts[i] or 0) if rts is not None else 0
                if l_val < min_likes and r_val < 1:
                    continue
                txt = normalize_text(raw, strip_urls=True)
                if is_clean_text(txt, min_len=20, max_len=1000, drop_promo=True):
                    yield ("twitter", txt)
                    emitted += 1
                    if max_docs and emitted >= max_docs:
                        print(f"[twitter] kept {emitted:,} docs", flush=True)
                        return
    print(f"[twitter] kept {emitted:,} docs", flush=True)


def iter_bluesky_docs(num_shards_alpindale: int = 8, num_shards_withalim: int = 4, max_docs: int | None = 800000) -> Iterator[tuple[str, str]]:
    api = HfApi()
    emitted = 0
    plan = [
        ("alpindale/two-million-bluesky-posts", num_shards_alpindale),
        ("withalim/bluesky-posts", num_shards_withalim),
    ]
    for repo, limit in plan:
        try:
            info = api.dataset_info(repo)
            files = sorted(s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".jsonl"))[:limit]
        except Exception as e:
            print(f"[bluesky:{repo}] skipped ({e})", flush=True)
            continue
        for rel_path in files:
            print(f"[bluesky] downloading {repo}/{rel_path}", flush=True)
            local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
            with open(local, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    raw = row.get("text") or ""
                    if not raw or not isinstance(raw, str):
                        continue
                    txt = normalize_text(raw, strip_urls=True)
                    if is_clean_text(txt, min_len=24, max_len=1200, drop_promo=True):
                        yield ("bluesky", txt)
                        emitted += 1
                        if max_docs and emitted >= max_docs:
                            print(f"[bluesky] kept {emitted:,} docs", flush=True)
                            return
    print(f"[bluesky] kept {emitted:,} docs", flush=True)


def iter_imageboard_threads(max_docs: int | None = None) -> Iterator[tuple[str, str]]:
    sources = [
        ("simonko912/chan-shitpost-2.5", "chat_dataset.parquet", "chan_25"),
        ("Guilherme34/chan-shitpost-3-cleaned", "chat_dataset_cleaned.parquet", "chan_3"),
    ]
    emitted = 0
    for repo, filename, label in sources:
        print(f"[{label}] downloading {filename}", flush=True)
        try:
            local = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
        except Exception as e:
            print(f"[{label}] skipped ({e})", flush=True)
            continue
        pf = pq.ParquetFile(local)
        cols = [c for c in ("site", "board", "thread_id", "position_in_thread", "text") if c in pf.schema_arrow.names]
        if "text" not in cols:
            continue
        threads: dict[tuple, list[tuple[int, str]]] = {}
        for batch in pf.iter_batches(batch_size=16384, columns=cols):
            data = batch.to_pydict()
            n = len(data["text"])
            sites = data.get("site") or [""] * n
            boards = data.get("board") or [""] * n
            tids = data.get("thread_id") or list(range(n))
            positions = data.get("position_in_thread") or list(range(n))
            texts = data["text"]
            for i in range(n):
                raw = texts[i]
                if not raw or not isinstance(raw, str):
                    continue
                cleaned = normalize_text(raw, strip_urls=True)
                if not is_clean_text(cleaned, min_len=16, max_len=2000):
                    continue
                try:
                    pos = int(positions[i]) if positions[i] is not None else i
                except (ValueError, TypeError):
                    pos = i
                key = (sites[i], boards[i], tids[i])
                threads.setdefault(key, []).append((pos, cleaned))

        # Pack multi-post threads into chunks so reply flow stays intact.
        for (_site, board, _tid), posts in threads.items():
            posts.sort(key=lambda x: x[0])
            chunk: list[str] = []
            size = 0
            for _pos, txt in posts:
                chunk.append(txt)
                size += len(txt) + 2
                if size >= 1400:
                    doc = "\n---\n".join(chunk)
                    if is_clean_text(doc, min_len=24, max_len=3500):
                        yield (label, doc)
                        emitted += 1
                        if max_docs and emitted >= max_docs:
                            print(f"[imageboards] kept {emitted:,} docs", flush=True)
                            return
                    chunk = []
                    size = 0
            if chunk:
                doc = "\n---\n".join(chunk)
                if is_clean_text(doc, min_len=24, max_len=3500):
                    yield (label, doc)
                    emitted += 1
                    if max_docs and emitted >= max_docs:
                        print(f"[imageboards] kept {emitted:,} docs", flush=True)
                        return
        print(f"[{label}] processed {len(threads):,} threads (total kept {emitted:,})", flush=True)
    print(f"[imageboards] kept {emitted:,} docs", flush=True)


def iter_youtube_comments(max_docs: int | None = 300000) -> Iterator[tuple[str, str]]:
    repo = "tskolm/youtube_top_popular_videos_comments"
    filename = "comments.csv"
    print(f"[youtube] downloading {filename}", flush=True)
    try:
        local = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset")
    except Exception as e:
        print(f"[youtube] skipped ({e})", flush=True)
        return
    emitted = 0
    with open(local, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw = row.get("comment") or ""
            txt = normalize_text(raw, strip_urls=True)
            if is_clean_text(txt, min_len=20, max_len=1200, drop_promo=True):
                yield ("youtube", txt)
                emitted += 1
                if max_docs and emitted >= max_docs:
                    break
    print(f"[youtube] kept {emitted:,} docs", flush=True)


def iter_urbandictionary_docs(min_score: int = 1, max_docs: int | None = None) -> Iterator[tuple[str, str]]:
    api = HfApi()
    repo = "georgiyozhegov/urbandictionary"
    info = api.dataset_info(repo)
    jsonl_files = [s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".jsonl")]
    if not jsonl_files:
        return
    print(f"[urban_dict] downloading {jsonl_files[0]}", flush=True)
    local = hf_hub_download(repo_id=repo, filename=jsonl_files[0], repo_type="dataset")
    emitted = 0
    with open(local, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                score = int(row.get("score", 0))
            except (ValueError, TypeError):
                score = 0
            if score < min_score:
                continue
            word = (row.get("word") or "").strip()
            definition = (row.get("definition") or "").strip()
            example = (row.get("example") or "").strip()
            if not word or not definition:
                continue
            txt = f"{word}: {definition}"
            if example:
                txt += f"\nexample: {example}"
            txt = normalize_text(txt, strip_urls=True)
            if is_clean_text(txt, min_len=24, max_len=1200):
                yield ("urbandictionary", txt)
                emitted += 1
                if max_docs and emitted >= max_docs:
                    break
    print(f"[urban_dict] kept {emitted:,} docs", flush=True)


def iter_discord_docs(max_docs: int | None = None) -> Iterator[tuple[str, str]]:
    repo = "mookiezi/Discord-OpenMicae"
    print(f"[discord] downloading data/train.parquet", flush=True)
    local = hf_hub_download(repo_id=repo, filename="data/train.parquet", repo_type="dataset")
    pf = pq.ParquetFile(local)
    emitted = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        for raw in batch.to_pydict()["text"]:
            if not raw or not isinstance(raw, str):
                continue
            txt = (
                raw.replace("<|im_start|>user\n", "<|user|>\n")
                .replace("<|im_start|>assistant\n", "<|assistant|>\n")
                .replace("<|im_end|>", "<|end|>")
            )
            txt = normalize_text(txt, strip_urls=False)
            if is_clean_text(txt, min_len=20, max_len=3500):
                yield ("discord", txt)
                emitted += 1
                if max_docs and emitted >= max_docs:
                    print(f"[discord] kept {emitted:,} docs", flush=True)
                    return
    print(f"[discord] kept {emitted:,} docs", flush=True)


def iter_greentext_docs(
    include_anon: bool = True,
    max_simple_docs: int | None = 25000,
    max_anon_docs: int | None = None,
) -> Iterator[tuple[str, str]]:
    if max_simple_docs != 0:
        repo_simple = "maxmyn/wholesome_simple_greentext_133k"
        print(f"[greentext_simple] downloading data/train-00000-of-00001.parquet", flush=True)
        local_simple = hf_hub_download(
            repo_id=repo_simple,
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        pf = pq.ParquetFile(local_simple)
        emitted = 0
        for batch in pf.iter_batches(batch_size=4096, columns=["greentexts"]):
            for raw in batch.to_pydict()["greentexts"]:
                if not raw or not isinstance(raw, str):
                    continue
                txt = normalize_text(raw, strip_urls=True)
                if is_clean_text(txt, min_len=25, max_len=1500):
                    yield ("greentext_simple", txt)
                    emitted += 1
                    if max_simple_docs and emitted >= max_simple_docs:
                        break
            if max_simple_docs and emitted >= max_simple_docs:
                break
        print(f"[greentext_simple] kept {emitted:,} docs", flush=True)

    if not include_anon:
        return

    repo_anon = "scratchyone/anon-greentext"
    print(f"[greentext_anon] downloading data/train-00000-of-00001.parquet", flush=True)
    local_anon = hf_hub_download(
        repo_id=repo_anon,
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf2 = pq.ParquetFile(local_anon)
    emitted_anon = 0
    for batch in pf2.iter_batches(batch_size=4096, columns=["text", "score"]):
        data = batch.to_pydict()
        for raw, score in zip(data["text"], data["score"]):
            if not raw or not isinstance(raw, str):
                continue
            try:
                if score is not None and int(score) < 5:
                    continue
            except (ValueError, TypeError):
                pass
            cleaned = GREENTEXT_HEADER_RE.sub("", raw)
            cleaned = normalize_text(cleaned, strip_urls=True)
            if ">" not in cleaned:
                continue
            if is_clean_text(cleaned, min_len=30, max_len=2500):
                yield ("greentext_anon", cleaned)
                emitted_anon += 1
                if max_anon_docs and emitted_anon >= max_anon_docs:
                    break
        if max_anon_docs and emitted_anon >= max_anon_docs:
            break
    print(f"[greentext_anon] kept {emitted_anon:,} docs", flush=True)


def iter_irc_docs(max_files: int = 1, max_docs: int | None = 120000) -> Iterator[tuple[str, str]]:
    repo = "common-pile/ubuntu_irc_filtered"
    api = HfApi()
    info = api.dataset_info(repo)
    files = sorted(s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".json.gz"))[:max_files]
    emitted = 0
    for rel_path in files:
        print(f"[irc] downloading {rel_path}", flush=True)
        local = hf_hub_download(repo_id=repo, filename=rel_path, repo_type="dataset")
        with gzip.open(local, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                raw = row.get("text") or ""
                if not raw:
                    continue
                cleaned = IRC_TS_RE.sub("", raw)
                lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip() and not WHITESPACE_ONLY_RE.match(ln)]
                chunk: list[str] = []
                size = 0
                for ln in lines:
                    chunk.append(ln)
                    size += len(ln) + 1
                    if size >= 1200:
                        txt = normalize_text("\n".join(chunk))
                        if is_clean_text(txt, min_len=80, max_len=2500):
                            yield ("irc", txt)
                            emitted += 1
                            if max_docs and emitted >= max_docs:
                                print(f"[irc] kept {emitted:,} docs", flush=True)
                                return
                        chunk = []
                        size = 0
                if chunk and size >= 120:
                    txt = normalize_text("\n".join(chunk))
                    if is_clean_text(txt, min_len=80, max_len=2500):
                        yield ("irc", txt)
                        emitted += 1
                        if max_docs and emitted >= max_docs:
                            print(f"[irc] kept {emitted:,} docs", flush=True)
                            return
    print(f"[irc] kept {emitted:,} docs", flush=True)


def build_corpus(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    raw_dir = Path(args.raw_dir)
    buckets_dir = raw_dir / f"buckets_{args.preset}"
    buckets_dir.mkdir(parents=True, exist_ok=True)
    num_buckets = 16
    bucket_paths = [buckets_dir / f"b{i:02d}.jsonl" for i in range(num_buckets)]
    bucket_files = [p.open("w", encoding="utf-8") for p in bucket_paths]

    rng = random.Random(args.seed)
    seen_hashes: set[int] = set()
    counts: dict[str, int] = {}

    if args.preset == "pilot":
        reddit_subs = ["Showerthoughts", "tifu", "gaming", "mildlyinteresting", "bestof"]
        sources = [
            iter_reddit_docs(reddit_subs, shards_per_sub=1, min_score=2, max_docs_per_sub=45000),
            iter_tumblr_docs(num_recent_shards=1, num_classic_shards=0, max_docs=100000),
            iter_urbandictionary_docs(min_score=2, max_docs=80000),
            iter_discord_docs(max_docs=None),
            iter_greentext_docs(include_anon=not args.no_anon_greentext, max_simple_docs=30000, max_anon_docs=30000),
        ]
    elif args.preset == "mega":
        reddit_subs = [
            "Showerthoughts",
            "tifu",
            "gaming",
            "mildlyinteresting",
            "bestof",
            "WritingPrompts",
            "todayilearned",
        ]
        sources = [
            iter_imageboard_threads(max_docs=None),
            iter_greentext_docs(include_anon=not args.no_anon_greentext, max_simple_docs=25000, max_anon_docs=None),
            iter_tumblr_docs(num_recent_shards=10, num_classic_shards=2, max_docs=None),
            iter_bluesky_docs(num_shards_alpindale=10, num_shards_withalim=5, max_docs=900000),
            iter_twitter_docs(num_shards=6, min_likes=2, max_docs=900000),
            iter_reddit_docs(reddit_subs, shards_per_sub=3, min_score=1, max_docs_per_sub=350000),
            iter_reddit_funny_docs(min_score=2, max_docs=350000),
            iter_youtube_comments(max_docs=300000),
            iter_urbandictionary_docs(min_score=1, max_docs=None),
            iter_discord_docs(max_docs=None),
            iter_irc_docs(max_files=1, max_docs=120000),
        ]
    else:
        raise ValueError(f"Unknown preset: {args.preset}")

    total_kept = 0
    total_dups = 0
    try:
        for gen in sources:
            for source_name, text in gen:
                h = xxhash.xxh64_intdigest(text.lower().encode("utf-8"))
                if h in seen_hashes:
                    total_dups += 1
                    continue
                seen_hashes.add(h)
                b_idx = h & (num_buckets - 1)
                bucket_files[b_idx].write(json.dumps({"source": source_name, "text": text}) + "\n")
                counts[source_name] = counts.get(source_name, 0) + 1
                total_kept += 1
    finally:
        for bf in bucket_files:
            bf.close()

    del seen_hashes
    print(f"\nDeduplicated corpus saved across {num_buckets} shuffled buckets: {total_kept:,} docs ({total_dups:,} exact dups dropped)")
    for k in sorted(counts):
        print(f"  {k:28s}: {counts[k]:,}")

    # Collect a uniform sample from the first buckets for tokenizer training.
    tok_path = Path(args.tokenizer_path)
    if args.train_tokenizer or not tok_path.exists():
        sample_texts: list[str] = []
        per_bucket = max(1000, args.tokenizer_sample_docs // num_buckets)
        for bp in bucket_paths:
            with bp.open("r", encoding="utf-8") as f:
                buf = []
                for line in f:
                    buf.append(json.loads(line)["text"])
                    if len(buf) >= per_bucket:
                        break
                sample_texts.extend(buf)
        rng.shuffle(sample_texts)
        print(f"\nTraining byte level BPE tokenizer (vocab={args.vocab_size}) on {len(sample_texts):,} docs...", flush=True)
        tokenizer = train_tokenizer(
            sample_texts,
            output_path=tok_path,
            vocab_size=args.vocab_size,
        )
        del sample_texts
        print(f"Saved tokenizer to {tok_path}", flush=True)
    else:
        tokenizer = load_tokenizer(tok_path)
        print(f"Reusing existing tokenizer at {tok_path}", flush=True)

    eos_id = tokenizer.token_to_id("<|eos|>")
    assert eos_id is not None, "Tokenizer is missing <|eos|>"

    shards_dir = Path(args.shards_dir)
    shards_dir.mkdir(parents=True, exist_ok=True)
    train_path = shards_dir / "train.bin"
    val_path = shards_dir / "val.bin"
    val_mod = max(10, int(round(1.0 / max(args.val_ratio, 0.001))))

    train_toks = 0
    val_toks = 0
    train_docs = 0
    val_docs = 0
    chunk_size = 4096

    with train_path.open("wb") as f_train, val_path.open("wb") as f_val:
        for b_idx, bp in enumerate(bucket_paths):
            texts: list[str] = []
            with bp.open("r", encoding="utf-8") as f:
                for line in f:
                    texts.append(json.loads(line)["text"])
            rng.shuffle(texts)

            is_val_bucket = []
            for t in texts:
                is_val_bucket.append((xxhash.xxh64_intdigest(t.encode("utf-8")) % val_mod) == 0)
            t_texts = [t for t, v in zip(texts, is_val_bucket) if not v]
            v_texts = [t for t, v in zip(texts, is_val_bucket) if v]
            del texts, is_val_bucket

            for i in tqdm(range(0, len(t_texts), chunk_size), desc=f"Tokenizing bucket {b_idx+1}/{num_buckets}"):
                encs = tokenizer.encode_batch(t_texts[i : i + chunk_size])
                buf = []
                for e in encs:
                    buf.extend(e.ids)
                    buf.append(eos_id)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_train)
                train_toks += len(arr)
            train_docs += len(t_texts)

            for i in range(0, len(v_texts), chunk_size):
                encs = tokenizer.encode_batch(v_texts[i : i + chunk_size])
                buf = []
                for e in encs:
                    buf.extend(e.ids)
                    buf.append(eos_id)
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f_val)
                val_toks += len(arr)
            val_docs += len(v_texts)
            del t_texts, v_texts

    meta = {
        "preset": args.preset,
        "vocab_size": tokenizer.get_vocab_size(),
        "total_docs": total_kept,
        "train_docs": train_docs,
        "val_docs": val_docs,
        "train_tokens": train_toks,
        "val_tokens": val_toks,
        "source_counts": counts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (shards_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone in {meta['elapsed_sec']:.1f}s")
    print(f"Train tokens: {train_toks:,} | Val tokens: {val_toks:,}")
    print(f"Saved shards to {shards_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="pilot", choices=["pilot", "mega"])
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--tokenizer-path", default="artifacts/tokenizer.json")
    parser.add_argument("--train-tokenizer", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--tokenizer-sample-docs", type=int, default=250000)
    parser.add_argument("--val-ratio", type=float, default=0.01)
    parser.add_argument("--no-anon-greentext", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_corpus(args)


if __name__ == "__main__":
    main()
