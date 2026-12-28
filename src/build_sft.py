"""Build supervised fine tuning dataset mixing reasoning QA, casual chat, and persona seed."""

import argparse
import glob
import json
from pathlib import Path
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

TURN_RE = re.compile(r"<\|(user|assistant)\|>\n(.*?)<\|end\|>", re.DOTALL)


def load_persona_seed(path: str | Path, upsample: int = 12) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return rows * upsample


def load_alpaca_cleaned(max_rows: int = 12000, seed: int = 42) -> list[dict]:
    local = hf_hub_download(
        repo_id="yahma/alpaca-cleaned",
        filename="alpaca_data_cleaned.json",
        repo_type="dataset",
    )
    data = json.loads(Path(local).read_text(encoding="utf-8"))
    rng = random.Random(seed)
    rng.shuffle(data)
    out = []
    for row in data:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        resp = (row.get("output") or "").strip()
        if not inst or not resp:
            continue
        if len(resp) < 15 or len(resp) > 1200:
            continue
        user_msg = f"{inst}\n{inp}" if inp else inst
        out.append(
            {
                "messages": [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": resp},
                ]
            }
        )
        if len(out) >= max_rows:
            break
    print(f"[alpaca_cleaned] kept {len(out):,} examples", flush=True)
    return out


def load_smoltalk_everyday(max_rows: int = 2500) -> list[dict]:
    repo = "HuggingFaceTB/smoltalk"
    out = []
    for split in ("train", "test"):
        rel = f"data/everyday-conversations/{split}-00000-of-00001.parquet"
        try:
            local = hf_hub_download(repo_id=repo, filename=rel, repo_type="dataset")
        except Exception:
            continue
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=1024, columns=["messages"]):
            for msgs in batch.to_pydict()["messages"]:
                if not msgs or len(msgs) < 2:
                    continue
                cleaned = [
                    {"role": m["role"], "content": m["content"].strip()}
                    for m in msgs
                    if m.get("role") in {"user", "assistant"} and m.get("content", "").strip()
                ]
                if len(cleaned) >= 2 and cleaned[0]["role"] == "user":
                    out.append({"messages": cleaned})
                    if len(out) >= max_rows:
                        print(f"[smoltalk_everyday] kept {len(out):,} examples", flush=True)
                        return out
    print(f"[smoltalk_everyday] kept {len(out):,} examples", flush=True)
    return out


def load_discord_turns(max_rows: int = 8000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    paths = sorted(glob.glob("data/raw/buckets_mega/b*.jsonl"))
    out = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["source"] != "discord":
                    continue
                matches = TURN_RE.findall(r["text"])
                if len(matches) < 2 or matches[0][0] != "user":
                    continue
                # Require at least one substantive assistant reply.
                msgs = [{"role": role, "content": content.strip()} for role, content in matches if content.strip()]
                asst = [m["content"] for m in msgs if m["role"] == "assistant"]
                if not asst or max(len(a) for a in asst) < 20:
                    continue
                if any(len(a) > 600 for a in asst):
                    continue
                out.append({"messages": msgs})
                if len(out) >= max_rows * 2:
                    break
        if len(out) >= max_rows * 2:
            break
    rng.shuffle(out)
    out = out[:max_rows]
    print(f"[discord_sft] kept {len(out):,} examples", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--persona-seed", default="data/sft/persona_seed.jsonl")
    parser.add_argument("--out-dir", default="data/sft")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    all_rows.extend(load_alpaca_cleaned(max_rows=12000, seed=args.seed))
    all_rows.extend(load_smoltalk_everyday(max_rows=2500))
    all_rows.extend(load_discord_turns(max_rows=8000, seed=args.seed))
    persona = load_persona_seed(args.persona_seed, upsample=12)
    print(f"[persona_seed] kept {len(persona):,} upsampled examples", flush=True)
    all_rows.extend(persona)

    rng.shuffle(all_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(200, int(len(all_rows) * 0.03))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")
    with (out_dir / "val.jsonl").open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    print(f"Saved {len(train_rows):,} train and {len(val_rows):,} val SFT examples to {out_dir}")


if __name__ == "__main__":
    main()
