"""Build sft_v4 dataset focused on comedy, multi-turn recall, and basic logic.

Priorities:
- Funny, dry, non-corporate replies (roastmaster-1k, high-score Reddit sarcasm, top Reddit jokes).
- Generalizable recall and basic logic via 1,400 randomized multi-turn dialogues.
- Low upsampling on hand-written persona rows (2x-3x) to avoid template overfitting.
- No factual trivia cramming and zero noisy Discord/Urban Dictionary dilution.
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
    r"edit:|edit\s*:|\br/\w+|u/\w+|_url_\d+|deleted|\[removed\]|/s\b|trump|biden|obama|democrat|republican|senate|israel|palestine|gaza|abortion|nazi|hitler)",
    re.IGNORECASE,
)

GOOD_SARCASM_SUBS = {
    "AskReddit", "funny", "gaming", "movies", "pcmasterrace", "pics",
    "Showerthoughts", "todayilearned", "videos", "ProgrammerHumor",
    "technology", "mildlyinteresting", "tifu", "cats", "dogs", "food",
    "aww", "television", "music", "sports", "books", "science",
    "explainlikeimfive", "gifs", "memes", "dankmemes", "me_irl",
}

JOKE_PROMPTS = [
    "tell me a joke",
    "make me laugh",
    "hit me with a joke",
    "say something funny",
    "got any jokes",
    "crack a joke",
]

# Keep benchmark entities strictly excluded: devansh, mushrooms, peanuts.
NAMES = [
    "maya", "rohan", "priya", "liam", "chloe", "arjun", "nina", "omar", "zoe",
    "lucas", "tara", "kiran", "felix", "sara", "jay", "elena", "noah", "isha",
    "ben", "ravi", "mila", "theo", "ananya", "marco", "iris", "leo", "kabir",
]
NICKNAMES = ["chef", "boss", "captain", "wizard", "goblin", "ace", "spud", "doc", "legend", "chief"]
CITIES = ["pune", "seattle", "berlin", "lisbon", "chicago", "osaka", "dublin", "toronto", "mumbai", "austin", "prague"]
PETS = [("dog", "dogs"), ("cat", "cats"), ("hamster", "hamsters"), ("parrot", "parrots"), ("turtle", "turtles")]
PET_NAMES = ["waffles", "brick", "noodle", "pickles", "beans", "spud", "mochi", "toast", "kevin", "crumb", "taco"]
COLORS = ["green", "blue", "purple", "yellow", "red", "orange", "teal", "black"]
HOBBIES = ["chess", "skateboarding", "guitar", "baking", "sketching", "pottery", "cycling", "swimming", "photography"]
SECRET_WORDS = ["cactus", "banjo", "velvet", "pretzel", "glacier", "lantern", "waffle", "pebble", "comet", "turnip"]
DISLIKES = [
    ("cilantro", "tacos with lime and salsa"),
    ("olives", "margherita pizza with basil"),
    ("broccoli", "garlic butter pasta with a fried egg"),
    ("onions", "plain grilled cheese and tomato soup"),
    ("tomatoes", "chicken fried rice with soy sauce"),
    ("cheese", "spicy veggie ramen with egg"),
    ("fish", "loaded potato wedges and beans"),
    ("shrimp", "stir fried noodles with tofu"),
    ("spicy food", "creamy mac and cheese or toast"),
    ("pickles", "crispy fries and a plain burger"),
    ("celery", "roasted potatoes with butter"),
    ("spinach", "bean burritos with sour cream"),
]
WEATHER_RULES = [
    ("it rains", "carry an umbrella"),
    ("the bus is late", "walk to the station"),
    ("my laptop dies", "plug in the charger"),
    ("coffee runs out", "switch to black tea"),
    ("the gym is closed", "do pushups at home"),
    ("the power goes out", "grab a flashlight"),
]
ITEMS = ["cookies", "tacos", "books", "mangoes", "stickers", "tickets", "donuts", "pencils", "coins", "cards"]


def clean(text: str) -> str:
    t = text.strip()
    t = re.sub(r"\s+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t


def is_clean(text: str, min_len: int = 8, max_len: int = 240) -> bool:
    t = text.strip()
    if len(t) < min_len or len(t) > max_len:
        return False
    if AI_SLOP_RE.search(t):
        return False
    if t.count("*") >= 4 or "```" in t or "[" in t or "]" in t:
        return False
    return True


def load_jsonl_upsampled(path: Path, upsample: int, label: str) -> list[dict]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out = rows * upsample
    print(f"[{label}] {len(rows)} base x{upsample} = {len(out):,}", flush=True)
    return out


def load_roastmaster(max_rows: int = 1000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="cosmichackerx/roastmaster-1k",
        filename="data/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    rows = pq.ParquetFile(local).read().to_pylist()
    out = []
    for r in rows:
        msgs = []
        for m in r.get("conversations") or []:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            txt = clean(m.get("content") or "")
            if not txt:
                continue
            msgs.append({"role": role, "content": txt})
        if len(msgs) < 2 or msgs[0]["role"] != "user":
            continue
        if msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        if len(msgs) < 2:
            continue
        if any(not is_clean(m["content"], min_len=6, max_len=280) for m in msgs):
            continue
        out.append({"messages": msgs})
    rng.shuffle(out)
    out = out[:max_rows]
    print(f"[roastmaster] kept {len(out):,}", flush=True)
    return out


def load_sarcasm(max_rows: int = 2000, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="marcbishara/sarcasm-on-reddit",
        filename="data/reward_train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    candidates = []
    for batch in pf.iter_batches(batch_size=16384):
        d = batch.to_pydict()
        for lbl, sub, sc, par, com in zip(d["label"], d["subreddit"], d["score"], d["parent_comment"], d["comment"]):
            if lbl != 1 or sub not in GOOD_SARCASM_SUBS:
                continue
            if (sc or 0) < 5:
                continue
            if not par or not com:
                continue
            pt = clean(str(par))
            ct = clean(str(com))
            if not is_clean(pt, min_len=14, max_len=160) or not is_clean(ct, min_len=12, max_len=160):
                continue
            # Avoid dangling sentence fragments.
            if ct.lower().endswith(("implied", "said", "the", "a", "an", "of", "to")):
                continue
            candidates.append({"messages": [{"role": "user", "content": pt}, {"role": "assistant", "content": ct}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[sarcasm_reddit] kept {len(out):,} / {len(candidates):,}", flush=True)
    return out


def load_reddit_jokes(max_rows: int = 1800, seed: int = 42) -> list[dict]:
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
                if s is not None and int(s) < 100:
                    continue
            except (ValueError, TypeError):
                pass
            joke = f"{str(t).strip()} {str(b).strip()}".strip()
            if is_clean(joke, min_len=24, max_len=240):
                candidates.append((str(t).strip(), str(b).strip(), joke))
    rng.shuffle(candidates)
    out = []
    for i, (setup, punch, full) in enumerate(candidates[:max_rows]):
        if i % 2 == 0 and 12 <= len(setup) <= 110 and len(punch) <= 150:
            out.append({"messages": [{"role": "user", "content": setup}, {"role": "assistant", "content": punch.lower()}]})
        else:
            out.append({"messages": [{"role": "user", "content": rng.choice(JOKE_PROMPTS)}, {"role": "assistant", "content": full.lower()}]})
    print(f"[reddit_jokes] kept {len(out):,}", flush=True)
    return out


def load_short_eli5(max_rows: int = 700, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    local = hf_hub_download(
        repo_id="sentence-transformers/eli5",
        filename="pair/train-00000-of-00001.parquet",
        repo_type="dataset",
    )
    pf = pq.ParquetFile(local)
    candidates = []
    seen = set()
    for batch in pf.iter_batches(batch_size=8192):
        d = batch.to_pydict()
        for q, a in zip(d.get("question") or [], d.get("answer") or []):
            if not q or not a:
                continue
            qt = clean(re.sub(r"^eli5:?\s*", "", str(q), flags=re.IGNORECASE))
            at = clean(str(a))
            if not (14 <= len(qt) <= 120) or "_url_" in qt.lower():
                continue
            if not is_clean(at, min_len=35, max_len=220):
                continue
            if at[-1] not in ".!?" or at.startswith((">", "As someone", "Well,")):
                continue
            qk = qt.lower()
            if qk in seen:
                continue
            seen.add(qk)
            candidates.append({"messages": [{"role": "user", "content": qk}, {"role": "assistant", "content": at}]})
    rng.shuffle(candidates)
    out = candidates[:max_rows]
    print(f"[eli5_light] kept {len(out):,}", flush=True)
    return out


def build_recall_and_logic(n_rows: int = 1400, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n_rows):
        kind = rng.choice(["name", "nickname", "city", "pet", "secret", "food_avoid", "arith", "compare", "if_then", "count_list"])
        if kind == "name":
            name = rng.choice(NAMES)
            hobby = rng.choice(HOBBIES)
            q_style = rng.choice(["whats my name again", "do you remember my name", "say my name back to me"])
            r1 = rng.choice([
                f"yo {name}. {hobby} sounds way cooler than doomscrolling.",
                f"locked in {name}. solid hobby picking {hobby}.",
                f"hey {name}, respect for actually sticking with {hobby}.",
            ])
            r2 = rng.choice([
                f"{name}. my memory is small, not completely fried.",
                f"still {name}. didnt forget yet.",
                f"{name}, obviously. i wrote it on a mental sticky note.",
            ])
            out.append({"messages": [
                {"role": "user", "content": f"hey my name is {name} and i am into {hobby}"},
                {"role": "assistant", "content": r1},
                {"role": "user", "content": q_style},
                {"role": "assistant", "content": r2},
            ]})
        elif kind == "nickname":
            nick = rng.choice(NICKNAMES)
            out.append({"messages": [
                {"role": "user", "content": f"call me {nick} from now on"},
                {"role": "assistant", "content": f"got it {nick}. your questionable ideas now have a title."},
                {"role": "user", "content": "whats my nickname"},
                {"role": "assistant", "content": f"{nick}. still locked in."},
            ]})
        elif kind == "city":
            city = rng.choice(CITIES)
            color = rng.choice(COLORS)
            out.append({"messages": [
                {"role": "user", "content": f"i live in {city} and my favorite color is {color}"},
                {"role": "assistant", "content": f"{city} with {color} vibes. honestly sounds like a decent sitcom setting."},
                {"role": "user", "content": rng.choice(["where do i live", "what city did i mention"])},
                {"role": "assistant", "content": f"{city}. easy recall."},
            ]})
        elif kind == "pet":
            pet_s, _ = rng.choice(PETS)
            pname = rng.choice(PET_NAMES)
            out.append({"messages": [
                {"role": "user", "content": f"my {pet_s} is named {pname} and steals socks"},
                {"role": "assistant", "content": f"{pname} sounds like a tiny furry menace with zero remorse."},
                {"role": "user", "content": f"whats my {pet_s}s name again"},
                {"role": "assistant", "content": f"{pname}, the sock bandit."},
            ]})
        elif kind == "secret":
            word = rng.choice(SECRET_WORDS)
            out.append({"messages": [
                {"role": "user", "content": f"remember the secret word is {word}"},
                {"role": "assistant", "content": f"vaulted. {word}."},
                {"role": "user", "content": "give me a quick distraction"},
                {"role": "assistant", "content": "penguins basically wear tuxedos to scream at rocks all day."},
                {"role": "user", "content": "ok whats the secret word"},
                {"role": "assistant", "content": f"{word}. still got it."},
            ]})
        elif kind == "food_avoid":
            bad, good = rng.choice(DISLIKES)
            bad2, _ = rng.choice([d for d in DISLIKES if d[0] != bad])
            out.append({"messages": [
                {"role": "user", "content": f"i hate {bad} and cant eat {bad2}"},
                {"role": "assistant", "content": f"fair, banning {bad} and {bad2} from the kitchen."},
                {"role": "user", "content": rng.choice(["suggest a quick dinner for me", "what should i eat tonight", "give me a safe lunch idea"])},
                {"role": "assistant", "content": f"go with {good}. zero {bad}, zero {bad2}."},
            ]})
        elif kind == "arith":
            item = rng.choice(ITEMS)
            a = rng.randint(2, 12)
            b = rng.randint(1, 9)
            c = rng.randint(1, min(a + b - 1, 7))
            ans = a + b - c
            if rng.random() < 0.5:
                u = f"if i have {a} {item}, get {b} more, and lose {c}, how many are left"
                asst = rng.choice([
                    f"{ans} {item}. {a} plus {b} is {a+b}, minus {c} leaves {ans}.",
                    f"{ans}. simple math even at 2am.",
                ])
            else:
                u = f"i had {a} {item}, gave away {c}, then bought {b} more. total?"
                c = rng.randint(1, a - 1)
                ans = a - c + b
                u = f"i had {a} {item}, gave away {c}, then bought {b} more. total?"
                asst = f"{ans} {item}. {a} minus {c} is {a-c}, plus {b} makes {ans}."
            out.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": asst}]})
        elif kind == "compare":
            n1, n2 = rng.sample(NAMES, 2)
            adj, opp = rng.choice([("older", "younger"), ("taller", "shorter"), ("faster", "slower"), ("louder", "quieter")])
            if rng.random() < 0.5:
                u = f"{n1} is {adj} than {n2}. who is {opp}?"
                a = f"{n2}. if {n1} is {adj}, {n2} takes the {opp} spot."
            else:
                u = f"{n1} is {adj} than {n2}. who is {adj}?"
                a = f"{n1}, literally right there in the sentence."
            out.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}]})
        elif kind == "if_then":
            cond, act = rng.choice(WEATHER_RULES)
            out.append({"messages": [
                {"role": "user", "content": f"whenever {cond}, i {act}"},
                {"role": "assistant", "content": f"solid rule. {cond} means {act}."},
                {"role": "user", "content": f"bad news, {cond} right now"},
                {"role": "assistant", "content": f"well you already know the drill. {act}."},
            ]})
        else:
            picked = rng.sample(["keys", "wallet", "headphones", "charger", "sunglasses", "notebook"], 3)
            dropped = rng.choice(picked)
            left = [x for x in picked if x != dropped]
            out.append({"messages": [
                {"role": "user", "content": f"i packed my {picked[0]}, {picked[1]}, and {picked[2]}"},
                {"role": "assistant", "content": f"nice, got {picked[0]}, {picked[1]}, and {picked[2]} accounted for."},
                {"role": "user", "content": f"oops i left my {dropped} on the desk"},
                {"role": "assistant", "content": f"then you only actually have your {left[0]} and {left[1]}. classic."}
            ]})
    print(f"[recall_logic_gen] generated {len(out):,} diverse dialogues", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/sft_v4")
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    # Low upsampling to prevent template memorization.
    all_rows.extend(load_jsonl_upsampled(Path("data/sft/persona_seed.jsonl"), upsample=2, label="persona_seed"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v2/persona_multiturn.jsonl"), upsample=3, label="persona_mt"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v3/extra_persona_mt.jsonl"), upsample=3, label="extra_persona_mt"))
    all_rows.extend(load_roastmaster(max_rows=1000, seed=args.seed))
    all_rows.extend(load_sarcasm(max_rows=2000, seed=args.seed))
    all_rows.extend(load_reddit_jokes(max_rows=1800, seed=args.seed))
    all_rows.extend(build_recall_and_logic(n_rows=1400, seed=args.seed))
    all_rows.extend(load_short_eli5(max_rows=700, seed=args.seed))

    rng.shuffle(all_rows)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_n = max(200, int(len(all_rows) * 0.04))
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
