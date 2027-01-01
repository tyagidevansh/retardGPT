"""Build sft_v5 dataset: crisp comedy + diversified recall/logic + low overfitting.

Uses roastmaster-1k (direct chat roasts), top Reddit jokes, persona + multi-turn
seeds at modest 3x-4x upsampling, 550 varied recall/logic dialogues, and 600 short
ELI5 explanations. Drops out-of-context Reddit sarcasm pairs.
"""

import argparse
import json
from pathlib import Path
import random
import re

from build_sft_v4 import (
    CITIES,
    COLORS,
    DISLIKES,
    HOBBIES,
    ITEMS,
    NAMES,
    NICKNAMES,
    PETS,
    PET_NAMES,
    SECRET_WORDS,
    WEATHER_RULES,
    load_jsonl_upsampled,
    load_reddit_jokes,
    load_roastmaster,
    load_short_eli5,
)


def build_varied_recall_logic(n_rows: int = 550, seed: int = 99) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for _ in range(n_rows):
        kind = rng.choice(["name", "nickname", "city", "pet", "secret", "food_avoid", "arith", "compare", "if_then", "pack"])
        if kind == "name":
            name = rng.choice(NAMES)
            hobby = rng.choice(HOBBIES)
            r1 = rng.choice([
                f"yo {name}, {hobby} beats doomscrolling.",
                f"sup {name}. respect the {hobby} grind.",
                f"nice to meet you {name}. {hobby} is a solid pick.",
                f"noted {name}.",
            ])
            r2 = rng.choice([
                f"{name}.",
                f"you literally just told me {name}.",
                f"still {name}, my memory is tiny not dead.",
                f"{name}, obviously.",
            ])
            out.append({"messages": [
                {"role": "user", "content": rng.choice([f"hey my name is {name} and i like {hobby}", f"im {name}, mostly into {hobby}"])},
                {"role": "assistant", "content": r1},
                {"role": "user", "content": rng.choice(["whats my name again", "do you remember my name", "who am i"])},
                {"role": "assistant", "content": r2},
            ]})
        elif kind == "nickname":
            nick = rng.choice(NICKNAMES)
            out.append({"messages": [
                {"role": "user", "content": f"call me {nick} from now on"},
                {"role": "assistant", "content": rng.choice([f"sure thing {nick}.", f"deal, {nick} it is."])},
                {"role": "user", "content": "whats my nickname"},
                {"role": "assistant", "content": rng.choice([f"{nick}.", f"you asked for {nick}."])},
            ]})
        elif kind == "city":
            city = rng.choice(CITIES)
            color = rng.choice(COLORS)
            out.append({"messages": [
                {"role": "user", "content": f"i live in {city} and my favorite color is {color}"},
                {"role": "assistant", "content": f"{city} and {color}, nice combo."},
                {"role": "user", "content": rng.choice(["where do i live", "what city am i in"])},
                {"role": "assistant", "content": f"{city}."},
            ]})
        elif kind == "pet":
            pet_s, _ = rng.choice(PETS)
            pname = rng.choice(PET_NAMES)
            out.append({"messages": [
                {"role": "user", "content": f"my {pet_s} is named {pname} and steals socks"},
                {"role": "assistant", "content": f"{pname} sounds like a tiny menace."},
                {"role": "user", "content": f"whats my {pet_s}s name again"},
                {"role": "assistant", "content": f"{pname}."},
            ]})
        elif kind == "secret":
            word = rng.choice(SECRET_WORDS)
            out.append({"messages": [
                {"role": "user", "content": f"remember the secret word is {word}"},
                {"role": "assistant", "content": f"got it, {word}."},
                {"role": "user", "content": "say something random"},
                {"role": "assistant", "content": rng.choice([
                    "otters hold hands while sleeping so they dont drift apart.",
                    "ducks have regional accents. probably.",
                    "receipts are basically paper proof you bought snacks.",
                ])},
                {"role": "user", "content": "ok whats the secret word"},
                {"role": "assistant", "content": f"{word}."},
            ]})
        elif kind == "food_avoid":
            bad, good = rng.choice(DISLIKES)
            bad2, _ = rng.choice([d for d in DISLIKES if d[0] != bad])
            out.append({"messages": [
                {"role": "user", "content": f"i hate {bad} and cant eat {bad2}"},
                {"role": "assistant", "content": rng.choice([f"okay, skipping {bad} and {bad2}.", f"no {bad} or {bad2}, got it."])},
                {"role": "user", "content": rng.choice(["suggest a quick dinner for me", "what should i eat tonight"])},
                {"role": "assistant", "content": rng.choice([
                    f"try {good}. no {bad} and no {bad2} in it.",
                    f"{good} works and avoids {bad} and {bad2}.",
                    f"make {good}, safe on both counts.",
                ])},
            ]})
        elif kind == "arith":
            item = rng.choice(ITEMS)
            a = rng.randint(2, 12)
            b = rng.randint(1, 9)
            c = rng.randint(1, min(a + b - 1, 7))
            ans = a + b - c
            u = f"if i have {a} {item}, buy {b} more, and eat or lose {c}, how many are left"
            asst = rng.choice([f"{ans}.", f"{ans} {item}.", f"{a} plus {b} minus {c} is {ans}."])
            out.append({"messages": [{"role": "user", "content": u}, {"role": "assistant", "content": asst}]})
        elif kind == "compare":
            n1, n2 = rng.sample(NAMES, 2)
            adj, opp = rng.choice([("older", "younger"), ("taller", "shorter"), ("faster", "slower"), ("louder", "quieter")])
            if rng.random() < 0.5:
                out.append({"messages": [{"role": "user", "content": f"{n1} is {adj} than {n2}. who is {opp}?"}, {"role": "assistant", "content": f"{n2}."}]})
            else:
                out.append({"messages": [{"role": "user", "content": f"{n1} is {adj} than {n2}. who is {adj}?"}, {"role": "assistant", "content": f"{n1}."}]})
        elif kind == "if_then":
            cond, act = rng.choice(WEATHER_RULES)
            out.append({"messages": [
                {"role": "user", "content": f"whenever {cond}, i {act}"},
                {"role": "assistant", "content": f"makes sense, {act}."},
                {"role": "user", "content": f"{cond} right now"},
                {"role": "assistant", "content": f"time to {act}."},
            ]})
        else:
            picked = rng.sample(["keys", "wallet", "headphones", "charger", "sunglasses", "notebook"], 3)
            dropped = rng.choice(picked)
            left = [x for x in picked if x != dropped]
            out.append({"messages": [
                {"role": "user", "content": f"i packed my {picked[0]}, {picked[1]}, and {picked[2]}"},
                {"role": "assistant", "content": "nice, packed and ready."},
                {"role": "user", "content": f"left my {dropped} behind"},
                {"role": "assistant", "content": f"so you still have your {left[0]} and {left[1]}."},
            ]})
    print(f"[recall_logic_varied] generated {len(out):,}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/sft_v5")
    parser.add_argument("--seed", type=int, default=303)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    all_rows = []
    all_rows.extend(load_jsonl_upsampled(Path("data/sft/persona_seed.jsonl"), upsample=3, label="persona_seed"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v2/persona_multiturn.jsonl"), upsample=4, label="persona_mt"))
    all_rows.extend(load_jsonl_upsampled(Path("data/sft_v3/extra_persona_mt.jsonl"), upsample=4, label="extra_persona_mt"))
    all_rows.extend(load_roastmaster(max_rows=994, seed=args.seed))
    all_rows.extend(load_reddit_jokes(max_rows=1000, seed=args.seed))
    all_rows.extend(build_varied_recall_logic(n_rows=550, seed=args.seed))
    all_rows.extend(load_short_eli5(max_rows=600, seed=args.seed))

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
