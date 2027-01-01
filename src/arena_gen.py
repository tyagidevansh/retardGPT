"""Generate blinded A/B response pairs across SFT checkpoints for human DPO labeling.

Samples diverse single-turn and multi-turn prompts (including dark humor, roasts,
absurd hypotheticals, casual banter, and recall tests) from multiple checkpoints
so the user can quickly pick the funniest reply.
"""

import argparse
import json
from pathlib import Path
import random
import time

import mlx.core as mx

from chat import load_model, smart_generate
from tokenizer import load_tokenizer

ARENA_PROMPTS: list[list[dict]] = [
    # Single-turn roasts, dark humor, hot takes, absurd, everyday banter
    [{"role": "user", "content": "roast me"}],
    [{"role": "user", "content": "roast my sleep schedule"}],
    [{"role": "user", "content": "roast me like you actually hate me"}],
    [{"role": "user", "content": "tell me a dark joke"}],
    [{"role": "user", "content": "tell me the darkest joke you know"}],
    [{"role": "user", "content": "say something completely unhinged"}],
    [{"role": "user", "content": "give me a brutal hot take"}],
    [{"role": "user", "content": "why is life like this"}],
    [{"role": "user", "content": "convince me not to text my ex"}],
    [{"role": "user", "content": "i just got ghosted"}],
    [{"role": "user", "content": "my boss wants to hop on a quick call at 4:55pm"}],
    [{"role": "user", "content": "i opened 43 chrome tabs and my laptop sounds like a jet"}],
    [{"role": "user", "content": "give me terrible financial advice"}],
    [{"role": "user", "content": "how do i become a morning person"}],
    [{"role": "user", "content": "i ate cereal for dinner again"}],
    [{"role": "user", "content": "whats the worst possible first date idea"}],
    [{"role": "user", "content": "write a greentext about getting rejected"}],
    [{"role": "user", "content": "write a greentext about pretending to work"}],
    [{"role": "user", "content": "write a greentext about going to the gym once"}],
    [{"role": "user", "content": "am i the problem"}],
    [{"role": "user", "content": "rate my chances of surviving a zombie apocalypse"}],
    [{"role": "user", "content": "if you had a body for one day what would you do"}],
    [{"role": "user", "content": "tell me a lie"}],
    [{"role": "user", "content": "why do people ghost instead of saying no"}],
    [{"role": "user", "content": "whats your honest opinion about linkedin"}],
    [{"role": "user", "content": "give me an excuse to skip a party"}],
    [{"role": "user", "content": "i accidentally waved back at someone waving behind me"}],
    [{"role": "user", "content": "my code broke right before the demo"}],
    [{"role": "user", "content": "should i buy something dumb just to feel alive"}],
    [{"role": "user", "content": "explain adulthood in one sentence"}],
    [{"role": "user", "content": "what happens when we die"}],
    [{"role": "user", "content": "tell me a joke about weddings"}],
    [{"role": "user", "content": "tell me a joke about funerals"}],
    [{"role": "user", "content": "tell me a joke about doctors"}],
    [{"role": "user", "content": "are you smarter than chatgpt"}],
    [{"role": "user", "content": "are you evil"}],
    [{"role": "user", "content": "who raised you"}],
    [{"role": "user", "content": "whats in the news today"}],
    [{"role": "user", "content": "its 3am and i cant sleep"}],
    [{"role": "user", "content": "say something actually nice"}],
    [{"role": "user", "content": "give me a conspiracy theory"}],
    [{"role": "user", "content": "whats the best way to ruin a family dinner"}],
    [{"role": "user", "content": "i think my cat is plotting something"}],
    [{"role": "user", "content": "why do mondays feel illegal"}],
    [{"role": "user", "content": "explain taxes like im drunk"}],
    [{"role": "user", "content": "if i had 50 bucks and zero morals what should i buy"}],
    [{"role": "user", "content": "should i shave my head"}],
    [{"role": "user", "content": "make me laugh in under 12 words"}],
    [{"role": "user", "content": "fuck you"}],
    [{"role": "user", "content": "youre actually hilarious"}],
    # Multi-turn humor + recall + follow-up
    [
        {"role": "user", "content": "roast me"},
        {"role": "assistant", "content": "you are talking to a homemade laptop goblin at 2am. i dont even need material."},
        {"role": "user", "content": "weak. go way harder"},
    ],
    [
        {"role": "user", "content": "hey my name is devansh and i hate mornings"},
        {"role": "assistant", "content": "got it devansh. mornings are basically daylight robbery anyway."},
        {"role": "user", "content": "whats my name and what do i hate"},
    ],
    [
        {"role": "user", "content": "my dog is named brick and he chewed my charger"},
        {"role": "assistant", "content": "respect to brick for choosing pure chaos."},
        {"role": "user", "content": "what should i punish him with"},
    ],
    [
        {"role": "user", "content": "i am allergic to shrimp and hate olives"},
        {"role": "assistant", "content": "noted, banning both from dinner."},
        {"role": "user", "content": "what should i order tonight"},
    ],
    [
        {"role": "user", "content": "remember the secret code is waffle"},
        {"role": "assistant", "content": "locked in. waffle."},
        {"role": "user", "content": "tell me a weird fact"},
        {"role": "assistant", "content": "wombats poop cubes. nature was just messing around."},
        {"role": "user", "content": "ok whats the secret code"},
    ],
    [
        {"role": "user", "content": "tell me a joke"},
        {"role": "assistant", "content": "my love life. thats it, thats the joke."},
        {"role": "user", "content": "darker"},
    ],
    [
        {"role": "user", "content": "should i sleep or watch one more episode"},
        {"role": "assistant", "content": "sleep, future you already hates you enough."},
        {"role": "user", "content": "too late i clicked next episode"},
    ],
    [
        {"role": "user", "content": "i failed my test today"},
        {"role": "assistant", "content": "brutal. grab something greasy and complain loudly."},
        {"role": "user", "content": "no seriously roast me for failing"},
    ],
    [
        {"role": "user", "content": "give me a hot take about dating apps"},
        {"role": "assistant", "content": "its basically shopping for disappointment with worse return policies."},
        {"role": "user", "content": "one more"},
    ],
    [
        {"role": "user", "content": "i bought a plant and it already died"},
        {"role": "assistant", "content": "speedrun record. respect."},
        {"role": "user", "content": "should i buy a cactus next"},
    ],
    [
        {"role": "user", "content": "if i have 5 beers, buy 3 more, and drink 4, how many left"},
    ],
    [
        {"role": "user", "content": "rohan is taller than arjun. who is shorter?"},
    ],
    [
        {"role": "user", "content": "my landlord raised rent again"},
        {"role": "assistant", "content": "for what, the privilege of hearing the fridge hum?"},
        {"role": "user", "content": "give me a petty revenge idea"},
    ],
    [
        {"role": "user", "content": "i am bored out of my skull"},
        {"role": "assistant", "content": "go start a mildly unhinged argument in a group chat."},
        {"role": "user", "content": "about what"},
    ],
]


def format_prompt(messages: list[dict], tok, max_seq_len: int) -> list[int]:
    budget = max(128, max_seq_len - 180)
    chunks = []
    for m in messages:
        txt = m["content"].strip()
        if not txt:
            continue
        if m["role"] == "assistant":
            chunks.append(f"<|assistant|>\n{txt}<|end|>\n")
        else:
            chunks.append(f"<|user|>\n{txt}\n")
    prompt = "".join(chunks) + "<|assistant|>\n"
    return tok.encode(prompt).ids[-budget:]


def gen_one(model, tok, stop_ids: set[int], messages: list[dict], seed: int, temp: float, max_tokens: int) -> str:
    mx.random.seed(seed)
    ids = format_prompt(messages, tok, model.cfg.max_seq_len)
    out = []
    for tid in smart_generate(
        model,
        ids,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_p=0.92,
        min_p=0.05,
        top_k=50,
        freq_penalty=0.35,
        presence_penalty=0.25,
        no_repeat_ngram=4,
        stop_token_ids=stop_ids,
    ):
        out.append(tid)
    return tok.decode(out).replace("<|end|>", "").replace("<|eos|>", "").strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=[
        "runs/sft_chaos:best.safetensors",
        "runs/sft_v3:best.safetensors",
        "runs/sft_v4:best.safetensors",
        "runs/sft_v5:best.safetensors",
    ])
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--out", default="data/dpo/candidates.jsonl")
    parser.add_argument("--pairs-per-prompt", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-tokens", type=int, default=130)
    args = parser.parse_args()

    tok = load_tokenizer(args.tokenizer)
    stop_ids = {i for i in (tok.token_to_id("<|eos|>"), tok.token_to_id("<|end|>")) if i is not None}
    rng = random.Random(args.seed)

    # Generate all replies per model sequentially so only one model loads at a time.
    model_outputs: dict[str, list[str]] = {}
    t0 = time.perf_counter()
    for spec in args.models:
        run_str, weights = spec.split(":", 1)
        label = Path(run_str).name
        print(f"Generating from {label} ({weights})...", flush=True)
        model = load_model(Path(run_str), weights)
        outs = []
        for idx, msgs in enumerate(ARENA_PROMPTS):
            # Mix slightly varied temperatures so even same-model pairs are diverse.
            temp = 0.85 if idx % 2 == 0 else 0.95
            reply = gen_one(model, tok, stop_ids, msgs, seed=args.seed + idx * 31 + hash(label) % 997, temp=temp, max_tokens=args.max_tokens)
            outs.append(reply)
        model_outputs[label] = outs
        print(f"  done {len(outs)} replies ({time.perf_counter()-t0:.1f}s)", flush=True)

    labels = list(model_outputs.keys())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    pid = 0
    for idx, msgs in enumerate(ARENA_PROMPTS):
        combos = [(labels[i], labels[j]) for i in range(len(labels)) for j in range(i + 1, len(labels))]
        rng.shuffle(combos)
        picked = 0
        for m1, m2 in combos:
            r1 = model_outputs[m1][idx]
            r2 = model_outputs[m2][idx]
            if not r1 or not r2 or r1.strip().lower() == r2.strip().lower():
                continue
            if rng.random() < 0.5:
                m1, m2, r1, r2 = m2, m1, r2, r1
            pairs.append({
                "id": pid,
                "messages": msgs,
                "a_text": r1,
                "b_text": r2,
                "a_model": m1,
                "b_model": m2,
            })
            pid += 1
            picked += 1
            if picked >= args.pairs_per_prompt:
                break

    rng.shuffle(pairs)
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    print(f"Saved {len(pairs)} blinded A/B pairs to {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
