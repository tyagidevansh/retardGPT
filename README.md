# retardGPT

A small decoder language model trained from scratch on Apple Silicon with MLX, focused on casual internet speech, humor, and fast local voice replies.

## Architecture

Implemented in `src/model.py` as a 202.41M parameter modern decoder transformer.

- Vocab size of 24,576 using a custom byte level BPE tokenizer trained directly on the internet corpus
- 16 transformer layers with embedding dimension 1,024 and context length 1,024
- Grouped query attention with 16 query heads and 4 key and value heads
- RoPE positional embeddings, RMSNorm, QK normalization, and SwiGLU feed forward blocks
- Tied input and output embeddings with residual projection init scaling
- Trained in `bfloat16` with AdamW and warmup stable decay scheduling

## Training pipeline

1. Stage 1 raw internet pretraining in `src/data.py` and `src/train.py` trains over 697.46M tokens of deduplicated English internet text from imageboard threads, greentext archives, Tumblr notes through December 2026, Bluesky posts, filtered tweets, seven Reddit subreddits, Urban Dictionary, Discord chat logs, and Ubuntu IRC logs. Stage 1 ran for 10,126 steps and reached validation loss `3.25375`.
2. Stage 2 cooldown annealing in `src/build_stage2.py` mixes 240,000 `fineweb-edu` docs, 120,000 `cosmopedia-v2` docs, 240,000 `hacker-news` docs, and 850,000 scrubbed internet docs across 350.87M training tokens while decaying the learning rate from `2.5e-4` to `1.5e-5`.
3. Stage 3 supervised fine-tuning in `src/build_sft.py` and `src/sft.py` uses assistant-only loss masking over `yahma/alpaca-cleaned`, `smoltalk` everyday conversations, filtered Discord exchanges, and `data/sft/persona_seed.jsonl`.

## Local voice mode and inference

`src/chat.py` runs KV-cached generation with frequency penalty, presence penalty, min-p filtering, and 4-gram repeat blocking. `src/tts.py` runs local neural speech synthesis with Kokoro ONNX on CPU on a background thread so replies start speaking sentence by sentence without delaying token generation. On an Apple M5 Pro, Kokoro generated audio at 4.5 times faster than real time and the 202.41M model generated over 300 tokens per second.

## Setup

Create a Python 3.12 environment with `uv` and install the dependencies.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx "tokenizers>=0.20,<1.0" datasets huggingface_hub numpy tqdm pyyaml pyarrow zstandard kokoro-onnx sounddevice
```

## Commands

Build the Stage 1 corpus and tokenizer.

```bash
.venv/bin/python src/data.py --preset mega --shards-dir data/shards_mega --tokenizer-path artifacts/tokenizer_24k.json --vocab-size 24576 --train-tokenizer --tokenizer-sample-docs 300000 --val-ratio 0.01
```

Build the Stage 2 cooldown mix and Stage 3 SFT datasets.

```bash
.venv/bin/python src/build_stage2.py
.venv/bin/python src/build_sft.py
```

Run training stages under `caffeinate` so macOS does not sleep while the lid stays open.

```bash
caffeinate -dims .venv/bin/python -u src/train.py --config configs/main_194m.yaml
caffeinate -dims .venv/bin/python -u src/train.py --config configs/stage2_cooldown.yaml
.venv/bin/python -u src/sft.py --config configs/sft_194m.yaml
```

Chat with voice output.

```bash
.venv/bin/python src/chat.py --run runs/sft_194m --weights best.safetensors --tokenizer artifacts/tokenizer_24k.json --mode chat --speak --stats
```
