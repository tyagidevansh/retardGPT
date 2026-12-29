# retardGPT

A 202M parameter language model trained from scratch in MLX on Apple Silicon. Trained on chaotic internet text, cleaned up with a second-stage mix, and fine-tuned to talk like a slightly sleep-deprived friend instead of a customer support bot.

Weights and GGUFs live on Hugging Face at https://huggingface.co/tyagidevansh/retardGPT-202m

## What's in here

- `src/model.py` has the transformer architecture (RoPE, RMSNorm, QK-norm, SwiGLU, GQA 16/4, tied embeddings, 24,576 vocab, 1,024 context).
- `src/tokenizer.py` trains the custom byte-level BPE tokenizer.
- `src/data.py`, `src/build_stage2_big.py`, and `src/build_sft_chaos.py` build the training sets.
- `src/train.py` and `src/sft.py` run pretraining, cooldown, and supervised fine-tuning.
- `src/server.py` and `web/` serve the paper-and-pencil chat UI with MLX streaming and Kokoro ONNX voice output.
- `src/server_gguf.py` serves the same `web/` UI on Windows, Linux, or Chromebooks backed by `llama-server`.
- `src/export_hf_qwen3.py` exports checkpoints to `Qwen3ForCausalLM` format for `llama.cpp` GGUF conversion.

## Run on Windows, Linux, or a Chromebook

Grab `retardGPT-202m-Q4_K_M.gguf` (130 MB) or `retardGPT-202m-Q8_0.gguf` (206 MB) from Hugging Face and run it with `llama.cpp`, LM Studio, or Ollama.

Terminal only with `llama.cpp`:

```bash
llama-cli -m retardGPT-202m-Q4_K_M.gguf -cnv -p "<|user|>\nhi\n<|assistant|>\n" --temp 0.85 --repeat-penalty 1.15
```

With the paper-and-pencil notebook UI (no MLX or PyTorch needed):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python fastapi uvicorn pydantic
.venv/bin/python src/server_gguf.py --model retardGPT-202m-Q4_K_M.gguf
```

On Windows, replace `.venv/bin/python` with `.venv\Scripts\python.exe` and pass `--llama-bin path\to\llama-server.exe` if it is not on `PATH`. Add `kokoro-onnx numpy` if you also want voice replies. Open http://127.0.0.1:8000.

Or with Ollama, save this as `Modelfile` next to the GGUF and run `ollama create retardgpt -f Modelfile && ollama run retardgpt`.

```
FROM ./retardGPT-202m-Q4_K_M.gguf
PARAMETER temperature 0.85
PARAMETER repeat_penalty 1.15
PARAMETER stop "<|end|>"
TEMPLATE "<|user|>\n{{ .Prompt }}\n<|assistant|>\n"
```

## Run on Apple Silicon with the notebook UI

```bash
git clone https://github.com/tyagidevansh/retardGPT.git
cd retardGPT
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python mlx "tokenizers>=0.20,<1.0" numpy pyyaml fastapi uvicorn pydantic kokoro-onnx sounddevice huggingface_hub

.venv/bin/python -c "from huggingface_hub import hf_hub_download; import shutil, pathlib; pathlib.Path('runs/sft_chaos').mkdir(parents=True, exist_ok=True); pathlib.Path('artifacts').mkdir(parents=True, exist_ok=True); shutil.copy(hf_hub_download('tyagidevansh/retardGPT-202m', 'best.safetensors'), 'runs/sft_chaos/best.safetensors'); shutil.copy(hf_hub_download('tyagidevansh/retardGPT-202m', 'config.json'), 'runs/sft_chaos/config.json'); shutil.copy(hf_hub_download('tyagidevansh/retardGPT-202m', 'tokenizer_24k.json'), 'artifacts/tokenizer_24k.json')"

.venv/bin/python src/server.py --run runs/sft_chaos --weights best.safetensors
```

Open http://127.0.0.1:8000. Voice files auto-download the first time you click `say` or toggle voice.

To expose it temporarily over HTTPS, set `RETARDGPT_PASSWORD` and run `cloudflared tunnel --url http://127.0.0.1:8000`.

## Training overview

- Stage 1 (`configs/main_194m.yaml`) ran 10,126 steps over 663.6M tokens of Reddit, Tumblr, Bluesky, Twitter, imageboards, greentext, Urban Dictionary, Discord, and Ubuntu IRC, reaching val loss `3.2538`.
- Stage 2 (`configs/stage2_cooldown.yaml` then `configs/stage2_long.yaml`) added `fineweb-edu`, `cosmopedia-v2`, `hacker-news`, and scrubbed internet text across ~914M more tokens with cooldown decay, reaching val loss `3.0875`.
- Stage 3 (`configs/sft_chaos.yaml`) ran 500 steps of assistant-only SFT over `data/sft/persona_seed.jsonl`, Reddit jokes, casual Discord chats, and Urban Dictionary definitions, reaching val loss `2.8609`.
- `src/sft.py` and `configs/sft_194m.yaml` are the older Alpaca/SmolTalk mix kept around for comparison. It sounded like a polite tutor, which is why `sft_chaos` replaced it.

## Train it yourself

```bash
.venv/bin/python src/data.py --preset mega --shards-dir data/shards_mega --tokenizer-path artifacts/tokenizer_24k.json --vocab-size 24576 --train-tokenizer --tokenizer-sample-docs 300000 --val-ratio 0.01
caffeinate -dims .venv/bin/python -u src/train.py --config configs/main_194m.yaml
.venv/bin/python src/build_stage2_big.py
caffeinate -dims .venv/bin/python -u src/train.py --config configs/stage2_long.yaml
.venv/bin/python src/build_sft_chaos.py
.venv/bin/python -u src/sft.py --config configs/sft_chaos.yaml
```
