"""FastAPI server for retardGPT with SSE streaming, Kokoro TTS, and static paper web UI."""

import argparse
import io
import json
import os
from pathlib import Path
import queue
import threading
import time
import wave

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import mlx.core as mx
import numpy as np
from pydantic import BaseModel, Field

from chat import smart_sample_next_token
from model import ModelConfig, RetardGPT
from tokenizer import load_tokenizer
from tts import load_kokoro

WEB_DIR = Path("web")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float = Field(default=0.88, ge=0.0, le=2.0)
    top_p: float = Field(default=0.92, ge=0.05, le=1.0)
    min_p: float = Field(default=0.05, ge=0.0, le=0.5)
    top_k: int = Field(default=50, ge=0, le=200)
    freq_penalty: float = Field(default=0.35, ge=0.0, le=2.0)
    presence_penalty: float = Field(default=0.25, ge=0.0, le=2.0)
    no_repeat_ngram: int = Field(default=4, ge=0, le=8)
    max_tokens: int = Field(default=180, ge=8, le=512)
    min_tokens: int = Field(default=5, ge=0, le=32)


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)
    voice: str = "am_adam"
    speed: float = Field(default=1.05, ge=0.5, le=1.8)


class ModelRuntime:
    def __init__(self, run_dir: Path, weights_name: str, tokenizer_path: Path):
        self.run_dir = run_dir
        self.weights_name = weights_name
        self.tokenizer_path = tokenizer_path
        self.lock = threading.Lock()
        self.tts_lock = threading.Lock()
        self.kokoro = None
        self.reload(run_dir, weights_name)

    def reload(self, run_dir: Path, weights_name: str) -> None:
        cfg_data = json.loads((run_dir / "config.json").read_text())
        model_cfg = ModelConfig(**cfg_data["model"])
        model = RetardGPT(model_cfg)
        model.load_weights(str(run_dir / weights_name))
        model.eval()
        mx.eval(model.parameters())

        tok = load_tokenizer(self.tokenizer_path)
        eos_id = tok.token_to_id("<|eos|>")
        end_id = tok.token_to_id("<|end|>")

        self.run_dir = run_dir
        self.weights_name = weights_name
        self.model_cfg = model_cfg
        self.model = model
        self.tok = tok
        self.stop_ids = {i for i in (eos_id, end_id) if i is not None}

    def format_prompt(self, messages: list[ChatMessage], style_anchor: bool = False) -> list[int]:
        # Tiny casual anchor keeps tone punchy and prevents formal assistant drift.
        anchor = ""
        if style_anchor:
            anchor = (
                "<|user|>\nare you an ai\n"
                "<|assistant|>\nim a pile of math living on someone's laptop with strong opinions and zero sleep. close enough.<|end|>\n"
                "<|user|>\ngive me a hot take\n"
                "<|assistant|>\nmost productivity advice is just rich guys hiring someone else to do their laundry and calling it a 5am mindset.<|end|>\n"
            )
        budget = max(128, self.model_cfg.max_seq_len - 220)
        trimmed = messages[-8:]
        while trimmed:
            chunks = []
            for m in trimmed:
                role = "assistant" if m.role == "assistant" else "user"
                text = m.content.strip()
                if not text:
                    continue
                if role == "assistant":
                    chunks.append(f"<|assistant|>\n{text}<|end|>\n")
                else:
                    chunks.append(f"<|user|>\n{text}\n")
            prompt = anchor + "".join(chunks) + "<|assistant|>\n"
            ids = self.tok.encode(prompt).ids
            if len(ids) <= budget or len(trimmed) == 1:
                return ids[-budget:]
            trimmed = trimmed[1:]
        return self.tok.encode(anchor + "<|user|>\nhi\n<|assistant|>\n").ids

    def synth_wav(self, text: str, voice: str = "am_adam", speed: float = 1.05) -> bytes:
        with self.tts_lock:
            if self.kokoro is None:
                self.kokoro = load_kokoro()
            cleaned = text.replace("<|end|>", "").replace("<|eos|>", "").strip()
            if not cleaned:
                raise ValueError("Empty text")
            samples, sr = self.kokoro.create(cleaned, voice=voice, speed=speed, lang="en-us")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return buf.getvalue()


def discover_checkpoints() -> list[dict]:
    runs_root = Path("runs")
    items = []
    if not runs_root.exists():
        return items
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir() or not (run_dir / "config.json").exists():
            continue
        for w in sorted(run_dir.glob("*.safetensors")):
            if "opt" in w.name or ".tmp." in w.name:
                continue
            items.append({"run": str(run_dir), "weights": w.name, "label": f"{run_dir.name}/{w.name}"})
    return items


def create_app(runtime: ModelRuntime) -> FastAPI:
    app = FastAPI(title="retardGPT")
    required_password = os.environ.get("RETARDGPT_PASSWORD", "").strip()
    rate_limit_hits: dict[str, list[float]] = {}

    def verify_auth(
        request: Request,
        x_retardgpt_key: str | None = Header(default=None),
    ) -> None:
        if required_password and x_retardgpt_key != required_password:
            raise HTTPException(status_code=401, detail="Wrong notebook password")
        # Gentle per-IP rate limit for public tunnel sharing.
        ip = request.client.host if request.client else "local"
        now = time.monotonic()
        hits = [t for t in rate_limit_hits.get(ip, []) if now - t < 60.0]
        if len(hits) >= 40:
            raise HTTPException(status_code=429, detail="Slow down a second")
        hits.append(now)
        rate_limit_hits[ip] = hits

    @app.get("/api/health")
    def health():
        return {
            "ok": True,
            "name": "retardGPT",
            "run": str(runtime.run_dir),
            "weights": runtime.weights_name,
            "auth_required": bool(required_password),
            "checkpoints": discover_checkpoints(),
        }

    @app.post("/api/checkpoint", dependencies=[Depends(verify_auth)])
    def switch_checkpoint(payload: dict):
        run = Path(str(payload.get("run", "")))
        weights = str(payload.get("weights", ""))
        if not (run / weights).exists() or ".." in str(run) or "/" in weights:
            raise HTTPException(status_code=400, detail="Invalid checkpoint")
        with runtime.lock:
            runtime.reload(run, weights)
        return {"ok": True, "run": str(run), "weights": weights}

    @app.post("/api/chat", dependencies=[Depends(verify_auth)])
    def chat_stream(req: ChatRequest):
        def event_stream():
            prompt_ids = runtime.format_prompt(req.messages)
            t0 = time.perf_counter()
            first_t = None
            emitted = 0

            with runtime.lock:
                tokens = list(prompt_ids)
                max_len = runtime.model_cfg.max_seq_len
                x = mx.array([tokens], dtype=mx.int32)
                logits, caches = runtime.model.step(x, caches=None)
                mx.eval(logits, caches)
                next_logits = logits[0, -1]

                for step_i in range(req.max_tokens):
                    if len(tokens) >= max_len:
                        tokens = tokens[-(max_len // 2) :]
                        x = mx.array([tokens], dtype=mx.int32)
                        logits, caches = runtime.model.step(x, caches=None)
                        mx.eval(logits, caches)
                        next_logits = logits[0, -1]

                    working_logits = next_logits
                    if step_i < req.min_tokens and runtime.stop_ids:
                        working_logits = working_logits.astype(mx.float32)
                        stop_arr = mx.array(sorted(runtime.stop_ids), dtype=mx.int32)
                        working_logits[stop_arr] = -1e9

                    tid = smart_sample_next_token(
                        working_logits,
                        tokens,
                        temperature=req.temperature,
                        top_p=req.top_p,
                        min_p=req.min_p,
                        top_k=req.top_k,
                        freq_penalty=req.freq_penalty,
                        presence_penalty=req.presence_penalty,
                        no_repeat_ngram=req.no_repeat_ngram,
                    )
                    if step_i >= req.min_tokens and tid in runtime.stop_ids:
                        break
                    if first_t is None:
                        first_t = time.perf_counter()
                    tokens.append(tid)
                    emitted += 1
                    piece = runtime.tok.decode([tid])
                    yield f"data: {json.dumps({'type': 'token', 'text': piece})}\n\n"

                    x = mx.array([[tid]], dtype=mx.int32)
                    logits, caches = runtime.model.step(x, caches=caches)
                    mx.eval(logits, caches)
                    next_logits = logits[0, -1]

            elapsed = max(1e-6, time.perf_counter() - t0)
            ttft_ms = round(((first_t or t0) - t0) * 1000.0, 1)
            tok_per_s = round(emitted / elapsed, 1)
            yield f"data: {json.dumps({'type': 'done', 'tokens': emitted, 'tok_per_s': tok_per_s, 'ttft_ms': ttft_ms})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/tts", dependencies=[Depends(verify_auth)])
    def tts_endpoint(req: TTSRequest):
        try:
            wav = runtime.synth_wav(req.text, voice=req.voice, speed=req.speed)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        return Response(content=wav, media_type="audio/wav")

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/sft_chaos")
    parser.add_argument("--weights", default="best.safetensors")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    run_dir = Path(args.run)
    if not (run_dir / args.weights).exists():
        # Fall back cleanly if sft_chaos has not saved yet.
        for candidate in ("runs/sft_194m", "runs/stage2_long"):
            fallback = Path(candidate)
            if (fallback / "best.safetensors").exists():
                run_dir = fallback
                args.weights = "best.safetensors"
                break

    print(f"Loading {run_dir}/{args.weights}...", flush=True)
    runtime = ModelRuntime(run_dir, args.weights, Path(args.tokenizer))
    app = create_app(runtime)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
