import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
import wave

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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


def format_prompt(messages: list[ChatMessage], max_turns: int = 8) -> str:
    chunks = []
    for m in messages[-max_turns:]:
        text = m.content.strip()
        if not text:
            continue
        if m.role == "assistant":
            chunks.append(f"<|assistant|>\n{text}<|end|>\n")
        else:
            chunks.append(f"<|user|>\n{text}\n")
    if not chunks:
        chunks.append("<|user|>\nhi\n")
    return "".join(chunks) + "<|assistant|>\n"


def find_ggufs() -> list[dict]:
    items = []
    for root in (Path("artifacts/gguf"), Path(".")):
        if not root.exists():
            continue
        for f in sorted(root.glob("*.gguf")):
            items.append({"run": str(f.parent), "weights": f.name, "label": f.name})
    return items


def create_app(llama_url: str, model_label: str) -> FastAPI:
    app = FastAPI(title="retardGPT")
    required_password = os.environ.get("RETARDGPT_PASSWORD", "").strip()
    rate_limit_hits: dict[str, list[float]] = {}
    tts_lock = threading.Lock()
    tts_state: dict = {"kokoro": None}

    def verify_auth(
        request: Request,
        x_retardgpt_key: str | None = Header(default=None),
    ) -> None:
        if required_password and x_retardgpt_key != required_password:
            raise HTTPException(status_code=401, detail="Wrong notebook password")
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
            "run": "gguf",
            "weights": model_label,
            "auth_required": bool(required_password),
            "checkpoints": find_ggufs(),
        }

    @app.post("/api/checkpoint", dependencies=[Depends(verify_auth)])
    def switch_checkpoint():
        raise HTTPException(status_code=400, detail="Restart server_gguf.py with --model to switch GGUF files")

    @app.post("/api/chat", dependencies=[Depends(verify_auth)])
    def chat_stream(req: ChatRequest):
        prompt = format_prompt(req.messages)
        body = {
            "prompt": prompt,
            "n_predict": req.max_tokens,
            "temperature": req.temperature,
            "top_p": req.top_p,
            "min_p": req.min_p,
            "top_k": req.top_k,
            "repeat_penalty": round(1.0 + req.freq_penalty * 0.45, 3),
            "presence_penalty": req.presence_penalty,
            "frequency_penalty": req.freq_penalty,
            "stop": ["<|end|>", "<|eos|>", "<|user|>"],
            "stream": True,
        }
        data = json.dumps(body).encode("utf-8")
        http_req = urllib.request.Request(
            f"{llama_url.rstrip('/')}/completion",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        def event_stream():
            t0 = time.perf_counter()
            first_t = None
            emitted = 0
            try:
                with urllib.request.urlopen(http_req, timeout=120) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="ignore").strip()
                        if not line.startswith("data: "):
                            continue
                        payload = json.loads(line[6:])
                        piece = payload.get("content") or ""
                        if piece:
                            if first_t is None:
                                first_t = time.perf_counter()
                            emitted += 1
                            yield f"data: {json.dumps({'type': 'token', 'text': piece})}\n\n"
                        if payload.get("stop"):
                            timings = payload.get("timings") or {}
                            tps = timings.get("predicted_per_second")
                            if tps is None:
                                tps = emitted / max(1e-6, time.perf_counter() - t0)
                            ttft_ms = round(((first_t or t0) - t0) * 1000.0, 1)
                            yield f"data: {json.dumps({'type': 'done', 'tokens': emitted, 'tok_per_s': round(tps, 1), 'ttft_ms': ttft_ms})}\n\n"
                            return
            except urllib.error.URLError as e:
                yield f"data: {json.dumps({'type': 'token', 'text': f'llama-server unreachable: {e.reason}'})}\n\n"
                yield f"data: {json.dumps({'type': 'done', 'tokens': 0, 'tok_per_s': 0.0, 'ttft_ms': 0.0})}\n\n"
                return

            elapsed = max(1e-6, time.perf_counter() - t0)
            ttft_ms = round(((first_t or t0) - t0) * 1000.0, 1)
            yield f"data: {json.dumps({'type': 'done', 'tokens': emitted, 'tok_per_s': round(emitted / elapsed, 1), 'ttft_ms': ttft_ms})}\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/tts", dependencies=[Depends(verify_auth)])
    def tts_endpoint(req: TTSRequest):
        try:
            import numpy as np
            from tts import load_kokoro
        except ImportError:
            raise HTTPException(status_code=501, detail="Install kokoro-onnx and numpy to enable voice")

        cleaned = req.text.replace("<|end|>", "").replace("<|eos|>", "").strip()
        if not cleaned:
            raise HTTPException(status_code=400, detail="Empty text")
        with tts_lock:
            if tts_state["kokoro"] is None:
                tts_state["kokoro"] = load_kokoro()
            samples, sr = tts_state["kokoro"].create(cleaned, voice=req.voice, speed=req.speed, lang="en-us")
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        return Response(content=buf.getvalue(), media_type="audio/wav")

    @app.get("/")
    def index():
        return FileResponse(WEB_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
    return app


def wait_for_llama(llama_url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{llama_url.rstrip('/')}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Path to .gguf file to auto-launch llama-server")
    parser.add_argument("--llama-bin", default=None, help="Path to llama-server binary")
    parser.add_argument("--llama-port", type=int, default=8080)
    parser.add_argument("--llama-url", default=None, help="Connect to an already running llama-server URL")
    parser.add_argument("--ctx-size", type=int, default=1024)
    parser.add_argument("--gpu-layers", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    proc = None
    llama_url = args.llama_url or f"http://127.0.0.1:{args.llama_port}"
    model_label = Path(args.model).name if args.model else llama_url

    if args.model and not args.llama_url:
        llama_bin = args.llama_bin or shutil.which("llama-server")
        if not llama_bin:
            raise SystemExit("llama-server not found on PATH. Pass --llama-bin or start it separately with --llama-url.")
        cmd = [
            llama_bin,
            "-m",
            args.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(args.llama_port),
            "-c",
            str(args.ctx_size),
            "-ngl",
            str(args.gpu_layers),
        ]
        print(f"Starting llama-server on port {args.llama_port}...", flush=True)
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not wait_for_llama(llama_url):
            proc.terminate()
            raise SystemExit("llama-server did not become ready in time.")

    try:
        app = create_app(llama_url, model_label)
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
