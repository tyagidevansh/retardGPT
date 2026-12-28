"""Local streaming text to speech module using Kokoro ONNX with macOS say fallback."""

from pathlib import Path
import queue
import subprocess
import threading
import urllib.request

import numpy as np

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/kokoro-v1.0.fp16.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.1/voices-v1.0.bin"
)


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    print(f"[tts] downloading {dest.name}...", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def ensure_kokoro_files(tts_dir: str | Path = "artifacts/tts") -> tuple[Path, Path]:
    base = Path(tts_dir)
    model_path = _download_if_missing(KOKORO_MODEL_URL, base / "kokoro-v1.0.fp16.onnx")
    voices_path = _download_if_missing(KOKORO_VOICES_URL, base / "voices-v1.0.bin")
    return model_path, voices_path


def load_kokoro(tts_dir: str | Path = "artifacts/tts"):
    from kokoro_onnx import Kokoro
    import onnxruntime as ort

    model_path, voices_path = ensure_kokoro_files(tts_dir)
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    return Kokoro.from_session(sess, str(voices_path))


class KokoroSpeaker:
    """Plays sentences sequentially using Kokoro ONNX on a background thread."""

    def __init__(
        self,
        voice: str = "am_adam",
        speed: float = 1.05,
        lang: str = "en-us",
        tts_dir: str | Path = "artifacts/tts",
    ):
        self.kokoro = load_kokoro(tts_dir)
        self.voice = voice
        self.speed = speed
        self.lang = lang
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        import sounddevice as sd

        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            cleaned = item.replace("<|end|>", "").replace("<|eos|>", "").strip()
            if cleaned:
                samples, sr = self.kokoro.create(
                    cleaned,
                    voice=self.voice,
                    speed=self.speed,
                    lang=self.lang,
                )
                sd.play(np.asarray(samples, dtype=np.float32), sr)
                sd.wait()
            self._q.task_done()

    def push(self, text: str) -> None:
        if text.strip():
            self._q.put(text)

    def wait(self) -> None:
        self._q.join()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)


class SaySpeaker:
    """Fallback speaker using macOS built in say command."""

    def __init__(self, voice: str | None = None, rate: int = 200):
        self.voice = voice
        self.rate = rate
        self._q: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            cleaned = item.replace("<|end|>", "").replace("<|eos|>", "").strip()
            if cleaned:
                cmd = ["say"]
                if self.voice:
                    cmd.extend(["-v", self.voice])
                if self.rate:
                    cmd.extend(["-r", str(self.rate)])
                cmd.append(cleaned)
                subprocess.run(cmd, check=False)
            self._q.task_done()

    def push(self, text: str) -> None:
        if text.strip():
            self._q.put(text)

    def wait(self) -> None:
        self._q.join()

    def close(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=10.0)


def make_speaker(
    backend: str = "kokoro",
    voice: str | None = None,
    speed: float = 1.05,
    rate: int = 200,
):
    if backend == "kokoro":
        return KokoroSpeaker(voice=voice or "am_adam", speed=speed)
    return SaySpeaker(voice=voice, rate=rate)


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--text", default="bro ngl this local neural voice actually sounds way cleaner than default mac speech")
    parser.add_argument("--voice", default="am_adam")
    parser.add_argument("--speed", type=float, default=1.05)
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    import sounddevice as sd

    kokoro = load_kokoro()
    t0 = time.perf_counter()
    samples, sr = kokoro.create(args.text, voice=args.voice, speed=args.speed, lang="en-us")
    gen_ms = (time.perf_counter() - t0) * 1000.0
    dur_s = len(samples) / sr
    print(f"Generated {dur_s:.2f}s audio in {gen_ms:.0f} ms ({dur_s / (gen_ms/1000):.1f}x realtime) voice={args.voice}")
    if args.save:
        import wave
        pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(args.save, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        print(f"Saved {args.save}")
    else:
        sd.play(np.asarray(samples, dtype=np.float32), sr)
        sd.wait()
