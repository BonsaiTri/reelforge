"""Offline test fixtures shared by the whole suite.

Every phase's CI gate runs 100% offline: model downloads, network probes and
FFmpeg renders are stubbed here. Live hardware gates opt in through
`REELFORGE_IT=1` and are marked `integration` (see tests/test_voxtral_integration.py).

The stubs implement the two backend protocols from `reelforge/engine/interfaces.py`:

    TranscribeBackend.transcribe(audio_path, *, language=None) -> Transcript
    LLMBackend.complete(prompt, *, model=None, temperature=0.0, **options) -> str
"""

from __future__ import annotations

import json
import os
import struct
import wave
from pathlib import Path
from typing import Any

import pytest

from reelforge.engine.interfaces import Transcript, Word


# --------------------------------------------------------------------------
# audio / media helpers
# --------------------------------------------------------------------------
def write_wav(
    path: Path,
    *,
    seconds: float = 3.0,
    rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
    freq: float = 220.0,
) -> Path:
    """A tiny synthetic PCM WAV — no FFmpeg, no model, deterministic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(rate)
        frames = bytearray()
        total = int(rate * seconds)
        for i in range(total):
            v = int(6000 * __import__("math").sin(2 * 3.141592653589793 * freq * i / rate))
            if sample_width == 2:
                frames += struct.pack("<h", v)
            else:  # pragma: no cover - exercised only if a test asks for 8-bit
                frames += struct.pack("<B", max(0, min(255, v // 256 + 128)))
        wf.writeframes(bytes(frames))
    return path


@pytest.fixture
def wav16k(tmp_path: Path) -> Path:
    """A normalized-format WAV (16 kHz mono pcm_s16le) as the engines expect."""
    return write_wav(tmp_path / "audio16k.wav", seconds=3.0)


# --------------------------------------------------------------------------
# backend stubs
# --------------------------------------------------------------------------
WORDS = (
    ("this", 0.10, 0.32),
    ("clutch", 0.34, 0.72),
    ("was", 0.74, 0.86),
    ("insane", 0.88, 1.30),
    ("chat", 1.60, 1.88),
    ("went", 1.90, 2.10),
    ("wild", 2.12, 2.44),
)


def stub_words(spec=WORDS) -> tuple[Word, ...]:
    return tuple(Word(text, start, end, 0.99, "measured") for text, start, end in spec)


class StubTranscriber:
    """Deterministic TranscribeBackend: never loads a model, never invents
    anything beyond the fixed word list above."""

    name = "stub"
    model_id = "stub-asr-v1"
    quality = "balanced"

    def __init__(self, words=WORDS, *, language: str = "en", seconds: float = 3.0) -> None:
        self._words = words
        self._language = language
        self._seconds = seconds
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        self.calls.append({"audio": str(audio_path), "language": language})
        return Transcript(
            language=language or self._language,
            duration=self._seconds,
            words=stub_words(self._words),
            segments=({"start": 0.1, "end": 2.44, "text": "stub transcript"},),
            path=Path(audio_path),
            backend=self.name,
            model=self.model_id,
        )


class StubLLM:
    """Deterministic LLMBackend. Records prompts and replays queued replies."""

    def __init__(self, replies: list[Any] | None = None, *, default: Any = None) -> None:
        self.replies = list(replies or [])
        self.default = default
        self.prompts: list[str] = []
        self.calls: list[dict[str, Any]] = []

    def complete(self, prompt: str, *, model: str | None = None, temperature: float = 0.0, **options) -> str:
        self.prompts.append(prompt)
        self.calls.append({"model": model, "temperature": temperature, **options})
        reply = self.replies.pop(0) if self.replies else (self.default if self.default is not None else "")
        return reply if isinstance(reply, str) else json.dumps(reply)

    # Convenience: the bundled LLM class exposes json(); mirror it for tests
    # that drive the director through the richer contract.
    def json(self, messages, *, validate=None, **_kw):
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        text = self.complete(prompt)
        obj = json.loads(text)
        return validate(obj) if validate else obj


@pytest.fixture
def transcriber() -> StubTranscriber:
    return StubTranscriber()


@pytest.fixture
def llm() -> StubLLM:
    return StubLLM()


@pytest.fixture
def work_dir(tmp_path: Path, monkeypatch) -> Path:
    """Isolated cache root; also keeps discovery.json out of the repo."""
    root = tmp_path / "work"
    root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("REELFORGE_WORK", str(root))
    return root


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fail any accidental real network call during offline tests."""
    if os.environ.get("REELFORGE_IT") == "1":
        yield
        return

    real_urlopen = __import__("urllib.request", fromlist=["urlopen"]).urlopen

    def guarded(req, *args, **kwargs):  # pragma: no cover - only on a leak
        url = getattr(req, "full_url", str(req))
        if url.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
            return real_urlopen(req, *args, **kwargs)
        raise AssertionError(f"offline test attempted network access: {url}")

    monkeypatch.setattr("urllib.request.urlopen", guarded)
    yield
