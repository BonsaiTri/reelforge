"""Backend contracts for the pipeline.

The pipeline orchestrates these protocols only; concrete backends
(faster-whisper, WhisperX, optional mlx-whisper, local OpenAI-compatible LLM
endpoints) are wired in through configuration. Tests inject fakes.
Importing this module never loads a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class Word:
    """One timestamped word. `provenance` states how the timing was obtained:
    "measured" (model-emitted), "estimated" (interpolated), or
    "distributed" (evenly spread — never faked from token indices)."""

    text: str
    start: float
    end: float
    prob: float = 1.0
    provenance: str = "measured"

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class Transcript:
    language: str
    duration: float
    words: tuple[Word, ...]
    segments: tuple[dict, ...]
    path: Path
    backend: str = ""
    model: str = ""
    #: Alignment refinement report (see engine/alignment.py) — always present
    #: after the pipeline's transcribe stage, so a fallback is visible.
    alignment: dict | None = None

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


@runtime_checkable
class TranscribeBackend(Protocol):
    """Speech-to-text with word-level timestamps.

    Implementations MUST be constructible without loading a model
    (lazy load inside `transcribe`), and must never invent timestamps:
    every word carries a `provenance` of "measured", "estimated", or
    "distributed".
    """

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> Transcript:
        ...


@runtime_checkable
class LLMBackend(Protocol):
    """Minimal core the pipeline relies on: one completion call.

    The bundled `LLM` class additionally provides `json()` (defensive
    extraction plus validator retries), provider discovery, and
    reasoning-budget handling. Injection sites only guarantee `complete`.
    """

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        **options,
    ) -> str:
        ...
