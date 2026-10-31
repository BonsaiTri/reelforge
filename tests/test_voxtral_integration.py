"""Opt-in real-ASR integration test (Phase E).

Runs only when explicitly enabled (REELFORGE_IT=1) with the ASR stack
installed — regular CI keeps offline guarantees by default.
It downloads the Voxtral model once and transcribes a generated tone,
exercising the full backend path (audio decode, generation, timestamps,
provenance)."""

from __future__ import annotations

import os
import struct
import wave
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def _tone_wav(path: Path, freq: float = 440.0, secs: float = 2.0, rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(int(rate * secs)):
            v = int(20000 * __import__("math").sin(2 * 3.141592653589793 * freq * i / rate))
            frames += struct.pack("<h", v)
        wf.writeframes(bytes(frames))
    return path


def test_voxtral_real_asr(tmp_path: Path):
    if os.environ.get("REELFORGE_IT") != "1":
        pytest.skip("opt-in only: set REELFORGE_IT=1")
    import soundfile  # noqa: F401  (ASR stack installed)

    from reelforge.engine.interfaces import Transcript  # noqa: F401
    from reelforge.engine.transcribe import VoxtralTranscriber

    wav = _tone_wav(tmp_path / "tone.wav")
    tr = VoxtralTranscriber(model="mistralai/Voxtral-Mini-4B-Realtime-2602").transcribe(wav)
    # A pure tone yields (near-)empty speech: the contract is a well-formed
    # Transcript with a provenance on every word, not a specific transcript.
    assert isinstance(tr.duration, float)
    for w in tr.words:
        assert w.provenance in ("measured", "estimated", "distributed")
        assert w.end >= w.start
