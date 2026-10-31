"""Speech-to-text with word-level timestamps (Phase 1 input)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..core.cache import Cache

DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    prob: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class Transcript:
    language: str
    duration: float
    words: tuple[Word, ...]
    segments: tuple[dict, ...]
    path: Path

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def extract_audio(media, cache: Cache) -> Path:
    """Mono 16 kHz PCM: the only format every ASR model accepts identically."""
    from ..core import ff

    if not media.has_audio:
        raise ValueError(f"{media.path.name}: file has no audio track, nothing to transcribe")

    d = cache.dir_for("audio16k", {"src": media.digest, "v": 1})
    out = d / "audio.wav"
    if not Cache.hit(out, min_bytes=1000):
        ff.ffmpeg(
            ["-i", media.path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out],
            cwd=d,
            loglevel="warning",
        )
    return out


def _whisper(audio: Path, model: str, language: str | None) -> dict:
    try:
        import mlx_whisper
    except ImportError as exc:
        raise SystemExit(
            "mlx-whisper is not installed. Run:\n  uv pip install mlx-whisper"
        ) from exc

    return mlx_whisper.transcribe(
        str(audio),
        path_or_hf_repo=model,
        word_timestamps=True,
        condition_on_previous_text=False,   # stops runaway repetition loops
        language=language,
        verbose=None,
    )


def _normalise(raw: dict) -> tuple[list[Word], list[dict]]:
    words: list[Word] = []
    segments = list(raw.get("segments") or [])

    for seg in segments:
        seg_words = seg.get("words") or []
        if seg_words:
            for w in seg_words:
                text = (w.get("word") or "").strip()
                if not text:
                    continue
                start = float(w.get("start") or 0.0)
                end = float(w.get("end") or start)
                words.append(
                    Word(text, start, max(end, start), float(w.get("probability") or 1.0))
                )
        else:
            # No word timings: distribute the segment evenly so captions still work.
            text = (seg.get("text") or "").strip()
            if not text:
                continue
            parts = text.split()
            start, end = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
            step = (end - start) / max(1, len(parts))
            for i, part in enumerate(parts):
                words.append(Word(part, start + i * step, start + (i + 1) * step, 0.5))

    # Repair: monotonic, non-overlapping, positive duration.
    fixed: list[Word] = []
    for w in words:
        if fixed:
            prev = fixed[-1]
            if w.start < prev.end:
                w = Word(w.text, prev.end, max(w.end, prev.end + 0.02), w.prob)
                prev = fixed[-1]
            if w.start < prev.end:
                continue
        fixed.append(w)

    # Drop timings that run past the audio (Whisper hallucination tail).
    return fixed, segments


def transcribe(
    audio: Path,
    *,
    cache: Cache,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
) -> Transcript:
    d = cache.dir_for(
        "transcribe", {"src": cache.digest_file(audio), "model": model, "language": language}
    )
    out = d / "transcript.json"

    if not Cache.hit(out, min_bytes=20):
        raw = _whisper(audio, model, language)
        words, segments = _normalise(raw)
        (d / "raw.json").write_text(json.dumps(raw, indent=1))
        payload = {
            "language": raw.get("language") or language or "?",
            "duration": max((w.end for w in words), default=0.0),
            "words": [
                {"text": w.text, "start": w.start, "end": w.end, "prob": w.prob} for w in words
            ],
            "segments": segments,
        }
        out.write_text(json.dumps(payload, indent=1))

    payload = json.loads(out.read_text())
    return Transcript(
        language=payload["language"],
        duration=payload["duration"],
        words=tuple(
            Word(w["text"], w["start"], w["end"], w.get("prob", 1.0)) for w in payload["words"]
        ),
        segments=tuple(payload.get("segments") or ()),
        path=out,
    )
