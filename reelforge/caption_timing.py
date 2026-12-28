"""Portable source-time words for footage edits, independent of cut and style."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

from .config import DEFAULT_ASR_MODEL, FeatureSettings
from .engine.cache import Cache, hash_config
from .engine.interfaces import Transcript, Word
from .engine.media import Media
from .logging import get_logger

_SCHEMA_VERSION = 1


def timing_path(edl_path: str | Path) -> Path:
    path = Path(edl_path).expanduser()
    return path.with_name(path.name + ".captions.json")


def request_fingerprint(
    settings: FeatureSettings,
    model: str | None,
    language: str | None,
    *,
    backend: str | None = None,
    quality: str | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
) -> str:
    """Match the ASR request without initializing a backend on the render machine."""
    speakers = settings.diarize if diarize is None else diarize
    if (backend or settings.asr_backend) == 'parakeet':
        from .engine.parakeet import Parakeet

        model = Parakeet().model_id
    diarizer = settings.diarization_engine if speakers else None
    if diarizer == 'sortformer':
        from .engine.sortformer import identity

        diarizer = identity()
    return hash_config({
        "model": model or DEFAULT_ASR_MODEL,
        "language": language,
        "backend": backend or settings.asr_backend,
        "quality": quality or settings.asr_quality,
        "fine_alignment": settings.needs_fine_alignment(),
        "clean_audio": settings.clean_audio if clean_audio is None else clean_audio,
        "diarization": diarizer,
    })


def _validate(words: tuple[Word, ...], duration: float) -> None:
    if not words or not math.isfinite(duration) or duration <= 0:
        raise ValueError("captions: missing source duration or word timing")
    previous_end = 0.0
    for word in words:
        if (not isinstance(word.text, str) or not word.text.strip()
                or not isinstance(word.provenance, str)
                or not all(type(n) in (int, float) and math.isfinite(n)
                           for n in (word.start, word.end, word.prob))
                or not previous_end <= word.start < word.end <= duration):
            raise ValueError("captions: invalid source word timing")
        word.text.encode("utf-8")  # Reject unpaired surrogates before writing subtitle tracks.
        previous_end = word.end


def save(edl_path: str | Path, cache: Cache, media: Media, transcript: Transcript, request: str) -> None:
    try:
        _validate(transcript.words, media.duration)
    except (ValueError, OverflowError):
        timing_path(edl_path).unlink(missing_ok=True)
        get_logger('captions').warn('Invalid word timing; future caption renders will require ASR.')
        return
    data = {
        "schema_version": _SCHEMA_VERSION,
        "source_digest": cache.digest_file(media.path),
        "duration": media.duration,
        "request": request,
        "language": transcript.language,
        "words": [asdict(word) for word in transcript.words],
    }
    data["checksum"] = hash_config(data)
    cache.write_atomic_text(timing_path(edl_path), json.dumps(data, ensure_ascii=False, allow_nan=False))


def load(edl_path: str | Path, cache: Cache, media: Media, request: str) -> Transcript | None:
    """A miss always means transcribe, never render without requested captions."""
    path = timing_path(edl_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
                or data["schema_version"] != _SCHEMA_VERSION or data["request"] != request
                or data["duration"] != media.duration or not isinstance(data["words"], list)
                or not isinstance(data["language"], str) or data.pop("checksum") != hash_config(data)
                or data["source_digest"] != cache.digest_file(media.path)):
            raise ValueError("incompatible caption timing")
        words = tuple(Word(**row) for row in data["words"])
        _validate(words, media.duration)
        return Transcript(
            language=data["language"], duration=media.duration, words=words, segments=(), path=path,
        )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        get_logger("captions").warn(
            "Saved timing missing, invalid or outdated. Running ASR for captions may take time; "
            "use --no-captions to skip transcription."
        )
        return None
