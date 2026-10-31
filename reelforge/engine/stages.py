"""Rev-18 stage bundle: normalize → clean → transcribe → align → diarize.

The pipeline used to inline this sequence; pulling it out keeps `pipeline.py`
about *planning* and makes every optional stage independently testable with
stubs (no torch, no ffmpeg, no network).

Every stage is best-effort in the strict sense: a missing optional dependency
produces a *reported* fallback (status string in the manifest), never a crash.
The only hard failures are ones that make the rest of the run meaningless —
no audio track, or a transcript with no words.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config
from ..logging import get_logger as _get_logger
from . import audio_clean as clean_mod
from . import diarization as diar_mod
from . import transcribe as stt
from .cache import Cache


@dataclass
class Prepared:
    """What the pipeline needs after the media/ASR half of the run."""

    transcript: object
    audio: Path
    info: dict = field(default_factory=dict)

    @property
    def words(self):
        return self.transcript.words


def needs_audio_clean(settings, *, enabled: bool | None = None) -> bool:
    if enabled is None:
        return bool(settings.clean_audio)
    return bool(enabled)


def prepare(
    media,
    cache: Cache,
    *,
    settings=None,
    transcriber=None,
    model: str | None = None,
    language: str | None = None,
    backend_name: str | None = None,
    quality: str | None = None,
    align: bool | None = None,
    clean_audio: bool | None = None,
    diarize: bool | None = None,
    diarization_engine: str | None = None,
    log=None,
) -> Prepared:
    """Run the ASR half of the pipeline and report what actually happened.

    Args:
        settings: `config.FeatureSettings` (env-derived) — the defaults layer.
        align: `None` means "decide from the feature settings"
            (fine alignment is required by hyperframes and --asr-quality high).
    """
    log = log or _get_logger("asr")
    s = settings or _config.FeatureSettings.from_env()
    info: dict = {}

    # 1. normalization — ALWAYS 16 kHz mono pcm_s16le (Rev-18 non-negotiable)
    audio = stt.extract_audio(media, cache)
    info["audio"] = str(audio)

    # 2. optional denoise, over the normalized WAV only
    want_clean = needs_audio_clean(s, enabled=clean_audio)
    clean_report = clean_mod.clean_stage(
        audio, cache=cache, enabled=want_clean, log=log
    ).as_dict()
    info["clean"] = clean_report
    if clean_report.get("status") == clean_mod.STATUS_OK and clean_report.get("path"):
        audio = Path(clean_report["path"])
        # the cleaner must return something ASR can actually read
        if not audio.is_file() or audio.stat().st_size < 1000:
            info["clean"] = {**clean_report, "status": clean_mod.STATUS_FAILED,
                             "reason": "cleaner produced no usable audio"}
            audio = stt.extract_audio(media, cache)

    # 3. transcription (quality/backend resolution + optional fine alignment)
    backend = transcriber
    if backend is None:
        backend = stt.make_backend_for_quality(
            model,
            backend_name=backend_name or s.asr_backend,
            quality=quality or s.asr_quality,
            log=log,
        )
    prefer_fine = align if align is not None else s.needs_fine_alignment()
    tr = stt.transcribe_stage(
        media=media,
        cache=cache,
        backend=backend,
        model=model,
        language=language,
        quality=quality or s.asr_quality,
        align=prefer_fine,
        log=log,
        audio_path=audio,  # denoised WAV when --clean-audio ran
    )
    info["transcribe"] = {
        "backend": tr.backend or getattr(backend, "name", "?"),
        "model": tr.model or model or "",
        "words": len(tr.words),
        "alignment": tr.alignment or {},
    }

    # 4. optional diarization (speaker labels ride on word provenance)
    want_diar = s.diarize if diarize is None else diarize
    tr, diar_report = diar_mod.diarize_stage(
        tr,
        audio,
        cache=cache,
        engine=diarization_engine or s.diarization_engine,
        enabled=want_diar,
        log=log,
    )
    info["diarization"] = diar_report

    if not tr.words:
        from ..pipeline import PipelineError  # local import: pipeline imports us

        raise PipelineError("transcription produced no words — nothing to edit")
    return Prepared(transcript=tr, audio=audio, info=info)
