"""Speech-to-text backends with word-level timestamps.

- faster-whisper — the default on all platforms, with word timestamps.
- WhisperX — optional, selected explicitly.
- mlx-whisper — optional, kept for macOS users who installed it manually.

Pipeline code goes through `transcribe_stage()`, which owns the content-
addressed cache; importing this module never loads a model.
"""

from __future__ import annotations

import json
import os
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import config as _config
from ..logging import get_logger
from .cache import Cache
from .interfaces import TranscribeBackend, Transcript, Word

# Re-exported for backward compatibility with old `from .transcribe import Word`.
__all__ = [
    "DEFAULT_MODEL",
    "MLX_MODEL_PREFIX",
    "TranscribeError",
    "Word",
    "Transcript",
    "extract_audio",
    "audio_seconds",
    "repair_words",
    "MLXTranscriber",
    "make_backend",
    "make_backend_for_quality",
    "transcribe_stage",
    "transcribe",
    "purge_vram",
]

DEFAULT_MODEL = _config.DEFAULT_ASR_MODEL
MLX_MODEL_PREFIX = "mlx-community/"


class TranscribeError(RuntimeError):
    """ASR failure with an actionable message."""


# --------------------------------------------------------------------------
# audio prep (shared)
# --------------------------------------------------------------------------
def extract_audio(media, cache: Cache) -> Path:
    """Mono 16 kHz PCM: the only format every ASR model accepts identically.

    Delegates to the mandatory normalization contract in engine/media.py so
    there is exactly one place that defines the audio format.
    """
    from . import media as media_mod

    if not media.has_audio:
        raise ValueError(f"{media.path.name}: file has no audio track, nothing to transcribe")
    return media_mod.normalized_audio(media, cache)


def purge_vram(log=None) -> None:
    """Release the ASR model and empty the CUDA cache (plan rev-18 §4).

    Called between ASR and local-LLM planning so the two never hold VRAM at
    the same time. Never imports torch when torch is not installed.
    """
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:  # a broken driver must not fail the job
        pass
    if log:
        log("vram purged")


def audio_seconds(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            return w.getnframes() / max(1, w.getframerate())
    except (wave.Error, OSError):
        return 0.0


# --------------------------------------------------------------------------
# word-timing repair (shared: monotonic, non-overlapping, positive duration)
# --------------------------------------------------------------------------
def repair_words(words: list[Word]) -> list[Word]:
    fixed: list[Word] = []
    for w in words:
        if w.end <= w.start:
            w = replace(w, end=w.start + 0.02)
        if fixed:
            prev = fixed[-1]
            if w.start < prev.end:
                w = replace(w, start=prev.end, end=max(w.end, prev.end + 0.02))
            if w.start < fixed[-1].end:
                continue
        fixed.append(w)
    return fixed


def _payload(tr: Transcript) -> dict:
    payload = {
        "language": tr.language,
        "duration": tr.duration,
        "backend": tr.backend,
        "model": tr.model,
        "words": [
            {"text": w.text, "start": w.start, "end": w.end, "prob": w.prob, "provenance": w.provenance}
            for w in tr.words
        ],
        "segments": list(tr.segments),
    }
    if tr.alignment is not None:
        payload["alignment"] = tr.alignment
    return payload


def _from_payload(payload: dict, path: Path) -> Transcript:
    return Transcript(
        language=payload.get("language") or "?",
        duration=payload.get("duration") or 0.0,
        words=tuple(
            Word(
                w["text"],
                float(w["start"]),
                float(w["end"]),
                float(w.get("prob", 1.0)),
                w.get("provenance", "measured"),
            )
            for w in payload.get("words", [])
        ),
        segments=tuple(payload.get("segments") or ()),
        path=path,
        backend=payload.get("backend") or "",
        model=payload.get("model") or "",
        alignment=payload.get("alignment"),
    )


# --------------------------------------------------------------------------
# mlx-whisper backend (optional)
# --------------------------------------------------------------------------
def _whisper(audio: Path, model: str, language: str | None) -> dict:
    try:
        import mlx_whisper
    except ImportError as exc:
        raise TranscribeError(
            "mlx-whisper is not installed (optional backend). "
            "Use the default faster-whisper backend, or:  uv pip install mlx-whisper"
        ) from exc

    return mlx_whisper.transcribe(
        str(audio),
        path_or_hf_repo=model,
        word_timestamps=True,
        condition_on_previous_text=False,  # stops runaway repetition loops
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
                    Word(text, start, max(end, start), float(w.get("probability") or 1.0), "measured")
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
                words.append(Word(part, start + i * step, start + (i + 1) * step, 0.5, "distributed"))

    return repair_words(words), segments


class MLXTranscriber:
    """mlx-whisper backend (macOS). Lazy-loads on first transcribe."""

    name = "mlx"

    def __init__(self, model: str = "mlx-community/whisper-large-v3-turbo", log=None) -> None:
        self.model_id = model
        self.log = log or get_logger("asr")

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        self.log(f"Backend: mlx-whisper ({self.model_id})")
        raw = _whisper(audio_path, self.model_id, language)
        words, segments = _normalise(raw)
        return Transcript(
            language=raw.get("language") or language or "en",
            duration=max((w.end for w in words), default=audio_seconds(audio_path)),
            words=tuple(words),
            segments=tuple(segments),
            path=audio_path,
            backend=self.name,
            model=self.model_id,
        )


_WHISPER_MODEL_IDS = frozenset({
    "tiny", "base", "small", "medium", "large",
    "large-v1", "large-v2", "large-v3", "turbo", "turbo-v2",
    "distil-large-v2", "distil-large-v3",
})


def _whisper_model_id(model: str | None, fallback: str) -> tuple[str, bool]:
    """Resolve a model id for the CTranslate2 backends; (id, was_remapped)."""
    if model:
        base = model.split("/")[-1].lower()
        if base in _WHISPER_MODEL_IDS:
            return base, False
    return fallback, bool(model)


def make_backend(model: str | None = None, **asr_overrides) -> TranscribeBackend:
    return make_backend_for_quality(model, **asr_overrides)


def make_backend_for_quality(
    model: str | None = None,
    *,
    backend_name: str | None = None,
    quality: str | None = None,
    log=None,
) -> TranscribeBackend:
    """Resolve the backend without loading optional libraries or probing a GPU."""
    name = (backend_name or _config.FeatureSettings.from_env().asr_backend).lower()
    if name == 'auto' and model and model.startswith(MLX_MODEL_PREFIX):
        return MLXTranscriber(model, log=log)
    if name == 'auto':
        name = 'faster-whisper'
    if name == 'parakeet':
        from .parakeet import Parakeet

        return Parakeet(log=log)
    if name not in ('faster-whisper', 'whisperx'):
        raise TranscribeError(f'Unsupported ASR backend {name!r}; select faster-whisper or whisperx')
    model_id, remapped = _whisper_model_id(model, 'small' if name == 'whisperx' else DEFAULT_MODEL)
    if log:
        if remapped:
            log(f'Unrecognized Whisper model; using {model_id!r} for {name}')
        log(f"asr backend '{name}' selected")
    return _WhisperCTranslateBackend(model_id, name=name, log=log)


class _WhisperCTranslateBackend:
    """Optional faster-whisper / whisperx backend (lazy import, optional)."""

    def __init__(self, model_id: str, *, name: str = "faster-whisper", log=None) -> None:
        self.model_id = model_id
        self.name = name
        self.log = log or get_logger("asr")
        self._model = None

    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        if self._model is None:
            # `device="cpu"` is explicit on purpose. CTranslate2 defaults to
            # "auto", which on a machine with any CUDA-capable driver picks the
            # GPU and then dies with
            #   RuntimeError: Library cublas64_12.dll is not found or cannot be loaded
            # because the CUDA libs are not bundled. int8 on CPU is the
            # documented sweet spot; a GPU is opt-in via REELFORGE_ASR_DEVICE.
            device = os.environ.get("REELFORGE_ASR_DEVICE", "cpu").strip() or "cpu"
            compute = os.environ.get("REELFORGE_ASR_COMPUTE", "int8").strip() or "int8"
            from . import network

            offline = network.current_mode() is not network.NetworkMode.EXTERNAL
            cache_dir = _config.default_hf_cache()
            if self.name == 'whisperx':
                try:
                    import whisperx
                except ImportError as exc:
                    raise TranscribeError('WhisperX unavailable; install reelforge[diarize]') from exc
                self._model = whisperx.load_model(
                    self.model_id, device=device, compute_type=compute,
                    download_root=str(cache_dir), local_files_only=offline,
                )
            else:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:
                    raise TranscribeError('faster-whisper unavailable; install reelforge[whisper]') from exc
                try:
                    self._model = WhisperModel(
                        self.model_id, device=device, compute_type=compute,
                        download_root=str(cache_dir), local_files_only=offline,
                    )
                except (OSError, ValueError) as exc:
                    if not offline:
                        raise
                    raise TranscribeError(
                        f"faster-whisper model {self.model_id!r} could not load locally from {cache_dir}; "
                        "provision the converted model before running in restricted mode"
                    ) from exc
        detected: str | None = None
        if self.name == "whisperx":
            raw = self._model.transcribe(str(audio_path), language=language)
            words, segments = _normalise_whisperx(raw)
            detected = str(raw.get("language") or "") or None
        else:
            # The pipeline already decoded and normalized to 16 kHz mono PCM;
            # handing the path over again re-decodes it through PyAV, which is
            # both a wasted pass and an extra native-code dependency to break.
            audio = _as_pcm(audio_path)
            segs, info = self._model.transcribe(
                audio, language=language, word_timestamps=True
            )
            words, segments = _normalise_faster_whisper(list(segs), info)
            detected = str(getattr(info, "language", None) or "") or None
        return Transcript(
            language=language or detected or "en",
            duration=audio_seconds(audio_path),
            words=tuple(words),
            segments=tuple(segments),
            path=audio_path,
            backend=self.name,
            model=self.model_id,
        )


def _as_pcm(audio_path: Path):
    """16 kHz mono float32 samples, or the path if the file is not raw PCM WAV.

    faster-whisper accepts either; passing the array skips a full decode.
    """
    try:
        import soundfile as sf

        data, rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except Exception:  # noqa: BLE001 - any decode problem: let faster-whisper try
        return str(audio_path)
    if rate != 16000:
        return str(audio_path)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32)


def _normalise_faster_whisper(segs: list, info) -> tuple[list[Word], list[dict]]:
    words: list[Word] = []
    segments: list[dict] = []
    for seg in segs:
        segments.append({"start": seg.start, "end": seg.end, "text": seg.text})
        for w in getattr(seg, "words", None) or []:
            words.append(Word(w.word.strip(), float(w.start), float(w.end),
                              float(getattr(w, "probability", 1.0))))
    return repair_words(words), segments


def _normalise_whisperx(raw: dict) -> tuple[list[Word], list[dict]]:
    words: list[Word] = []
    segments: list[dict] = []
    for seg in raw.get("segments") or []:
        segments.append({"start": seg.get("start"), "end": seg.get("end"), "text": seg.get("text")})
        for w in seg.get("words") or []:
            if w.get("start") is None or w.get("end") is None:
                continue
            words.append(
                Word(str(w.get("word", "")).strip(), float(w["start"]), float(w["end"]),
                     float(w.get("score", 1.0)))
            )
    return repair_words(words), segments


def _cached_transcript(path: Path) -> Transcript | None:
    """Read a cached transcript, treating a corrupt file as a cache miss.

    A half-written or schema-drifted JSON used to raise straight out of the
    pipeline on the second run — the one situation a cache is supposed to
    make *faster*, not broken.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        tr = _from_payload(payload, path)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return tr if tr.words else None


def transcribe_stage(
    *,
    media,
    cache: Cache,
    backend: TranscribeBackend,
    model: str | None = None,
    language: str | None = None,
    quality: str | None = None,
    align: bool = False,
    aligner=None,
    log=None,
    audio_path: str | Path | None = None,
) -> Transcript:
    """Pipeline entry: normalization + cached transcription (+ alignment).

    Stage 1 is the ASR pass; stage 2 is the optional sub-30 ms refinement
    (plan rev-18 §2.2) whose result is recorded on the transcript and in the
    cache metadata. A cache hit returns without loading any model.
    """
    log = log or get_logger("transcribe")
    # `audio_path` lets the caller pass a *processed* WAV (denoised) instead of
    # the raw normalization. Re-extracting here silently ignored --clean-audio:
    # the cleaner produced a file, the manifest recorded it, and ASR still read
    # the noisy one.
    audio = Path(audio_path).expanduser() if audio_path else extract_audio(media, cache)
    model_id = getattr(backend, 'model_id', None) or model or _config.DEFAULT_ASR_MODEL
    s = _config.FeatureSettings.from_env()
    q = (quality or getattr(backend, "quality", None) or s.asr_quality or "balanced").lower()
    # the key records what the run actually did, not just what was asked for
    preferred = "fine" if align else "coarse"

    d = cache.stage_dir(
        "transcribe",
        inputs=[audio],
        model_id=model_id,
        prompt_version=f"align:{preferred}",
        config={"language": language, "backend": getattr(backend, "name", "?"), "quality": q},
        engine_version="4",
    )
    out = d / "transcript.json"
    if cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}):
        cached = _cached_transcript(out)
        if cached is not None:
            log("cache hit")
            return cached
        log("cache entry unreadable — re-transcribing")
        out.unlink(missing_ok=True)

    tr = backend.transcribe(audio, language=language)
    words = list(tr.words)
    report = None
    if align and tr.backend == 'parakeet' and tr.language != 'en':
        log('Keeping Parakeet timings; English alignment requires an explicit English language')
    elif align:
        from . import alignment as aln

        words, report = aln.refine_words(words, audio, aligner=aligner, log=log)
        log(
            f"alignment {'ok' if report.aligned else 'skipped'}: "
            f"{report.precision_ms:.0f} ms resolution" + (f" ({report.reason})" if report.reason else "")
        )
        tr = replace(tr, words=tuple(words), alignment=report.as_dict())

    cache.write_atomic_text(out, json.dumps(_payload(tr), indent=1) + "\n")
    cache.complete_stage(
        d,
        stage="transcribe",
        outputs={"transcript.json": out},
        config={"language": language, "backend": getattr(backend, "name", "?"), "quality": q,
                "alignment": report.as_dict() if report else None},
        model=model_id,
    )
    log(f"{len(tr.words)} words ({tr.language}, backend={tr.backend or getattr(backend, 'name', '?')})")
    return replace(tr, path=out)


# --------------------------------------------------------------------------
# legacy wrapper (kept for existing callers/tests)
# --------------------------------------------------------------------------
def transcribe(
    audio: Path,
    *,
    cache: Cache,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
    backend: TranscribeBackend | None = None,
) -> Transcript:
    backend = backend or make_backend(model)
    if backend.name == 'parakeet':
        model = getattr(backend, 'model_id', model)
    d = cache.dir_for(
        "transcribe",
        {"src": cache.digest_file(audio), "model": model, "language": language,
         "backend": backend.name, "v": 2},
    )
    out = d / "transcript.json"
    if cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}):
        return _from_payload(json.loads(out.read_text(encoding="utf-8")), out)
    tr = backend.transcribe(audio, language=language)
    cache.write_atomic_text(out, json.dumps(_payload(tr), indent=1) + "\n")
    cache.complete_stage(
        d,
        stage="transcribe",
        outputs={"transcript.json": out},
        config={"language": language},
        model=model,
    )
    return tr
