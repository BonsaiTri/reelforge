"""Speech-to-text backends with word-level timestamps.

Two backends implement `TranscribeBackend`:

- Voxtral (Transformers) — the default. Word timing comes from the model's
  own timestamp tokens when it emits them; otherwise timings are marked
  "distributed" (even split). Timestamps are NEVER faked by multiplying
  token indices.
- mlx-whisper — optional, kept for macOS users who installed it manually.

Pipeline code goes through `transcribe_stage()`, which owns the content-
addressed cache; importing this module never loads a model.
"""

from __future__ import annotations

import json
import re
import wave
from dataclasses import replace

import numpy as np
from pathlib import Path

from .. import config as _config
from .cache import Cache, CacheError
from ..logging import get_logger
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
    "VoxtralTranscriber",
    "make_backend",
    "transcribe_stage",
    "transcribe",
]

DEFAULT_MODEL = _config.DEFAULT_ASR_MODEL
MLX_MODEL_PREFIX = "mlx-community/"


class TranscribeError(RuntimeError):
    """ASR failure with an actionable message."""


# --------------------------------------------------------------------------
# audio prep (shared)
# --------------------------------------------------------------------------
def extract_audio(media, cache: Cache) -> Path:
    """Mono 16 kHz PCM: the only format every ASR model accepts identically."""
    from . import ffmpeg as ff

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
    return {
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
            "Use the default Voxtral backend, or:  uv pip install mlx-whisper"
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


# --------------------------------------------------------------------------
# Voxtral backend (Transformers) — default
# --------------------------------------------------------------------------
def _read_audio(path: Path) -> "tuple":  # (samples: list[int], samplerate: int)
    """Read 16 kHz mono audio via soundfile, falling back to the stdlib wave
    module (pipeline audio is always 16 kHz mono PCM)."""
    try:
        import soundfile as sf

        data, rate = sf.read(path, dtype="int16", always_2d=False)
        return [int(x) for x in data], int(rate)
    except (ImportError, OSError):
        with wave.open(str(path)) as w:
            frames = w.readframes(w.getnframes())
            data = list(int.from_bytes(frames[i : i + 2], "little", signed=True) for i in range(0, len(frames) - 1, 2))
            return data, w.getframerate()


# A timestamp token emitted by the realtime model: "[1.234]" optionally
# followed by a unit ("1.234s"). Anything else is a word token.
_TS = re.compile(r"\[?([0-9]{1,4}(?:\.[0-9]{1,3})?)\s*(?:s|sec|secs|seconds)?\]?")


def _parse_voxtral_text(text: str, duration: float) -> list[Word]:
    """Build words from model output. Words adjacent to an explicit timestamp
    token are "measured"; gaps between them are "estimated" (interpolated);
    when the model emits no timestamps at all the whole text is
    "distributed" evenly over the audio. No index-based faking."""
    tokens = re.findall(r"\[[^\[\]]*\]|\S+", text)
    pending: float | None = None
    raw: list[Word] = []
    for tok in tokens:
        if tok.startswith("["):
            m = _TS.fullmatch(tok.strip("[]"))
            if m:
                pending = float(m.group(1))
            continue
        m = _TS.fullmatch(tok)
        if m:
            pending = float(m.group(1))
            continue
        word = tok.strip()
        if not word:
            continue
        if pending is not None:
            raw.append(Word(word, pending, min(pending + 0.4, max(pending + 0.02, duration)), 1.0, "measured"))
            pending = None
        else:
            raw.append(Word(word, 0.0, 0.0, 1.0, "estimated"))

    measured = [w for w in raw if w.provenance == "measured"]
    if not measured:
        # Model emitted no timestamps: honest even distribution.
        if not raw:
            return []
        n = len(raw)
        step = duration / n
        return [replace(w, start=i * step, end=(i + 1) * step, provenance="distributed") for i, w in enumerate(raw)]

    # Anchor measured words; interpolate unanchored ones between anchors.
    anchors = sorted(measured, key=lambda w: w.start)
    out: list[Word] = []
    ai = 0
    prev_end = 0.0
    for w in raw:
        if w.provenance == "measured":
            if ai < len(anchors) and anchors[ai].text == w.text and abs(anchors[ai].start - w.start) < 1e-6:
                out.append(replace(w, start=max(w.start, prev_end), end=max(w.end, max(w.start, prev_end) + 0.02)))
                prev_end = max(prev_end, out[-1].end)
                ai += 1
                continue
        # estimated: fill the gap up to the next measured word (or +0.4s)
        next_start = anchors[ai].start if ai < len(anchors) else w.start + 0.4
        start = max(prev_end, 0.0)
        if next_start <= start:
            start = prev_end
        end = min(max(next_start, start + 0.1), duration or start + 0.4)
        out.append(replace(w, start=start, end=end, provenance="estimated"))
        prev_end = max(prev_end, end)
    return repair_words(out)


class VoxtralTranscriber:
    """Transformers-based Voxtral backend. The model is loaded lazily on the
    first transcribe() call; construction is cheap and offline."""

    name = "voxtral"

    def __init__(
        self,
        model: str | None = None,
        *,
        device: str | None = None,
        dtype: str | None = None,
        hf_cache: str | Path | None = None,
        log=None,
    ) -> None:
        s = _config.AsrSettings.from_env()
        self.model_id = model or s.model
        self.device = device or s.device
        self.dtype = dtype or s.dtype
        self.hf_cache = Path(hf_cache or s.hf_cache)
        self.base_url = _config.AsrSettings.from_env().base_url
        self.log = log or get_logger("asr")
        self._model = None
        self._processor = None

    # -- lazy model load ---------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        log = self.log
        log(f"Backend: Transformers (Voxtral)")
        log(f"Model: {self.model_id}")

        if self.base_url:
            raise TranscribeError(
                f"REELFORGE_ASR_URL={self.base_url} points at an OpenAI-compatible ASR "
                "endpoint; that integration is not enabled in this build yet. "
                "Unset it to use the local Transformers backend."
            )

        try:
            import torch
        except ImportError as exc:
            raise TranscribeError(
                "The Transformers ASR backend needs PyTorch. Install the ASR stack with:\n"
                "  uv sync --extra asr   (or: uv pip install reelforge[asr])"
            ) from exc
        try:
            from transformers import AutoProcessor
            try:
                from transformers import VoxtralRealtimeForConditionalGeneration
            except ImportError:
                from transformers import AutoModelForImageTextToText as VoxtralRealtimeForConditionalGeneration
        except ImportError as exc:
            raise TranscribeError(
                "transformers is not installed. Install the ASR stack with:\n"
                "  uv sync --extra asr   (or: uv pip install reelforge[asr])"
            ) from exc

        dev = self.device or ("auto")
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }.get((self.dtype or "").lower())
        log(f"Device: {dev}" + (f"  DType: {self.dtype}" if self.dtype else ""))

        # Check the local HF cache before touching the network at all.
        hub = self.hf_cache / f"models--{self.model_id.replace('/', '--')}"
        if (hub / "snapshots").is_dir() and any((hub / "snapshots").iterdir()):
            log("Checking local Hugging Face cache... found (offline load)")
        else:
            log("Checking local Hugging Face cache... miss")
            log("Downloading model files (first run only) — real progress from huggingface_hub below.")

        log("Loading processor...")
        self._processor = AutoProcessor.from_pretrained(
            self.model_id,
            cache_dir=str(self.hf_cache),
            trust_remote_code=True,
        )
        log("Loading model weights...")
        try:
            self._model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
                self.model_id,
                cache_dir=str(self.hf_cache),
                trust_remote_code=True,
                torch_dtype=dtype or torch.float32,
            )
        except Exception as exc:  # hub 401/404/OOM show up as varied types
            raise TranscribeError(
                f"Could not load {self.model_id}: {exc}\n"
                "If the weights already exist, make sure they are under "
                f"{self.hf_cache} (set REELFORGE_HF_CACHE to override)."
            ) from exc
        if dev != "auto":
            try:
                self._model = self._model.to(dev)
            except Exception as exc:
                raise TranscribeError(f"Could not move model to device '{dev}': {exc}") from exc
        self._model.eval()
        log("Initializing inference...")

    def _device_of(self) -> str:
        try:
            import torch

            return str(next(self._model.parameters()).device)
        except Exception:
            return "cpu"

    # -- transcribe ---------------------------------------------------------
    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        self._ensure_loaded()
        log = self.log
        log("Transcription started.")
        import torch

        samples, rate = _read_audio(audio_path)
        dur = audio_seconds(audio_path) or (len(samples) / max(1, rate))
        try:
            audio = np.asarray(samples, dtype=np.float32) / 32768.0
            inputs = self._processor(audio, sampling_rate=rate, return_tensors="pt")
            inputs = {k: v.to(self._model.device) for k, v in inputs.items() if torch.is_tensor(v)}
            n_in = int(inputs.get("input_ids", torch.zeros((1, 0), dtype=torch.long)).shape[-1])
            with torch.inference_mode():
                gen = self._model.generate(**inputs, max_new_tokens=4096, do_sample=False)
            new_ids = gen[0][n_in:]
            decoded = self._processor.batch_decode(new_ids, skip_special_tokens=True)
            text = decoded[0] if isinstance(decoded, (list, tuple)) else str(decoded)
        except TranscribeError:
            raise
        except Exception as exc:
            raise TranscribeError(f"Voxtral inference failed: {exc}") from exc

        words = _parse_voxtral_text(text, dur)
        return Transcript(
            language=language or "en",
            duration=dur,
            words=tuple(words),
            segments=(),
            path=audio_path,
            backend=self.name,
            model=self.model_id,
        )


# --------------------------------------------------------------------------
# factory + cache wrapper
# --------------------------------------------------------------------------
def make_backend(model: str | None = None, **asr_overrides) -> TranscribeBackend:
    """Pick a backend for a model id: mlx-community/* → mlx, else Voxtral."""
    m = model or _config.DEFAULT_ASR_MODEL
    if m.startswith(MLX_MODEL_PREFIX):
        return MLXTranscriber(m)
    return VoxtralTranscriber(m, **asr_overrides)


def transcribe_stage(
    *,
    media,
    cache: Cache,
    backend: TranscribeBackend,
    model: str | None = None,
    language: str | None = None,
    log=None,
) -> Transcript:
    """Pipeline entry: audio extraction + cached transcription.

    A valid cache hit (meta.json `status: complete`) returns without loading
    any model.
    """
    log = log or get_logger("transcribe")
    audio = extract_audio(media, cache)
    model_id = model or (getattr(backend, "model_id", None) or _config.DEFAULT_ASR_MODEL)
    d = cache.dir_for(
        "transcribe",
        {"src": cache.digest_file(audio), "model": model_id, "language": language, "backend": backend.name, "v": 2},
    )
    out = d / "transcript.json"
    if cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}):
        log("cache hit")
        return _from_payload(json.loads(out.read_text(encoding="utf-8")), out)

    tr = backend.transcribe(audio, language=language)
    cache.write_atomic_text(out, json.dumps(_payload(tr), indent=1) + "\n")
    cache.complete_stage(
        d,
        stage="transcribe",
        outputs={"transcript.json": out},
        config={"language": language, "backend": backend.name},
        model=model_id,
    )
    log(f"{len(tr.words)} words ({tr.language}, backend={tr.name if hasattr(tr, 'name') else tr.backend})")
    return tr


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
    log = get_logger("transcribe")
    d = cache.dir_for(
        "transcribe",
        {"src": cache.digest_file(audio), "model": model, "language": language, "backend": (backend or make_backend(model)).name, "v": 2},
    )
    out = d / "transcript.json"
    if cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}):
        return _from_payload(json.loads(out.read_text(encoding="utf-8")), out)
    tr = (backend or make_backend(model)).transcribe(audio, language=language)
    cache.write_atomic_text(out, json.dumps(_payload(tr), indent=1) + "\n")
    cache.complete_stage(
        d,
        stage="transcribe",
        outputs={"transcript.json": out},
        config={"language": language},
        model=model,
    )
    return tr
