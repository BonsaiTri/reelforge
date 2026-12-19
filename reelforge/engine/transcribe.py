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
import os
import re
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
    "VoxtralTranscriber",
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
def _read_audio(path: Path) -> tuple:  # (samples: np.ndarray int16, samplerate: int)
    """Read 16 kHz mono audio via soundfile, falling back to the stdlib wave
    module (pipeline audio is always 16 kHz mono PCM). Returns a numpy array
    - a Python list of ~25M ints is about a gigabyte of garbage for 26
    minutes of audio, and every consumer below wants an array anyway."""
    try:
        import soundfile as sf

        data, rate = sf.read(path, dtype="int16", always_2d=False)
        return np.asarray(data, dtype=np.int16), int(rate)
    except (ImportError, OSError):
        with wave.open(str(path)) as w:
            frames = w.readframes(w.getnframes())
            data = np.frombuffer(frames[: len(frames) - len(frames) % 2], dtype=np.int16, count=-1)
            return data, w.getframerate()


# Timestamps the realtime model can emit:
#   "[12.34]"  - bracketed token (the model's native form)
#   "12.34s"   - number plus explicit unit, as one token
# A bare number is a *word* (a spoken year, a count): treating it as a
# timestamp would swallow it and pin the next word at start=2025.0,
# corrupting every later timing.
_TS_BRACKET = re.compile(r"([0-9]{1,4}(?:\.[0-9]{1,3})?)")
_TS_UNIT = re.compile(r"([0-9]{1,4}(?:\.[0-9]{1,3})?)(?:s|sec|secs|seconds)\b")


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
            m = _TS_BRACKET.fullmatch(tok.strip("[]"))
            if m:
                t = float(m.group(1))
                # A timestamp beyond the end of the window is not a timestamp.
                if duration <= 0 or t < duration:
                    pending = t
            continue
        m = _TS_UNIT.fullmatch(tok)
        if m:
            pending = float(m.group(1))
            continue
        word = tok.strip()
        if not word:
            continue
        if pending is not None:
            raw.append(Word(word, pending, min(pending + 0.4, max(pending + 0.02, duration)),
                            1.0, "measured"))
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
        return [replace(w, start=i * step, end=(i + 1) * step, provenance="distributed")
                for i, w in enumerate(raw)]

    # Anchor measured words; interpolate unanchored ones between anchors.
    anchors = sorted(measured, key=lambda w: w.start)
    out: list[Word] = []
    ai = 0
    prev_end = 0.0
    for w in raw:
        if w.provenance == "measured":
            if ai < len(anchors) and anchors[ai].text == w.text and abs(anchors[ai].start - w.start) < 1e-6:
                out.append(replace(w, start=max(w.start, prev_end),
                                   end=max(w.end, max(w.start, prev_end) + 0.02)))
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


# One encoder pass covers at most this much audio; longer input is split
# into windows (see VoxtralTranscriber._generate_window).
_VOXTRAL_WINDOW_SECONDS = 60.0


def _voxtral_windows(audio: np.ndarray, rate: int):
    """(offset_seconds, window) pairs, at most _VOXTRAL_WINDOW_SECONDS each;
    short audio is a single window."""
    step = int(_VOXTRAL_WINDOW_SECONDS * rate)
    for i in range(0, len(audio), step):
        window = audio[i : i + step]
        if window.size:
            yield i / rate, window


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
        quality: str | None = None,
        log=None,
    ) -> None:
        s = _config.AsrSettings.from_env()
        self.model_id = model or s.model
        self.quality = (quality or _config.FeatureSettings.from_env().asr_quality or "balanced").lower()
        self.device = device or s.device
        self.dtype = dtype or s.dtype
        self.hf_cache = Path(hf_cache or s.hf_cache)
        self.base_url = _config.AsrSettings.from_env().base_url
        self.log = log or get_logger("asr")
        self._model = None
        self._processor = None

    # -- quality profiles ---------------------------------------------------
    def resolved_dtype(self) -> str:
        """`fast` runs fp16/bf16 on an accelerator, `balanced` runs quantized
        int8 on CPU, `high` keeps float32 for maximum decoding fidelity."""
        if self.dtype:
            return self.dtype.lower()
        return {"fast": "float16", "balanced": "int8", "high": "float32"}.get(self.quality, "float32")

    def release(self) -> None:
        """Drop the loaded model so its VRAM can be reused (VRAM lifecycle)."""
        self._model = None
        self._processor = None
        purge_vram(self.log)

    # -- lazy model load ---------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        log = self.log
        log("Backend: Transformers (Voxtral)")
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
                from transformers import (
                    AutoModelForImageTextToText as VoxtralRealtimeForConditionalGeneration,
                )
        except ImportError as exc:
            raise TranscribeError(
                "transformers is not installed. Install the ASR stack with:\n"
                "  uv sync --extra asr   (or: uv pip install reelforge[asr])"
            ) from exc

        dev = self.device or "auto"
        if dev == "auto":
            # "auto" passed to .to() below would silently fall back to CPU -
            # exactly the GPU machines that chose Voxtral. Resolve it here,
            # where we can confirm CUDA.
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        quantize = self.resolved_dtype() == "int8"
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "int8": torch.float32,
        }.get(self.resolved_dtype())
        log(f"Device: {dev}  Quality: {self.quality}" + (f"  DType: {self.dtype}" if self.dtype else ""))

        # Check the local HF cache before touching the network at all.
        from . import network

        if network.hf_model_provisioned(self.model_id, self.hf_cache):
            log("Checking local Hugging Face cache... found (offline load)")
        else:
            mode = network.current_mode()
            if network.gate_blocks(mode, provisioned=False):
                # RF-19: no model downloads outside external mode — fail with
                # the exact remedy instead of reaching for the hub.
                raise TranscribeError(network.provisioning_remediation(
                    f"ASR model {self.model_id}", self.hf_cache,
                    f"provision it while online (e.g. `hf download {self.model_id} "
                    f"--cache-dir {self.hf_cache}`), or point REELFORGE_HF_CACHE at a "
                    "provisioned cache"))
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
        try:
            self._model = self._model.to(dev)
        except Exception as exc:
            raise TranscribeError(f"Could not move model to device '{dev}': {exc}") from exc
        if quantize:
            # `balanced`: CPU-quantized weights keep a 4B model usable on a
            # 4-core machine without a GPU.
            try:
                self._model = torch.ao.quantization.quantize_dynamic(
                    self._model, {torch.nn.Linear}, dtype=torch.qint8
                )
                log("Quantized Linear layers to int8 (balanced profile)")
            except Exception as exc:
                log(f"int8 quantization unavailable ({type(exc).__name__}); continuing in float32")
        self._model.eval()
        log("Initializing inference...")

    def _device_of(self) -> str:
        try:

            return str(next(self._model.parameters()).device)
        except Exception:
            return "cpu"

    # -- windowed generation ------------------------------------------------
    def _generate_window(self, window: np.ndarray, rate: int, offset: float) -> list[Word]:
        """Transcribe one audio window and shift its words to absolute time."""
        import torch

        window_dur = len(window) / rate
        inputs = self._processor(window, sampling_rate=rate, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items() if torch.is_tensor(v)}
        n_in = int(inputs.get("input_ids", torch.zeros((1, 0), dtype=torch.long)).shape[-1])
        # Output cadence is ~12.5 tokens per second of audio: 2x headroom,
        # 1k floor, 32k cap (the old fixed 4096 silently truncated anything
        # past ~5.5 minutes).
        max_new = min(32768, max(1024, int(window_dur * 25.0)))
        with torch.inference_mode():
            gen = self._model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        new_ids = gen[0][n_in:]
        decoded = self._processor.batch_decode(new_ids, skip_special_tokens=True)
        text = decoded[0] if isinstance(decoded, (list, tuple)) else str(decoded)
        words = _parse_voxtral_text(text, window_dur)
        return [replace(w, start=w.start + offset, end=w.end + offset) for w in words]

    # -- transcribe ---------------------------------------------------------
    def transcribe(self, audio_path: Path, *, language: str | None = None) -> Transcript:
        self._ensure_loaded()
        log = self.log
        log("Transcription started.")

        samples, rate = _read_audio(audio_path)
        dur = audio_seconds(audio_path) or (len(samples) / max(1, rate))
        audio = np.asarray(samples, dtype=np.float32) / 32768.0
        # The 4B encoder's activations scale with input length; one forward
        # pass over the whole recording is what pushed multi-GB intermediate
        # tensors (and VRAM OOM) on long audio. Chunk it, like the alignment
        # module does.
        try:
            words: list[Word] = []
            for offset, window in _voxtral_windows(audio, rate):
                words.extend(self._generate_window(window, rate, offset))
        except TranscribeError:
            raise
        except Exception as exc:
            raise TranscribeError(f"Voxtral inference failed: {exc}") from exc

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


def _transcribe_backend_names() -> tuple[str, ...]:
    return _config.ASR_BACKENDS


def _first_usable_backend() -> str:
    """The best backend that can actually run on this machine, in order:

    * `voxtral` only when CUDA is available — the 4B model is impractically
      slow on CPU (minutes per minute of audio), which is exactly the failure
      mode auto-selection must not create. With the [align] extra installed
      torch is importable on CPU-only boxes, so without this gate every
      unflagged job silently picked the 4B model and crawled.
    * `faster-whisper` (CTranslate2 int8) — fast on CPU, already cached in the
      HF cache for `base`.
    * `whisperx` (wraps faster-whisper; needed for diarization anyway).
    * `voxtral` last, so the resulting error tells the user what to install.
    """
    import importlib.util

    def _spec(name: str) -> bool:
        return importlib.util.find_spec(name) is not None

    if _spec("torch"):
        import torch  # heavy, but torch is present only in installs that run models

        if torch.cuda.is_available():
            return "voxtral"
    for name in ("faster_whisper", "whisperx"):
        if _spec(name):
            return "faster-whisper" if name == "faster_whisper" else "whisperx"
    return "voxtral"


# Model ids the CTranslate2 backends actually accept (Whisper sizes, plus the
# CTranslate2 community conversions). Anything else — most notably the
# Voxtral HF name that is the CLI default — must be remapped, or
# `WhisperModel("mistralai/Voxtral-...")` fails on first use.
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


def make_backend_for_quality(
    model: str | None = None,
    *,
    backend_name: str | None = None,
    quality: str | None = None,
    log=None,
) -> TranscribeBackend:
    """Resolve `--asr-backend` / `--asr-quality` to a concrete backend.

    `voxtral` is the default on CUDA installs; CPU-only installs auto-select
    `faster-whisper` (see `_first_usable_backend`). When a backend package is
    absent the Voxtral backend is used and the reason is reported, never a
    hard crash.
    """
    s = _config.FeatureSettings.from_env()
    name = (backend_name or s.asr_backend or "auto").lower()
    q = (quality or s.asr_quality or "balanced").lower()

    if name in {"", "auto"}:
        # Nothing chosen: pick the first backend that can actually run here
        # (CUDA-gated — see _first_usable_backend).
        name = _first_usable_backend()
        if name != "voxtral" and log:
            log(f"asr backend auto-selected: {name}")

    if name in {"faster-whisper", "whisperx"}:
        module = "faster_whisper" if name == "faster-whisper" else "whisperx"
        try:
            __import__(module)
        except ImportError:
            if log:
                log(
                    f"asr backend '{name}' is not installed — falling back to voxtral. "
                    f"Install it with: uv pip install reelforge[{name.replace('-', '_')}]"
                )
            name = "voxtral"
        else:
            if log:
                log(f"asr backend '{name}' selected")
            # Both wrap Whisper (CTranslate2 / faster-whisper inside whisperx).
            # The CLI default model id is the Voxtral HF name — remap it to a
            # real Whisper size, otherwise WhisperModel() fails on first use.
            model_id, remapped = _whisper_model_id(
                model, "base" if name == "faster-whisper" else "small"
            )
            if remapped and log:
                log(f"asr model '{model}' is not a Whisper id — using '{model_id}' for {name}")
            return _WhisperCTranslateBackend(model_id, name=name, log=log)

    return make_backend(model, quality=q)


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
            if self.name == "whisperx":
                import whisperx

                self._model = whisperx.load_model(self.model_id, device=device, compute_type=compute)
            else:
                from faster_whisper import WhisperModel

                from . import network

                offline = network.current_mode() is not network.NetworkMode.EXTERNAL
                cache_dir = _config.default_hf_cache()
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
    model_id = model or (getattr(backend, "model_id", None) or _config.DEFAULT_ASR_MODEL)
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
    if align:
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
    d = cache.dir_for(
        "transcribe",
        {"src": cache.digest_file(audio), "model": model, "language": language,
         "backend": (backend or make_backend(model)).name, "v": 2},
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
