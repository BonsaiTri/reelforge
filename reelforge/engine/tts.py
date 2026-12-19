"""TTS voice-over: Ming TTS (inclusionAI) over an OpenAI-compatible endpoint.

ReelForge talks to a *served* Ming model through the standard
`POST /v1/audio/speech` API (vLLM-Omni, SGLang-Omni, ming-tts-serve
shimmed to OpenAI format, or any OpenAI-compatible TTS server that
accepts `ref_audio`). This keeps the engine free of model weights: a
0.5 B Ming checkpoint on a local GPU serves it, and the rest of the
pipeline never imports torch.

Config precedence: explicit arguments > $REELFORGE_TTS_* env >
~/.config/reelforge/tts.json > built-in default (no endpoint).::

    {
      "base_url": "http://127.0.0.1:8000",
      "api_key": "EMPTY",
      "model": "inclusionAI/Ming-omni-tts-0.5B",
      "voice": null,                 # built-in voice / IP name
      "instructions": null,          # free-form or JSON style control
      "ref_audio": "/path/ref.wav",  # zero-shot voice-cloning reference
      "ref_text": null,              # transcript of ref_audio (optional)
      "timeout": 600.0
    }

Env overrides: REELFORGE_TTS_URL, REELFORGE_TTS_KEY, REELFORGE_TTS_MODEL,
REELFORGE_TTS_VOICE, REELFORGE_TTS_REF, REELFORGE_TTS_REF_TEXT.
"""

from __future__ import annotations

import base64
import json
import os
import re
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config
from ..logging import get_logger as _get_logger
from .cache import Cache

USER_CONFIG_DIR = _config.USER_CONFIG_DIR
TTS_CONFIG_PATH = USER_CONFIG_DIR / "tts.json"

#: ~16 chars/s ≈ 150 wpm English, 5 chars/s Chinese at Ming's default pace.
#: Used only to *distribute* the script across the EDL; the server's real
#: pacing wins, and a chunk is allowed to spill into the next clip.
DEFAULT_CHARS_PER_SEC = 16.0

_VO_MODES = ("duck", "mix", "replace")


class TtsError(RuntimeError):
    """TTS endpoint unreachable, request rejected, or synthesis failed."""


@dataclass(frozen=True)
class TtsSettings:
    """Resolved TTS endpoint + voice parameters for one run."""

    base_url: str = ""
    api_key: str | None = None
    model: str | None = None
    voice: str | None = None
    instructions: str | None = None
    ref_audio: Path | None = None
    ref_text: str | None = None
    timeout: float = 600.0

    def fingerprint(self) -> str:
        """Cache-key material: anything that changes the synthesis."""
        ref = ""
        if self.ref_audio is not None:
            try:
                ref = Cache._fingerprint({"ref": str(self.ref_audio)})  # noqa: SLF001
            except OSError:
                ref = str(self.ref_audio)
        return json.dumps(
            {
                "model": self.model or "",
                "voice": self.voice or "",
                "instructions": self.instructions or "",
                "ref": ref,
                "ref_text": self.ref_text or "",
                "base": self.base_url.rstrip("/"),
            },
            sort_keys=True,
            ensure_ascii=False,
        )


def load_tts_config(path: str | Path | None = None) -> TtsSettings:
    """Layered TTS settings: env > tts.json > default (no endpoint)."""
    path = Path(path) if path else TTS_CONFIG_PATH
    data: dict = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (json.JSONDecodeError, OSError):
            pass

    def raw(field: str, env: str | None) -> str | None:
        if env is not None:
            v = os.environ.get(env)
            if v is not None and v.strip():
                return v
        v = data.get(field)
        if v is None:
            return None
        if isinstance(v, str) and not v.strip():
            return None
        return v

    base_url = raw("base_url", "REELFORGE_TTS_URL") or ""
    ref = raw("ref_audio", "REELFORGE_TTS_REF")
    try:
        timeout = float(data.get("timeout", 600.0))
    except (TypeError, ValueError):
        timeout = 600.0
    return TtsSettings(
        base_url=base_url.rstrip("/"),
        api_key=raw("api_key", "REELFORGE_TTS_KEY"),
        model=raw("model", "REELFORGE_TTS_MODEL"),
        voice=raw("voice", "REELFORGE_TTS_VOICE"),
        instructions=raw("instructions", None),
        ref_audio=Path(ref).expanduser() if ref else None,
        ref_text=raw("ref_text", "REELFORGE_TTS_REF_TEXT"),
        timeout=timeout,
    )


def tts_settings(
    base_url: str | None = None,
    ref_audio: str | Path | None = None,
    ref_text: str | None = None,
    config_path: str | Path | None = None,
) -> TtsSettings:
    """Per-job overrides on top of the layered config.

    `base_url`/`ref_audio`/`ref_text` win when non-empty; everything else
    falls through to env / tts.json / defaults.
    """
    s = load_tts_config(config_path)
    if base_url:
        s = _replace(s, base_url=base_url.rstrip("/"))
    if ref_audio is not None and str(ref_audio) != "":
        s = _replace(s, ref_audio=Path(ref_audio).expanduser())
    if ref_text is not None:
        s = _replace(s, ref_text=ref_text)
    return s


def _replace(s: TtsSettings, **kw) -> TtsSettings:
    vals = {f: getattr(s, f) for f in s.__dataclass_fields__}
    vals.update(kw)
    return TtsSettings(**vals)


_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aac": "audio/aac",
    ".m4a": "audio/mp4",
}


def encode_ref_audio(ref: str | Path) -> str:
    """Reference audio as the endpoint wants it.

    HTTP(S) URLs pass through; local files become a base64 data URL, which
    is the spelling the vLLM-Omni/SGLang Ming serving stack expects.
    """
    ref = str(ref)
    if ref.startswith(("http://", "https://", "data:")):
        return ref
    p = Path(ref).expanduser()
    if not p.is_file():
        raise TtsError(f"voice-cloning reference not found: {p}")
    mime = _MIME.get(p.suffix.lower(), "audio/wav")
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")


class TTS:
    """One connection to a TTS endpoint. Cheap to build; probes lazily."""

    def __init__(self, settings: TtsSettings, *, log=None, opener=None) -> None:
        self.settings = settings
        self.log = log or _log
        self._open = opener or urllib.request.urlopen

    # -- liveness ---------------------------------------------------------
    def available(self) -> bool:
        """True when the endpoint answers /v1/models (or /health)."""
        if not self.settings.base_url:
            return False
        for path in ("/v1/models", "/health"):
            try:
                req = urllib.request.Request(self.settings.base_url + path, headers=self._headers())
                with self._open(req, timeout=4.0) as resp:
                    if 200 <= int(getattr(resp, "status", 200)) < 300:
                        return True
            except (urllib.error.URLError, OSError, ValueError):
                continue
        return False

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    # -- synthesis ---------------------------------------------------------
    def synthesize(self, text: str, out: Path) -> Path:
        """POST /v1/audio/speech for `text`; write the WAV to `out` atomically.

        Raises TtsError on connection failure, HTTP error, or a body that
        starts with `{"error"` (the servers' JSON error convention).
        """
        text = text.strip()
        if not text:
            raise TtsError("empty TTS text")
        if not self.settings.base_url:
            raise TtsError(
                "no TTS endpoint configured. Set REELFORGE_TTS_URL or edit "
                f"{TTS_CONFIG_PATH} (base_url of a served Ming model)."
            )
        payload: dict = {
            "model": self.settings.model or "inclusionAI/Ming-omni-tts-0.5B",
            "input": text,
            "response_format": "wav",
        }
        if self.settings.voice:
            payload["voice"] = self.settings.voice
        if self.settings.instructions:
            payload["instructions"] = self.settings.instructions
        if self.settings.ref_audio is not None:
            payload["ref_audio"] = encode_ref_audio(self.settings.ref_audio)
        if self.settings.ref_text:
            payload["ref_text"] = self.settings.ref_text

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.settings.base_url + "/v1/audio/speech",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with self._open(req, timeout=self.settings.timeout) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(2000).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                detail = str(exc)
            raise TtsError(f"TTS endpoint returned HTTP {exc.code}: {detail[:300]}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise TtsError(f"TTS endpoint unreachable ({self.settings.base_url}): {exc}") from exc

        if data[:1] == b"{" and data.lstrip()[:1] in (b"{",):
            # JSON error body, not audio (the reference client checks the
            # same way: Ming answers 200 with {"error": ...} on some paths).
            try:
                err = json.loads(data.decode("utf-8"))
                if isinstance(err, dict) and err.get("error"):
                    raise TtsError(f"TTS rejected the request: {str(err['error'])[:300]}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return out


def wav_duration(path: str | Path) -> float:
    """Best-effort duration from a WAV header (no ffprobe needed)."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(60)
        if len(head) < 44 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return 0.0
        i = 12
        while i + 8 <= len(head):
            cid = head[i : i + 4]
            size = struct.unpack("<I", head[i + 4 : i + 8])[0]
            if cid == b"fmt ":
                rate = struct.unpack("<I", head[i + 12 : i + 16])[0]
                bytes_rate = struct.unpack("<I", head[i + 16 : i + 20])[0]
                break
            i += 8 + size + (size & 1)
        else:
            return 0.0
        total = Path(path).stat().st_size
        return max(0.0, (total - 44) / bytes_rate) if bytes_rate else 0.0
    except (OSError, struct.error, IndexError):
        return 0.0


# --------------------------------------------------------------------------
# script splitting + EDL placement
# --------------------------------------------------------------------------
# Sentence ends: punctuation (a digit after "." means a decimal, not a stop)
# or a line break. Whitespace after the punctuation is optional, so CJK text
# without spaces still splits at 。！？
_SENT_END = re.compile(r"(?<=[.!?。！？!?…:;])(?!\d)\s*|\n+")
_WS = re.compile(r"\s+")


def split_sentences(text: str) -> list[str]:
    """Split a script into speakable sentences, in order.

    Newlines are boundaries too, so a one-line-per-beat script keeps its
    beat structure. Fragments shorter than a word are dropped.
    """
    out: list[str] = []
    for raw in _SENT_END.split(text):
        s = _WS.sub(" ", raw).strip(" \t\u00a0-–—•*")
        if len(s) >= 2:
            out.append(s)
    return out


@dataclass
class VoiceTrack:
    """One synthesized segment placed at `offset` seconds of the FINAL timeline."""

    offset: float
    text: str
    wav: Path


@dataclass
class VoicePlan:
    tracks: list[VoiceTrack] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.tracks)


def assign_script(edl, sentences: list[str], chars_per_sec: float = DEFAULT_CHARS_PER_SEC) -> list[list[str]]:
    """Distribute the script across the EDL's clips, in order.

    Each clip targets `clip.duration * chars_per_sec` characters; sentences
    are handed to clips front-to-back. A short script leaves later clips
    silent; a long script spills into the last clip.
    """
    chunks: list[list[str]] = []
    it = iter(sentences)
    for clip in edl.clips:
        target = clip.duration * chars_per_sec
        acc: list[str] = []
        used = 0.0
        while used < target:
            s = next(it, None)
            if s is None:
                break
            acc.append(s)
            used += len(s)
        if acc:
            chunks.append(acc)
    return chunks


def plan(
    edl,
    script_text: str,
    *,
    cache: Cache,
    tts: TTS | None = None,
    settings: TtsSettings | None = None,
    chars_per_sec: float = DEFAULT_CHARS_PER_SEC,
    log=None,
) -> VoicePlan:
    """Synthesize the script and place it on the final timeline.

    One TTS request per clip-chunk (keeps each request small and lets the
    cache serve unchanged chunks across re-plans). Offsets are computed from
    clip order — the EDL is a straight concatenation, so the final timeline
    position of clip i is the sum of the durations before it.
    """
    log = log or _log
    sentences = split_sentences(script_text)
    if not sentences:
        raise TtsError("voice-over script has no speakable text")
    settings = settings or load_tts_config()
    tts = tts or TTS(settings)

    chunks = assign_script(edl, sentences, chars_per_sec=chars_per_sec)
    if not chunks:
        raise TtsError("no clips to place the voice-over on")

    plan_ = VoicePlan()
    offset = 0.0
    for i, (clip, chunk) in enumerate(zip(edl.clips, chunks)):
        text = " ".join(chunk)
        d = cache.dir_for(
            "tts",
            {
                "text": text,
                "fp": tts.settings.fingerprint(),
                "chars_per_sec": chars_per_sec,
                "v": 1,
            },
        )
        wav = d / "speech.wav"
        if not (wav.is_file() and wav.stat().st_size >= 1000):
            log(f"tts chunk {i + 1}/{len(chunks)} ({len(text)} chars)")
            tts.synthesize(text, wav)
        dur = wav_duration(wav)
        plan_.tracks.append(VoiceTrack(offset=round(offset, 3), text=text, wav=wav))
        log(f"tts chunk {i + 1} @ {offset:.1f}s ({dur:.1f}s)")
        offset += clip.duration
    return plan_


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LocalMingTTS(TTS):
    """Connect to a local Ming TTS on 127.0.0.1 only."""

    _EXPECTED_MODEL = "inclusionAI/Ming-3.0-tts-0.5B"

    def __init__(self, *, log=None) -> None:
        port_str = os.environ.get("REELFORGE_LOCAL_MING_PORT", "18765")
        if not port_str.isascii() or not port_str.isdigit() or len(port_str) > 5:
            raise TtsError(
                "REELFORGE_LOCAL_MING_PORT must be 1-5 ASCII digits"
            )
        port = int(port_str)
        if not (1 <= port <= 65535):
            raise TtsError(
                "REELFORGE_LOCAL_MING_PORT must be between 1 and 65535"
            )
        base_url = f"http://127.0.0.1:{port}"
        settings = TtsSettings(
            model=self._EXPECTED_MODEL,
            base_url=base_url,
        )
        cj = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirect(),
        )
        super().__init__(settings, log=log, opener=cj.open)

    def available(self) -> bool:
        """GET /health; expect JSON with status ok and matching model."""
        if not self.settings.base_url:
            return False
        try:
            req = urllib.request.Request(
                self.settings.base_url + "/health",
                headers=self._headers(),
            )
            with self._open(req, timeout=4.0) as resp:
                raw = resp.read(4096)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                return False
            return (
                data.get("status") == "ok"
                and data.get("model") == self._EXPECTED_MODEL
            )
        except (urllib.error.URLError, OSError, json.JSONDecodeError,
                UnicodeDecodeError, RecursionError, ValueError):
            return False

    def synthesize(self, text: str, out: Path, *, reference: bytes | None = None, ref_text: str | None = None) -> Path:
        """POST /v1/audio/speech; write WAV to *out* atomically.

        When *reference* (wav bytes) is provided the request includes
        ``ref_audio`` (base64-encoded) and optionally ``ref_text``, enabling
        zero-shot voice cloning.  Without a reference the payload is identical
        to the parent :meth:`TTS.synthesize`.
        """
        text = text.strip()
        if not text:
            raise TtsError("empty TTS text")
        if not self.settings.base_url:
            raise TtsError(
                "no TTS endpoint configured. Set REELFORGE_TTS_URL or edit "
                f"{TTS_CONFIG_PATH} (base_url of a served Ming model)."
            )
        payload: dict = {
            "model": self.settings.model or "inclusionAI/Ming-omni-tts-0.5B",
            "input": text,
            "response_format": "wav",
        }
        if self.settings.voice:
            payload["voice"] = self.settings.voice
        if self.settings.instructions:
            payload["instructions"] = self.settings.instructions
        if reference is not None:
            payload["ref_audio"] = base64.b64encode(reference).decode("ascii")
            if ref_text:
                payload["ref_text"] = ref_text

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.settings.base_url + "/v1/audio/speech",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with self._open(req, timeout=self.settings.timeout) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(2000).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                detail = str(exc)
            raise TtsError(f"TTS endpoint returned HTTP {exc.code}: {detail[:300]}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise TtsError(f"TTS endpoint unreachable ({self.settings.base_url}): {exc}") from exc

        if data[:1] == b"{" and data.lstrip()[:1] in (b"{",):
            try:
                err = json.loads(data.decode("utf-8"))
                if isinstance(err, dict) and err.get("error"):
                    raise TtsError(f"TTS rejected the request: {str(err['error'])[:300]}")
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, out)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return out
def _log(msg: str) -> None:
    _get_logger("tts")(msg)
