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
import hashlib
import json
import os
import re
import struct
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .. import config as _config
from ..logging import get_logger as _get_logger
from . import network
from .cache import Cache

USER_CONFIG_DIR = _config.USER_CONFIG_DIR
TTS_CONFIG_PATH = USER_CONFIG_DIR / "tts.json"

#: ~16 chars/s ≈ 150 wpm English, 5 chars/s Chinese at Ming's default pace.
#: Used only to *distribute* the script across the EDL; the server's real
#: pacing wins, and a chunk is allowed to spill into the next clip.
DEFAULT_CHARS_PER_SEC = 16.0

_VO_MODES = ("duck", "mix", "replace")

#: Script-splitting/normalization version. Bump when ``split_sentences`` or
#: the placement math changes so cached chunks are invalidated (RF-14 pt 6).
NORM_VERSION = 1

#: Hard ceiling for one synthesized response (shared with tts_transport).
MAX_AUDIO_BYTES = 64 * 1024 * 1024

#: Hard ceiling for a voice-cloning reference file (RF-14 pt 7).
MAX_REF_BYTES = 32 * 1024 * 1024


class TtsError(RuntimeError):
    """TTS endpoint unreachable, request rejected, or synthesis failed."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: credentials must never be forwarded across origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _sleep_cancelling(seconds: float, cancel_event) -> None:
    """Sleep up to *seconds*, waking early if *cancel_event* is set."""
    if cancel_event is None:
        time.sleep(seconds)
        return
    end = time.monotonic() + seconds
    while not cancel_event.is_set() and time.monotonic() < end:
        time.sleep(0.1)


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        detail = exc.read(2000).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        detail = str(exc)
    code = exc.code
    if code == 404:
        return ("TTS endpoint does not implement /v1/audio/speech (HTTP 404) "
                "— the server may be catalog-only or serving a different API")
    if code in (401, 403):
        return (f"TTS endpoint rejected credentials (HTTP {code}) "
                "— check REELFORGE_TTS_KEY")
    return f"TTS endpoint returned HTTP {code}: {detail[:300]}"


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
    #: Owner consent: send voice-cloning references to NON-loopback endpoints.
    #: Off by default — references only go to approved/loopback providers.
    allow_remote_ref: bool = False

    def fingerprint(self) -> str:
        """Cache-key material: anything that changes the synthesis.

        The voice-cloning reference is hashed by CONTENT (size + sha256),
        never stored raw — editing the reference file invalidates the cache
        (RF-14 pt 6/7).
        """
        ref = ""
        if self.ref_audio is not None:
            try:
                raw = self.ref_audio.read_bytes()
                ref = f"{len(raw)}:{hashlib.sha256(raw).hexdigest()}"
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
                "norm": NORM_VERSION,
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

    def raw_bool(field: str, env: str | None) -> bool:
        if env is not None:
            v = os.environ.get(env)
            if v is not None and v.strip():
                return v.strip().lower() in ("1", "true", "yes", "on")
        return bool(data.get(field))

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
        allow_remote_ref=raw_bool("allow_remote_ref", "REELFORGE_TTS_ALLOW_REMOTE_REF"),
    )


def tts_settings(
    base_url: str | None = None,
    ref_audio: str | Path | None = None,
    ref_text: str | None = None,
    instructions: str | None = None,
    config_path: str | Path | None = None,
) -> TtsSettings:
    """Per-job overrides on top of the layered config.

    `base_url`/`ref_audio`/`ref_text`/`instructions` win when non-empty;
    everything else falls through to env / tts.json / defaults.
    """
    s = load_tts_config(config_path)
    if base_url:
        s = _replace(s, base_url=base_url.rstrip("/"))
    if ref_audio is not None and str(ref_audio) != "":
        s = _replace(s, ref_audio=Path(ref_audio).expanduser())
    if ref_text is not None:
        s = _replace(s, ref_text=ref_text)
    if instructions:
        s = _replace(s, instructions=instructions)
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
    Local files are size-validated (RF-14 pt 7) before encoding.
    """
    ref = str(ref)
    if ref.startswith(("http://", "https://", "data:")):
        return ref
    p = Path(ref).expanduser()
    if not p.is_file():
        raise TtsError(f"voice-cloning reference not found: {p}")
    try:
        size = p.stat().st_size
    except OSError as exc:
        raise TtsError(f"cannot stat voice-cloning reference: {p}") from exc
    if size > MAX_REF_BYTES:
        raise TtsError(
            f"voice-cloning reference too large ({size} bytes > {MAX_REF_BYTES})"
        )
    raw = p.read_bytes()
    if not raw:
        raise TtsError("voice-cloning reference is empty")
    mime = _MIME.get(p.suffix.lower(), "audio/wav")
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


class TTS:
    """One connection to a TTS endpoint. Cheap to build; probes lazily."""

    def __init__(self, settings: TtsSettings, *, log=None, opener=None) -> None:
        self.settings = settings
        self.log = log or _log
        if opener is None:
            # Default transport: no proxy, no redirects — the API key must
            # never be forwarded to a different origin (RF-14 pt 9).
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}), _NoRedirect()
            ).open
        self._transport = opener

    def _open(self, req: urllib.request.Request, *, timeout: float):
        pin = network.parse_mode_pin(os.environ.get(network.MODE_ENV))
        if pin in (network.NetworkMode.STRICT_OFFLINE, network.NetworkMode.APPROVED_LAN):
            return network.open_restricted_service(req, timeout=timeout)
        return self._transport(req, timeout=timeout)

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
    def _check_ref_policy(self) -> None:
        """Voice-cloning consent: references only to approved/loopback (RF-14 pt 7)."""
        if self.settings.ref_audio is None:
            return
        from .tts_transport import is_loopback

        if not is_loopback(self.settings.base_url) and not self.settings.allow_remote_ref:
            raise TtsError(
                "voice-cloning reference withheld: the TTS endpoint is remote "
                f"({self.settings.base_url}) and REELFORGE_TTS_ALLOW_REMOTE_REF is "
                "not set — reference samples are only sent to approved/loopback "
                "endpoints"
            )

    def _read_bounded(self, resp, *, cancel_event=None):
        """Read the response in chunks with a byte ceiling and cancel checks."""
        chunks: list[bytes] = []
        total = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise TtsError("TTS request cancelled")
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_AUDIO_BYTES:
                raise TtsError(f"oversized audio response (> {MAX_AUDIO_BYTES} bytes)")
            chunks.append(chunk)
        try:
            content_type = resp.headers.get("Content-Type", "") or ""
        except Exception:  # noqa: BLE001 - header access is best-effort
            content_type = ""
        return b"".join(chunks), content_type

    def _post_speech(self, payload: dict, *, cancel_event=None):
        """POST /v1/audio/speech; return a validated AudioReceipt.

        Bounded reads, cancel checks, retry only for 429/503, typed HTTP
        errors, JSON error/path-only detection, and audio validation
        (content type, size, WAV structure). Raises TtsError otherwise.
        """
        from .tts_transport import (
            _PATH_KEYS,
            classify_json_body,
            path_only_message,
            validate_audio,
        )

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.settings.base_url + "/v1/audio/speech",
            data=body,
            headers=self._headers(),
            method="POST",
        )
        data = b""
        content_type = ""
        for attempt in range(3):
            if cancel_event is not None and cancel_event.is_set():
                raise TtsError("TTS request cancelled")
            try:
                with self._open(req, timeout=self.settings.timeout) as resp:
                    data, content_type = self._read_bounded(resp, cancel_event=cancel_event)
                break
            except network.EndpointPolicyError as exc:
                raise TtsError(str(exc)) from exc
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 503) and attempt < 2:
                    _sleep_cancelling(0.5 * (attempt + 1), cancel_event)
                    continue
                raise TtsError(_http_error_message(exc)) from exc
            except (urllib.error.URLError, OSError) as exc:
                raise TtsError(
                    f"TTS endpoint unreachable ({self.settings.base_url}): {exc}"
                ) from exc

        if data.lstrip()[:1] == b"{":
            # JSON body where audio was expected: typed reasons, never audio.
            kind = classify_json_body(data)
            if kind == "error":
                try:
                    detail = str(json.loads(data.decode("utf-8")).get("error"))[:300]
                except Exception:  # noqa: BLE001
                    detail = "unknown error"
                raise TtsError(f"TTS rejected the request: {detail}")
            if kind == "path-only":
                try:
                    obj = json.loads(data.decode("utf-8"))
                    keys = tuple(k for k in _PATH_KEYS if k in obj)
                except Exception:  # noqa: BLE001
                    keys = ()
                raise TtsError(path_only_message(keys))
            raise TtsError("TTS returned an unexpected JSON body where audio was expected")
        return validate_audio(content_type, data, max_bytes=MAX_AUDIO_BYTES)

    def synthesize(self, text: str, out: Path, *, cancel_event=None) -> Path:
        """POST /v1/audio/speech for `text`; write the validated WAV to `out`.

        Raises TtsError on connection failure, HTTP error, empty/truncated
        or oversized audio, a `{"error": ...}` body, a path-only (native)
        body, or cancellation. Atomic write via `.tmp` + ``os.replace``.
        """
        text = text.strip()
        if not text:
            raise TtsError("empty TTS text")
        if not self.settings.base_url:
            raise TtsError(
                "no TTS endpoint configured. Set REELFORGE_TTS_URL or edit "
                f"{TTS_CONFIG_PATH} (base_url of a served Ming model)."
            )
        if cancel_event is not None and cancel_event.is_set():
            raise TtsError("TTS request cancelled")
        self._check_ref_policy()
        payload: dict = {
            "model": self.settings.model or "inclusionAI/Ming-omni-tts-0.5B",
            "input": text,
            "response_format": "wav",
        }
        if self.settings.voice:
            payload["voice"] = self.settings.voice
        if self.settings.instructions:
            # `instruction` (singular) is the field Ming-3.0-tts servers use;
            # `instructions` is the vLLM-Omni/SGLang spelling. Send both —
            # unknown fields are ignored by either dialect.
            payload["instruction"] = self.settings.instructions
            payload["instructions"] = self.settings.instructions
        if self.settings.ref_audio is not None:
            payload["ref_audio"] = encode_ref_audio(self.settings.ref_audio)
        if self.settings.ref_text:
            # `prompt_text` pairs with a server-side reference voice
            # (`voice` = a .wav stem in the server's voices dir); `ref_text`
            # is the vLLM-Omni spelling. Send both.
            payload["prompt_text"] = self.settings.ref_text
            payload["ref_text"] = self.settings.ref_text
        receipt = self._post_speech(payload, cancel_event=cancel_event)
        return self._write_atomic(out, receipt.data)

    def _write_atomic(self, out: Path, data: bytes) -> Path:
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
    """One synthesized segment placed at `offset` seconds of the FINAL timeline.

    ``clip_index`` is the stable EDL clip association; ``duration`` is the
    MEASURED wav duration (seconds) for QA/mux alignment (RF-14 pt 6).
    """

    offset: float
    text: str
    wav: Path
    clip_index: int = -1
    duration: float = 0.0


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
    cancel_event=None,
) -> VoicePlan:
    """Synthesize the script and place it on the final timeline.

    One TTS request per clip-chunk (keeps each request small and lets the
    cache serve unchanged chunks across re-plans). Offsets are computed from
    clip order — the EDL is a straight concatenation, so the final timeline
    position of clip i is the sum of the durations before it. Each track
    carries its measured duration and stable clip index; every chunk must
    yield real audio (empty/truncated chunks raise TtsError). Cancellation
    is checked before every request.
    """
    log = log or _log
    sentences = split_sentences(script_text)
    if not sentences:
        raise TtsError("voice-over script has no speakable text")
    from ..local_pack import bundled_ming

    settings = settings or load_tts_config()
    local = tts is None and not settings.base_url and bundled_ming() is not None
    if local:
        if settings.instructions or settings.voice not in (None, '', 'default'):
            raise TtsError('Bundled Ming uses the default voice or a WAV reference. '
                           'Remove custom voice/instructions or configure a compatible endpoint.')
        # Never key cached speech on an ephemeral port or the worker's bearer token.
        fingerprint = 'ming-local:3.0:UK_George:' + settings.fingerprint()
    else:
        tts = tts or TTS(settings)
        fingerprint = tts.settings.fingerprint()

    chunks = assign_script(edl, sentences, chars_per_sec=chars_per_sec)
    if not chunks:
        raise TtsError("no clips to place the voice-over on")

    plan_ = VoicePlan()
    offset = 0.0
    for i, (clip, chunk) in enumerate(zip(edl.clips, chunks, strict=False)):
        if cancel_event is not None and cancel_event.is_set():
            raise TtsError("voice-over planning cancelled")
        text = " ".join(chunk)
        d = cache.dir_for(
            "tts",
            {
                "text": text,
                "fp": fingerprint,
                "chars_per_sec": chars_per_sec,
                "v": 1,
                "norm": NORM_VERSION,
            },
        )
        wav = d / "speech.wav"
        if not (wav.is_file() and wav.stat().st_size >= 1000):
            log(f"tts chunk {i + 1}/{len(chunks)} ({len(text)} chars)")
            if local:
                client = LocalMingTTS(log=log)
                reference = settings.ref_audio.read_bytes() if settings.ref_audio else None
                client.synthesize(text, wav, reference=reference, ref_text=settings.ref_text,
                                  cancel_event=cancel_event)
            else:
                assert tts is not None
                tts.synthesize(text, wav, cancel_event=cancel_event)
        dur = wav_duration(wav)
        if dur <= 0:
            raise TtsError(
                f"voice-over chunk {i + 1} produced empty or truncated audio ({wav})"
            )
        plan_.tracks.append(
            VoiceTrack(offset=round(offset, 3), text=text, wav=wav,
                       clip_index=i, duration=round(dur, 3))
        )
        log(f"tts chunk {i + 1} @ {offset:.1f}s ({dur:.1f}s)")
        offset += clip.duration
    return plan_


class LocalMingTTS(TTS):
    """Connect to a local Ming TTS on 127.0.0.1 only."""

    _EXPECTED_MODEL = "inclusionAI/Ming-3.0-tts-0.5B"

    def __init__(self, *, log=None) -> None:
        from ..local_pack import bundled_ming, speech

        port_str = os.environ.get("REELFORGE_LOCAL_MING_PORT", "18765")
        secret = None
        if root := bundled_ming():
            try:
                number, secret = speech.start(root)
            except (OSError, RuntimeError) as exc:
                raise TtsError(f'Bundled Ming unavailable: {exc}') from exc
            port_str = str(number)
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
            api_key=secret,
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

    def synthesize(self, text: str, out: Path, *, reference: bytes | None = None,
                   ref_text: str | None = None, cancel_event=None) -> Path:
        """POST /v1/audio/speech; write validated WAV to *out* atomically.

        When *reference* (wav bytes) is provided the request includes
        ``ref_audio`` (base64-encoded) and optionally ``ref_text``, enabling
        zero-shot voice cloning.  The local sidecar is loopback-only, so the
        reference consent policy always permits cloning here.  Without a
        reference the payload is identical to the parent
        :meth:`TTS.synthesize`.
        """
        text = text.strip()
        if not text:
            raise TtsError("empty TTS text")
        if not self.settings.base_url:
            raise TtsError(
                "no TTS endpoint configured. Set REELFORGE_TTS_URL or edit "
                f"{TTS_CONFIG_PATH} (base_url of a served Ming model)."
            )
        if cancel_event is not None and cancel_event.is_set():
            raise TtsError("TTS request cancelled")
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
        receipt = self._post_speech(payload, cancel_event=cancel_event)
        return self._write_atomic(out, receipt.data)
def _log(msg: str) -> None:
    _get_logger("tts")(msg)
