"""TTS endpoint qualification and audio-response validation (RF-14).

Discovery is not capability. A Ming endpoint that answers ``/health`` or
``/voices`` is *catalog-only* until it is proven to return actual audio
bytes. This module separates the provider types the pipeline has to
distinguish (spec RF-14 point 2):

- ``audio-bytes-verified`` — a synthesis route returned real audio bytes.
- ``native-path-only`` — the native ``POST /tts`` answered with a
  server-local path instead of audio; no safe client transport exists.
- ``catalog-only`` — catalog/health routes answer; no synthesis capability
  was verified.
- ``openai-compatible-unverified`` — ``/v1/models`` answers; whether
  ``/v1/audio/speech`` returns audio needs a bounded synthesis probe.
- ``unreachable`` / ``not-configured``.

Also provides:

- :func:`validate_audio` — status/content-type/byte-limit checks, WAV
  parsing (channels, sample rate, duration), truncated-audio detection.
- :func:`probe_endpoint` — sanitized probe of documented routes
  (``/health``, ``/voices``, ``/v1/models``, optional ``POST /tts``).
  Reports carry status codes, content types and JSON schema keys only —
  never raw bodies, never credentials.
- :func:`is_loopback` — the local-sidecar test used by the voice-cloning
  consent policy (references may only go to approved/loopback endpoints).
"""

from __future__ import annotations

import json
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from .tts import MAX_AUDIO_BYTES, TtsError, _NoRedirect  # noqa: PLC0415

#: Hard ceiling for one synthesized response (defined in tts.py, re-exported).
__all__ = [
    "AUDIO_BYTES_VERIFIED", "NATIVE_PATH_ONLY", "CATALOG_ONLY",
    "OPENAI_UNVERIFIED", "UNREACHABLE", "NOT_CONFIGURED", "MAX_AUDIO_BYTES",
    "AudioReceipt", "EndpointReport", "RouteProbe",
    "classify_json_body", "is_loopback", "parse_wav", "path_only_message",
    "probe_endpoint", "probe_route", "validate_audio",
]

_PROBE_PREVIEW_LIMIT = 200

#: Keys that mean "the server put the audio somewhere on *its* disk".
_PATH_KEYS = ("path", "file", "audio_path", "wav_path", "output_path", "result_path", "output")


# ---------------------------------------------------------------------------
# provider classes
# ---------------------------------------------------------------------------

AUDIO_BYTES_VERIFIED = "audio-bytes-verified"
NATIVE_PATH_ONLY = "native-path-only"
CATALOG_ONLY = "catalog-only"
OPENAI_UNVERIFIED = "openai-compatible-unverified"
UNREACHABLE = "unreachable"
NOT_CONFIGURED = "not-configured"


def is_loopback(base_url: str) -> bool:
    """True when *base_url* points at this machine (local sidecar test)."""
    if not base_url:
        return False
    try:
        host = urllib.parse.urlsplit(base_url).hostname or ""
    except ValueError:
        return False
    return host.lower() in ("127.0.0.1", "localhost", "::1")


@dataclass(frozen=True)
class RouteProbe:
    """One sanitized route probe result."""

    route: str
    reachable: bool = False
    status: int | None = None
    content_type: str | None = None
    schema: tuple[str, ...] = ()          # top-level JSON keys, if JSON
    json_kind: str = ""                   # classify_json_body: error/path-only/invalid
    preview: str = ""                     # truncated, sanitized text
    audio: bool = False                   # body sniffed as a known audio container
    error: str = ""                       # sanitized failure reason


@dataclass(frozen=True)
class EndpointReport:
    """Sanitized report for one configured endpoint."""

    base_url: str
    reachable: bool = False
    routes: tuple[RouteProbe, ...] = ()
    provider: str = NOT_CONFIGURED
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "base_url": self.base_url,
            "reachable": self.reachable,
            "provider": self.provider,
            "notes": list(self.notes),
            "routes": [
                {
                    "route": r.route,
                    "reachable": r.reachable,
                    "status": r.status,
                    "content_type": r.content_type,
                    "schema": list(r.schema),
                    "audio": r.audio,
                    **({"error": r.error} if r.error else {}),
                }
                for r in self.routes
            ],
        }


def _sanitize(text: str, limit: int = _PROBE_PREVIEW_LIMIT) -> str:
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", text or "")
    text = text.replace("\r", " ").replace("\n", " ")
    return text[:limit]


# ---------------------------------------------------------------------------
# audio response validation
# ---------------------------------------------------------------------------

def _sniff_container(data: bytes) -> str | None:
    """Magic-byte container identification (no content-type trust)."""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[:4] == b"fLaC":
        return "flac"
    if data[:4] == b"OggS":
        return "ogg"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "mp3"
    return None


def parse_wav(data: bytes) -> tuple[int, int, int]:
    """Parse a PCM WAV in memory.

    Returns ``(channels, sample_rate, data_bytes)``. Raises TtsError for a
    truncated/empty/unparsable RIFF-WAVE container (spec RF-14 point 5).
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise TtsError("response is not a RIFF/WAVE container")
    i = 12
    fmt: tuple[int, int, int] | None = None  # channels, rate, byte_rate
    data_bytes = -1
    while i + 8 <= len(data):
        cid = data[i : i + 4]
        size = struct.unpack("<I", data[i + 4 : i + 8])[0]
        payload = data[i + 8 : i + 8 + size]
        if cid == b"fmt " and len(payload) >= 16:
            channels = struct.unpack("<H", payload[2:4])[0]
            rate = struct.unpack("<I", payload[4:8])[0]
            byte_rate = struct.unpack("<I", payload[8:12])[0]
            fmt = (channels, rate, byte_rate)
        elif cid == b"data":
            data_bytes = size
        i += 8 + size + (size & 1)
    if fmt is None:
        raise TtsError("WAV response has no fmt chunk")
    channels, rate, byte_rate = fmt
    if not (1 <= channels <= 8):
        raise TtsError(f"WAV response has implausible channel count ({channels})")
    if not (8000 <= rate <= 192000):
        raise TtsError(f"WAV response has implausible sample rate ({rate} Hz)")
    if byte_rate <= 0:
        raise TtsError("WAV response has byte_rate <= 0")
    if data_bytes <= 0:
        raise TtsError("WAV response is truncated or contains no audio data")
    return channels, rate, data_bytes


@dataclass(frozen=True)
class AudioReceipt:
    """A validated audio response."""

    data: bytes
    container: str
    content_type: str
    channels: int = 0          # WAV only; 0 for other containers
    sample_rate: int = 0       # WAV only
    duration: float = 0.0      # seconds; WAV only (parsed), 0 otherwise

    @property
    def nbytes(self) -> int:
        return len(self.data)


def validate_audio(
    content_type: str | None,
    data: bytes,
    *,
    max_bytes: int = MAX_AUDIO_BYTES,
) -> AudioReceipt:
    """Validate a synthesis response body; raise TtsError with typed reasons.

    Checks, in order: non-empty, byte cap, container sniff, content-type
    agreement, WAV structural parse (truncation/channels/rate/duration).
    """
    if not data:
        raise TtsError("empty audio response")
    if len(data) > max_bytes:
        raise TtsError(f"oversized audio response (> {max_bytes} bytes)")
    container = _sniff_container(data)
    if container is None:
        raise TtsError(
            f"response body is not a recognized audio container "
            f"(content-type {content_type or 'unknown'})"
        )
    ct = (content_type or "").lower()
    if ct and not ct.startswith("audio/") and ct not in ("application/octet-stream",):
        raise TtsError(
            f"non-audio content type {content_type!r} on a synthesis response"
        )
    if container == "wav":
        channels, rate, data_bytes = parse_wav(data)
        byte_rate = rate * channels * 2  # PCM-16 assumption for duration only
        duration = data_bytes / byte_rate if byte_rate else 0.0
        return AudioReceipt(
            data=data, container=container, content_type=content_type or "",
            channels=channels, sample_rate=rate, duration=duration,
        )
    return AudioReceipt(data=data, container=container, content_type=content_type or "")


def classify_json_body(data: bytes) -> str | None:
    """Classify a JSON synthesis body.

    Returns ``"error"`` when the body carries an ``error`` field,
    ``"path-only"`` when it carries a server-local path (the native Ming
    ``POST /tts`` shape), or ``None`` when it is neither. Raises TtsError
    for unparseable JSON so callers never treat garbage as audio.
    """
    try:
        obj = json.loads(data.decode("utf-8", "strict"))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise TtsError("TTS returned invalid JSON where audio was expected") from None
    if not isinstance(obj, dict):
        raise TtsError("TTS returned a JSON body that is not an object")
    if obj.get("error"):
        return "error"
    for key in _PATH_KEYS:
        if key in obj:
            return "path-only"
    return None


def path_only_message(keys: tuple[str, ...] = ()) -> str:
    return (
        "unsupported TTS transport: the endpoint answered with a server-local "
        "path instead of audio bytes"
        + (f" ({', '.join(keys)})" if keys else "")
        + "; ReelForge will not read paths on the TTS host's filesystem. "
        "A client-side download route or the local audio-return sidecar is "
        "required before remote synthesis can be enabled."
    )


# ---------------------------------------------------------------------------
# endpoint probing
# ---------------------------------------------------------------------------

def _default_opener():
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirect(),
    ).open


def probe_route(
    base_url: str,
    route: str,
    *,
    opener=None,
    timeout: float = 4.0,
    method: str = "GET",
    body: bytes | None = None,
    api_key: str | None = None,
) -> RouteProbe:
    """Probe one documented route; never raises, never leaks credentials.

    The API key (when given) is sent ONLY to the configured origin — the
    opener refuses redirects and proxies, so it is never forwarded
    cross-origin (RF-14 pt 9). Reports carry status/content-type/schema
    only, never raw bodies.
    """
    opener = opener or _default_opener()
    url = base_url.rstrip("/") + route
    headers = {"Content-Type": "application/json"} if body else {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with opener(req, timeout=timeout) as resp:
            raw = resp.read(_PROBE_PREVIEW_LIMIT + 1)
            ct = resp.headers.get("Content-Type", "")
            raw_status = getattr(resp, "status", None)
            if raw_status is None:
                raw_status = resp.getcode()
            status = int(raw_status)
    except urllib.error.HTTPError as exc:
        return RouteProbe(route=route, reachable=True, status=exc.code,
                          error=f"HTTP {exc.code}")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return RouteProbe(route=route, error=_sanitize(str(exc), 120))
    audio = _sniff_container(raw[:16]) is not None
    schema: tuple[str, ...] = ()
    json_kind = ""
    preview = ""
    text = raw.decode("utf-8", "replace")
    if text.lstrip()[:1] == "{":
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                schema = tuple(sorted(k for k in obj.keys())[:8])
                # JSON bodies are summarized by schema + kind only — no raw body.
                try:
                    json_kind = classify_json_body(text.encode("utf-8", "replace")) or ""
                except TtsError:
                    json_kind = "invalid"
            else:
                json_kind = "invalid"
        except (json.JSONDecodeError, ValueError):
            json_kind = "invalid"
            preview = _sanitize(text)
    if not audio and not schema:
        preview = _sanitize(text)
    return RouteProbe(route=route, reachable=True, status=status,
                      content_type=ct or None, schema=schema, json_kind=json_kind,
                      audio=audio, preview=preview)


def probe_endpoint(
    base_url: str,
    *,
    opener=None,
    timeout: float = 4.0,
    probe_synthesis: bool = False,
    api_key: str | None = None,
) -> EndpointReport:
    """Sanitized qualification probe of a configured TTS endpoint.

    GET probes are side-effect free. ``probe_synthesis`` adds one bounded
    ``POST /tts`` with a throwaway text — the only way to distinguish
    ``native-path-only`` from ``native-audio`` without running the pipeline.
    """
    base_url = (base_url or "").strip().rstrip("/")
    if not base_url:
        return EndpointReport(base_url=base_url, provider=NOT_CONFIGURED)
    opener = opener or _default_opener()
    routes = [probe_route(base_url, "/health", opener=opener, timeout=timeout, api_key=api_key),
              probe_route(base_url, "/voices", opener=opener, timeout=timeout, api_key=api_key),
              probe_route(base_url, "/v1/models", opener=opener, timeout=timeout, api_key=api_key)]
    notes: list[str] = []
    reachable = any(r.reachable and (r.status or 0) < 400 for r in routes)
    provider = _classify(routes, notes)
    if probe_synthesis:
        synth = probe_route(
            base_url, "/tts", opener=opener, timeout=timeout, method="POST",
            body=json.dumps({"text": "probe"}).encode("utf-8"), api_key=api_key,
        )
        routes.append(synth)
        if synth.reachable and synth.audio:
            provider = AUDIO_BYTES_VERIFIED
        elif synth.reachable and synth.json_kind == "path-only":
            provider = NATIVE_PATH_ONLY
            notes.append(path_only_message())
        elif synth.reachable and synth.json_kind == "error":
            notes.append("synthesis route answered with an error body")
        reachable = reachable or (synth.reachable and (synth.status or 0) < 400)
    return EndpointReport(base_url=base_url, reachable=reachable,
                          routes=tuple(routes), provider=provider, notes=tuple(notes))


def _classify(routes: tuple[RouteProbe, ...], notes: list[str]) -> str:
    by_route = {r.route: r for r in routes}
    models = by_route.get("/v1/models")
    voices = by_route.get("/voices")
    health = by_route.get("/health")
    ok = lambda r: r is not None and r.reachable and (r.status or 0) < 400  # noqa: E731
    if ok(models):
        return OPENAI_UNVERIFIED
    if ok(voices) or ok(health):
        notes.append("catalog/health answers do not prove synthesis capability")
        return CATALOG_ONLY
    return UNREACHABLE
