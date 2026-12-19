"""Native Ming read-only voice discovery."""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .tts import TtsError

_MAX_BYTES = 128 * 1024
_MAX_VOICES = 256
_FIELDS = ("id", "name", "language")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def list_voices(base_url: str, *, timeout: float = 3.0) -> list[dict[str, str]]:
    try:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError("scheme")
        if not parsed.hostname or len(parsed.hostname) > 253:
            raise ValueError("hostname")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("userinfo")
        if "?" in base_url or "#" in base_url:
            raise ValueError("query/fragment")
        if any(ord(c) < 33 or ord(c) == 127 for c in base_url):
            raise ValueError("control chars")
        if "\\" in base_url:
            raise ValueError("backslash")
        port = parsed.port
        if port is not None and not (1 <= port <= 65535):
            raise ValueError("port")
        url = parsed._replace(path=parsed.path.rstrip("/") + "/voices").geturl()
    except (TypeError, ValueError):
        raise TtsError("invalid base URL") from None

    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(_MAX_BYTES + 1)
    except (OSError, ValueError):
        raise TtsError("voice request failed") from None

    if len(raw) > _MAX_BYTES:
        raise TtsError("response too large")
    try:
        data: Any = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError, RecursionError):
        raise TtsError("invalid response encoding") from None

    if not isinstance(data, dict):
        raise TtsError("expected object response")
    voices = data.get("voices")
    if not isinstance(voices, list) or len(voices) > _MAX_VOICES:
        raise TtsError("invalid voices list")

    result: list[dict[str, str]] = []
    for entry in voices:
        if not isinstance(entry, dict):
            continue
        record: dict[str, str] = {}
        valid = True
        for field in _FIELDS:
            val = entry.get(field)
            if not isinstance(val, str) or not val or len(val) > 256:
                valid = False
                break
            record[field] = val
        if valid:
            result.append(record)
    return result
