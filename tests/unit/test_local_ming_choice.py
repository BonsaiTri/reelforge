"""HTTP-level tests for LocalMingTTS: health check, model mismatch, redirect rejection."""

from __future__ import annotations

import json
import threading
from collections.abc import Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from reelforge.engine.tts import LocalMingTTS, TtsError


@contextmanager
def _local_server(
    handler: type[BaseHTTPRequestHandler],
) -> Generator[tuple[str, int], None, None]:
    """Start a threaded HTTPServer on 127.0.0.1; yield (base_url, port)."""
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _patch_port(monkeypatch: pytest.MonkeyPatch, port: int) -> None:
    monkeypatch.setenv("REELFORGE_LOCAL_MING_PORT", str(port))


def test_health_ok(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health returns status ok with the expected model."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps(
                    {"status": "ok", "model": LocalMingTTS._EXPECTED_MODEL}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with _local_server(Handler) as (base_url, port):
        _patch_port(monkeypatch, port)
        tts = LocalMingTTS()
        assert tts.settings.base_url == base_url
        assert tts.available() is True


def test_health_wrong_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health returns ok but a different model name."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps(
                    {"status": "ok", "model": "wrong/model"}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with _local_server(Handler) as (base_url, port):
        _patch_port(monkeypatch, port)
        tts = LocalMingTTS()
        assert tts.available() is False


def test_post_speech_redirect_not_followed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """POST /v1/audio/speech returns 302; redirect target is never reached."""

    post_hit = False
    get_hit = False

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            nonlocal post_hit
            if self.path == "/v1/audio/speech":
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                post_hit = True
                self.send_response(302)
                self.send_header("Location", "/unexpected")
                self.end_headers()
            else:
                self.send_error(404)

        def do_GET(self) -> None:  # noqa: N802
            nonlocal get_hit
            if self.path == "/unexpected":
                get_hit = True
                self.send_response(200)
                self.end_headers()
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    with _local_server(Handler) as (base_url, port):
        _patch_port(monkeypatch, port)
        tts = LocalMingTTS()
        out = tmp_path / "speech.wav"
        with pytest.raises(TtsError):
            tts.synthesize("hello world", out)
        assert post_hit is True
        assert get_hit is False
        assert not out.exists()

def test_credentials_unset_despite_remote_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalMingTTS ignores REELFORGE_TTS_KEY and REELFORGE_TTS_MODEL."""

    monkeypatch.setenv("REELFORGE_TTS_KEY", "secret-key")
    monkeypatch.setenv("REELFORGE_TTS_MODEL", "remote/model")
    monkeypatch.setenv("REELFORGE_LOCAL_MING_PORT", "18765")

    tts = LocalMingTTS()
    assert tts.settings.api_key is None
    assert tts.settings.model == LocalMingTTS._EXPECTED_MODEL
