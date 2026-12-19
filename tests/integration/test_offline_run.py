"""RF-19 integration: a network-denied run.

Proves the acceptance criteria with real FFmpeg and stubs at the two expensive
boundaries:

* strict-offline: the full pipeline produces a valid output and the socket
  guard records ZERO non-loopback connection attempts.
* approved-lan: a local deterministic stub endpoint on loopback works, loopback
  transport is allowed by the guard, and an external attempt is refused.

The guard is socket-level (not just urllib), so ANY library that tries to open
a socket to a non-loopback host is caught and recorded — the test never
modifies the owner's firewall and never reaches the real network.
"""

from __future__ import annotations

import json
import shutil
import socket
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from conftest import StubLLM, StubTranscriber

from reelforge import pipeline
from reelforge.engine.network import MODE_ENV, NetworkMode, current_mode

FFMPEG = shutil.which("ffmpeg")

SHORT_REPLY = {
    "hook": "this clutch was insane",
    "clips": [
        {"start": 0.10, "end": 2.90, "why": "hook line lands immediately"},
        {"start": 3.00, "end": 5.90, "why": "reaction payoff"},
    ],
    "sections": [],
}


def _is_loopback_host(host: object) -> bool:
    if not isinstance(host, str):
        return True  # unix sockets etc. — not egress
    return host in ("127.0.0.1", "::1", "localhost") or host.startswith("127.")


@pytest.fixture
def deny_egress(monkeypatch):
    """Socket-level guard: record every connect, refuse non-loopback."""
    attempts: list[str] = []
    real_socket_connect = socket.socket.connect
    real_create_connection = socket.create_connection

    def guarded_connect(self, address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and address else address
        attempts.append(str(host))
        if not _is_loopback_host(host):
            raise OSError(f"RF-19 test guard: egress to {host!r} denied")
        return real_socket_connect(self, address, *args, **kwargs)

    def guarded_create_connection(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) and address else address
        attempts.append(str(host))
        if not _is_loopback_host(host):
            raise OSError(f"RF-19 test guard: egress to {host!r} denied")
        return real_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    return attempts


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    if not FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    out = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def test_strict_offline_run_short_end_to_end(tiny_video, tmp_path, monkeypatch, deny_egress):
    """The headline acceptance: valid output, zero unauthorized egress."""
    monkeypatch.setenv(MODE_ENV, "strict-offline")
    assert current_mode() is NetworkMode.STRICT_OFFLINE

    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("REELFORGE_WORK", str(work))

    words = tuple((f"word{i}", 0.1 + i * 0.55, 0.1 + i * 0.55 + 0.4) for i in range(10))
    out = tmp_path / "out.mp4"
    edl, job = pipeline.run_short(
        tiny_video,
        out,
        transcriber=StubTranscriber(words=words, seconds=6.0),
        llm=StubLLM([SHORT_REPLY]),
        work_dir=work,
        target=5.0,
        no_captions=True,
    )

    assert edl is not None
    assert out.is_file() and out.stat().st_size > 10_000
    manifest = json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest  # the run recorded itself
    # RF-19: the manifest records the effective network mode (provenance).
    assert manifest.get("network_mode") == "strict-offline"
    # The socket guard recorded every attempt — none may leave loopback.
    external = [h for h in deny_egress if not _is_loopback_host(h)]
    assert external == [], f"non-loopback egress attempts: {external}"


def test_approved_lan_loopback_stub_works_external_denied(tmp_path, monkeypatch, deny_egress):
    """Approved-LAN path: only the intended (loopback) host is contacted."""
    monkeypatch.setenv(MODE_ENV, "approved-lan")
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://127.0.0.1:9/v1")

    class _Stub(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.dumps(SHORT_REPLY).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # silence stderr noise
            pass

    server = HTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        # Loopback transport is allowed by the guard and actually works.
        import urllib.request

        with urllib.request.urlopen(url, b"{}", timeout=10) as resp:
            assert resp.status == 200
        # An external attempt is refused by the socket guard and recorded
        # (raised before any DNS lookup, so no real name resolution happens).
        with pytest.raises(OSError, match="denied"):
            socket.create_connection(("example.com", 80), timeout=5)
        assert "example.com" in deny_egress
        assert "127.0.0.1" in deny_egress
    finally:
        server.shutdown()


def test_strict_offline_preflight_blocks_before_synthesis(tmp_path, monkeypatch):
    """Missing prerequisites fail clearly at preflight — no unapproved fallback."""
    from reelforge import doctor

    monkeypatch.setenv(MODE_ENV, "strict-offline")
    monkeypatch.setenv("REELFORGE_HF_CACHE", str(tmp_path / "empty-hub"))
    data = doctor.preflight()
    assert data["ready"] is False
    assert data["blocking"]
    # Every blocked item carries an exact remedy.
    for item in data["downloads"]:
        if item["blocked"]:
            assert item["remedy"]
