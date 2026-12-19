"""Tests for the Ming local TTS sidecar HTTP server."""

import http.client
import io
import os
import json
import struct
import threading
import wave
from http.server import HTTPServer

import pytest

import tools.ming_local_server as srv


def _make_wav(sample_rate: int = 44100, nframes: int = 100) -> bytes:
    """Build a minimal valid PCM-16 WAV in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes)
    return buf.getvalue()


@pytest.fixture()
def server(monkeypatch):
    """Start an ephemeral HTTPServer with a stubbed _synthesize."""
    wav_bytes = _make_wav(44100)

    monkeypatch.setattr(srv, "_sample_rate", 44100)
    monkeypatch.setattr(
        srv.Handler, "_synthesize", lambda self, text: wav_bytes,
    )

    httpd = HTTPServer(("127.0.0.1", 0), srv.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield port
    httpd.shutdown()
    httpd.server_close()
    t.join(timeout=5)


def _conn(port: int) -> http.client.HTTPConnection:
    return http.client.HTTPConnection("127.0.0.1", port, timeout=5)


# ── health endpoint ──────────────────────────────────────────────────────────

def test_health_returns_model_id_and_sample_rate(server):
    c = _conn(server)
    try:
        c.request("GET", "/health")
        r = c.getresponse()
        assert r.status == 200
        body = json.loads(r.read())
        assert body["status"] == "ok"
        assert body["model"] == srv.MODEL_ID
        assert body["sample_rate"] == 44100
    finally:
        c.close()


# ── models endpoint ──────────────────────────────────────────────────────────

def test_models_lists_current_id(server):
    c = _conn(server)
    try:
        c.request("GET", "/v1/models")
        r = c.getresponse()
        assert r.status == 200
        body = json.loads(r.read())
        ids = [m["id"] for m in body["data"]]
        assert srv.MODEL_ID in ids
    finally:
        c.close()


# ── speech synthesis – actual model ID ───────────────────────────────────────

def test_speech_current_model_id(server):
    payload = json.dumps({"input": "hello", "model": srv.MODEL_ID}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200
        assert r.getheader("Content-Type") == "audio/wav"
        data = r.read()
        with wave.open(io.BytesIO(data), "rb") as wf:
            assert wf.getframerate() == 44100
            assert wf.getsampwidth() == 2
    finally:
        c.close()


# ── speech synthesis – legacy model ID ───────────────────────────────────────

def test_speech_legacy_model_id(server):
    payload = json.dumps({"input": "hello", "model": srv.LEGACY_MODEL_ID}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200
        assert r.getheader("Content-Type") == "audio/wav"
        data = r.read()
        with wave.open(io.BytesIO(data), "rb") as wf:
            assert wf.getframerate() == 44100
    finally:
        c.close()


# ── unsupported Host header ──────────────────────────────────────────────────

def test_rejects_bad_host(server):
    c = _conn(server)
    try:
        c.putrequest("GET", "/health")
        c.putheader("Host", "evil.example.com")
        c.endheaders()
        r = c.getresponse()
        assert r.status == 403
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()


# ── Origin header present → rejected ─────────────────────────────────────────

def test_rejects_origin_header(server):
    c = _conn(server)
    try:
        c.request("GET", "/health", headers={"Origin": "http://evil.com"})
        r = c.getresponse()
        assert r.status == 403
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()


# ── stream=true rejected ─────────────────────────────────────────────────────

def test_rejects_stream_true(server):
    payload = json.dumps({"input": "hello", "stream": True}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "stream" in body["error"].lower() or "non-streaming" in body["error"].lower()
    finally:
        c.close()


# ── plain text Content-Type rejected ─────────────────────────────────────────

def test_rejects_plain_text_content_type(server):
    payload = json.dumps({"input": "hello"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "text/plain"})
        r = c.getresponse()
        assert r.status == 415
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()


# ── invalid model rejected ───────────────────────────────────────────────────

def test_rejects_invalid_model(server):
    payload = json.dumps({"input": "hello", "model": "bad/model"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "model" in body["error"].lower() or "unsupported" in body["error"].lower()
    finally:
        c.close()


# ── instructions field still rejected ───────────────────────────────────────

def test_rejects_instructions_field(server):
    payload = json.dumps({"input": "hello", "instructions": "speak louder"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "instructions" in body["error"]
    finally:
        c.close()


# ── punctuation-only text rejected as non-speakable ─────────────────────────

def test_rejects_punctuation_only_text(server):
    payload = json.dumps({"input": "}" + chr(39)}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "speakable" in body["error"]
    finally:
        c.close()


# ── valid ref_audio + ref_text reaches engine with voice cloning ────────────

def test_ref_audio_reaches_engine(server, monkeypatch):
    import tempfile as _tf
    wav_bytes = _make_wav(44100)
    ref_b64 = __import__("base64").b64encode(wav_bytes).decode()
    captured = {}

    def fake_synth(self, text, prompt_wav_path=None, prompt_text=None):
        captured["prompt_wav_path"] = prompt_wav_path
        captured["prompt_text"] = prompt_text
        if prompt_wav_path:
            assert os.path.isfile(prompt_wav_path)
        return wav_bytes

    monkeypatch.setattr(srv.Handler, "_synthesize", fake_synth)
    payload = json.dumps({"input": "hello", "ref_audio": ref_b64, "ref_text": "reference"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200
        assert captured["prompt_text"] == "reference"
        assert captured["prompt_wav_path"] is not None
    finally:
        c.close()


# ── invalid base64 ref_audio returns 400 ────────────────────────────────────

def test_invalid_ref_audio_returns_400(server):
    payload = json.dumps({"input": "hello", "ref_audio": "not-valid-base64!!!"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "ref_audio" in body["error"]
    finally:
        c.close()


# ── valid base64 but not WAV returns 400 ────────────────────────────────────

def test_non_wav_ref_audio_returns_400(server):
    import base64 as _b64
    fake = _b64.b64encode(b"this is not a wav file at all").decode()
    payload = json.dumps({"input": "hello", "ref_audio": fake}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "ref_audio" in body["error"]
    finally:
        c.close()

# ── blank script rejected ───────────────────────────────────────────────────

def test_rejects_blank_script(server):
    payload = json.dumps({"input": "   "}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()


# ── privacy: static errors do not echo caller text ───────────────────────────

def test_error_does_not_echo_caller_text(server):
    secret = "SECRET_TOKEN_XYZ_12345"
    payload = json.dumps({"input": secret, "model": "bad/model"}).encode()
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=payload,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        raw = r.read().decode()
        assert secret not in raw
    finally:
        c.close()


# ── malformed JSON body ─────────────────────────────────────────────────────

def test_rejects_malformed_json(server):
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech",
                  body=b"{not valid json!!!",
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()


# ── oversize body rejected ───────────────────────────────────────────────────

def test_rejects_oversize_body(server):
    big = b"A" * (srv.MAX_BODY_BYTES + 1)
    c = _conn(server)
    try:
        c.request("POST", "/v1/audio/speech", body=big,
                  headers={"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 400
        body = json.loads(r.read())
        assert "error" in body
    finally:
        c.close()
