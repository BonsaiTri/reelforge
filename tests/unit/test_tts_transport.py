"""RF-14: TTS transport qualification, audio validation, cloning consent policy.

Covers the spec RF-14 test list: catalog-only remote responses, valid audio
bytes, path-only JSON, 404, truncated WAV, wrong content type, oversized
responses, cancellation, credential isolation across origins, voice
selection, reference-hash invalidation, unauthorized-reference policy,
frozen local-Ming behaviour, and no-LLM narration planning.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from reelforge.engine import tts as tts_mod
from reelforge.engine import tts_transport as tt
from reelforge.engine.cache import Cache


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_wav(sample_rate: int = 44100, nframes: int = 4410, channels: int = 1) -> bytes:
    """Minimal valid PCM-16 WAV in memory (~0.1s default)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes * channels)
    return buf.getvalue()


class _FakeResp:
    def __init__(self, data: bytes, content_type: str = "audio/wav", status: int = 200):
        self._data = data
        self.headers = {"Content-Type": content_type}
        self.status = status

    def read(self, n=-1):
        if n is None or n < 0:
            out, self._data = self._data, b""
        else:
            out, self._data = self._data[:n], self._data[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _stub_opener(responses, calls: list | None = None):
    """Opener returning queued _FakeResp / raising queued exceptions."""

    def opener(req, timeout=None):
        if calls is not None:
            calls.append(req)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return opener


def _http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "http://tts.invalid/speech", code, f"HTTP {code}", {}, io.BytesIO(body)
    )


def _edl(durations: list[float]):
    return SimpleNamespace(clips=[SimpleNamespace(duration=d) for d in durations])


class _StubTTS(tts_mod.TTS):
    """TTS that writes canned audio and records calls (no network)."""

    def __init__(self, wav_bytes: bytes, settings: tts_mod.TtsSettings | None = None):
        super().__init__(
            settings or tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub"),
            log=lambda msg: None,
        )
        self.calls: list[str] = []
        self._wav = wav_bytes

    def synthesize(self, text, out, *, cancel_event=None):
        if cancel_event is not None and cancel_event.is_set():
            raise tts_mod.TtsError("TTS request cancelled")
        self.calls.append(text)
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self._wav)
        return out


# ---------------------------------------------------------------------------
# validate_audio / container parsing
# ---------------------------------------------------------------------------

def test_validate_audio_wav_receipt():
    data = _make_wav(44100, 44100)  # exactly 1.0 s
    receipt = tt.validate_audio("audio/wav", data)
    assert receipt.container == "wav"
    assert receipt.channels == 1
    assert receipt.sample_rate == 44100
    assert receipt.duration == pytest.approx(1.0, abs=0.05)


def test_validate_audio_empty():
    with pytest.raises(tts_mod.TtsError, match="empty audio response"):
        tt.validate_audio("audio/wav", b"")


def test_validate_audio_oversized():
    with pytest.raises(tts_mod.TtsError, match="oversized audio response"):
        tt.validate_audio("audio/wav", _make_wav(), max_bytes=100)


def test_validate_audio_truncated_wav_no_fmt():
    head = b"RIFF" + (100).to_bytes(4, "little") + b"WAVE" + b"\x00" * 64
    with pytest.raises(tts_mod.TtsError, match="no fmt chunk"):
        tt.validate_audio("audio/wav", head)


def test_validate_audio_truncated_wav_zero_data():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        # no frames written
    data = buf.getvalue()
    # patch the data chunk size to 0 to simulate truncation
    i = data.find(b"data")
    data = data[: i + 4] + (0).to_bytes(4, "little") + data[i + 8 :]
    with pytest.raises(tts_mod.TtsError, match="truncated or contains no audio data"):
        tt.validate_audio("audio/wav", data)


def test_validate_audio_wrong_content_type():
    with pytest.raises(tts_mod.TtsError, match="non-audio content type"):
        tt.validate_audio("text/plain", _make_wav())


def test_validate_audio_magic_containers():
    mp3 = tt.validate_audio("audio/mpeg", b"ID3\x04\x00" + b"\x00" * 64)
    assert mp3.container == "mp3"
    flac = tt.validate_audio("audio/flac", b"fLaC" + b"\x00" * 64)
    assert flac.container == "flac"
    ogg = tt.validate_audio("audio/ogg", b"OggS" + b"\x00" * 64)
    assert ogg.container == "ogg"
    with pytest.raises(tts_mod.TtsError, match="not a recognized audio container"):
        tt.validate_audio("audio/wav", b"hello world, definitely not audio")


# ---------------------------------------------------------------------------
# JSON body classification
# ---------------------------------------------------------------------------

def test_classify_json_body():
    assert tt.classify_json_body(b'{"error": "model not loaded"}') == "error"
    assert tt.classify_json_body(b'{"path": "/srv/ming/out.wav"}') == "path-only"
    assert tt.classify_json_body(b'{"status": "ok"}') is None
    with pytest.raises(tts_mod.TtsError):
        tt.classify_json_body(b"{not json")
    with pytest.raises(tts_mod.TtsError, match="not an object"):
        tt.classify_json_body(b"[1, 2, 3]")


# ---------------------------------------------------------------------------
# TTS.synthesize transport behaviour
# ---------------------------------------------------------------------------

def test_synthesize_path_only_json_explicit_unsupported(tmp_path: Path):
    """Native Ming answers 200 with a server-local path: unsupported, never a file."""
    out = tmp_path / "speech.wav"
    opener = _stub_opener([_FakeResp(b'{"path": "/srv/ming/abc.wav"}', "application/json")])
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError) as exc:
        tts.synthesize("hello", out)
    msg = str(exc.value)
    assert "server-local path" in msg
    assert "unsupported TTS transport" in msg
    assert not out.exists()


def test_synthesize_json_error_body(tmp_path: Path):
    out = tmp_path / "speech.wav"
    opener = _stub_opener([_FakeResp(b'{"error": "model not loaded"}', "application/json")])
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError, match="TTS rejected the request: model not loaded"):
        tts.synthesize("hello", out)
    assert not out.exists()


def test_synthesize_404_typed_no_retry(tmp_path: Path):
    calls: list = []
    opener = _stub_opener([_http_error(404)], calls)
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError, match="does not implement /v1/audio/speech"):
        tts.synthesize("hello", tmp_path / "speech.wav")
    assert len(calls) == 1  # 404 is definitive, never retried


def test_synthesize_auth_error(tmp_path: Path):
    opener = _stub_opener([_http_error(401, b"bad key")])
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m", api_key="k"),
                      opener=opener)
    with pytest.raises(tts_mod.TtsError, match="rejected credentials"):
        tts.synthesize("hello", tmp_path / "speech.wav")


def test_synthesize_429_retries_then_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tts_mod, "_sleep_cancelling", lambda s, e: None)
    calls: list = []
    opener = _stub_opener(
        [_http_error(429), _FakeResp(_make_wav())],
        calls,
    )
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    out = tts.synthesize("hello", tmp_path / "speech.wav")
    assert len(calls) == 2
    assert out.is_file()


def test_synthesize_500_definitive(tmp_path: Path):
    calls: list = []
    opener = _stub_opener([_http_error(500)], calls)
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError, match="HTTP 500"):
        tts.synthesize("hello", tmp_path / "speech.wav")
    assert len(calls) == 1


def test_synthesize_empty_body(tmp_path: Path):
    opener = _stub_opener([_FakeResp(b"")])
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError, match="empty audio response"):
        tts.synthesize("hello", tmp_path / "speech.wav")


def test_synthesize_cancel_before_request(tmp_path: Path):
    calls: list = []
    opener = _stub_opener([_FakeResp(_make_wav())], calls)
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    event = threading.Event()
    event.set()
    with pytest.raises(tts_mod.TtsError, match="TTS request cancelled"):
        tts.synthesize("hello", tmp_path / "speech.wav", cancel_event=event)
    assert calls == []


def test_synthesize_oversized_bounded_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tts_mod, "MAX_AUDIO_BYTES", 200)
    opener = _stub_opener([_FakeResp(b"\x00" * 500)])
    tts = tts_mod.TTS(tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m"), opener=opener)
    with pytest.raises(tts_mod.TtsError, match="oversized audio response"):
        tts.synthesize("hello", tmp_path / "speech.wav")


# ---------------------------------------------------------------------------
# voice-cloning consent policy (RF-14 pt 7)
# ---------------------------------------------------------------------------

def test_remote_reference_withheld_by_policy(tmp_path: Path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_make_wav())
    calls: list = []
    opener = _stub_opener([_FakeResp(_make_wav())], calls)
    settings = tts_mod.TtsSettings(
        base_url="http://192.0.2.10:8000",  # TEST-NET-1: remote, not loopback
        model="m", ref_audio=ref,
    )
    tts = tts_mod.TTS(settings, opener=opener)
    with pytest.raises(tts_mod.TtsError, match="voice-cloning reference withheld"):
        tts.synthesize("hello", tmp_path / "speech.wav")
    assert calls == []  # nothing sent to the unapproved remote


def test_remote_reference_allowed_sends_reference(tmp_path: Path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_make_wav())
    captured: list[dict] = []

    def opener(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(_make_wav())

    settings = tts_mod.TtsSettings(
        base_url="http://192.0.2.10:8000", model="m", ref_audio=ref,
        allow_remote_ref=True,
    )
    tts = tts_mod.TTS(settings, opener=opener)
    out = tts.synthesize("hello", tmp_path / "speech.wav")
    assert out.is_file()
    assert captured[0]["ref_audio"].startswith("data:audio/wav;base64,")


def test_fingerprint_invalidates_on_reference_content_change(tmp_path: Path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(_make_wav(44100, 1000))
    settings = tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m", ref_audio=ref)
    fp1 = settings.fingerprint()
    ref.write_bytes(_make_wav(44100, 2000))
    fp2 = settings.fingerprint()
    assert fp1 != fp2
    assert str(ref) not in fp2  # raw path never stored in cache material
    assert "norm" in fp2  # normalization version is part of cache identity


def test_voice_selection_changes_payload_and_fingerprint(tmp_path: Path):
    captured: list[dict] = []

    def opener(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(_make_wav())

    base = tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m",
                               voice="nova", instructions="calm")
    tts = tts_mod.TTS(base, opener=opener)
    tts.synthesize("hello", tmp_path / "speech.wav")
    assert captured[0]["voice"] == "nova"
    assert captured[0]["instructions"] == "calm"
    other = tts_mod.TtsSettings(base_url="http://127.0.0.1:9", model="m", voice="echo")
    assert other.fingerprint() != base.fingerprint()


def test_local_ming_is_frozen_loopback():
    tts = tts_mod.LocalMingTTS()
    assert tts.settings.base_url.startswith("http://127.0.0.1:")
    assert tt.is_loopback(tts.settings.base_url)
    assert tts.settings.api_key is None  # local sidecar never carries keys


def test_is_loopback_variants():
    assert tt.is_loopback("http://127.0.0.1:8000")
    assert tt.is_loopback("http://localhost:8000")
    assert tt.is_loopback("http://[::1]:8000")
    assert not tt.is_loopback("http://192.168.68.102:8765")
    assert not tt.is_loopback("")


# ---------------------------------------------------------------------------
# default opener: credentials never forwarded across origins (RF-14 pt 9)
# ---------------------------------------------------------------------------

def test_default_opener_refuses_redirects(tmp_path: Path):
    elsewhere_hit = False

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            self.rfile.read(length)
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()

        def do_GET(self):  # noqa: N802
            nonlocal elsewhere_hit
            if self.path == "/elsewhere":
                elsewhere_hit = True
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        tts = tts_mod.TTS(tts_mod.TtsSettings(base_url=base, model="m", api_key="secret"))
        with pytest.raises(tts_mod.TtsError, match="HTTP 302"):
            tts.synthesize("hello", tmp_path / "speech.wav")
        assert elsewhere_hit is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# plan(): measured alignment, cache reuse, cancellation, no-LLM narration
# ---------------------------------------------------------------------------

def test_plan_measured_alignment_and_stable_clip_association(tmp_path: Path):
    wav = _make_wav(44100, 4410)  # 0.1 s
    stub = _StubTTS(wav)
    edl = _edl([10.0, 5.0])
    # Six 40-char sentences: clip 0 (10 s x 16 chars/s = 160) takes four,
    # clip 1 (5 s x 16 = 80) takes the remaining two -> two chunks.
    script = " ".join(
        f"Clause {i} " + "y" * 30 + "." for i in range(6)
    )
    assert len(tts_mod.split_sentences(script)) == 6  # each sentence is 40 chars
    plan_ = tts_mod.plan(
        edl, script,
        cache=Cache(tmp_path / "cache"), tts=stub,
        settings=tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub"),
    )
    assert len(plan_.tracks) == 2
    # offsets follow the EDL concatenation, clip_index is stable
    assert [t.offset for t in plan_.tracks] == [0.0, 10.0]
    assert [t.clip_index for t in plan_.tracks] == [0, 1]
    # measured duration is real audio, not an estimate
    assert all(t.duration > 0 for t in plan_.tracks)
    assert plan_.tracks[0].duration == pytest.approx(0.1, abs=0.02)
    # pasted script is never silently rewritten or truncated
    joined = " ".join(t.text for t in plan_.tracks)
    for i in range(6):
        assert f"Clause {i} " in joined


def test_plan_cache_reuse_skips_second_synthesis(tmp_path: Path):
    stub = _StubTTS(_make_wav())
    settings = tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub")
    cache = Cache(tmp_path / "cache")
    edl = _edl([10.0])
    script = "One two three."
    tts_mod.plan(edl, script, cache=cache, tts=stub, settings=settings)
    first_calls = len(stub.calls)
    assert first_calls == 1
    tts_mod.plan(edl, script, cache=cache, tts=stub, settings=settings)
    assert len(stub.calls) == first_calls  # cache hit, no new synthesis


def test_plan_cancelled_before_synthesis(tmp_path: Path):
    stub = _StubTTS(_make_wav())
    event = threading.Event()
    event.set()
    with pytest.raises(tts_mod.TtsError, match="voice-over planning cancelled"):
        tts_mod.plan(
            _edl([10.0]), "hello there.",
            cache=Cache(tmp_path / "cache"), tts=stub,
            settings=tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub"),
            cancel_event=event,
        )
    assert stub.calls == []


def test_plan_truncated_audio_raises(tmp_path: Path):
    """A chunk whose wav carries no playable audio must fail, not pass silently."""
    stub = _StubTTS(b"\x00" * 1200)  # >= 1000 bytes so the cache path accepts it
    with pytest.raises(tts_mod.TtsError, match="empty or truncated audio"):
        tts_mod.plan(
            _edl([10.0]), "hello there.",
            cache=Cache(tmp_path / "cache"), tts=stub,
            settings=tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub"),
        )


def test_pasted_script_never_calls_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Narration planning is pure TTS: the LLM must not be touched."""
    from reelforge.engine import llm as llm_mod

    def _boom(*args, **kwargs):
        raise AssertionError("LLM must not be called for narration planning")

    monkeypatch.setattr(llm_mod.LLM, "json", _boom)
    stub = _StubTTS(_make_wav())
    plan_ = tts_mod.plan(
        _edl([10.0, 5.0]), "Hello world. How are you?",
        cache=Cache(tmp_path / "cache"), tts=stub,
        settings=tts_mod.TtsSettings(base_url="http://127.0.0.1:1", model="stub"),
    )
    assert plan_.ok


# ---------------------------------------------------------------------------
# endpoint probing / classification (RF-14 pts 2-3)
# ---------------------------------------------------------------------------

def test_probe_endpoint_catalog_only_sanitized():
    calls: list = []

    def opener(req, timeout=None):
        calls.append(req)
        if req.full_url.endswith("/health"):
            return _FakeResp(b'{"status": "ok", "token": "xyz"}', "application/json")
        raise _http_error(404)

    report = tt.probe_endpoint("http://127.0.0.1:9", opener=opener, timeout=1)
    assert report.provider == tt.CATALOG_ONLY
    assert report.reachable is True
    health = next(r for r in report.routes if r.route == "/health")
    assert health.schema == ("status", "token")
    assert health.preview == ""  # JSON bodies are summarized, never raw
    dumped = json.dumps(report.as_dict())
    assert "xyz" not in dumped  # no credential material in the report


def test_probe_endpoint_native_path_only():
    def opener(req, timeout=None):
        if req.method == "POST":
            return _FakeResp(b'{"path": "/srv/ming/out.wav"}', "application/json")
        raise _http_error(404)

    report = tt.probe_endpoint("http://127.0.0.1:9", opener=opener,
                              timeout=1, probe_synthesis=True)
    assert report.provider == tt.NATIVE_PATH_ONLY
    assert any("server-local path" in n for n in report.notes)


def test_probe_endpoint_audio_verified():
    def opener(req, timeout=None):
        if req.method == "POST":
            return _FakeResp(_make_wav(), "audio/wav")
        raise _http_error(404)

    report = tt.probe_endpoint("http://127.0.0.1:9", opener=opener,
                              timeout=1, probe_synthesis=True)
    assert report.provider == tt.AUDIO_BYTES_VERIFIED


def test_probe_endpoint_unreachable():
    def opener(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    report = tt.probe_endpoint("http://127.0.0.1:9", opener=opener, timeout=1)
    assert report.provider == tt.UNREACHABLE
    assert report.reachable is False


def test_probe_endpoint_not_configured():
    report = tt.probe_endpoint("", timeout=1)
    assert report.provider == tt.NOT_CONFIGURED


# ---------------------------------------------------------------------------
# config layering: allow_remote_ref
# ---------------------------------------------------------------------------

def test_load_tts_config_allow_remote_ref(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = tmp_path / "tts.json"
    cfg.write_text(json.dumps({"base_url": "http://127.0.0.1:8000",
                               "allow_remote_ref": True}))
    monkeypatch.delenv("REELFORGE_TTS_ALLOW_REMOTE_REF", raising=False)
    settings = tts_mod.load_tts_config(cfg)
    assert settings.allow_remote_ref is True

    monkeypatch.setenv("REELFORGE_TTS_ALLOW_REMOTE_REF", "0")
    settings = tts_mod.load_tts_config(cfg)
    assert settings.allow_remote_ref is False  # env wins over file

    monkeypatch.delenv("REELFORGE_TTS_ALLOW_REMOTE_REF")
    missing = tmp_path / "absent.json"
    assert tts_mod.load_tts_config(missing).allow_remote_ref is False


def test_encode_ref_audio_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"")
    with pytest.raises(tts_mod.TtsError, match="is empty"):
        tts_mod.encode_ref_audio(ref)

    ref.write_bytes(_make_wav())
    monkeypatch.setattr(tts_mod, "MAX_REF_BYTES", 10)
    with pytest.raises(tts_mod.TtsError, match="too large"):
        tts_mod.encode_ref_audio(ref)

    assert tts_mod.encode_ref_audio("https://example.com/ref.wav") == "https://example.com/ref.wav"


# ---------------------------------------------------------------------------
# doctor reporting (existing pathway, no new UI)
# ---------------------------------------------------------------------------

def test_doctor_check_tts_reports_capability(monkeypatch: pytest.MonkeyPatch):
    from reelforge import doctor

    def _fake_urlopen(req, timeout=None):
        payload = json.dumps({"data": [{"id": "ming"}]}).encode()
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    # no endpoint configured
    monkeypatch.setattr(tts_mod, "load_tts_config",
                        lambda path=None: tts_mod.TtsSettings(base_url=""))
    check = doctor.check_tts()
    assert check.status == doctor.MISSING

    # remote endpoint with a cloning reference → withheld note
    settings = tts_mod.TtsSettings(
        base_url="http://192.0.2.10:8000", api_key="k",
        ref_audio=Path("ref.wav"),
    )
    monkeypatch.setattr(tts_mod, "load_tts_config", lambda path=None: settings)
    check = doctor.check_tts()
    assert check.status == doctor.OK
    assert "cloning withheld" in check.detail
    assert check.extra["provider"] == tt.OPENAI_UNVERIFIED

    # loopback endpoint → cloning on
    settings = tts_mod.TtsSettings(
        base_url="http://127.0.0.1:8000", ref_audio=Path("ref.wav"),
    )
    monkeypatch.setattr(tts_mod, "load_tts_config", lambda path=None: settings)
    check = doctor.check_tts()
    assert "cloning on" in check.detail