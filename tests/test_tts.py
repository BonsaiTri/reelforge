"""Offline tests for the TTS voice-over engine (engine/tts.py + render._tts_graph).

No real TTS server: synthesis is stubbed with a tiny fake WAV writer, so the
suite stays offline like the rest of the suite.
"""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest

from reelforge.edl import Clip, Edl
from reelforge.engine import tts as tts_mod
from reelforge.engine.cache import Cache
from reelforge.engine.tts import (
    TTS,
    TtsError,
    TtsSettings,
    assign_script,
    encode_ref_audio,
    plan,
    split_sentences,
    tts_settings,
    wav_duration,
)


def _fake_wav(path: Path, seconds: float = 1.0, rate: int = 48000) -> Path:
    """A valid tiny PCM WAV large enough to count as real synthesis."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(int(rate * seconds)):
            frames += struct.pack("<h", int(3000 * (i % 7) / 7 - 3))
        wf.writeframes(bytes(frames))
    return path


def _edl(clips: list[tuple[float, float]]) -> Edl:
    return Edl(
        source={"path": "/tmp/never.mp4", "width": 1920, "height": 1080, "duration": 10.0, "fps": 30.0},
        clips=tuple(Clip(start=s, end=e) for s, e in clips),
        output={"aspect": "16:9"},
    )


def _stub_tts(monkeypatch, tmp_path: Path, calls: list):
    def fake_synthesize(self, text, out, *, cancel_event=None):
        calls.append(text)
        return _fake_wav(Path(out), seconds=1.0)

    monkeypatch.setattr(TTS, "synthesize", fake_synthesize)
    return TTS(TtsSettings(base_url="http://127.0.0.1:1/v1"))


# --------------------------------------------------------------------------
# script splitting
# --------------------------------------------------------------------------

def test_split_sentences_english():
    assert split_sentences("One two. Three four!") == ["One two.", "Three four!"]


def test_split_sentences_newlines_and_punctuation():
    out = split_sentences("Alpha.\nBeta? gamma; delta\nepsilon.")
    assert out == ["Alpha.", "Beta?", "gamma;", "delta", "epsilon."]


def test_split_sentences_cjk():
    out = split_sentences("你好。世界！再试。")
    assert out == ["你好。", "世界！", "再试。"]


def test_split_sentences_drops_fragments():
    # the one-character fragment "d" is dropped
    out = split_sentences("a b c . d")
    assert out == ["a b c ."]
    assert "d" not in out
    # a lone "." is not a sentence
    assert "." not in split_sentences("ok. . fine.")


# --------------------------------------------------------------------------
# script placement
# --------------------------------------------------------------------------

def test_assign_script_distributes_in_order():
    edl = _edl([(0, 0.5), (0.5, 2.5)])
    # 0.5s clip at 16 chars/s takes ~8 chars: "One two." (8)
    chunks = assign_script(edl, ["One two.", "Three four."])
    assert chunks == [["One two."], ["Three four."]]


def test_assign_script_short_script_leaves_tail_silent():
    edl = _edl([(0, 10), (10, 20)])
    chunks = assign_script(edl, ["Only one line."])
    assert len(chunks) == 1


def test_assign_script_long_script_spills_into_last_clip():
    edl = _edl([(0, 1.0)])
    chunks = assign_script(edl, ["aa.", "bb.", "cc.", "dd."])
    assert len(chunks) == 1 and len(chunks[0]) == 4


# --------------------------------------------------------------------------
# plan(): synthesis + placement + cache
# --------------------------------------------------------------------------

def test_bundled_voice_is_detected_and_speaks_without_endpoint(monkeypatch, tmp_path):
    from reelforge import doctor, local_pack
    from reelforge.engine import tts as engine

    root = tmp_path / 'local' / 'ming'
    monkeypatch.setenv('REELFORGE_LOCAL_PACK', str(root.parent))
    monkeypatch.delenv('REELFORGE_LOCAL_MING_PORT', raising=False)
    monkeypatch.setattr(engine, 'load_tts_config', lambda: TtsSettings())
    for path in [local_pack.speech_python(root), root/'server.py', root/'src/ming_tts.py',
                 root/'model/model.safetensors', root/'model/campplus.onnx', root/'model/config.json']:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.touch()
    calls = []
    monkeypatch.setattr(local_pack.speech, 'start', lambda _: (calls.append('start') or (12345, 'private')))
    check = doctor.check_tts()
    assert check.status == doctor.OK and 'on demand' in check.detail and not calls
    assert 'private' not in str(check.as_dict())

    def synth(self, text, out, **kwargs):
        calls.append((text, kwargs['reference'], kwargs['ref_text']))
        return _fake_wav(out)

    monkeypatch.setattr(engine.LocalMingTTS, 'synthesize', synth)
    ref = tmp_path / 'reference.wav'
    ref.write_bytes(b'voice')
    cache = Cache(tmp_path / 'work')
    for _ in range(2):
        result = plan(_edl([(0, 3)]), 'Hello.', cache=cache,
                      settings=TtsSettings(ref_audio=ref, ref_text='Example'))
        assert result.tracks[0].duration == 1.0
    assert calls == ['start', ('Hello.', b'voice', 'Example')]
    (root/'model/campplus.onnx').unlink()
    assert doctor.check_tts().status != doctor.OK


def test_plan_places_segments_and_caches(monkeypatch, tmp_path: Path):
    cache = Cache(tmp_path / "work")
    calls: list[str] = []
    tts = _stub_tts(monkeypatch, tmp_path, calls)
    edl = _edl([(0, 0.5), (0.5, 2.5)])

    p1 = plan(edl, "One two. Three four.", cache=cache, tts=tts)
    assert len(p1.tracks) == 2
    assert p1.tracks[0].offset == 0.0
    assert p1.tracks[1].offset == pytest.approx(0.5)
    assert all(t.wav.is_file() for t in p1.tracks)
    assert len(calls) == 2

    # Second plan with the same script: served from cache, no new synthesis.
    p2 = plan(edl, "One two. Three four.", cache=cache, tts=tts)
    assert len(calls) == 2
    assert [t.wav for t in p1.tracks] == [t.wav for t in p2.tracks]

    # A different script re-synthesizes.
    plan(edl, "Something else entirely. New words here.", cache=cache, tts=tts)
    assert len(calls) == 4


def test_plan_rejects_empty_script(monkeypatch, tmp_path: Path):
    cache = Cache(tmp_path / "work")
    tts = _stub_tts(monkeypatch, tmp_path, [])
    with pytest.raises(TtsError):
        plan(_edl([(0, 1)]), "   \n  ", cache=cache, tts=tts)


def test_tts_settings_default_no_endpoint(tmp_path: Path, monkeypatch):
    """With no tts.json and no env, the config layer yields no endpoint."""
    monkeypatch.setattr(tts_mod, "TTS_CONFIG_PATH", tmp_path / "absent.json")
    for var in ("REELFORGE_TTS_URL", "REELFORGE_TTS_REF"):
        monkeypatch.delenv(var, raising=False)
    s = tts_settings()
    assert s.base_url == ""


# --------------------------------------------------------------------------
# settings layering + reference encoding
# --------------------------------------------------------------------------

def test_tts_settings_layering(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "tts.json"
    cfg.write_text(
        '{"base_url": "http://from-file:1", "model": "m-file", "voice": "v-file"}',
        encoding="utf-8",
    )
    monkeypatch.delenv("REELFORGE_TTS_URL", raising=False)
    s = tts_settings(config_path=cfg)
    assert s.base_url == "http://from-file:1"
    assert s.model == "m-file"
    assert s.voice == "v-file"

    # env wins over the file
    monkeypatch.setenv("REELFORGE_TTS_URL", "http://from-env:2")
    s = tts_settings(config_path=cfg)
    assert s.base_url == "http://from-env:2"

    # per-job overrides win over everything
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"fake")
    s = tts_settings(base_url="http://job:3", ref_audio=ref, config_path=cfg)
    assert s.base_url == "http://job:3"
    assert s.ref_audio == ref
    assert s.voice == "v-file"  # untouched fields fall through


def test_tts_settings_env_ref(tmp_path: Path, monkeypatch):
    ref = tmp_path / "clone.wav"
    ref.write_bytes(b"fake")
    monkeypatch.setenv("REELFORGE_TTS_URL", "http://env:9")
    monkeypatch.setenv("REELFORGE_TTS_REF", str(ref))
    s = tts_settings()
    assert s.base_url == "http://env:9"
    assert s.ref_audio == ref


def test_encode_ref_audio_local_and_url(tmp_path: Path):
    p = tmp_path / "ref.wav"
    p.write_bytes(b"abcd")
    out = encode_ref_audio(p)
    assert out.startswith("data:audio/wav;base64,")
    assert "YWJjZA" in out  # base64 of "abcd"

    url = "http://127.0.0.1:1/ref.wav"
    assert encode_ref_audio(url) == url
    assert encode_ref_audio("data:audio/mp3;base64,xx") == "data:audio/mp3;base64,xx"

    with pytest.raises(TtsError):
        encode_ref_audio(tmp_path / "missing.wav")


def test_fingerprint_changes_with_material():
    a = TtsSettings(base_url="http://x:1", model="m", voice="v")
    b = TtsSettings(base_url="http://x:1/", model="m", voice="v")
    assert a.fingerprint() == b.fingerprint()  # trailing slash is not material
    c = TtsSettings(base_url="http://x:1", model="m", voice="other")
    assert c.fingerprint() != a.fingerprint()


# --------------------------------------------------------------------------
# wav_duration
# --------------------------------------------------------------------------

def test_wav_duration(tmp_path: Path):
    p = _fake_wav(tmp_path / "d.wav", seconds=2.0)
    assert wav_duration(p) == pytest.approx(2.0, abs=0.2)
    assert wav_duration(tmp_path / "nope.wav") == 0.0


# --------------------------------------------------------------------------
# render._tts_graph
# --------------------------------------------------------------------------

def test_tts_graph_duck_single_segment():
    from reelforge.engine.render import _tts_graph

    chains, audio = _tts_graph([(0.5, Path("/x/a.wav"))], 1, vo_mode="duck", vo_vol=1.0, lufs=-14.0)
    assert chains[0] == "[1:a]adelay=500,aresample=48000,volume=1[vo0]"
    assert "[0:a][vo0]sidechaincompress=" in chains[1]
    assert chains[1].endswith("[ducked]")
    assert chains[2] == "[ducked][vo0]amix=inputs=2:normalize=0[mix]"
    assert chains[3].startswith("[mix]loudnorm=I=-14.0")
    assert audio == "[afout]"


def test_tts_graph_duck_multi_segment():
    from reelforge.engine.render import _tts_graph

    chains, audio = _tts_graph(
        [(0.0, Path("/x/a.wav")), (2.0, Path("/x/b.wav"))],
        2, vo_mode="duck", vo_vol=0.8, lufs=None,
    )
    assert chains[0].startswith("[2:a]adelay=0")
    assert chains[1].startswith("[3:a]adelay=2000")
    assert "[vo0][vo1]amix=inputs=2:normalize=0[trig]" in chains
    assert any(c.startswith("[0:a][trig]sidechaincompress=") for c in chains)
    assert "[ducked][vo0][vo1]amix=inputs=3:normalize=0[mix]" in chains
    assert audio == "[mix]"


def test_tts_graph_mix_and_replace():
    from reelforge.engine.render import _tts_graph

    chains, audio = _tts_graph([(1.0, Path("/x/a.wav"))], 1, vo_mode="mix", vo_vol=1.0, lufs=None)
    assert "[0:a][vo0]amix=inputs=2:normalize=0[mix]" in chains
    assert audio == "[mix]"

    chains, audio = _tts_graph([(1.0, Path("/x/a.wav"))], 1, vo_mode="replace", vo_vol=1.0, lufs=None)
    assert chains[-1].endswith("[mix]")
    assert "amix" not in " ".join(chains)

    chains, audio = _tts_graph(
        [(0.0, Path("/x/a.wav")), (3.0, Path("/x/b.wav"))],
        1, vo_mode="replace", vo_vol=1.0, lufs=None,
    )
    assert "[vo0][vo1]amix=inputs=2:normalize=0[mix]" in chains


def test_tts_graph_rejects_unknown_mode():
    from reelforge.engine.render import _tts_graph

    with pytest.raises(ValueError):
        _tts_graph([(0.0, Path("/x/a.wav"))], 1, vo_mode="boom", vo_vol=1.0, lufs=None)


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------

def test_doctor_tts_missing_when_unconfigured(tmp_path: Path, monkeypatch):
    from reelforge import doctor

    for var in ("REELFORGE_TTS_URL",):
        monkeypatch.delenv(var, raising=False)
    checks = doctor.report(work_dir=tmp_path / "work")
    tts = [c for c in checks["checks"] if c["key"] == "tts"]
    assert len(tts) == 1
    assert tts[0]["status"] == "missing"
    # never blocking: the pipeline works without TTS
    assert "tts" not in checks["blocking"]
