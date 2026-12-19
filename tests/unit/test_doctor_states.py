"""RF-04: truthful readiness states.

The doctor must distinguish "the executable exists" from "the tested
operation works". A feature whose required asset is absent but which can
bootstrap it on first use is UNVERIFIED — never a false ``ok``. All tests
here are mocked: no real HF tokens, no gated weights, no heavy packages.
"""

from __future__ import annotations

from reelforge import doctor as d


def _fake_modules(present: set[str]):
    def fake(name: str) -> bool:
        return name in present

    return fake


def _by_key(checks, key):
    return next(c for c in checks if c.key == key)


# --- align -----------------------------------------------------------------

def test_align_unverified_when_model_not_cached(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"torch", "transformers", "soundfile"}))
    monkeypatch.setattr(d, "_hf_model_present", lambda repo: False)
    align = _by_key(d.check_asr(), "align")
    assert align.status == d.UNVERIFIED
    assert "not cached" in align.detail


def test_align_ok_when_model_cached(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"torch", "transformers", "soundfile"}))
    monkeypatch.setattr(d, "_hf_model_present", lambda repo: True)
    align = _by_key(d.check_asr(), "align")
    assert align.status == d.OK
    assert "cached" in align.detail


def test_align_degraded_when_stack_incomplete(monkeypatch):
    # no torch -> forced alignment impossible; ASR timestamps remain
    monkeypatch.setattr(d, "_module", _fake_modules({"transformers", "soundfile"}))
    align = _by_key(d.check_asr(), "align")
    assert align.status == d.DEGRADED
    assert "torch" in align.detail


# --- reframe ----------------------------------------------------------------

def test_reframe_unverified_without_weights(monkeypatch):
    import reelforge.engine.reframe as reframe_mod

    monkeypatch.setattr(d, "_module", _fake_modules({"ultralytics"}))
    monkeypatch.setattr(reframe_mod, "yolo_weights_present", lambda *a, **k: False)
    r = _by_key(d.check_asr(), "reframe")
    assert r.status == d.UNVERIFIED
    # RF-04: actionable reasons, but no private paths in doctor output
    from reelforge import config

    assert str(config.user_data_dir()) not in r.detail


def test_reframe_ok_with_weights(monkeypatch):
    import reelforge.engine.reframe as reframe_mod

    monkeypatch.setattr(d, "_module", _fake_modules({"ultralytics"}))
    monkeypatch.setattr(reframe_mod, "yolo_weights_present", lambda *a, **k: True)
    r = _by_key(d.check_asr(), "reframe")
    assert r.status == d.OK
    assert reframe_mod.DEFAULT_WEIGHTS_FILENAME in r.detail


def test_reframe_missing_without_ultralytics(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules(set()))
    r = _by_key(d.check_asr(), "reframe")
    assert r.status == d.MISSING
    assert "reelforge[reframe]" in r.hint


# --- clean (DeepFilterNet) ----------------------------------------------------

def test_clean_unverified_without_model_assets(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"df.enhance"}))
    monkeypatch.setattr(d, "_df_models_present", lambda: False)
    c = _by_key(d.check_asr(), "clean")
    assert c.status == d.UNVERIFIED
    assert "no model assets" in c.detail


def test_clean_ok_with_model_assets(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"df.enhance"}))
    monkeypatch.setattr(d, "_df_models_present", lambda: True)
    c = _by_key(d.check_asr(), "clean")
    assert c.status == d.OK
    assert "model assets present" in c.detail


def test_clean_missing_without_package(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules(set()))
    c = _by_key(d.check_asr(), "clean")
    assert c.status == d.MISSING
    assert "reelforge[clean]" in c.hint


# --- diarize (gated pyannote weights) -----------------------------------------

def test_diarize_ok_with_token(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"whisperx"}))
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    c = _by_key(d.check_asr(), "diarize")
    assert c.status == d.OK


def test_diarize_degraded_without_token(monkeypatch):
    monkeypatch.setattr(d, "_module", _fake_modules({"whisperx"}))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    c = _by_key(d.check_asr(), "diarize")
    assert c.status == d.DEGRADED
    assert "HF_TOKEN" in c.detail
    # the gated-model reason must be actionable
    assert "speaker-diarization-3.1" in c.detail


# --- report rendering ----------------------------------------------------------

def test_format_report_renders_unverified():
    data = {
        "python": "3.13.1",
        "platform": "test",
        "frozen": False,
        "ready": True,
        "blocking": [],
        "checks": [
            {
                "key": "reframe",
                "label": "auto-reframe (YOLO)",
                "status": d.UNVERIFIED,
                "detail": "weights not cached",
                "hint": "",
                "extra": {},
            }
        ],
        "build": {},
        "workflows": {},
    }
    out = d.format_report(data)
    assert "UNVT" in out
    assert "auto-reframe" in out


def test_unverified_does_not_block_workflows(tmp_path, monkeypatch):
    checks = [d.Check(k, d.OK, "stub") for k in ("ffmpeg", "ffprobe", "libass", "asr", "llm")]
    monkeypatch.setattr(d, "check_ffmpeg", lambda: checks[:3])
    monkeypatch.setattr(d, "check_asr", lambda: checks[3:5])
    monkeypatch.setattr(d, "check_llm", lambda: d.Check("llm", d.OK, "stub"))
    monkeypatch.setattr(d, "check_tts", lambda: d.Check("tts", d.OK, "stub"))
    monkeypatch.setattr(d, "check_hyperframes", lambda: d.Check("hyperframes", d.OK, "stub"))
    monkeypatch.setattr(d, "check_ui", lambda: [])
    monkeypatch.setattr(d, "check_disk", lambda w=None: d.Check("disk", d.UNVERIFIED, "stub"))
    wf = d.report(work_dir=tmp_path)["workflows"]
    # UNVERIFIED bootstraps on first use: it is not a blocker, and it is not
    # silently promoted to "degraded" either — the workflow stays ready.
    assert wf["motion_render"]["ready"] is True
    assert "disk" not in wf["motion_render"]["degraded"]
    assert wf["motion_render"]["missing"] == []
