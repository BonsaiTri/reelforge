"""RF-08 — hardware encoder selection. Fully offline: the `-encoders`
listing and every capability probe encode are stubbed, so no GPU or driver
is needed. The tests pin the SPEC rules:

* a listing is not a capability test — only a probed-working encoder is
  selected;
* explicit hardware failure is a readable error (or a recorded software
  fallback), never a silent substitution;
* software CRF is never passed verbatim to hardware encoders;
* probe results are cached and reused on unchanged machines.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from reelforge.engine import encoders as enc
from reelforge.engine.cache import Cache


def _ok() -> dict:
    return {"ok": True, "seconds": 0.1, "rc": 0, "detail": ""}


def _bad(detail: str = "stub probe failure") -> dict:
    return {"ok": False, "seconds": 0.1, "rc": 1, "detail": detail}


# ------------------------------------------------------------------ software

def test_software_mode_never_probes(monkeypatch):
    """`software` is libx264 with no probing at all."""
    def boom(*a, **k):
        raise AssertionError("software mode must not probe or list encoders")

    monkeypatch.setattr(enc, "available_encoders", boom)
    monkeypatch.setattr(enc, "probe_cached", boom)
    choice = enc.select_encoder("software")
    assert choice.name == enc.SOFTWARE_ENCODER
    assert choice.kind == "software"
    assert not choice.is_hardware


def test_unknown_mode_raises_readable_error():
    with pytest.raises(enc.EncoderUnavailableError) as exc:
        enc.select_encoder("h264_magic")
    msg = str(exc.value)
    assert "h264_magic" in msg
    assert "software" in msg and "auto" in msg  # actionable: what IS valid


# ------------------------------------------------------------- platform order

def test_candidate_order_is_platform_deterministic():
    assert enc.candidates_for_platform("Windows") == ("h264_nvenc", "h264_amf", "h264_qsv")
    assert enc.candidates_for_platform("Darwin") == ("h264_videotoolbox",)
    assert enc.candidates_for_platform("Linux") == ("h264_vaapi", "h264_nvenc", "h264_qsv", "h264_amf")


# ---------------------------------------------------------------------- auto

def test_auto_selects_first_probed_working_candidate(monkeypatch):
    probed: list[str] = []

    monkeypatch.setattr(enc, "available_encoders",
                        lambda **k: frozenset({"h264_nvenc", "h264_amf", "h264_qsv"}))
    monkeypatch.setattr(enc, "candidates_for_platform",
                        lambda os_name=None: ("h264_nvenc", "h264_amf"))

    def fake_probe(cache, name, **k):
        probed.append(name)
        return _bad() if name == "h264_nvenc" else _ok()

    monkeypatch.setattr(enc, "probe_cached", fake_probe)
    choice = enc.select_encoder("auto", hw_fallback=True)
    assert choice.name == "h264_amf"
    assert choice.kind == "hardware"
    assert choice.approximate_quality  # hw quality mapping is an approximation
    assert probed == ["h264_nvenc", "h264_amf"]  # probed in platform order


def test_auto_skips_encoders_missing_from_the_build(monkeypatch):
    probed: list[str] = []
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_amf"}))
    monkeypatch.setattr(enc, "candidates_for_platform",
                        lambda os_name=None: ("h264_nvenc", "h264_amf"))

    def fake_probe(cache, name, **k):
        probed.append(name)
        return _ok()

    monkeypatch.setattr(enc, "probe_cached", fake_probe)
    choice = enc.select_encoder("auto")
    assert choice.name == "h264_amf"
    assert probed == ["h264_amf"]  # nvenc isn't listed → never probed


def test_auto_falls_back_to_software_when_nothing_probes(monkeypatch):
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_nvenc"}))
    monkeypatch.setattr(enc, "candidates_for_platform",
                        lambda os_name=None: ("h264_nvenc",))
    monkeypatch.setattr(enc, "probe_cached", lambda cache, name, **k: _bad())
    choice = enc.select_encoder("auto")
    assert choice.name == enc.SOFTWARE_ENCODER
    assert choice.kind == "software"
    assert not choice.approximate_quality
    assert "fallback" in choice.reason


# ------------------------------------------------------- explicit hardware

def test_explicit_encoder_missing_from_build_raises_readable_error(monkeypatch):
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_amf"}))
    with pytest.raises(enc.EncoderUnavailableError) as exc:
        enc.select_encoder("h264_nvenc")
    msg = str(exc.value)
    assert "h264_nvenc" in msg
    assert "unavailable" in msg
    # actionable guidance, and no silent substitution claim
    assert "encoder_hw_fallback" in msg


def test_explicit_encoder_missing_falls_back_when_configured(monkeypatch):
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_amf"}))
    choice = enc.select_encoder("h264_nvenc", hw_fallback=True)
    assert choice.name == enc.SOFTWARE_ENCODER
    assert choice.kind == "software"
    assert "h264_nvenc unavailable" in choice.reason
    assert "encoder_hw_fallback" in choice.reason


def test_explicit_encoder_probe_failure_raises(monkeypatch):
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_nvenc"}))
    monkeypatch.setattr(enc, "probe_cached", lambda cache, name, **k: _bad("driver init failed"))
    with pytest.raises(enc.EncoderUnavailableError) as exc:
        enc.select_encoder("h264_nvenc")
    assert "driver init failed" in str(exc.value)  # WHY, not just which


def test_explicit_encoder_probe_failure_falls_back_when_configured(monkeypatch):
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_nvenc"}))
    monkeypatch.setattr(enc, "probe_cached", lambda cache, name, **k: _bad("driver init failed"))
    choice = enc.select_encoder("h264_nvenc", hw_fallback=True)
    assert choice.name == enc.SOFTWARE_ENCODER
    assert "driver init failed" in choice.reason


# ------------------------------------------------------------ probe caching

def test_probe_cached_reuses_result_and_reprobes_on_change(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    calls: list[str] = []

    def fake_probe(name, **k):
        calls.append(name)
        return _ok()

    monkeypatch.setattr(enc, "probe_encoder", fake_probe)

    first = enc.probe_cached(cache, "h264_nvenc")
    assert first["ok"]
    second = enc.probe_cached(cache, "h264_nvenc")
    assert second == first
    assert calls == ["h264_nvenc"]  # unchanged machine → cached, no re-probe

    # corrupt the record → next call re-probes instead of trusting garbage
    d = cache.dir_for("encoder-probe", {"bin": cache.fingerprint(enc.ff.ffmpeg_bin()),
                                        "name": "h264_nvenc", "v": enc.PROBE_SCHEMA_VERSION})
    (d / "result.json").write_text("{not json", encoding="utf-8")
    third = enc.probe_cached(cache, "h264_nvenc")
    assert third["ok"]
    assert calls == ["h264_nvenc", "h264_nvenc"]


def test_probe_result_is_written_as_json(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    monkeypatch.setattr(enc, "probe_encoder", lambda name, **k: _ok())
    enc.probe_cached(cache, "h264_amf")
    d = cache.dir_for("encoder-probe", {"bin": cache.fingerprint(enc.ff.ffmpeg_bin()),
                                        "name": "h264_amf", "v": enc.PROBE_SCHEMA_VERSION})
    stored = json.loads((d / "result.json").read_text(encoding="utf-8"))
    assert stored == _ok()


# ---------------------------------------------------------- rate control map

def test_software_crf_passed_verbatim():
    choice = enc.EncoderChoice(enc.SOFTWARE_ENCODER, "software", "test")
    args = enc.encode_args(choice, crf=18, preset="veryfast")
    assert args == ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-pix_fmt", "yuv420p"]


def test_nvenc_maps_crf_to_cq_and_preset_to_p_scale():
    choice = enc.EncoderChoice("h264_nvenc", "hardware", "test")
    args = enc.encode_args(choice, crf=20, preset="medium")
    assert "-rc" in args and args[args.index("-rc") + 1] == "vbr"
    assert args[args.index("-cq") + 1] == "20"
    assert args[args.index("-preset") + 1] == "p4"


def test_amf_qp_clamped_to_0_51():
    choice = enc.EncoderChoice("h264_amf", "hardware", "test")
    assert enc.encode_args(choice, crf=80, preset="veryfast")[
        enc.encode_args(choice, crf=80, preset="veryfast").index("-qp") + 1] == "51"
    low = enc.encode_args(choice, crf=-5, preset="veryfast")
    assert low[low.index("-qp") + 1] == "0"


def test_unknown_encoder_raises():
    choice = enc.EncoderChoice("h264_mystery", "hardware", "test")
    with pytest.raises(enc.EncoderUnavailableError):
        enc.encode_args(choice, crf=18, preset="veryfast")


# ------------------------------------------------- settings entry point

@pytest.mark.parametrize("system, expected_auto", [
    ("Windows", "h264_nvenc"), ("Linux", "h264_nvenc"), ("Darwin", "libx264"),
])
def test_resolve_for_settings_uses_settings_fields(monkeypatch, system, expected_auto):
    # An NVENC-only build has no eligible automatic candidate on macOS.
    monkeypatch.setattr(enc.platform, "system", lambda: system)
    monkeypatch.setattr(enc, "available_encoders", lambda **k: frozenset({"h264_nvenc"}))
    monkeypatch.setattr(enc, "probe_cached", lambda cache, name, **k: _ok())

    s = SimpleNamespace(encoder_mode="h264_nvenc", encoder_hw_fallback=False)
    choice = enc.resolve_for_settings(s)
    assert choice.name == "h264_nvenc"
    assert choice.kind == "hardware"

    s_auto = SimpleNamespace(encoder_mode="auto", encoder_hw_fallback=True)
    choice = enc.resolve_for_settings(s_auto)
    assert choice.name == expected_auto


def test_feature_settings_defaults_to_software():
    """The config layer defaults to software; hardware is opt-in."""
    from reelforge.config import FeatureSettings

    s = FeatureSettings.from_env()
    assert s.encoder_mode == "software"
    assert s.encoder_hw_fallback is False


# ------------------------------------------------------------- CLI wiring

def test_cli_exposes_encoder_flags_and_settings_maps_them():
    from reelforge import cli
    from reelforge.commands import _settings

    parser = cli.build_parser()
    args = parser.parse_args(
        ["run", "input.mp4", "--encoder", "auto", "--encoder-hw-fallback"])
    assert args.encoder == "auto"
    assert args.encoder_hw_fallback is True

    s = _settings(args)
    assert s.encoder_mode == "auto"
    assert s.encoder_hw_fallback is True

    # not given → env/settings-file layer wins (defaults here)
    args2 = parser.parse_args(["run", "input.mp4"])
    assert args2.encoder is None
    s2 = _settings(args2)
    assert s2.encoder_mode == "software"
    assert s2.encoder_hw_fallback is False


def test_encoder_unavailable_error_is_a_cli_engine_error():
    """A failed explicit encoder prints an actionable message, no traceback."""
    from reelforge import cli

    assert "EncoderUnavailableError" in cli.ENGINE_ERRORS


# ------------------------------------------------------- pipeline wiring

def test_render_passes_encoder_through_to_render_edl(monkeypatch, tmp_path):
    """pipeline._render must hand the resolved choice to render_edl."""
    from reelforge import pipeline

    captured: dict = {}

    def fake_render_edl(**kwargs):
        captured.update(kwargs)
        return {"size": [1920, 1080], "duration": 1.0, "audio": []}

    monkeypatch.setattr(pipeline.render_mod, "render_edl", fake_render_edl)

    choice = enc.EncoderChoice("h264_nvenc", "hardware", "test choice")
    edl = SimpleNamespace(clips=[])
    cancel = pipeline.CancelController()
    pipeline._render(
        source=tmp_path / "src.mp4",
        edl=edl,
        out=tmp_path / "out.mp4",
        cache=Cache(tmp_path / "cache"),
        aspect="source",
        tracks=None,
        crf=18,
        preview=False,
        log=lambda *a, **k: None,
        cancel=cancel,
        encoder=choice,
    )
    assert captured["encoder"] is choice


def test_finish_records_encoder_choice_in_job_detail(monkeypatch, tmp_path):
    """_finish writes the encoder provenance into the job manifest."""
    from reelforge import pipeline

    recorded: dict = {}

    class FakeJob:
        edl = None

        def stage_done(self, name):
            pass

        def detail(self, key, value):
            recorded[key] = value

    monkeypatch.setattr(pipeline, "_render",
                        lambda *a, **k: {"size": [1920, 1080], "duration": 1.0, "audio": []})
    monkeypatch.setattr(pipeline, "_default_edl_path", lambda out: tmp_path / "x.edl.json")

    edl = SimpleNamespace(
        clips=[], duration=1.0,
        save=lambda p: None,
        output={}, source={},
    )
    job = FakeJob()
    choice = enc.EncoderChoice("h264_amf", "hardware", "test provenance")

    # _finish does EDL save → dry-run check → subtitles → render; drive it
    # with the minimum viable inputs and stub the heavy helpers.
    monkeypatch.setattr(pipeline, "jobs", SimpleNamespace(check_disk_space=lambda p: None))
    try:
        pipeline._finish(
            edl, job,
            out=tmp_path / "out.mp4",
            source=tmp_path / "src.mp4",
            aspect="source",
            style=None,
            out_w=1920, out_h=1080,
            transcript=None,
            cache=Cache(tmp_path / "cache"),
            crf=18,
            no_captions=True,
            dry_run=False,
            quiet=True,
            log=lambda *a, **k: None,
            cancel=pipeline.CancelController(),
            encoder=choice,
        )
    except Exception:
        # _finish has many downstream stages; the encoder detail is recorded
        # BEFORE the render call, so it must exist even if later stages fail.
        pass
    assert recorded.get("encoder") == {
        "name": "h264_amf", "kind": "hardware", "reason": "test provenance",
    }
