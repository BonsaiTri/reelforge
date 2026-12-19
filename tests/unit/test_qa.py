"""QA gate (engine.qa) — offline: every subprocess seam is monkeypatched.

The seams are `_sh`, `_sh_bytes` and `_ffprobe` (module-level functions); the
checks and the verdict logic are pure Python. The One-Accent pixel check runs
for real against in-memory PIL images (numpy + Pillow are core deps).
"""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from reelforge import duration as dur_mod
from reelforge.engine import qa as qa_mod
from reelforge.engine import purity


# ------------------------------------------------------------------ fakes
def _proc(rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=rc,
                                       stdout=stdout, stderr=stderr)


# Canned loudnorm analysis output (print_format=json) — input_tp is the
# BS.1770 true-peak reading the true-peak check parses.
_LOUDNORM_JSON = ('{"input_i": "-14.1", "input_tp": "-2.1", "input_lra": "6.0", '
                  '"input_thresh": "-24.0", "target_offset": "0.1", '
                  '"output_i": "-14.0", "output_tp": "-2.0"}')
_LOUDNORM_JSON_HOT = ('{"input_i": "-12.0", "input_tp": "0.4", "input_lra": "6.0", '
                      '"input_thresh": "-24.0", "target_offset": "0.1", '
                      '"output_i": "-14.0", "output_tp": "-1.5"}')


def _is_loudnorm_json_cmd(cmd) -> bool:
    return any("print_format=json" in str(a) for a in cmd)


def _loudness_sh(i_lufs: str = "-14.0", *, hot_tp: bool = False):
    """Custom _sh dispatch: loudnorm-analysis commands get canned JSON,
    everything else gets a canned ebur128 integrated-loudness line."""
    def sh(cmd):
        if _is_loudnorm_json_cmd(cmd):
            return _proc(stderr=_LOUDNORM_JSON_HOT if hot_tp else _LOUDNORM_JSON)
        return _proc(stderr=f"I:         {i_lufs} LUFS")
    return sh


def _probed(**stream_over):
    streams = [
        {"codec_type": "video", "nb_frames": "900", "width": 1920,
         "height": 1080, "r_frame_rate": "30/1"},
        {"codec_type": "audio", "sample_rate": 48000, "channels": 2},
    ]
    for key, value in stream_over.items():
        if value is None:
            streams = [s for s in streams if s.get("codec_type") != key]
        else:
            for s in streams:
                if s.get("codec_type") == key:
                    s.update(value)
    return {"streams": streams, "format": {"duration": "30.0"}}


def _install(monkeypatch, *, probed=None, sh=None, sh_bytes=None):
    monkeypatch.setattr(qa_mod, "_ffprobe", lambda path: probed or _probed())
    monkeypatch.setattr(qa_mod, "_sh",
                        lambda cmd, **kw: sh(cmd) if sh else (_proc(stderr=_LOUDNORM_JSON)
                                          if _is_loudnorm_json_cmd(cmd) else _proc()))
    monkeypatch.setattr(qa_mod, "_sh_bytes",
                        lambda cmd, **kw: sh_bytes(cmd) if sh_bytes else _proc(stdout=b"\x00" * 100))


# ------------------------------------------------------------------ streams
def test_streams_container_overhead_does_not_false_fail(monkeypatch):
    """Format duration carries AAC priming (+0.07s); video stream duration is
    exact — the frames check must use the stream duration (real smoke render
    on 2025-12-08 test media: 2400 frames vs format-dur expectation 2404)."""
    _install(monkeypatch, probed={
        "streams": [
            {"codec_type": "video", "nb_frames": "2400", "width": 1920,
             "height": 1080, "r_frame_rate": "60/1", "duration": "40.000000"},
            {"codec_type": "audio", "sample_rate": 48000, "channels": 2,
             "duration": "40.068000"},
        ],
        "format": {"duration": "40.068000"},
    })
    checks = qa_mod.check_streams("v.mp4")
    frames = next(c for c in checks if c.name == "frames")
    assert frames.status == qa_mod.PASS, frames.detail


def test_streams_truncation_still_fails(monkeypatch):
    """A real truncation (1s missing: 1740 vs 1800 expected) must FAIL even
    with the 0.2% slack."""
    _install(monkeypatch, probed={
        "streams": [
            {"codec_type": "video", "nb_frames": "1740", "width": 1920,
             "height": 1080, "r_frame_rate": "60/1", "duration": "30.000000"},
            {"codec_type": "audio", "sample_rate": 48000, "channels": 2,
             "duration": "30.000000"},
        ],
        "format": {"duration": "30.000000"},
    })
    checks = qa_mod.check_streams("v.mp4")
    frames = next(c for c in checks if c.name == "frames")
    assert frames.status == qa_mod.FAIL


def test_streams_all_pass(monkeypatch):
    _install(monkeypatch)
    checks = qa_mod.check_streams("v.mp4", expect_dims=(1920, 1080))
    assert all(c.status == qa_mod.PASS for c in checks)
    assert {c.name for c in checks} == {"frames", "dims", "audio"}


def test_streams_missing_audio_fails(monkeypatch):
    _install(monkeypatch, probed=_probed(audio=None))
    checks = qa_mod.check_streams("v.mp4")
    assert any(c.status == qa_mod.FAIL and "audio" in c.detail for c in checks)


def test_streams_odd_sample_rate_warns(monkeypatch):
    _install(monkeypatch, probed=_probed(audio={"sample_rate": "22050", "channels": "1"}))
    checks = qa_mod.check_streams("v.mp4")
    audio = next(c for c in checks if c.name == "audio")
    assert audio.status == qa_mod.WARN


def test_streams_frame_count_mismatch_fails(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"nb_frames": "450"}))
    checks = qa_mod.check_streams("v.mp4")
    frames = next(c for c in checks if c.name == "frames")
    assert frames.status == qa_mod.FAIL


def test_streams_probe_failure_fails(monkeypatch):
    from reelforge.engine.ffmpeg import FFError
    monkeypatch.setattr(qa_mod, "_ffprobe", lambda path: (_ for _ in ()).throw(FFError("boom")))
    checks = qa_mod.check_streams("v.mp4")
    assert checks[0].status == qa_mod.FAIL


# ------------------------------------------------------------------ decode
def test_decode_pass(monkeypatch):
    _install(monkeypatch)
    assert qa_mod.check_decode("v.mp4").status == qa_mod.PASS


def test_decode_fail_captures_stderr_tail(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(rc=1, stderr="moov atom not found"))
    check = qa_mod.check_decode("v.mp4")
    assert check.status == qa_mod.FAIL
    assert "moov atom not found" in check.detail


# ------------------------------------------------------------------ loudness
def test_loudness_within_tolerance_passes(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -14.2 LUFS"))
    check = qa_mod.check_loudness("v.mp4")
    assert check.status == qa_mod.PASS


def test_loudness_out_of_tolerance_fails(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -18.0 LUFS"))
    assert qa_mod.check_loudness("v.mp4").status == qa_mod.FAIL


def test_loudness_optional_demotes_to_warn(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -18.0 LUFS"))
    check = qa_mod.check_loudness("v.mp4", required=False)
    assert check.status == qa_mod.WARN
    assert "warn only" in check.detail


def test_loudness_missing_reading(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="nothing here"))
    assert qa_mod.check_loudness("v.mp4").status == qa_mod.FAIL
    assert qa_mod.check_loudness("v.mp4", required=False).status == qa_mod.WARN


# ------------------------------------------------------------------ blackdetect
def test_blackdetect_true_dip_fails(monkeypatch):
    _install(monkeypatch,
              sh=lambda cmd: _proc(stderr="black_start:5.000000 black_end:6.000000"),
              sh_bytes=lambda cmd: _proc(stdout=b"\x01" * 100))
    check = qa_mod.check_blackdetect("v.mp4")
    assert check.status == qa_mod.FAIL
    assert (5.0, 6.0) in [tuple(map(float, d.split("-"))) for d in ["5.0-6.0"]]


def test_blackdetect_near_black_demotes_to_warn(monkeypatch):
    # luma 32 >= floor 8 -> near-black brand background, not true black
    _install(monkeypatch,
              sh=lambda cmd: _proc(stderr="black_start:5.000000 black_end:6.000000"),
              sh_bytes=lambda cmd: _proc(stdout=b"\x20" * 100))
    assert qa_mod.check_blackdetect("v.mp4").status == qa_mod.WARN


def test_blackdetect_exempt_window_demotes(monkeypatch):
    _install(monkeypatch,
              sh=lambda cmd: _proc(stderr="black_start:5.000000 black_end:6.000000"),
              sh_bytes=lambda cmd: _proc(stdout=b"\x01" * 100))
    check = qa_mod.check_blackdetect("v.mp4", windows=[(4.0, 7.0)])
    assert check.status == qa_mod.WARN


def test_blackdetect_no_hits_passes(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr=""))
    assert qa_mod.check_blackdetect("v.mp4").status == qa_mod.PASS


# ------------------------------------------------------------------ purity
def _dirty_edl():
    return SimpleNamespace(
        hook="The opener", title="", rationale="",
        clips=[SimpleNamespace(text="Goal! (needs confirmation)", why="")],
        sections=[],
    )


def test_purity_skip_without_edl():
    assert qa_mod.check_purity(None).status == qa_mod.SKIP


def test_purity_offenders_fail():
    check = qa_mod.check_purity(_dirty_edl())
    assert check.status == qa_mod.FAIL
    assert "clip[0].text" in check.detail


def test_purity_clean_passes():
    edl = SimpleNamespace(hook="Clean hook", title="", rationale="",
                          clips=[SimpleNamespace(text="Goal!", why="peak")], sections=[])
    assert qa_mod.check_purity(edl).status == qa_mod.PASS


# ------------------------------------------------------------------ accent pixels
def _img_with_rects(*rects, size=(200, 200)):
    from PIL import Image, ImageDraw
    img = Image.new("RGB", size, (10, 10, 14))
    draw = ImageDraw.Draw(img)
    for box, color in rects:
        draw.rectangle(box, fill=color)
    return img


AMBER = qa_mod.AMBER


def test_verify_one_accent_single_region():
    img = _img_with_rects(((20, 20, 60, 60), AMBER))
    assert qa_mod.verify_one_accent(img, AMBER) is None


def test_verify_one_accent_two_regions_violates():
    img = _img_with_rects(((20, 20, 60, 60), AMBER), ((120, 120, 160, 160), AMBER))
    err = qa_mod.verify_one_accent(img, AMBER)
    assert err and "2 distinct accent regions" in err


def test_verify_one_accent_none_found():
    img = _img_with_rects(((20, 20, 60, 60), (80, 120, 200)))
    err = qa_mod.verify_one_accent(img, AMBER)
    assert err and "no accent region found" in err


def test_verify_one_accent_bottom_band_exempt():
    # accent confined to the bottom band: crop_bottom_frac removes it -> "none found"
    img = _img_with_rects(((20, 190, 60, 199), AMBER), size=(200, 200))
    err = qa_mod.verify_one_accent(img, AMBER, crop_bottom_frac=0.05)
    assert err and "no accent region found" in err


def test_parse_accent_hex():
    assert qa_mod.parse_accent("#F2A541") == (242, 165, 65)
    assert qa_mod.parse_accent("f2a541") == (242, 165, 65)
    assert qa_mod.parse_accent(None) == AMBER
    with pytest.raises(ValueError):
        qa_mod.parse_accent("#F2A54")


# ------------------------------------------------------------------ verdict
def test_run_qa_ships_when_all_pass(monkeypatch, tmp_path):
    _install(monkeypatch, sh=_loudness_sh("-14.0"))
    report = tmp_path / "qa_report.json"
    result = qa_mod.run_qa("v.mp4", report_path=report)
    assert result.ok and result.verdict == "ship"
    assert all(c.status in (qa_mod.PASS, qa_mod.SKIP) for c in result.checks)
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["verdict"] == "ship"
    assert {c["name"] for c in data["checks"]} >= {"frames", "decode", "loudness", "black", "purity"}


def test_run_qa_no_ship_on_loudness_fail(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -20.0 LUFS"))
    result = qa_mod.run_qa("v.mp4")
    assert not result.ok and result.verdict == "no-ship"
    assert any(c.name == "loudness" for c in result.fails)


def test_run_qa_warn_does_not_block(monkeypatch):
    _install(monkeypatch,
              sh=lambda cmd: _proc(stderr="I:         -20.0 LUFS"),
              sh_bytes=lambda cmd: _proc(stdout=b"\x20" * 100))
    result = qa_mod.run_qa("v.mp4", loudness_required=False)
    # loudness demoted to warn; black has no hits -> ship
    assert result.ok
    assert any(c.status == qa_mod.WARN for c in result.checks)


def test_run_qa_purity_fail_blocks(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -14.0 LUFS"))
    result = qa_mod.run_qa("v.mp4", edl=_dirty_edl())
    assert not result.ok
    assert any(c.name == "purity" for c in result.fails)


def test_run_qa_accent_opt_in(monkeypatch, tmp_path):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -14.0 LUFS"))
    # samples=0 (default) -> no accent checks at all
    result = qa_mod.run_qa("v.mp4")
    assert not any(c.name.startswith("accent") for c in result.checks)


def test_run_qa_summary_lists_fails(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr="I:         -20.0 LUFS"))
    result = qa_mod.run_qa("v.mp4")
    summary = result.summary()
    assert "no-ship" in summary and "loudness" in summary


# ---------------------------------------------------------------- duration (RF-02)
def test_duration_without_policy_is_no_op_pass(monkeypatch):
    _install(monkeypatch)
    c = qa_mod.check_duration("x.mp4")
    assert c.status == qa_mod.PASS
    assert "not checked" in c.detail


def test_duration_strict_within_band_passes(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"duration": "30.0"}))
    p = dur_mod.DurationPolicy(requested=30.0)
    c = qa_mod.check_duration("x.mp4", policy=p)
    assert c.status == qa_mod.PASS


def test_duration_strict_outside_band_fails(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"duration": "33.0"}))
    p = dur_mod.DurationPolicy(requested=30.0)
    c = qa_mod.check_duration("x.mp4", policy=p)
    assert c.status == qa_mod.FAIL
    assert "deviation" in c.detail


def test_duration_flexible_outside_band_warns(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"duration": "33.0"}))
    p = dur_mod.DurationPolicy(requested=30.0, mode="flexible")
    c = qa_mod.check_duration("x.mp4", policy=p)
    assert c.status == qa_mod.WARN


def test_duration_probe_failure_fails(monkeypatch):
    from reelforge.engine.ffmpeg import FFError
    monkeypatch.setattr(
        qa_mod, "_ffprobe",
        lambda path: (_ for _ in ()).throw(FFError("boom")))
    c = qa_mod.check_duration("x.mp4", policy=dur_mod.DurationPolicy(requested=30.0))
    assert c.status == qa_mod.FAIL
    assert "probe failed" in c.detail


def test_run_qa_strict_duration_miss_blocks_ship(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"duration": "33.0"}),
              sh=_loudness_sh("-14.0"))
    result = qa_mod.run_qa("v.mp4",
                           policy=dur_mod.DurationPolicy(requested=30.0))
    assert not result.ok
    assert "duration" in result.summary()


# ------------------------------------------------------------------ true peak (RF-05)
def test_true_peak_within_ceiling_passes(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr=_LOUDNORM_JSON))
    c = qa_mod.check_true_peak("v.mp4")
    assert c.status == qa_mod.PASS
    assert "dBTP" in c.detail


def test_true_peak_above_ceiling_fails(monkeypatch):
    """Inter-sample clipping risk is a visible FAIL, not a widened tolerance."""
    _install(monkeypatch, sh=lambda cmd: _proc(stderr=_LOUDNORM_JSON_HOT))
    c = qa_mod.check_true_peak("v.mp4")
    assert c.status == qa_mod.FAIL
    assert "clipping" in c.detail


def test_true_peak_custom_ceiling(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr=_LOUDNORM_JSON))  # tp -2.1
    assert qa_mod.check_true_peak("v.mp4", limit=-3.0).status == qa_mod.FAIL
    assert qa_mod.check_true_peak("v.mp4", limit=-1.0).status == qa_mod.PASS


def test_true_peak_missing_reading(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(stderr=""))
    assert qa_mod.check_true_peak("v.mp4").status == qa_mod.FAIL
    assert qa_mod.check_true_peak("v.mp4", required=False).status == qa_mod.WARN


# ------------------------------------------------------------------ sync (RF-05)
def test_sync_matching_durations_passes(monkeypatch):
    _install(monkeypatch,
              probed=_probed(video={"duration": "30.0"}, audio={"duration": "30.068"}))
    c = qa_mod.check_sync("v.mp4")
    assert c.status == qa_mod.PASS


def test_sync_truncated_audio_fails(monkeypatch):
    _install(monkeypatch,
              probed=_probed(video={"duration": "30.0"}, audio={"duration": "28.0"}))
    c = qa_mod.check_sync("v.mp4")
    assert c.status == qa_mod.FAIL
    assert "truncated" in c.detail


def test_sync_missing_audio_fails(monkeypatch):
    _install(monkeypatch, probed=_probed(audio=None))
    c = qa_mod.check_sync("v.mp4")
    assert c.status == qa_mod.FAIL
    assert "no audio stream" in c.detail


def test_sync_probe_failure_fails(monkeypatch):
    from reelforge.engine.ffmpeg import FFError
    monkeypatch.setattr(
        qa_mod, "_ffprobe",
        lambda path: (_ for _ in ()).throw(FFError("boom")))
    assert qa_mod.check_sync("v.mp4").status == qa_mod.FAIL


# ------------------------------------------------------------------ narration (RF-05)
def test_narration_skip_without_vo(monkeypatch):
    _install(monkeypatch)
    c = qa_mod.check_narration("v.mp4")
    assert c.status == qa_mod.SKIP


def test_narration_covered_passes(monkeypatch):
    _install(monkeypatch, probed=_probed(video={"duration": "30.0"}))
    c = qa_mod.check_narration("v.mp4", narration_end=28.0)
    assert c.status == qa_mod.PASS


def test_narration_truncated_fails(monkeypatch):
    """Narration silently cut short is a defect — FAIL, never shipped."""
    _install(monkeypatch, probed=_probed(video={"duration": "30.0"}))
    c = qa_mod.check_narration("v.mp4", narration_end=32.0)
    assert c.status == qa_mod.FAIL
    assert "truncated" in c.detail


def test_run_qa_narration_end_blocks_ship(monkeypatch):
    _install(monkeypatch, sh=_loudness_sh("-14.0"))
    result = qa_mod.run_qa("v.mp4", narration_end=40.0)  # container is 30.0s
    assert not result.ok
    assert any(c.name == "narration" for c in result.fails)


def test_run_qa_true_peak_fail_blocks_ship(monkeypatch):
    _install(monkeypatch, sh=lambda cmd: _proc(
        stderr=_LOUDNORM_JSON_HOT if _is_loudnorm_json_cmd(cmd) else "I:         -14.0 LUFS"))
    result = qa_mod.run_qa("v.mp4")
    assert not result.ok
    assert any(c.name == "true_peak" for c in result.fails)
