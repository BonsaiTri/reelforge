"""RF-16 artifact gate: report contract + required-check semantics.

Spec test list (offline seams): good output passes with a schema-valid
report; missing audio, wrong dims, fps mismatch, bad loudness, sync offsets,
narration truncation, strict-duration miss and unwanted black each FAIL; an
UNVERIFIED required check is never a pass; caption bounds gate covers
inside/outside/empty/no-cues/no-bounds; the pipeline gate refuses missing or
zero-byte outputs before measuring and records the artifact_state on the
manifest. Real-FFmpeg fixtures live in tests/integration/test_qa_artifact.py.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from reelforge import pipeline
from reelforge.duration import DurationPolicy
from reelforge.edl import Clip, Edl
from reelforge.engine import qa as qa_mod
from reelforge.engine.captions import Cue
from reelforge.engine.interfaces import Word


# ------------------------------------------------------------------ fakes
def _proc(rc=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(args=["ffmpeg"], returncode=rc,
                                       stdout=stdout, stderr=stderr)


_LOUDNORM_JSON = ('{"input_i": "-14.1", "input_tp": "-2.1", "input_lra": "6.0", '
                  '"input_thresh": "-24.0", "target_offset": "0.1", '
                  '"output_i": "-14.0", "output_tp": "-2.0"}')


def _is_loudnorm_json_cmd(cmd) -> bool:
    return any("print_format=json" in str(a) for a in cmd)


def _probed(width=1920, height=1080, audio=True, nb_frames="900"):
    streams = [
        {"codec_type": "video", "nb_frames": nb_frames, "width": width,
         "height": height, "r_frame_rate": "30/1"},
    ]
    if audio:
        streams.append({"codec_type": "audio", "sample_rate": 48000,
                        "channels": 2})
    return {"streams": streams, "format": {"duration": "30.0"}}


def _install(monkeypatch, *, probed=None, loudness="-14.0", tp="-2.1"):
    monkeypatch.setattr(qa_mod, "_ffprobe", lambda path, **kw: probed or _probed())

    def sh(cmd, **kw):
        if _is_loudnorm_json_cmd(cmd):
            return _proc(stderr=json.dumps({
                "input_i": loudness, "input_tp": tp, "input_lra": "6.0",
                "input_thresh": "-24.0", "target_offset": "0.1",
                "output_i": "-14.0", "output_tp": "-2.0"}))
        return _proc(stderr=f"I:         {loudness} LUFS")
    monkeypatch.setattr(qa_mod, "_sh", sh)
    monkeypatch.setattr(qa_mod, "_sh_bytes",
                        lambda cmd, **kw: _proc(stdout=b"\x00" * 100))


def _cues(*spans):
    out = []
    for start, end, text in spans:
        out.append(Cue(words=(Word(text, start, end),), start=start, end=end))
    return out


def _edl(duration=30.0, clip=(2.0, 28.0)):
    return Edl(source={"duration": duration},
               clips=(Clip(start=clip[0], end=clip[1], why="hook"),),
               mode="short", hook="opening", title="rf16")


# ------------------------------------------------------- report contract
def test_good_output_passes_with_schema_valid_report(monkeypatch, tmp_path):
    _install(monkeypatch)
    report = tmp_path / "qa_report.json"
    result = qa_mod.run_qa(tmp_path / "out.mp4", edl=_edl(),
                           expect_dims=(1920, 1080),
                           report_path=report, artifact_state="rendered_unapproved")
    assert result.ok and result.verdict == "ship"
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["qa_verdict"] == "ship"
    assert data["artifact_state"] == "rendered_unapproved"
    names = {c["name"] for c in data["checks"]}
    assert {"frames", "dims", "audio", "decode", "loudness", "true_peak",
            "sync", "black", "duration", "narration", "caption_bounds"} <= names
    for check in data["checks"]:
        assert check["check_id"].startswith("qa.")
        assert check["applicability"] in ("applicable", "not_applicable")
        assert isinstance(check["required"], bool)
        assert isinstance(check["measurement"], dict)
        assert check["timestamp"]  # every check carries a measurement timestamp


def test_report_omits_artifact_state_when_unset(monkeypatch, tmp_path):
    _install(monkeypatch)
    result = qa_mod.run_qa(tmp_path / "out.mp4", edl=_edl())
    assert "artifact_state" not in result.as_dict()


# ------------------------------------------------- required-check semantics
def test_unverified_required_check_is_never_a_pass(monkeypatch):
    _install(monkeypatch)
    # cues supplied but NO bounds available (no edl, no duration) -> UNVERIFIED
    result = qa_mod.run_qa(Path("out.mp4"), cues=_cues((1.0, 2.0, "hi")),
                           edl=None)
    bounds = next(c for c in result.checks if c.name == "caption_bounds")
    assert bounds.status == qa_mod.UNVERIFIED
    assert bounds.required
    assert not result.ok
    assert result.verdict == "no-ship"


def test_caption_bounds_pass_inside_span(monkeypatch):
    _install(monkeypatch)
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(clip=(2.0, 28.0)),
                           cues=_cues((3.0, 5.0, "ok")))
    bounds = next(c for c in result.checks if c.name == "caption_bounds")
    assert bounds.status == qa_mod.PASS and bounds.required
    assert result.ok


def test_caption_bounds_fail_outside_span(monkeypatch):
    _install(monkeypatch)
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(clip=(2.0, 28.0)),
                           cues=_cues((3.0, 5.0, "ok"), (28.5, 31.0, "late")))
    bounds = next(c for c in result.checks if c.name == "caption_bounds")
    assert bounds.status == qa_mod.FAIL
    assert not result.ok


def test_caption_bounds_fail_on_empty_text(monkeypatch):
    _install(monkeypatch)
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(),
                           cues=_cues((3.0, 5.0, "   ")))
    bounds = next(c for c in result.checks if c.name == "caption_bounds")
    assert bounds.status == qa_mod.FAIL
    assert "empty" in bounds.detail


def test_caption_bounds_not_applicable_without_track(monkeypatch):
    _install(monkeypatch)
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), cues=None)
    bounds = next(c for c in result.checks if c.name == "caption_bounds")
    assert bounds.status == qa_mod.SKIP
    assert bounds.applicability == "not_applicable"
    assert result.ok  # not applicable is not a failure


# ------------------------------------------------------ individual failures
def test_missing_audio_fails(monkeypatch):
    _install(monkeypatch, probed=_probed(audio=False))
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl())
    assert any(c.name == "streams" and c.status == qa_mod.FAIL for c in result.checks)
    assert not result.ok


def test_wrong_dims_fail(monkeypatch):
    _install(monkeypatch, probed=_probed(width=1280, height=720))
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), expect_dims=(1920, 1080))
    assert any(c.name == "dims" and c.status == qa_mod.FAIL for c in result.checks)
    assert not result.ok


def test_fps_mismatch_fails_match_passes(monkeypatch):
    _install(monkeypatch)
    bad = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), expected_fps=60.0)
    fps = next(c for c in bad.checks if c.name == "fps")
    assert fps.status == qa_mod.FAIL
    _install(monkeypatch)
    good = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), expected_fps=30.0)
    fps = next(c for c in good.checks if c.name == "fps")
    assert fps.status == qa_mod.PASS


def test_bad_loudness_blocks_but_optional_demotes(monkeypatch):
    _install(monkeypatch, loudness="-22.0")
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl())
    assert not result.ok
    _install(monkeypatch, loudness="-22.0")
    relaxed = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), loudness_required=False)
    loud = next(c for c in relaxed.checks if c.name == "loudness")
    assert loud.status == qa_mod.WARN
    assert relaxed.ok  # demotion keeps existing verdict semantics


def test_sync_offset_fails(monkeypatch):
    _install(monkeypatch)
    # audio stream much shorter than video -> sync FAIL
    monkeypatch.setattr(qa_mod, "_ffprobe",
                        lambda p, **kw: {"streams": [
                            {"codec_type": "video", "nb_frames": "900", "width": 1920,
                             "height": 1080, "r_frame_rate": "30/1"},
                            {"codec_type": "audio", "sample_rate": 48000, "channels": 2,
                             "duration": "10.0"}],
                          "format": {"duration": "30.0"}})
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl())
    sync = next(c for c in result.checks if c.name == "sync")
    assert sync.status == qa_mod.FAIL
    assert not result.ok


def test_narration_truncation_fails(monkeypatch):
    _install(monkeypatch)
    monkeypatch.setattr(qa_mod, "_ffprobe",
                        lambda p, **kw: {"streams": _probed()["streams"],
                                   "format": {"duration": "10.0"}})
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(duration=10.0), narration_end=14.0)
    narr = next(c for c in result.checks if c.name == "narration")
    assert narr.status == qa_mod.FAIL
    assert not result.ok


def test_strict_duration_miss_fails_despite_decode_pass(monkeypatch):
    _install(monkeypatch)
    policy = DurationPolicy(requested=10.0, mode="strict")
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl(), policy=policy)
    duration = next(c for c in result.checks if c.name == "duration")
    decode = next(c for c in result.checks if c.name == "decode")
    assert decode.status == qa_mod.PASS  # decode alone is not enough
    assert duration.status == qa_mod.FAIL
    assert not result.ok


def test_unwanted_black_fails_expected_transition_exempt(monkeypatch):
    def _black_sh(cmd, **kw):
        return _proc(
            stderr="[blackdetect @ 0x1] black_start:4.960000 black_end:5.040000 "
                   "d:0.080000 pix_th:0.100000\n")
    _install(monkeypatch)
    monkeypatch.setattr(qa_mod, "_sh", _black_sh)
    result = qa_mod.run_qa(Path("out.mp4"), edl=_edl())
    black = next(c for c in result.checks if c.name == "black")
    assert black.status == qa_mod.FAIL
    assert not result.ok
    _install(monkeypatch)
    monkeypatch.setattr(qa_mod, "_sh", _black_sh)
    exempt = qa_mod.run_qa(Path("out.mp4"), edl=_edl(),
                           black_windows=[(4.5, 5.5)])
    black = next(c for c in exempt.checks if c.name == "black")
    assert black.status != qa_mod.FAIL  # expected transition -> not a defect


# ------------------------------------------------- pipeline gate behaviour
def _job(tmp_path: Path) -> pipeline.Job:
    jdir = tmp_path / "job-rf16"
    jdir.mkdir(parents=True, exist_ok=True)
    return pipeline.Job(job_dir=jdir, mode="short", source="in.mp4",
                        output=str(tmp_path / "out.mp4"), preset="gaming-hud",
                        dry_run=False)


@pytest.mark.parametrize('outcome', ['ship', 'no-ship', 'cancel', 'error'])
def test_existing_master_survives_until_approval(tmp_path, monkeypatch, outcome):
    job = _job(tmp_path)
    out = Path(job.output)
    out.write_bytes(b'old master')
    _install(monkeypatch, probed=_probed(audio=outcome != 'no-ship'))

    def deliver():
        with pipeline._delivery(out, job, pipeline.CancelController()) as candidate:
            candidate.write_bytes(b'new master')
            assert out.read_bytes() == b'old master'
            if outcome == 'error':
                raise OSError('disk full')
            if outcome == 'cancel':
                raise pipeline.Cancelled('stopped')
            pipeline._qa_gate(candidate, None, job, lambda *a: None)

    if outcome == 'ship':
        deliver()
        assert out.read_bytes() == b'new master'
    else:
        with pytest.raises(OSError if outcome == 'error' else pipeline.PipelineError):
            deliver()
        assert out.read_bytes() == b'old master'
    if outcome == 'no-ship':
        assert Path(job.artifacts['rejected']).read_bytes() == b'new master'
    else:
        assert list(tmp_path.glob('*.mp4')) == [out]


def test_gate_refuses_missing_output_before_measuring(tmp_path, monkeypatch):
    job = _job(tmp_path)
    calls = []
    monkeypatch.setattr(qa_mod, "run_qa",
                        lambda *a, **kw: calls.append(a) or qa_mod.QaResult(video="x"))
    with pytest.raises(pipeline.PipelineError, match="missing or empty"):
        pipeline._qa_gate(tmp_path / "absent.mp4", None, job, lambda *a: None)
    assert calls == []  # nothing was measured
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["details"]["artifact_state"]["state"] == "missing"


def test_gate_refuses_zero_byte_output(tmp_path, monkeypatch):
    job = _job(tmp_path)
    zero = tmp_path / "out.mp4"
    zero.write_bytes(b"")
    with pytest.raises(pipeline.PipelineError, match="missing or empty"):
        pipeline._qa_gate(zero, None, job, lambda *a: None)
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["details"]["artifact_state"]["state"] == "missing"


def test_gate_records_approved_on_ship(tmp_path, monkeypatch):
    job = _job(tmp_path)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"\x00" * 64)
    _install(monkeypatch)
    pipeline._qa_gate(out, _edl(), job, lambda *a: None)
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["details"]["artifact_state"]["state"] == "approved"
    assert manifest["qa_disposition"] == "ship"


def test_gate_records_rendered_unapproved_on_no_ship(tmp_path, monkeypatch):
    job = _job(tmp_path)
    out = tmp_path / "out.mp4"
    out.write_bytes(b"\x00" * 64)
    _install(monkeypatch, probed=_probed(audio=False))
    with pytest.raises(pipeline.PipelineError, match="not cleared to ship"):
        pipeline._qa_gate(out, None, job, lambda *a: None)
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    assert manifest["details"]["artifact_state"]["state"] == "rendered_unapproved"
    assert manifest["qa_disposition"] == "no-ship"
