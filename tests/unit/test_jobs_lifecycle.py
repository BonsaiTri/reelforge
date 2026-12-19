"""RF-06 lifecycle tests: manifest transitions, startup recovery, resume
validation, fingerprints, disk floor, error taxonomy.

Offline: no provider, no FFmpeg process — `pipeline` is monkeypatched where
the acceptance criteria need to observe resume wiring rather than run it.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from reelforge import jobs, pipeline
from reelforge.engine.ffmpeg import FFError, FFTimeout


def _manifest(jdir: Path, **over) -> dict:
    data = {
        "schema_version": 2,
        "status": "running",
        "mode": "short",
        "source": "in.mp4",
        "output": "out.mp4",
        "created": "2026-01-01T00:00:00",
        "attempts": 1,
    }
    data.update(over)
    jdir.mkdir(parents=True, exist_ok=True)
    (jdir / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    return data


# --- startup recovery ---------------------------------------------------------
def test_recover_stale_cli_layout(tmp_path):
    jobs_root = tmp_path / "jobs"
    _manifest(jobs_root / "job-001", status="running")
    _manifest(jobs_root / "job-002", status="queued")
    _manifest(jobs_root / "job-003", status="completed")
    result = jobs.recover_stale(tmp_path)
    assert result == {"scanned": 3, "marked": 2}
    for name, want in (("job-001", "interrupted"), ("job-002", "interrupted"),
                       ("job-003", "completed")):
        got = json.loads((jobs_root / name / "manifest.json").read_text())
        assert got["status"] == want
        if want == "interrupted":
            assert got["error_id"] == "recovered-stale"
            assert "resume explicitly" in got["error"]


def test_recover_stale_session_layout_and_bounded(tmp_path):
    # web session layout: <work_root>/<session-12hex>/jobs/job-NNN
    _manifest(tmp_path / "abcdef012345" / "jobs" / "job-001", status="running")
    _manifest(tmp_path / "fedcba987654" / "jobs" / "job-002", status="running")
    _manifest(tmp_path / "not-a-session" / "jobs" / "job-003", status="running")
    result = jobs.recover_stale(tmp_path, session_limit=1)
    # sorted session order: first session only; non-hex dir never scanned
    assert result["scanned"] == 1 and result["marked"] == 1
    first = json.loads((tmp_path / "abcdef012345" / "jobs" / "job-001"
                        / "manifest.json").read_text())
    assert first["status"] == "interrupted"
    second = json.loads((tmp_path / "fedcba987654" / "jobs" / "job-002"
                         / "manifest.json").read_text())
    assert second["status"] == "running"  # beyond the session limit: untouched


def test_recover_stale_skips_unreadable_and_missing_root(tmp_path):
    _manifest(tmp_path / "jobs" / "job-001", schema_version=3)
    result = jobs.recover_stale(tmp_path)
    assert result == {"scanned": 1, "marked": 0}  # scanned, schema refused
    assert jobs.recover_stale(tmp_path / "nope") == {"scanned": 0, "marked": 0}


# --- resume validation --------------------------------------------------------
@pytest.mark.parametrize("status", ["interrupted", "failed", "cancelled"])
def test_resume_allowed_statuses(tmp_path, status):
    jdir = tmp_path / "job-001"
    _manifest(jdir, status=status)
    assert jobs.resume_rejection(jdir) is None


def test_resume_rejects_completed_and_unreadable(tmp_path):
    _manifest(tmp_path / "job-001", status="completed")
    assert "not resumable" in jobs.resume_rejection(tmp_path / "job-001")
    assert "no readable manifest" in jobs.resume_rejection(tmp_path / "job-002")


def test_read_manifest_schema_and_status_gates(tmp_path):
    _manifest(tmp_path / "job-001", schema_version=3)
    assert jobs.read_manifest(tmp_path / "job-001") is None
    _manifest(tmp_path / "job-002", status="exploded")
    assert jobs.read_manifest(tmp_path / "job-002") is None
    (tmp_path / "job-003").mkdir(parents=True)
    (tmp_path / "job-003" / "manifest.json").write_text("{not json")
    assert jobs.read_manifest(tmp_path / "job-003") is None
    _manifest(tmp_path / "job-004", schema_version=1)  # legacy stays readable
    assert jobs.read_manifest(tmp_path / "job-004") is not None


# --- fingerprints -------------------------------------------------------------
def test_settings_fingerprint_is_stable_and_secret_free():
    s1 = SimpleNamespace(asr_backend="faster-whisper", llm_url="http://key:aaa@h:8080/v1")
    s2 = SimpleNamespace(asr_backend="faster-whisper", llm_url="http://key:bbb@h:8080/v1")
    assert jobs.settings_fingerprint(s1) == jobs.settings_fingerprint(s2)
    s3 = SimpleNamespace(asr_backend="whisper-mlx", llm_url="http://key:aaa@h:8080/v1")
    assert jobs.settings_fingerprint(s1) != jobs.settings_fingerprint(s3)
    # None settings still produce a stable fingerprint (extras included)
    assert jobs.settings_fingerprint(None, mode="short") == \
        jobs.settings_fingerprint(None, mode="short")
    assert jobs.settings_fingerprint(None, mode="short") != \
        jobs.settings_fingerprint(None, mode="longform")


def test_input_fingerprint_stable_and_detects_change(tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 100)
    rec = jobs.input_fingerprint(src)
    assert rec == jobs.input_fingerprint(src)  # stat fingerprint: no mtime drift
    assert jobs.input_changed(None, src) is False
    assert jobs.input_changed(rec, src) is False
    src.write_bytes(b"x" * 101)
    assert jobs.input_changed(rec, src) is True
    src.unlink()
    assert jobs.input_changed(rec, src) is True


# --- error taxonomy -----------------------------------------------------------
def test_error_id_mapping():
    assert jobs.error_id_for(FFTimeout("render timed out")) == "timeout"
    assert jobs.error_id_for(OSError(28, "No space left on device")) == "disk-full"
    assert jobs.error_id_for(
        jobs.InsufficientDiskSpace("insufficient disk space: 0.1 GiB")) == "disk-full"
    assert jobs.error_id_for(FFError("ffmpeg exited 1")) == "ffmpeg-failed"
    assert jobs.error_id_for(pipeline.PipelineError(
        "QA gate failed: loudness — out.mp4 is not cleared to ship")) == "qa-no-ship"
    assert jobs.error_id_for(FileNotFoundError("in.mp4")) == "input-missing"
    assert jobs.error_id_for(ValueError("bad duration")) == "input-invalid"
    assert jobs.error_id_for(RuntimeError("worker died")) == "stage-error"


def test_check_disk_space_floor(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs.shutil, "disk_usage",
                        lambda p: SimpleNamespace(free=2 * 1024 ** 3))
    assert jobs.check_disk_space(tmp_path / "out.mp4", min_bytes=1024 ** 3) == 2 * 1024 ** 3
    monkeypatch.setattr(jobs.shutil, "disk_usage", lambda p: SimpleNamespace(free=100))
    with pytest.raises(jobs.InsufficientDiskSpace) as exc:
        jobs.check_disk_space(tmp_path / "out.mp4", min_bytes=1024 ** 3)
    assert "resume the job" in str(exc.value)  # recoverable framing
    monkeypatch.delenv("REELFORGE_MIN_FREE_MB", raising=False)
    assert jobs.min_free_bytes() == 512 * 1024 * 1024


# --- Job lifecycle ------------------------------------------------------------
def _job(tmp_path: Path, **kw) -> pipeline.Job:
    jdir = tmp_path / "job-001"
    jdir.mkdir(parents=True, exist_ok=True)
    defaults = dict(job_dir=jdir, mode="short", source="in.mp4",
                    output=str(tmp_path / "out.mp4"), preset="gaming-hud",
                    dry_run=False)
    defaults.update(kw)
    return pipeline.Job(**defaults)


def test_job_transitions_and_manifest_v2(tmp_path):
    job = _job(tmp_path)
    assert job.status == jobs.STATUS_QUEUED
    job.begin()
    assert job.status == jobs.STATUS_RUNNING
    # complete() from queued is not an allowed transition
    fresh = _job(tmp_path / "j2")
    with pytest.raises(jobs.InvalidTransition):
        fresh.complete()
    out = Path(job.output)
    out.write_bytes(b"video")
    job.qa_disposition = jobs.QA_SHIP
    job.complete()
    assert job.status == jobs.STATUS_COMPLETED and job.finished
    data = jobs.read_manifest(job.job_dir)
    assert data["schema_version"] == 2
    assert data["status"] == "completed"
    assert data["qa_disposition"] == "ship"
    assert data["artifacts"]["output"]["bytes"] == 5
    assert data["build"]  # build+engine identity recorded


def test_job_fail_cancel_interrupt(tmp_path):
    job = _job(tmp_path)
    job.begin()
    job.fail(ValueError("bad duration"))
    assert job.status == jobs.STATUS_FAILED
    assert job.error_id == "input-invalid"
    # a completed job cannot be cancelled or re-failed
    done = _job(tmp_path / "j2")
    done.begin()
    done.complete()
    done.cancel()
    assert done.status == jobs.STATUS_COMPLETED
    done.fail(RuntimeError("late"))
    assert done.status == jobs.STATUS_COMPLETED

    interrupted = _job(tmp_path / "j3")
    interrupted.begin()
    interrupted.interrupt()
    assert interrupted.status == jobs.STATUS_INTERRUPTED
    cancelled = _job(tmp_path / "j4")
    cancelled.cancel()  # queued -> cancelled is allowed
    assert cancelled.status == jobs.STATUS_CANCELLED


def test_job_session_property(tmp_path):
    job = _job(tmp_path / "abcdef012345" / "jobs")
    assert job.job_dir.name == "job-001"
    assert job.session == "abcdef012345"
    assert _job(tmp_path / "jobs" / "alt").session is None


# --- resume wiring (pipeline.resume_job, pipeline monkeypatched) --------------
def test_resume_job_rejects_completed_and_missing(tmp_path):
    _manifest(tmp_path / "job-001", status="completed")
    with pytest.raises(pipeline.PipelineError, match="resume rejected"):
        pipeline.resume_job(tmp_path / "job-001")
    with pytest.raises(pipeline.PipelineError, match="resume rejected"):
        pipeline.resume_job(tmp_path / "job-002")


def test_resume_short_requires_existing_input(tmp_path):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x")
    _manifest(tmp_path / "job-001", status="interrupted", source=str(tmp_path / "gone.mp4"))
    with pytest.raises(pipeline.PipelineError, match="input no longer exists"):
        pipeline.resume_job(tmp_path / "job-001")


def test_resume_short_requeues_same_job_dir(tmp_path, monkeypatch):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 10)
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", source=str(src),
              output=str(tmp_path / "out.mp4"))
    seen: dict = {}

    def fake_run_short(media, out, **kw):
        seen.update(kw)
        seen["media"] = media
        seen["out"] = out
        return SimpleNamespace(edl=None), SimpleNamespace(
            manifest_path=str(jdir / "manifest.json"), edl=None,
            output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run_short", fake_run_short)
    edl, pj = pipeline.resume_job(jdir)
    assert seen["job_dir"] == jdir          # SAME directory, attempts+1 inside
    assert seen["media"] == src
    assert pj.qa_disposition == "ship"


def test_resume_motion_reuses_saved_script(tmp_path, monkeypatch):
    jdir = tmp_path / "job-001"
    script = {"title": "Test Reel", "scenes": [
        {"text": "Scene one narration here.", "visual": "a"},
        {"text": "Scene two narration here.", "visual": "b"},
        {"text": "Scene three narration here.", "visual": "c"},
    ]}
    _manifest(jdir, status="failed", mode="motion", source="Pasted script",
              details={"voice": {"backend": "ming-local"},
                       "duration": {"mode": "strict"}})
    (jdir / "script.json").write_text(json.dumps(script), encoding="utf-8")
    seen: dict = {}

    def fake_run_motion(prompt, out, **kw):
        seen.update(kw)
        return SimpleNamespace(edl=None), SimpleNamespace(
            manifest_path=str(jdir / "manifest.json"), edl=None,
            output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run_motion", fake_run_motion)
    pipeline.resume_job(jdir)
    assert seen["script"].title == "Test Reel"
    assert len(seen["script"].scenes) == 3
    assert seen["voice_backend"] == "ming-local"
    assert seen["strict_duration"] is True


def test_resume_motion_requires_readable_script(tmp_path):
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", mode="motion")
    with pytest.raises(pipeline.PipelineError, match="no script.json"):
        pipeline.resume_job(jdir)
    (jdir / "script.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(pipeline.PipelineError, match="unreadable script.json"):
        pipeline.resume_job(jdir)


def test_resume_unknown_mode(tmp_path):
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", mode="render")
    with pytest.raises(pipeline.PipelineError, match="unknown mode"):
        pipeline.resume_job(jdir)


def test_resume_short_replays_recorded_plan_params(tmp_path, monkeypatch):
    """RF-06 fidelity (found by RF-10 B9): resume must re-run with the
    original fmt_name/target — otherwise the unscaled short envelope rejects
    the resumed plan ("total runtime ... outside the allowed 24-172s")."""
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 10)
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", source=str(src),
              output=str(tmp_path / "out.mp4"),
              details={"plan_params": {"fmt_name": "short", "target": 20.0,
                                       "aspect": None, "note": "bench"}})
    seen: dict = {}

    def fake_run_short(media, out, **kw):
        seen.update(kw)
        return SimpleNamespace(edl=None), SimpleNamespace(
            manifest_path=str(jdir / "manifest.json"), edl=None,
            output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run_short", fake_run_short)
    pipeline.resume_job(jdir)
    assert seen["fmt_name"] == "short"
    assert seen["target"] == 20.0
    assert seen["note"] == "bench"


def test_resume_falls_back_to_defaults_without_plan_params(tmp_path, monkeypatch):
    """Manifests written before the plan_params field keep the old resume
    behaviour (format defaults, no target)."""
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 10)
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", source=str(src),
              output=str(tmp_path / "out.mp4"))
    seen: dict = {}

    def fake_run_short(media, out, **kw):
        seen.update(kw)
        return SimpleNamespace(edl=None), SimpleNamespace(
            manifest_path=str(jdir / "manifest.json"), edl=None,
            output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run_short", fake_run_short)
    pipeline.resume_job(jdir)
    assert seen["fmt_name"] == "short"
    assert seen["target"] is None


def test_resume_longform_replays_retain(tmp_path, monkeypatch):
    src = tmp_path / "in.mp4"
    src.write_bytes(b"x" * 10)
    jdir = tmp_path / "job-001"
    _manifest(jdir, status="interrupted", mode="longform", source=str(src),
              output=str(tmp_path / "out.mp4"),
              details={"plan_params": {"fmt_name": "longform", "retain": 0.8}})
    seen: dict = {}

    def fake_run_longform(media, out, **kw):
        seen.update(kw)
        return SimpleNamespace(edl=None), SimpleNamespace(
            manifest_path=str(jdir / "manifest.json"), edl=None,
            output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run_longform", fake_run_longform)
    pipeline.resume_job(jdir)
    assert seen["fmt_name"] == "longform"
    assert seen["retain"] == 0.8