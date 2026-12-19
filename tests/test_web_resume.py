"""RF-06 web-layer tests: explicit resume endpoint, draft preview gating.

The pipeline is monkeypatched — no model, network, or FFmpeg involved."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from reelforge import pipeline
from reelforge.web import server as web_server


def _wait_terminal(client: TestClient, job_id: str, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(f"/jobs/{job_id}").json()
        if snap["status"] in ("completed", "failed", "cancelled"):
            return snap
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish in {timeout}s")


def _wait_adopted(client: TestClient, job_id: str, timeout: float = 15.0):
    """Wait until the failure-path manifest adoption has landed.

    ``_settle`` flips the status before ``_adopt_from_manifest`` runs, so a
    terminal snapshot can momentarily still lack the manifest/disposition.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snap = client.get(f"/jobs/{job_id}").json()
        if snap["manifest"] is not None:
            return snap
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} manifest was never adopted")


def _start_job(client: TestClient, fake_run) -> str:
    r = client.post(
        "/run",
        files={"file": ("clip.mp4", b"fake-bytes", "video/mp4")},
        data={"mode": "short"},
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _fail_with_manifest(fake_state: dict):
    """Fake pipeline.run: write a job manifest under <work>/jobs/job-001 and
    fail (QA gate style), mirroring the real pipeline's no-ship path."""

    def fake_run(media, output, **kw):
        output = Path(output)
        jdir = output.parent / "jobs" / "job-001"
        jdir.mkdir(parents=True, exist_ok=True)
        if fake_state.get("write_output"):
            output.write_bytes(fake_state["output_bytes"])
        manifest = {
            "schema_version": 2,
            "status": "failed",
            "mode": "short",
            "source": str(media),
            "output": str(output),
            "created": "2026-01-01T00:00:00",
            "attempts": 1,
            "qa_disposition": fake_state.get("qa_disposition"),
        }
        (jdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        fake_state["job_dir"] = jdir
        raise pipeline.PipelineError(
            fake_state.get("error", "QA gate failed: loudness — not cleared to ship")
        )

    return fake_run


def test_resume_rejects_completed_job(tmp_path, monkeypatch):
    def fake_run(media, output, **kw):
        output = Path(output)
        output.write_bytes(b"fake-video")
        return None, SimpleNamespace(edl=None, manifest_path=None,
                                     output=str(output), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "run", fake_run)
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, fake_run)
    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "completed"
    r = client.post(f"/jobs/{job_id}/resume")
    assert r.status_code == 409
    assert "not resumable" in r.json()["detail"]


def test_resume_rejects_missing_manifest(tmp_path, monkeypatch):
    def fake_run(media, output, **kw):
        raise pipeline.PipelineError("stage died before any manifest existed")

    monkeypatch.setattr(pipeline, "run", fake_run)
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, fake_run)
    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "failed"
    assert snap["manifest"] is None
    r = client.post(f"/jobs/{job_id}/resume")
    assert r.status_code == 409
    assert "manifest missing" in r.json()["detail"]


def test_resume_unknown_job_404(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: None)
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    r = client.post("/jobs/nope000000/resume")
    assert r.status_code == 404


def test_resume_failed_job_requeues_same_job_dir(tmp_path, monkeypatch):
    state: dict = {}
    monkeypatch.setattr(pipeline, "run", _fail_with_manifest(state))
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, None)
    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "failed"
    snap = _wait_adopted(client, job_id)
    assert snap["manifest"] is not None
    assert snap["resumable"] is True

    seen: dict = {}

    def fake_resume(job_dir, **kw):
        seen["job_dir"] = job_dir
        # a successful resume completes with the same job dir
        mf = Path(job_dir) / "manifest.json"
        data = json.loads(mf.read_text(encoding="utf-8"))
        data.update({"status": "completed", "attempts": data.get("attempts", 1) + 1,
                     "qa_disposition": "ship"})
        mf.write_text(json.dumps(data), encoding="utf-8")
        out = Path(data["output"])
        out.write_bytes(b"resumed-video")
        return None, SimpleNamespace(edl=None, manifest_path=str(mf),
                                     output=str(out), qa_disposition="ship")

    monkeypatch.setattr(pipeline, "resume_job", fake_resume)
    r = client.post(f"/jobs/{job_id}/resume")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert Path(body["job_dir"]) == state["job_dir"]  # SAME directory re-queued
    snap = _wait_terminal(client, job_id)
    assert snap["status"] == "completed"
    assert seen["job_dir"] == state["job_dir"]


def test_preview_serves_qa_rejected_render_as_labelled_draft(tmp_path, monkeypatch):
    state = {"qa_disposition": "no-ship", "write_output": True,
             "output_bytes": b"partial-video"}
    monkeypatch.setattr(pipeline, "run", _fail_with_manifest(state))
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, None)
    _wait_terminal(client, job_id)
    snap = _wait_adopted(client, job_id)
    assert snap["status"] == "failed"
    assert snap["qa_disposition"] == "no-ship"
    r = client.get(f"/preview/{job_id}")
    assert r.status_code == 200
    assert r.headers["X-Reelforge-Draft"] == "true"
    assert "DRAFT-" in r.headers["content-disposition"]
    # the session listing must not present it as completed output
    listing = client.get("/jobs").json()["jobs"]
    entry = next(e for e in listing if e["id"] == job_id)
    assert entry["status"] == "failed"


def test_preview_withheld_for_failed_job_without_draft(tmp_path, monkeypatch):
    state = {"error": "disk-full"}  # no disposition, no output file
    monkeypatch.setattr(pipeline, "run", _fail_with_manifest(state))
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, None)
    _wait_terminal(client, job_id)
    r = client.get(f"/preview/{job_id}")
    assert r.status_code == 404


def test_manifest_output_outside_work_dir_is_not_adopted(tmp_path, monkeypatch):
    """RF-18 containment: a doctored manifest must not point the preview
    endpoint at a file outside the job's work directory."""
    outside = tmp_path / "outside-the-job"
    outside.mkdir(parents=True, exist_ok=True)
    evil = outside / "stolen.mp4"
    evil.write_bytes(b"not-this-job's-video")

    def fake_run(media, output, **kw):
        output = Path(output)
        jdir = output.parent / "jobs" / "job-001"
        jdir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema_version": 2,
            "status": "failed",
            "mode": "short",
            "source": str(media),
            "output": str(evil),  # doctored: points outside the job dir
            "created": "2026-01-01T00:00:00",
            "attempts": 1,
            "qa_disposition": "no-ship",
        }
        (jdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        raise pipeline.PipelineError("QA gate failed: loudness — not cleared to ship")

    monkeypatch.setattr(pipeline, "run", fake_run)
    app = web_server.create_app(work_root=tmp_path / "webroot")
    client = TestClient(app)
    job_id = _start_job(client, None)
    _wait_terminal(client, job_id)
    snap = _wait_adopted(client, job_id)
    # the manifest was adopted (disposition recorded), but the foreign
    # output path was refused — preview stays 404.
    assert snap["qa_disposition"] == "no-ship"
    assert client.get(f"/preview/{job_id}").status_code == 404
