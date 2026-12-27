"""Exercise both executor targets without a pool race, a model or real media."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from reelforge import pipeline
from reelforge.web import server


@pytest.fixture(params=["new", "resume"])
def attempt(request, tmp_path, monkeypatch):
    registry = server.JobRegistry(1, keep=0)
    job = server.WebJob(
        id="attempt",
        busy=True,
        work_dir=tmp_path,
        input_path=tmp_path / "source.mp4",
        output=tmp_path / "requested.mp4",
        args={"mode": "short", "preset": None},
    )
    registry.add(job)
    directory = tmp_path / "jobs" / "original"
    directory.mkdir(parents=True)
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"qa_disposition": "no-ship"}))
    resume = request.param == "resume"
    operation = Mock()
    if resume:
        job.manifest = manifest
    monkeypatch.setattr(pipeline, "resume_job" if resume else "run", operation)

    def run():
        if resume:
            server._worker_resume(job, registry, directory)
        else:
            server._worker(job, registry)
        assert getattr(server._tls, "job", None) is None
        assert not job.busy
        assert registry.get(job.id) is None  # released before pruning
        assert manifest.is_file()  # pruning history must not delete assets
        assert job.finished is not None

    try:
        yield job, operation, run, resume, manifest
    finally:
        registry.shutdown()


@pytest.mark.parametrize('available', [True, False])
def test_rejected_replacement_never_labels_prior_master_as_draft(attempt, tmp_path, available):
    job, operation, run, _, manifest = attempt
    job.output.write_bytes(b'previous')
    draft = tmp_path / '.rf-candidate-test.mp4'
    if available:
        draft.write_bytes(b'rejected')
    manifest.write_text(json.dumps({'qa_disposition': 'no-ship', 'artifacts': {'rejected': str(draft)}}))
    operation.side_effect = pipeline.PipelineError('QA failed')
    run()
    assert job.output == (draft if available else None)


def test_pre_cancel_skips_operation_and_manifest_adoption(attempt):
    job, operation, run, _, _ = attempt
    job.cancel.set()
    run()
    operation.assert_not_called()
    assert (job.status, job.stage, job.error) == ("cancelled", "cancelled", None)
    assert job.qa_disposition is None


@pytest.mark.parametrize("render_only", [True, False])
def test_running_progress_and_result_publication(attempt, tmp_path, render_only):
    job, operation, run, resume, manifest = attempt
    published = tmp_path / "published.mp4"
    edl = tmp_path / "published.edl.json"
    observed = []

    def execute(*args, **kwargs):
        server._route_stage("render")
        server._route_progress("run", "encoding")
        observed.append((job.status, job.busy, job.stage, job.progress))
        if render_only:
            return published
        return None, SimpleNamespace(
            edl=str(edl), output=str(published), manifest_path=str(manifest), qa_disposition="ship"
        )

    operation.side_effect = execute
    requested = job.output
    run()
    if resume:
        operation.assert_called_once_with(manifest.parent, cancel_event=job.cancel)
    else:
        operation.assert_called_once_with(job.input_path, requested, mode="short", cancel_event=job.cancel)
    assert observed == [("running", True, "render", server._STAGE_PROGRESS["render"])]
    assert job.log == ["[run] encoding"]
    assert (job.status, job.stage, job.progress, job.output) == ("completed", "done", 1.0, published)
    assert job.edl == (None if render_only else edl)
    assert job.manifest == (None if render_only and not resume else manifest)
    assert job.qa_disposition == (None if render_only else "ship")


@pytest.mark.parametrize(
    ("exception", "error"),
    [
        (pipeline.Cancelled(), None),
        (pipeline.PipelineError("bad edit"), "bad edit"),
        (ValueError("bad input"), "ValueError: bad input"),
    ],
)
def test_exception_mapping_and_manifest_adoption(attempt, exception, error):
    job, operation, run, resume, manifest = attempt
    operation.side_effect = exception
    run()
    assert job.status == ("failed" if error else "cancelled")
    assert job.error == error
    assert job.manifest == manifest
    assert job.qa_disposition == (None if resume and not error else "no-ship")
    assert job.snapshot()["resumable"]


def test_malformed_result_fails_without_partial_artifacts(attempt, tmp_path):
    job, operation, run, _, _ = attempt
    operation.return_value = None, SimpleNamespace(edl=str(tmp_path / "partial.edl.json"), output=object())
    run()
    assert job.status == "failed"
    assert job.error.startswith("TypeError:")
    assert job.edl is None


@pytest.fixture(params=["new", "resume"])
def submission(request, tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_WEB_WORKERS", "1")
    app = server.create_app(work_root=tmp_path)
    registry = app.state.registry
    with TestClient(app, raise_server_exceptions=False) as client:
        if request.param == "resume":
            manifest = tmp_path / "manifest.json"
            manifest.write_text("{}")
            job = server.WebJob(id="attempt", status="failed", manifest=manifest)
            registry.add(job)

            def submit():
                return client.post(f"/jobs/{job.id}/resume")
        else:

            def submit():
                return client.post("/run", files={"file": ("source.mp4", b"clip", "video/mp4")})

        operation = Mock()
        monkeypatch.setattr(pipeline, "resume_job" if request.param == "resume" else "run", operation)
        yield client, registry, operation, submit


@pytest.mark.parametrize("fails", [False, True])
def test_acknowledged_cancel_wins_before_publication(submission, tmp_path, fails):
    client, registry, operation, submit = submission
    started, finish = threading.Event(), threading.Event()

    def delayed(*args, **kwargs):
        started.set()
        assert finish.wait(5)
        if fails:
            raise pipeline.PipelineError("late failure")
        return tmp_path / "late.mp4"

    operation.side_effect = delayed
    try:
        job_id = submit().json()["id"]
        assert started.wait(2)
        job = registry.get(job_id)
        requested = job.output
        cancel = f"/jobs/{job_id}/cancel"
        assert client.post(cancel).json()["status"] == "cancelling"
    finally:
        finish.set()
    # The single pool thread can only run this check after worker cleanup.
    assert registry.executor.submit(lambda: getattr(server._tls, "job", None)).result(timeout=2) is None
    assert (job.status, job.stage, job.error) == ("cancelled", "cancelled", None)
    assert job.output == requested
    assert job.progress != 1.0
    assert not job.busy
    finished = job.finished
    assert client.post(cancel).status_code == 409
    assert job.finished == finished


def test_shutdown_releases_queued_attempt_before_worker_entry(submission):
    _, registry, operation, submit = submission
    release = threading.Event()
    blocker = registry.executor.submit(release.wait, 5)
    try:
        job = registry.get(submit().json()["id"])
        assert job.busy and job.status == "queued"
        registry.shutdown()
        assert not job.busy and job.status == "cancelled"
        assert job.finished is not None
        operation.assert_not_called()
    finally:
        release.set()
        blocker.result(timeout=2)


def test_executor_rejection_releases_attempt(submission):
    _, registry, operation, submit = submission
    registry.executor.shutdown()
    assert submit().status_code == 500
    (job,) = registry.recent()
    assert not job.busy and job.status == "failed"
    assert job.finished is not None
    assert "RuntimeError" in job.error
    operation.assert_not_called()


def test_published_attempt_stays_terminal(submission, tmp_path, monkeypatch):
    client, registry, operation, submit = submission
    output = tmp_path / "published.mp4"
    output.write_bytes(b"published")
    operation.return_value = output
    job_id = submit().json()["id"]
    registry.executor.submit(lambda: None).result(timeout=2)
    job = registry.get(job_id)
    assert job.status == "completed"
    finished = job.finished
    assert client.post(f"/jobs/{job_id}/cancel").status_code == 409
    assert not job.cancel.is_set()
    # Neither a stale stage event nor a duplicate cleanup may re-settle it.
    monkeypatch.setattr(server._tls, "job", job, raising=False)
    server._route_stage("render")
    registry.finish(job, "cancelled")
    assert (job.status, job.stage, job.finished) == ("completed", "done", finished)
    assert client.get(f"/preview/{job_id}").content == b"published"
