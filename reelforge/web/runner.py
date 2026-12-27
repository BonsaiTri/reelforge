"""One worker attempt for a new or explicitly resumed web job."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import jobs, pipeline
from .history import _artifact

if TYPE_CHECKING:
    from .server import JobRegistry, WebJob

_tls = threading.local()
PipelineResult = Path | tuple[object, pipeline.Job]


@dataclass(frozen=True)
class Artifacts:
    """A complete snapshot to publish only after all result conversions succeed."""

    output: Path | None
    edl: Path | None
    manifest: Path | None
    qa_disposition: str | None


def run_attempt(
    job: WebJob,
    registry: JobRegistry,
    *,
    operation: Callable[[], PipelineResult],
    adapt_result: Callable[[WebJob, PipelineResult], Artifacts],
    adopt_on_cancel: bool,
) -> None:
    status = "cancelled"
    error = None
    artifacts = None
    _tls.job = job
    try:
        with job.lock:
            if job.cancel.is_set():
                return
            job.status = "running"
        try:
            artifacts = adapt_result(job, operation())
            status = "completed"
        except pipeline.Cancelled:
            status = "cancelled"
        except pipeline.PipelineError as exc:
            status, error = "failed", str(exc)
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        if status == "failed" or (status == "cancelled" and adopt_on_cancel):
            artifacts = _manifest_artifacts(job)
    finally:
        # Pool threads outlive individual jobs and must not retain their logs.
        _tls.job = None
        registry.finish(job, status, error=error, artifacts=artifacts, adopt_on_cancel=adopt_on_cancel)


def _manifest_artifacts(job: WebJob) -> Artifacts | None:
    """Adopt the pipeline manifest's QA disposition on failure paths (RF-06).

    A QA-rejected render leaves the file on disk and the manifest records
    ``qa_disposition: no-ship``; the web job must label it a draft so the
    preview endpoint serves it clearly marked — never as completed output.
    Bounded: scans one job-directory level, newest manifest wins.
    """
    if job.work_dir is None:
        return None
    jobs_root = job.work_dir / "jobs"
    if not jobs_root.is_dir():
        return None
    best: Path | None = None
    best_mtime = -1.0
    try:
        candidates = sorted(jobs_root.iterdir())
    except OSError:
        return None
    for jd in candidates:
        mf = jd / "manifest.json"
        try:
            if not mf.is_file():
                continue
            mt = mf.stat().st_mtime
        except OSError:
            continue
        if mt > best_mtime:
            best_mtime, best = mt, mf
    if best is None:
        return None
    try:
        data = json.loads(best.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    disp = data.get("qa_disposition")
    output = job.output
    # RF-06/RF-18: only a labelled draft contained in this work directory
    # may supply a missing preview path. The manifest is untrusted input.
    artifacts = data.get('artifacts')
    if not isinstance(artifacts, dict):
        artifacts = {}
    if disp == jobs.QA_NO_SHIP and (output is None or 'rejected' in artifacts):
        output = _artifact(data, 'output', job.work_dir, artifacts)
    return Artifacts(output, job.edl, best, disp if isinstance(disp, str) and disp else job.qa_disposition)
