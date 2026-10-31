"""FastAPI web shell over the existing application pipeline (Phase D).

Responsibilities:
  * accept pipeline job submissions (POST /run)
  * report job state and stage progress (GET /jobs/{id})
  * expose EDL results (GET /edl/{id}) and preview artifacts (GET /preview/{id})
  * graceful cancellation (POST /jobs/{id}/cancel)

It contains no editing or rendering logic of its own — every job is delegated
to reelforge.pipeline. Jobs run in an in-process worker pool with isolated
work directories under <work>/web/<job-id>/.

Run:  python -m reelforge.web.server  (or import create_app() from a host)
"""

from __future__ import annotations

import os
import shutil
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .. import pipeline
from ..config import default_work_dir
from ..logging import on_progress
from ..pipeline import Cancelled, PipelineError

_CHUNK = 1 << 20
_ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg"}


@dataclass
class WebJob:
    id: str
    status: str = "running"  # running | completed | failed | cancelled
    stage: str = "queued"
    log: list = field(default_factory=list)
    input_path: Path | None = None
    work_dir: Path | None = None
    output: Path | None = None
    edl: Path | None = None
    manifest: Path | None = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    args: dict = field(default_factory=dict)

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "status": self.status,
            "stage": self.stage,
            "log": self.log[-200:],
            "error": self.error,
            "input": str(self.input_path) if self.input_path else None,
            "output": str(self.output) if self.output else None,
            "edl": str(self.edl) if self.edl else None,
            "manifest": str(self.manifest) if self.manifest else None,
        }


_tls = threading.local()
_JOBS: dict[str, WebJob] = {}
_JOBS_LOCK = threading.Lock()
_executor = None  # ThreadPoolExecutor, created in create_app
_listener_registered = False


LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"}


def is_loopback(host: str | None) -> bool:
    """True for loopback literals only — no DNS lookups, no wildcards."""
    if not host:
        return False
    h = host.strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if h in LOOPBACK_NAMES:
        return True
    return h.startswith("127.")


def _ensure_listener() -> None:
    global _listener_registered
    if not _listener_registered:
        on_progress(_route_progress)
        _listener_registered = True


def _route_progress(stage: str, msg: str) -> None:
    """Progress listener: route (stage, msg) to the job on the current thread."""
    job = getattr(_tls, "job", None)
    if job is None:
        return
    job.stage = stage
    job.log.append(f"[{stage}] {msg}")
    if len(job.log) > 500:
        del job.log[: len(job.log) - 500]


def _validate_form(mode: str | None, target: str | None, retain: str | None, crf: str | None) -> None:
    if mode not in (None, "short", "longform"):
        raise HTTPException(400, f"mode must be short or longform, got {mode!r}")
    for name, raw, lo, hi in (
        ("target", target, 0.0, 3600.0),
        ("retain", retain, 0.0, 1.0),
        ("crf", crf, 0, 51),
    ):
        if raw is None:
            continue
        try:
            v = float(raw)
        except ValueError:
            raise HTTPException(400, f"{name} must be a number")
        if not (lo < v <= hi if name != "crf" else 0 <= v <= hi):
            raise HTTPException(400, f"{name} out of range")


def _worker(job: WebJob) -> None:
    _tls.job = job
    try:
        result = pipeline.run(
            job.input_path,
            job.output,
            **{k: v for k, v in job.args.items() if v is not None},
            cancel_event=job.cancel,
        )
    except Cancelled:
        job.status = "cancelled"
        return
    except PipelineError as exc:
        job.status = "failed"
        job.error = str(exc)
        return
    except Exception as exc:  # noqa: BLE001
        job.status = "failed"
        job.error = f"{type(exc).__name__}: {exc}"
        return
    if isinstance(result, tuple):  # (Edl, Job)
        edl_obj, pj = result
        job.edl = Path(pj.edl) if pj.edl else None
        job.manifest = Path(pj.manifest_path) if getattr(pj, "manifest_path", None) else None
    else:  # render-only path returned a Path
        job.output = Path(result)
    job.status = "completed"


def create_app(
    *,
    work_root: str | Path | None = None,
    max_upload_mb: int | None = None,
    max_workers: int | None = None,
) -> FastAPI:
    """Build the FastAPI app (factory for tests and embedding)."""
    from concurrent.futures import ThreadPoolExecutor

    global _executor
    work_root = Path(work_root).expanduser() if work_root else default_work_dir() / "web"
    max_upload_mb = int(os.environ.get("REELFORGE_MAX_UPLOAD_MB", max_upload_mb or 2048))
    max_bytes = max_upload_mb * 1024 * 1024
    max_workers = int(os.environ.get("REELFORGE_WEB_WORKERS", max_workers or 2))
    work_root.mkdir(parents=True, exist_ok=True)

    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="reelforge-web")
    _ensure_listener()

    app = FastAPI(title="ReelForge", version="1.2.0")
    app.state.work_root = work_root

    @app.get("/")
    def index() -> dict:
        return {"name": "reelforge", "endpoints": ["/run", "/jobs/{id}", "/edl/{id}", "/preview/{id}"]}

    @app.post("/run")
    def run(
        file: UploadFile = File(...),
        mode: str | None = Form(None),
        preset: str | None = Form(None),
        profile: str | None = Form(None),
        target: str | None = Form(None),
        retain: str | None = Form(None),
        aspect: str | None = Form(None),
        note: str | None = Form(None),
        model: str | None = Form(None),
        language: str | None = Form(None),
        no_captions: str | None = Form(None),
        crf: str | None = Form(None),
        dry_run: str | None = Form(None),
    ) -> dict:
        if file.filename and Path(file.filename).suffix.lower() not in _ALLOWED_EXT:
            raise HTTPException(400, f"unsupported video extension: {file.filename!r}")
        _validate_form(mode, target, retain, crf)

        # `mkdir(exist_ok=True)` on a short random id could silently adopt an
        # existing job directory and overwrite its input/manifest. Claim a fresh
        # directory atomically instead.
        for _ in range(8):
            job_id = uuid.uuid4().hex[:12]
            job_dir = work_root / job_id
            try:
                job_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:  # pragma: no cover - astronomically rare
                continue
        else:  # pragma: no cover
            raise HTTPException(500, "could not allocate a job directory")
        src = job_dir / f"input{Path(file.filename or 'video.mp4').suffix.lower()}"

        # stream upload with a hard size limit
        size = 0
        try:
            with open(src, "wb") as fh:
                while chunk := file.file.read(_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        fh.close()
                        src.unlink(missing_ok=True)
                        raise HTTPException(413, f"upload exceeds {max_upload_mb} MB limit")
                    fh.write(chunk)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(400, f"could not store upload: {exc}")

        out_name = f"output{src.suffix}"
        job = WebJob(
            id=job_id,
            input_path=src,
            work_dir=job_dir,
            output=job_dir / out_name,
            args={
                "mode": mode or "short",
                "preset": preset,
                "profile": profile,
                "target": float(target) if target is not None else None,
                "retain": float(retain) if retain is not None else None,
                "aspect": aspect,
                "note": note,
                "model": model,
                "language": language,
                "work_dir": job_dir,
                "dry_run": dry_run in ("1", "true", "True", "yes"),
                "no_captions": no_captions in ("1", "true", "True", "yes"),
                "crf": int(float(crf)) if crf is not None else None,
            },
        )
        with _JOBS_LOCK:
            _JOBS[job_id] = job
        _executor.submit(_worker, job)
        return {"id": job_id, "status": job.status, "work_dir": str(job_dir)}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        return job.snapshot()

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        if job.status != "running":
            raise HTTPException(409, f"job is {job.status}, not running")
        job.cancel.set()
        job.stage = "cancelling"
        return {"id": job_id, "status": "cancelling"}

    @app.get("/edl/{job_id}")
    def get_edl(job_id: str) -> FileResponse:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        if job.edl is None or not Path(job.edl).is_file():
            raise HTTPException(404, "EDL not available yet")
        return FileResponse(job.edl, media_type="application/json", filename=job.edl.name)

    @app.get("/preview/{job_id}")
    def get_preview(job_id: str) -> FileResponse:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        out = job.output
        if out is None or not Path(out).is_file():
            raise HTTPException(404, "preview not available yet")
        return FileResponse(out, media_type="video/mp4", filename=out.name)

    return app


def main(host: str | None = None, port: int | None = None) -> int:
    """Run the job API. Loopback only: the API is unauthenticated and can read
    and write local files through `source_path`, so binding it to a public
    interface would be a footgun."""
    import uvicorn

    host = host or os.environ.get("REELFORGE_WEB_HOST", "127.0.0.1")
    if not is_loopback(host):
        raise ValueError(
            f"refusing to listen on {host!r}: the job API is unauthenticated "
            "and must stay on loopback (127.0.0.1 / localhost / ::1)"
        )
    port = int(port or os.environ.get("REELFORGE_WEB_PORT", "8787"))
    # Built here, not at import: `create_app()` owns a ThreadPoolExecutor, and a
    # module-level instance leaked that pool (never shut down) for every process
    # that merely imported the module — including the test suite.
    uvicorn.run(create_app(), host=host, port=port)
    return 0


if __name__ == "__main__":
    main()
