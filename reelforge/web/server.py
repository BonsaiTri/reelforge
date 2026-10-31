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
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from .. import pipeline
from ..logging import on_progress
from ..pipeline import Cancelled, PipelineError

_CHUNK = 1 << 20
_TRUE = {"1", "true", "True", "yes", "on"}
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
    progress: float = 0.0
    started: float = field(default_factory=time.monotonic)

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started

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
            # The UI shows these instead of guessing from log text.
            "progress": self.progress,
            "elapsed": round(self.elapsed, 1),
            "args": {k: v for k, v in self.args.items() if k != "work_dir"},
        }


_tls = threading.local()
_JOBS: dict[str, WebJob] = {}
_JOBS_LOCK = threading.Lock()
_executor = None  # ThreadPoolExecutor, created in create_app
_listener_registered = False


LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"}

# Coarse, monotonic progress per stage. The pipeline reports stages, not
# sub-percentages, so the UI shows a stage bar rather than a fake percentage.
_STAGE_PROGRESS = {
    "probe": 0.03,
    "audio": 0.08,
    "clean": 0.12,
    "transcribe": 0.30,
    "alignment": 0.38,
    "diarize": 0.42,
    "proxy": 0.48,
    "signals": 0.55,
    "scenes": 0.62,
    "candidates": 0.68,
    "plan": 0.74,
    "edl": 0.78,
    "subtitles": 0.84,
    "render": 0.92,
}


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
    fraction = _STAGE_PROGRESS.get(stage.split()[0].lower())
    if fraction is not None:
        job.progress = fraction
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
        try:
            result = pipeline.run(
                job.input_path,
                job.output,
                **{k: v for k, v in job.args.items() if v is not None},
                cancel_event=job.cancel,
            )
        except Cancelled:
            job.status = "cancelled"
            job.stage = "cancelled"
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
            _edl_obj, pj = result
            job.edl = Path(pj.edl) if pj.edl else None
            job.manifest = (
                Path(pj.manifest_path) if getattr(pj, "manifest_path", None) else None
            )
        else:  # render-only path returned a Path
            job.output = Path(result)
        job.progress = 1.0
        job.status = "completed"
        job.stage = "done"
    finally:
        # The pool threads are long-lived: without this, `_tls.job` kept every
        # finished job and its log alive for the life of the process.
        _tls.job = None
        prune_jobs()


MAX_JOBS = 100


def prune_jobs(*, keep: int = MAX_JOBS) -> None:
    """Forget the oldest finished jobs beyond `keep`; never drop a live one."""
    with _JOBS_LOCK:
        excess = len(_JOBS) - keep
        if excess <= 0:
            return
        finished = sorted(
            (j for j in _JOBS.values() if j.status != "running"),
            key=lambda j: j.started,
        )
        for job in finished[:excess]:
            _JOBS.pop(job.id, None)


def _user_data_dir() -> Path:
    """Per-user writable directory for jobs, cache and logs."""
    from ..config import user_data_dir

    return user_data_dir()


def create_app(
    *,
    work_root: str | Path | None = None,
    max_upload_mb: int | None = None,
    max_workers: int | None = None,
) -> FastAPI:
    """Build the FastAPI app (factory for tests and embedding)."""
    from concurrent.futures import ThreadPoolExecutor

    global _executor
    if work_root is not None:
        work_root = Path(work_root).expanduser()
    else:
        # `Path.cwd()/work` breaks badly for a double-clicked desktop app (cwd
        # is `/` on macOS, the exe folder on Windows, often unwritable). Prefer
        # an explicit env var, then the user's data dir.
        env = os.environ.get("REELFORGE_WORK")
        if env:
            work_root = Path(env).expanduser()
        else:
            base = Path(os.environ.get("REELFORGE_HOME") or _user_data_dir())
            work_root = base / "work"
    max_upload_mb = int(os.environ.get("REELFORGE_MAX_UPLOAD_MB", max_upload_mb or 2048))
    max_bytes = max_upload_mb * 1024 * 1024
    max_workers = int(os.environ.get("REELFORGE_WEB_WORKERS", max_workers or 2))
    work_root.mkdir(parents=True, exist_ok=True)

    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="reelforge-web")
    _ensure_listener()

    app = FastAPI(title="ReelForge", version="1.2.0")
    app.state.work_root = work_root

    @app.get("/health")
    def health() -> dict:
        """Cheap readiness probe: no filesystem scan, no model, no network."""
        return {"status": "ok", "app": "reelforge"}

    @app.get("/api/options")
    def options() -> dict:
        """Everything the UI needs to build its form, from the real defaults.

        Read from the same tables the CLI validates against — a hard-coded list
        here drifts, and the drift shows up as a form that offers a preset the
        backend rejects.
        """
        from ..cli import PROFILES
        from ..config import ASR_BACKENDS, ASR_QUALITIES, SUBTITLE_ENGINES, FeatureSettings
        from ..engine.captions import PRESET_DIR
        from ..format import FORMATS

        settings = FeatureSettings.from_env()
        return {
            "modes": ["short", "longform"],
            "aspects": ["source", "16:9", "9:16", "1:1", "4:5", "4:3"],
            "profiles": list(PROFILES),
            "presets": sorted(q.stem for q in PRESET_DIR.glob("*.json")),
            "subtitle_engines": list(SUBTITLE_ENGINES),
            "asr_backends": list(ASR_BACKENDS),
            "default_asr_backend": settings.asr_backend,
            "asr_qualities": list(ASR_QUALITIES),
            "framings": sorted(FORMATS),
            "features": {
                "clean_audio": bool(settings.clean_audio),
                "diarize": bool(settings.diarize),
                "auto_reframe": bool(settings.auto_reframe),
            },
            "work_dir": str(work_root),
        }

    @app.get("/api/doctor")
    def doctor() -> dict:
        """Environment report: what this build can actually do.

        The UI shows this before the first upload so a missing FFmpeg or a
        missing ASR stack is an explained banner, not a mysterious 500 in the
        middle of a job.
        """
        from .. import doctor as doctor_mod

        return doctor_mod.report()

    @app.get("/")
    def index():
        from ..desktop import INDEX_HTML

        if INDEX_HTML.is_file():
            return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))
        return {
            "name": "reelforge",
            "endpoints": ["/run", "/jobs/{id}", "/edl/{id}", "/preview/{id}", "/api/doctor"],
        }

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
        subtitle_engine: str | None = Form(None),
        asr_backend: str | None = Form(None),
        asr_quality: str | None = Form(None),
        auto_reframe: str | None = Form(None),
        clean_audio: str | None = Form(None),
        diarize: str | None = Form(None),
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
                # Optional feature gates the GUI exposes as switches. Unset
                # means "whatever the environment says", which is why they are
                # dropped by the `v is not None` filter in _worker.
                "subtitle_engine": subtitle_engine or None,
                "asr_backend": asr_backend or None,
                "asr_quality": asr_quality or None,
                "auto_reframe": None if auto_reframe is None else auto_reframe in _TRUE,
                "clean_audio": None if clean_audio is None else clean_audio in _TRUE,
                "diarize": None if diarize is None else diarize in _TRUE,
            },
        )
        with _JOBS_LOCK:
            _JOBS[job_id] = job
        _executor.submit(_worker, job)
        return {"id": job_id, "status": job.status, "work_dir": str(job_dir)}

    @app.get("/jobs")
    def list_jobs() -> dict:
        """Recent jobs, newest first — what the desktop app shows on open."""
        with _JOBS_LOCK:
            jobs = sorted(_JOBS.values(), key=lambda j: j.started, reverse=True)
        return {"jobs": [j.snapshot() for j in jobs[:50]]}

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
