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

import json
import math
import mimetypes
import os
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from .. import jobs, pipeline
from ..engine import motion as motion_engine
from ..logging import on_progress, on_stage
from ..pipeline import Cancelled, PipelineError

_CHUNK = 1 << 20
_TRUE = {"1", "true", "True", "yes", "on"}
_FALSE = {"0", "false", "False", "no", "off"}
_ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts", ".m2ts", ".mpg", ".mpeg"}
# Voice-cloning reference audio the TTS endpoint can ingest as-is (or
# transcode to) — anything ffmpeg can demux is fine for storage; this list
# only guards the upload form.
_VO_AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".opus"}


@dataclass
class WebJob:
    id: str
    # queued: accepted, waiting for a pool slot. The distinction matters: a
    # queued job has no pipeline running, so "cancel" must not claim it did.
    busy: bool = False
    status: str = "queued"  # queued | running | completed | failed | cancelled
    stage: str = "queued"
    log: list = field(default_factory=list)
    input_path: Path | None = None
    work_dir: Path | None = None
    output: Path | None = None
    edl: Path | None = None
    manifest: Path | None = None
    error: str | None = None
    #: RF-06: QA disposition of the produced artifact, independent of the
    #: technical completion status — "no-ship" means the MP4 exists but is a
    #: labelled draft, never release output.
    qa_disposition: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    args: dict = field(default_factory=dict)
    llm_endpoint: str | None = None
    progress: float = 0.0
    started: float = field(default_factory=time.monotonic)
    #: monotonic stamp when the job reached a terminal state. Without it,
    #: `elapsed` kept ticking after completion and the session list showed a
    #: finished 50 s job as "611.8s" minutes later.
    finished: float | None = None
    # Writers (pipeline progress listener, cancel endpoint, worker) and readers
    # (snapshot) share this lock: the log is truncated and sliced concurrently.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def elapsed(self) -> float:
        """Seconds of work: frozen once the job is terminal."""
        end = self.finished if self.finished is not None else time.monotonic()
        return max(0.0, end - self.started)

    @property
    def has_video(self) -> bool:
        return bool(self.output) and Path(self.output).is_file()

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "id": self.id,
                "status": self.status,
                "stage": self.stage,
                "log": list(self.log[-200:]),
                "error": self.error,
                "input": str(self.input_path) if self.input_path else None,
                "output": str(self.output) if self.output else None,
                "edl": str(self.edl) if self.edl else None,
                "manifest": str(self.manifest) if self.manifest else None,
                # The UI shows these instead of guessing from log text.
                "progress": self.progress,
                "elapsed": round(self.elapsed, 1),
                "llm_endpoint": self.llm_endpoint,
                "args": {
                    **{k: v for k, v in self.args.items()
                       if k not in ('work_dir', 'llm_url', 'tts_url', 'script_text', 'prompt',
                                    'ref_text', 'instructions', 'vo_ref')},
                    **({"script_input": bool(self.args.get("script_text"))}
                       if self.args.get("kind") == "motion" else {}),
                },
                # A dry run completes with an EDL and no media; the UI must not
                # offer a video that will 404.
                "has_video": self.has_video,
                # RF-06: the UI shows QA disposition and whether an explicit
                # resume is allowed (failed/cancelled/interrupted only).
                "qa_disposition": self.qa_disposition,
                "resumable": self.status in ("failed", "cancelled", "interrupted"),
            }


_tls = threading.local()

# Per-app state, not module state. These used to be module globals, which meant
# a second `create_app()` (the desktop window plus `reelforge serve`, or a test
# fixture) served the *first* app's jobs — including /edl and /preview paths
# from a different work root — and silently ignored its own max_workers.
MAX_JOBS = 100


class JobRegistry:
    """Jobs + worker pool for one app instance."""

    def __init__(self, max_workers: int, *, keep: int = MAX_JOBS) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.jobs: dict[str, WebJob] = {}
        self.lock = threading.RLock()
        self.policy = None
        self.keep = keep
        self.executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="reelforge-web"
        )

    def add(self, job: WebJob) -> None:
        with self.lock:
            self.jobs[job.id] = job

    def enqueue(self, job):
        with self.lock:
            if self.policy:
                raise HTTPException(409, "Server is stopping")
            job.busy = True
            self.add(job)
            self.executor.submit(_worker, job, self)

    def get(self, job_id: str) -> WebJob | None:
        with self.lock:
            return self.jobs.get(job_id)

    def recent(self, limit: int = 50) -> list[WebJob]:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j.started, reverse=True)
        return jobs[:limit]

    def prune(self) -> None:
        """Bound the in-memory list only. History eviction isn't disk cleanup."""
        with self.lock:
            excess = len(self.jobs) - self.keep
            if excess <= 0:
                return
            finished = sorted(
                (j for j in self.jobs.values() if not j.busy and j.status not in ("queued", "running")),
                key=lambda j: j.started,
            )
            dropped = finished[:excess]
            for job in dropped:
                self.jobs.pop(job.id, None)


    def shutdown(self) -> None:
        """Stop the pool so closing the window actually exits the process.

        ThreadPoolExecutor registers an atexit hook that joins its non-daemon
        threads: without this, closing the GUI left ReelForge.exe running until
        the current render finished (or forever, if a stage hung).
        """
        self.executor.shutdown(wait=False, cancel_futures=True)


LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1", "0:0:0:0:0:0:0:1"}

# Coarse, monotonic progress per stage. The pipeline reports stages, not
# sub-percentages, so the UI shows a stage bar rather than a fake percentage.
_STAGE_PROGRESS = {
    "probe": 0.03,
    "audio": 0.08,
    "clean": 0.12,
    # Motion pipeline (prompt -> script -> voice -> hyperframes -> render):
    # there is no probe/transcribe, and the voice is synthesized before the
    # composition exists, so its bar sits well ahead of the render stage.
    "script": 0.15,
    "voice": 0.45,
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
    "hyperframes": 0.86,
    "tts": 0.88,
    "render": 0.92,
    # The ship-gate QA runs after the render lands and before "done".
    "qa": 0.96,
    # Longform's dead-air removal runs after candidates but before planning.
    "silence": 0.71,
    "done": 1.0,
    # NB: "run" is the logger tag on every pipeline message and deliberately
    # has no fraction — it is not a stage. `test_progress_map_covers_every_
    # emitted_stage` fails the build if a new `stage_done()` name is unmapped.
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
        on_stage(_route_stage)
        _listener_registered = True


_listener_registered = False


def _route_stage(stage: str) -> None:
    """Stage listener: move the current job's bar when a stage really ends.

    The message listener cannot do this: every pipeline log line is tagged
    `[run]`, so `_STAGE_PROGRESS[stage]` missed and `job.progress` sat at 0.0
    for an entire render — a 115 s job showed a 0% bar from start to finish.
    `Job.stage_done()` is the authoritative signal, so it is what we map.
    """
    job = getattr(_tls, "job", None)
    if job is None:
        return
    fraction = _STAGE_PROGRESS.get(stage.split()[0].lower())
    if fraction is None:
        return
    with job.lock:
        if fraction > job.progress:
            job.progress = fraction
        # The bar alone is coarse; the stage label is what tells the user
        # whether it is transcribing or encoding.
        job.stage = stage


def _route_progress(stage: str, msg: str) -> None:
    """Progress listener: route (stage, msg) to the job on the current thread."""
    job = getattr(_tls, "job", None)
    if job is None:
        return
    with job.lock:
        # Deliberately NOT `job.stage = stage`: pipeline log lines are all
        # tagged "run", and that overwrote the real stage label ("transcribe",
        # "render") that _route_stage derives from Job.stage_done().
        if stage == "llm-endpoint":
            job.llm_endpoint = msg
        job.log.append(f"[{stage}] {msg}")
        if len(job.log) > 500:
            del job.log[: len(job.log) - 500]


def _validate_url(name: str, value: str | None) -> None:
    """Validate that *value* is a well-formed http(s) URL; raise 400 otherwise."""
    from urllib.parse import urlsplit

    raw = (value or '').strip(' ')
    if not raw:
        return
    try:
        if '?' in raw or '#' in raw:
            raise ValueError
        for c in raw:
            if c.isspace() or ord(c) < 33 or ord(c) == 127 or c == '\\':
                raise ValueError
        parsed = urlsplit(raw)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError
        if parsed.username is not None or parsed.password is not None:
            raise ValueError
        _ = parsed.port  # raises ValueError on malformed port
        if parsed.port == 0:
            raise ValueError
    except ValueError:
        raise HTTPException(400, f'{name} must be a valid http(s) URL') from None


def _validate_form(
    mode: str | None,
    target: str | None,
    retain: str | None,
    crf: str | None,
    preset: str | None = None,
    profile: str | None = None,
    aspect: str | None = None,
    subtitle_engine: str | None = None,
    asr_backend: str | None = None,
    asr_quality: str | None = None,
    no_captions: str | None = None,
    dry_run: str | None = None,
    auto_reframe: str | None = None,
    clean_audio: str | None = None,
    diarize: str | None = None,
    vo_mode: str | None = None,
    llm_url: str | None = None,
    tts_url: str | None = None,
) -> None:
    if mode not in (None, "short", "longform"):
        raise HTTPException(400, f"mode must be short or longform, got {mode!r}")
    if preset:
        # Style.load would happily treat a path-like value as a file and
        # parse it as a style preset: whitelist bundled preset names.
        from ..engine.captions import PRESET_DIR

        available = sorted(q.stem for q in PRESET_DIR.glob("*.json"))
        if preset not in available:
            raise HTTPException(
                400, f"unknown preset: {preset!r} (available: {', '.join(available)})"
            )
    for name, raw, lo, hi in (
        ("target", target, 0.0, math.inf),
        ("retain", retain, 0.0, 1.0),
        ("crf", crf, 0, 51),
    ):
        if raw is None:
            continue
        try:
            v = float(raw)
        except ValueError:
            raise HTTPException(400, f"{name} must be a number") from None
        if not math.isfinite(v) or not (lo < v <= hi if name != "crf" else 0 <= v <= hi):
            raise HTTPException(400, f"{name} out of range")
    # Enum-typed fields: reject unknown values here with a 400 instead of
    # letting a bogus backend/engine/profile fail deep inside the pipeline.
    from ..cli import ASPECTS, PROFILES
    from ..config import ASR_BACKENDS, ASR_QUALITIES, SUBTITLE_ENGINES
    from ..engine.render import VO_MODES

    for name, value, allowed in (
        ("profile", profile, PROFILES),
        ("aspect", aspect, ASPECTS),
        ("subtitle_engine", subtitle_engine, SUBTITLE_ENGINES),
        ("asr_backend", asr_backend, ASR_BACKENDS),
        ("asr_quality", asr_quality, ASR_QUALITIES),
        ("vo_mode", vo_mode, VO_MODES),
    ):
        if value is None or value == "":
            continue
        if value not in allowed:
            raise HTTPException(
                400, f"invalid {name}: {value!r} (expected one of {', '.join(allowed)})"
            )
    # Per-job endpoint overrides (GUI "Custom endpoints"): when set, they win
    # over env/tts.json/settings for this job; must be absolute http(s) URLs.
    for name, value in (("llm_url", llm_url), ("tts_url", tts_url)):
        _validate_url(name, value)
    # Boolean switches: the GUI sends "1"/"true" and "0"/"false"; reject
    # anything that isn't a recognizable spelling.
    for name, value in (
        ("no_captions", no_captions),
        ("dry_run", dry_run),
        ("auto_reframe", auto_reframe),
        ("clean_audio", clean_audio),
        ("diarize", diarize),
    ):
        # An empty string means "unset" (clients other than the GUI may omit
        # the value as "" rather than not sending the field at all).
        if value is None or value == "" or value in _TRUE or value in _FALSE:
            continue
        raise HTTPException(400, f"{name} must be a true/false switch, got {value!r}")


def _adopt_from_manifest(job: WebJob) -> None:
    """Adopt the pipeline manifest's QA disposition on failure paths (RF-06).

    A QA-rejected render leaves the file on disk and the manifest records
    ``qa_disposition: no-ship``; the web job must label it a draft so the
    preview endpoint serves it clearly marked — never as completed output.
    Bounded: scans one job-directory level, newest manifest wins.
    """
    if job.work_dir is None:
        return
    jobs_root = job.work_dir / "jobs"
    if not jobs_root.is_dir():
        return
    best: Path | None = None
    best_mtime = -1.0
    try:
        candidates = sorted(jobs_root.iterdir())
    except OSError:
        return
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
        return
    try:
        data = json.loads(best.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(data, dict):
        return
    with job.lock:
        job.manifest = best
        disp = data.get("qa_disposition")
        if isinstance(disp, str) and disp:
            job.qa_disposition = disp
        # RF-06: a QA-rejected render leaves the MP4 on disk and the job
        # failed — the web layer must still be able to PREVIEW it as a
        # labelled draft (never as completed output). Adopt the manifest's
        # output path only for the no-ship disposition.
        if disp == jobs.QA_NO_SHIP and job.output is None:
            out_val = data.get("output")
            if isinstance(out_val, str) and out_val:
                out_path = Path(out_val)
                # RF-18 containment: the manifest is untrusted input — adopt
                # the output only when it resolves inside this job's work
                # directory, so a doctored manifest cannot point the preview
                # endpoint at an arbitrary file.
                if job.work_dir is not None:
                    try:
                        contained = job.work_dir.resolve() in out_path.resolve().parents
                    except OSError:
                        contained = False
                    if not contained:
                        out_path = None
                if out_path is not None and out_path.is_file():
                    job.output = out_path


def _worker(job: WebJob, registry: JobRegistry) -> None:
    _tls.job = job
    try:
        with job.lock:
            if job.status == "queued":
                job.status = "running"
            # A cancel that arrived while the job sat in the queue must not be
            # forgotten just because the work had not started yet.
            cancelled_early = job.cancel.is_set()
        if cancelled_early:
            _settle(job, "cancelled", stage="cancelled")
            return
        try:
            if job.args.get("kind") == "motion":
                # Motion jobs have no source media: the input is a prompt or
                # pasted narration, and the pipeline builds composition + voice.
                _motion_kw = {}
                if job.args.get("script_text"):
                    _motion_kw["script_text"] = job.args["script_text"]
                if job.args.get("voice_backend"):
                    _motion_kw["voice_backend"] = job.args["voice_backend"]
                if job.args.get("ref_text"):
                    _motion_kw["ref_text"] = job.args["ref_text"]
                if job.args.get("instructions"):
                    _motion_kw["instructions"] = job.args["instructions"]
                result = pipeline.run_motion(
                    job.args["prompt"],
                    job.output,
                    aspect=job.args.get("aspect") or "9:16",
                    target_seconds=float(job.args.get("target_seconds") or 30.0),
                    style=job.args.get("style"),
                    theme=job.args.get("theme") or None,
                    work_dir=job.work_dir,
                    dry_run=bool(job.args.get("dry_run")),
                    vo_ref=Path(job.args["vo_ref"]) if job.args.get("vo_ref") else None,
                    tts_url=job.args.get("tts_url"),
                    llm_url=job.args.get("llm_url"),
                    cancel_event=job.cancel,
                    **_motion_kw,
                )
            else:
                result = pipeline.run(
                    job.input_path,
                    job.output,
                    **{k: v for k, v in job.args.items() if v is not None},
                    cancel_event=job.cancel,
                )
        except Cancelled:
            _settle(job, "cancelled", stage="cancelled")
            _adopt_from_manifest(job)
            return
        except PipelineError as exc:
            _settle(job, "failed", error=str(exc))
            _adopt_from_manifest(job)
            return
        except Exception as exc:  # noqa: BLE001
            _settle(job, "failed", error=f"{type(exc).__name__}: {exc}")
            _adopt_from_manifest(job)
            return
        if isinstance(result, tuple):  # (Edl, Job)
            _edl_obj, pj = result
            with job.lock:
                job.edl = Path(pj.edl) if pj.edl else None
                job.manifest = (
                    Path(pj.manifest_path) if getattr(pj, "manifest_path", None) else None
                )
                if getattr(pj, "output", None):
                    job.output = Path(pj.output)
                job.qa_disposition = getattr(pj, "qa_disposition", None)
        else:  # render-only path returned a Path
            with job.lock:
                job.output = Path(result)
        _settle(job, "completed", stage="done", progress=1.0)
    finally:
        # The pool threads are long-lived: without this, `_tls.job` kept every
        # finished job and its log alive for the life of the process.
        _tls.job = None
        with registry.lock:
            job.busy = False
            registry.prune()


def _worker_resume(job: WebJob, registry: JobRegistry, job_dir: Path) -> None:
    """Re-run an explicitly resumed job from its existing job directory (RF-06).

    The pipeline reuses valid upstream stages through the engine cache; only
    missing/invalidated stages recompute. Never automatic — only the
    /resume endpoint (or the CLI ``resume`` command) reaches this.
    """
    _tls.job = job
    try:
        with job.lock:
            if job.status == "queued":
                job.status = "running"
            cancelled_early = job.cancel.is_set()
        if cancelled_early:
            _settle(job, "cancelled", stage="cancelled")
            return
        try:
            result = pipeline.resume_job(job_dir, cancel_event=job.cancel)
        except Cancelled:
            _settle(job, "cancelled", stage="cancelled")
            return
        except PipelineError as exc:
            _settle(job, "failed", error=str(exc))
            _adopt_from_manifest(job)
            return
        except Exception as exc:  # noqa: BLE001
            _settle(job, "failed", error=f"{type(exc).__name__}: {exc}")
            _adopt_from_manifest(job)
            return
        if isinstance(result, tuple):  # (Edl, Job)
            _edl_obj, pj = result
            with job.lock:
                job.edl = Path(pj.edl) if pj.edl else None
                job.manifest = (
                    Path(pj.manifest_path) if getattr(pj, "manifest_path", None) else None
                )
                if getattr(pj, "output", None):
                    job.output = Path(pj.output)
                job.qa_disposition = getattr(pj, "qa_disposition", None)
        else:
            with job.lock:
                job.output = Path(result)
        _settle(job, "completed", stage="done", progress=1.0)
    finally:
        _tls.job = None
        with registry.lock:
            job.busy = False
            registry.prune()


def _settle(
    job: WebJob,
    status: str,
    *,
    stage: str | None = None,
    error: str | None = None,
    progress: float | None = None,
) -> None:
    with job.lock:
        job.status = status
        # Freeze the clock exactly once: a cancelled/failed job that is
        # re-settled must keep its original duration.
        if job.finished is None and status in ("completed", "failed", "cancelled"):
            job.finished = time.monotonic()
        if stage is not None:
            job.stage = stage
        if error is not None:
            job.error = error
        if progress is not None:
            job.progress = progress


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
    work_root = work_root.resolve()

    _ensure_listener()
    # RF-06: after a crash/restart, manifests left in queued/running are
    # marked interrupted so history tells the truth and the jobs become
    # explicitly resumable. Bounded scan, no network calls, never re-runs.
    try:
        _recovered = jobs.recover_stale(work_root)
        if _recovered["marked"]:
            print(f"recovery: marked {_recovered['marked']} stale job(s) "
                  f"interrupted (scanned {_recovered['scanned']})")
    except Exception:  # noqa: BLE001 - recovery must never block startup
        pass
    registry = JobRegistry(max_workers)
    from .history import load_history
    _t0 = time.monotonic()
    for _i, _saved in enumerate(load_history(work_root, registry.keep)):
        _completed = _saved["status"] == "completed"
        _job = WebJob(
            id=_saved["id"],
            status=_saved["status"],
            stage="done" if _completed else _saved["status"],
            input_path=Path(_saved["input"]) if _saved.get("input") else None,
            manifest=Path(_saved["manifest"]),
            output=(Path(_saved["output"]) if _completed and _saved.get("output")
                    else Path(_saved["draft_output"]) if _saved.get("draft_output") else None),
            edl=Path(_saved["edl"]) if _completed and _saved.get("edl") else None,
            qa_disposition=_saved.get("qa_disposition"),
            args={"mode": _saved["mode"], **({"kind": "motion"} if _saved["mode"] == "motion" else {})},
            progress=1.0 if _completed else 0.0,
            started=_t0 + _i * 1e-6,
            finished=_t0 + _i * 1e-6,
        )
        registry.add(_job)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        registry.shutdown()

    app = FastAPI(title="ReelForge", version="1.2.0", lifespan=lifespan)
    app.state.work_root = work_root
    app.state.registry = registry

    @app.middleware("http")
    async def _reject_oversize(request, call_next):
        """Refuse a huge POST before Starlette spools it to the temp dir.

        The per-file streaming check in /run only bounds the copy into the job
        directory: python-multipart has already written the whole body to a
        SpooledTemporaryFile by then, so a 20 GB upload fills /tmp first and
        learns about the limit afterwards.
        """
        if request.url.path == "/run":
            raw = request.headers.get("content-length")
            if raw and raw.isdigit() and int(raw) > max_bytes + (1 << 20):
                return JSONResponse(
                    {"detail": f"upload exceeds {max_upload_mb} MB limit"}, status_code=413
                )
        return await call_next(request)

    @app.middleware("http")
    async def _guard_browser_abuse(request, call_next):
        """RF-18: close browser-mediated abuse of the unauthenticated job API.

        The API binds loopback-only and has no auth (by design — it serves the
        local shell), so the threats are browser-mediated:

        * **Cross-origin CSRF** — a page on any other origin issuing state-
          changing requests. Browsers attach ``Origin`` to cross-origin POSTs
          (and to same-origin POSTs too), so a mismatched ``Origin`` is
          refused. Clients that send no ``Origin`` (CLI, curl, the desktop
          handshake) are unaffected.
        * **DNS rebinding** — an attacker domain whose DNS resolves to
          127.0.0.1. The page would then be *same-origin* with the API, so
          the Origin check alone does not stop it; the ``Host`` header names
          the attacker's domain and is refused here. Browsers set ``Host``
          from the URL and scripts cannot override it (forbidden header name),
          so this cannot be forged from a page.

        The literal ``testserver`` Host is Starlette's TestClient convention.
        A browser cannot send it (forbidden header), so allowing it costs
        nothing against browser abuse.
        """
        host_header = request.headers.get("host", "")
        if host_header and host_header != "testserver":
            try:
                hostname = urlsplit(f"//{host_header}").hostname or ""
            except ValueError:
                hostname = ""
            if not is_loopback(hostname):
                return JSONResponse(
                    {"detail": f"refusing request with Host {host_header!r}: "
                               "the job API serves loopback only"},
                    status_code=403,
                )
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                own = str(request.base_url).rstrip("/")
                if origin.rstrip("/") != own:
                    return JSONResponse(
                        {"detail": f"cross-origin request refused: Origin {origin!r}"},
                        status_code=403,
                    )
        return await call_next(request)

    @app.get('/dashboard.js')
    def dashboard_js():
        return FileResponse(Path(__file__).parent / 'ui/dashboard.js', media_type='text/javascript',
                            headers={'Cache-Control': 'no-store'})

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
        from ..engine.render import VO_MODES
        from ..format import FORMATS
        from ..local_pack import asset, bundled_ming, denoiser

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
                "voice_over": True,
            },
            "packaged": {
                "reframe": bool(asset('yolov8n.pt')),
                "denoise": bool(denoiser()),
                "ming": bool(bundled_ming() and asset('ming/model/model.safetensors')),
            },
            "vo_modes": list(VO_MODES),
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

    @app.get("/studio", include_in_schema=False)
    @app.get("/")
    def index():
        from ..desktop import INDEX_HTML

        if INDEX_HTML.is_file():
            studio = INDEX_HTML.with_name('studio.html').read_text(encoding='utf-8')
            page = INDEX_HTML.read_text(encoding='utf-8').replace('<!-- STUDIO_WORKSPACE -->', studio, 1)
            return HTMLResponse(page, headers={'Cache-Control': 'no-store'})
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
        vo_script: UploadFile | None = Form(None),
        vo_ref: UploadFile | None = Form(None),
        vo_mode: str | None = Form(None),
        llm_url: str | None = Form(None),
        tts_url: str | None = Form(None),
    ) -> dict:
        if file.filename and Path(file.filename).suffix.lower() not in _ALLOWED_EXT:
            raise HTTPException(400, f"unsupported video extension: {file.filename!r}")
        _validate_form(
            mode, target, retain, crf, preset,
            profile, aspect, subtitle_engine, asr_backend, asr_quality,
            no_captions, dry_run, auto_reframe, clean_audio, diarize,
            vo_mode=vo_mode,
            llm_url=llm_url,
            tts_url=tts_url,
        )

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

        # Optional voice-over uploads: a plain-text script and an optional
        # voice-cloning reference (a short clip of the voice to imitate).
        vo_script_path: Path | None = None
        vo_ref_path: Path | None = None
        if vo_script is not None:
            ext = Path(vo_script.filename or "script.txt").suffix.lower() or ".txt"
            vo_script_path = job_dir / f"vo_script{ext}"
        if vo_ref is not None:
            ref_ext = Path(vo_ref.filename or "ref.wav").suffix.lower()
            if ref_ext not in _VO_AUDIO_EXT:
                raise HTTPException(
                    400,
                    f"unsupported voice-reference extension: {vo_ref.filename!r} "
                    f"(expected {'/'.join(_VO_AUDIO_EXT)})",
                )
            vo_ref_path = job_dir / f"vo_ref{ref_ext}"

        # stream upload with a hard size limit
        size = 0
        try:
            with open(src, "wb") as fh:
                while chunk := file.file.read(_CHUNK):
                    size += len(chunk)
                    if size > max_bytes:
                        fh.close()
                        src.unlink(missing_ok=True)
                        # The job dir has no _JOBS entry, so nothing else will
                        # ever clean it up: one orphan per rejected upload.
                        shutil.rmtree(job_dir, ignore_errors=True)
                        raise HTTPException(413, f"upload exceeds {max_upload_mb} MB limit")
                    fh.write(chunk)
            for up, dest, limit in (
                (vo_script, vo_script_path, 4 * 1024 * 1024),
                (vo_ref, vo_ref_path, 64 * 1024 * 1024),
            ):
                if up is None or dest is None:
                    continue
                up_size = 0
                with open(dest, "wb") as fh:
                    while chunk := up.file.read(_CHUNK):
                        up_size += len(chunk)
                        if up_size > limit:
                            fh.close()
                            dest.unlink(missing_ok=True)
                            shutil.rmtree(job_dir, ignore_errors=True)
                            raise HTTPException(
                                413, f"voice-over upload exceeds {limit // (1024 * 1024)} MB limit"
                            )
                        fh.write(chunk)
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(400, f"could not store upload: {exc}") from exc

        # Always mp4: ffmpeg picks the muxer from the extension, and h264+aac
        # in a .webm/.avi/.mpg container is a hard failure, not a preference.
        out_name = "output.mp4"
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
                # Voice over: script text + optional cloning reference, stored
                # in the job dir. Endpoints default to env / tts.json / LLM
                # settings; per-job overrides win when the GUI sends them.
                "vo_script": vo_script_path,
                "vo_ref": vo_ref_path,
                "vo_mode": vo_mode or None,
                "tts_url": (tts_url or "").strip() or None,
                "llm_url": (llm_url or "").strip() or None,
            },
        )
        registry.enqueue(job)
        return {"id": job_id, "status": job.status, "work_dir": str(job_dir)}

    # Motion aspect whitelist: full-frame generated video needs a fixed
    # canvas, so "source" (follow the input) is not an option here.
    _MOTION_ASPECTS = ("9:16", "16:9", "1:1", "4:5", "4:3")

    @app.post("/motion")
    def create_motion(
        prompt: str | None = Form(None),
        aspect: str | None = Form(None),
        target: str | None = Form(None),
        style: str | None = Form(None),
        theme: str | None = Form(None),
        dry_run: str | None = Form(None),
        vo_ref: UploadFile | None = Form(None),
        tts_url: str | None = Form(None),
        llm_url: str | None = Form(None),
        script_text: str | None = Form(None),
        voice_backend: str | None = Form(None),
        ref_text: str | None = Form(None),
        instructions: str | None = Form(None),
    ) -> dict:
        """Render a prompt or pasted narration as a narrated motion-graphics MP4."""
        if voice_backend is not None:
            voice_backend = voice_backend.strip().lower() or None
        _VOICE_BACKENDS = ("auto", "windows", "ming", "ming-local")
        if voice_backend and voice_backend not in _VOICE_BACKENDS:
            raise HTTPException(
                400, f"invalid voice_backend: {voice_backend!r} "
                     f"(expected one of {', '.join(_VOICE_BACKENDS)})"
            )
        if script_text is not None:
            if prompt and prompt.strip():
                raise HTTPException(400, "provide either prompt or script_text, not both")
            try:
                motion_engine.script_from_text(script_text)
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from None
            llm_url = None
        else:
            prompt = (prompt or "").strip()
            if len(prompt) < 12:
                raise HTTPException(
                    400, "prompt must be at least 12 characters — give the film a subject and a vibe"
                )
        if voice_backend == "windows":
            if tts_url:
                raise HTTPException(400, "voice_backend 'windows' cannot be combined with tts_url")
            if vo_ref is not None:
                raise HTTPException(400, "voice_backend 'windows' cannot be combined with vo_ref")
        if voice_backend == "ming-local":
            if tts_url:
                raise HTTPException(400, "voice_backend 'ming-local' cannot be combined with tts_url")
        aspect = aspect or "9:16"
        if aspect not in _MOTION_ASPECTS:
            raise HTTPException(
                400, f"invalid aspect: {aspect!r} (expected one of {', '.join(_MOTION_ASPECTS)})"
            )
        try:
            target_s = float(target) if target is not None else 30.0
        except ValueError:
            raise HTTPException(400,
                                 f"target must be a number of seconds, got {target!r}") from None
        if not math.isfinite(target_s) or target_s < 5:
            raise HTTPException(400, "target must be a finite number of at least 5 seconds")
        style = (style or "").strip() or None
        theme = (theme or "").strip() or None
        if theme and len(theme) > 600:
            raise HTTPException(400, "theme must be at most 600 characters")
        if style and style not in motion_engine.PALETTES:
            raise HTTPException(
                400, f"invalid style: {style!r} (expected one of {', '.join(motion_engine.PALETTES)})"
            )
        for name, value in (("llm_url", llm_url), ("tts_url", tts_url)):
            _validate_url(name, value)
        if dry_run is not None and dry_run != "" and dry_run not in _TRUE and dry_run not in _FALSE:
            raise HTTPException(400, f"dry_run must be a true/false switch, got {dry_run!r}")

        for _ in range(8):
            job_id = uuid.uuid4().hex[:12]
            job_dir = work_root / job_id
            try:
                job_dir.mkdir(parents=True, exist_ok=False)
                break
            except FileExistsError:
                continue
        else:
            raise HTTPException(500, "could not allocate a job directory")

        # Optional voice-cloning reference (Ming TTS ingests wav/mp3/m4a/... as-is).
        vo_ref_path: Path | None = None
        if vo_ref is not None:
            ref_ext = Path(vo_ref.filename or "ref.wav").suffix.lower() or ".wav"
            if ref_ext not in _VO_AUDIO_EXT:
                raise HTTPException(
                    400,
                    f"unsupported voice-reference extension: {vo_ref.filename!r} "
                    f"(expected {'/'.join(sorted(_VO_AUDIO_EXT))})",
                )
            vo_ref_path = job_dir / f"vo_ref{ref_ext}"
            try:
                size = 0
                with open(vo_ref_path, "wb") as fh:
                    while chunk := vo_ref.file.read(_CHUNK):
                        size += len(chunk)
                        if size > 64 * 1024 * 1024:
                            raise HTTPException(413, "voice reference exceeds 64 MB limit")
                        fh.write(chunk)
            except HTTPException:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise
            except Exception as exc:  # noqa: BLE001 - cleanup + friendly error
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(400,
                                    f"could not store voice reference: {exc}") from exc

        job = WebJob(
            id=job_id,
            input_path=None,
            work_dir=job_dir,
            output=job_dir / "output.mp4",
            args={
                "kind": "motion",
                "mode": "motion",
                "prompt": prompt or "",
                "aspect": aspect,
                "target_seconds": target_s,
                "style": style,
                **({"theme": theme} if theme else {}),
                "work_dir": job_dir,
                "dry_run": dry_run in _TRUE,
                "vo_ref": vo_ref_path,
                "tts_url": (tts_url or "").strip() or None,
                "llm_url": (llm_url or "").strip() or None,
                **({"script_text": script_text} if script_text else {}),
                **({"voice_backend": voice_backend} if voice_backend else {}),
                **({"ref_text": ref_text} if ref_text else {}),
                **({"instructions": instructions.strip()} if instructions and instructions.strip() else {}),
            },
        )
        registry.enqueue(job)
        return {"id": job_id, "status": job.status, "work_dir": str(job_dir)}

    @app.get("/jobs")
    def list_jobs() -> dict:
        """Recent jobs, newest first — what the desktop app shows on open."""
        rows = [j.snapshot() for j in registry.recent(len(registry.jobs) + 1)]
        return {"jobs": rows + app.state.studio.history()}

    @app.get("/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = registry.get(job_id)
        if job is None:
            return app.state.studio.detail(job_id)
        return job.snapshot()

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict:
        job = registry.get(job_id)
        if job is None:
            return app.state.studio.cancel(job_id)
        with job.lock:
            # A queued job can be cancelled too: the worker checks the event
            # before it starts the pipeline.
            if job.status not in ("queued", "running"):
                raise HTTPException(409, f"job is {job.status}, not running")
            job.cancel.set()
            job.stage = "cancelling"
        return {"id": job_id, "status": "cancelling"}

    @app.post("/jobs/{job_id}/resume")
    def resume_job_endpoint(job_id: str) -> dict:
        """Explicit resume of a failed/cancelled/interrupted job (RF-06).

        Never automatic. Valid upstream stages are reused through the engine
        cache; the job re-queues in the SAME job directory with attempts+1.
        """
        with registry.lock:
            return resume_locked(job_id)

    def resume_locked(job_id):
        if registry.policy:
            raise HTTPException(409, "Server is stopping")
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        with job.lock:
            if job.busy or job.status not in ("failed", "cancelled", "interrupted"):
                raise HTTPException(409, f"job is {job.status}, not resumable")
            if job.manifest is None or not job.manifest.is_file():
                raise HTTPException(409, "job manifest missing — nothing to resume from")
            job_dir = job.manifest.parent
            # Reset for a fresh attempt; a brand-new cancel token so a stop
            # aimed at the previous attempt cannot kill the new one.
            job.status = "queued"
            job.stage = "queued"
            job.error = None
            job.finished = None
            job.progress = 0.0
            job.started = time.monotonic()
            job.cancel = threading.Event()
            job.busy = True
        registry.executor.submit(_worker_resume, job, registry, job_dir)
        return {"id": job_id, "status": "queued", "job_dir": str(job_dir)}

    @app.get("/edl/{job_id}")
    def get_edl(job_id: str) -> FileResponse:
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        if job.edl is None or not Path(job.edl).is_file():
            raise HTTPException(404, "EDL not available yet")
        return FileResponse(job.edl, media_type="application/json", filename=job.edl.name)

    @app.get("/preview/{job_id}")
    def get_preview(job_id: str) -> FileResponse:
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job: {job_id}")
        out = job.output
        if out is None or not Path(out).is_file():
            raise HTTPException(404, "preview not available yet")
        # RF-06: only completed, QA-validated artifacts are served as
        # releases. A QA-rejected render stays previewable but is explicitly
        # labelled a draft — never presented as completed output, and a
        # partial/stale file is withheld entirely.
        draft = job.qa_disposition == jobs.QA_NO_SHIP
        if job.status != "completed" and not draft:
            raise HTTPException(404, "preview not available: job is not completed")
        mime = mimetypes.guess_type(out.name)[0] or "application/octet-stream"
        response = FileResponse(
            out, media_type=mime,
            filename=("DRAFT-" + out.name) if draft else out.name,
        )
        if draft:
            response.headers["X-Reelforge-Draft"] = "true"
        return response

    from .studio import mount

    mount(app, work_root)
    from . import lifecycle, queue_api
    queue_api.mount(app)
    lifecycle.mount(app)
    return app


def main(host: str | None = None, port: int | None = None) -> int:
    """Run the job API. Loopback only: the API is unauthenticated and can read
    and write local files through `source_path`, so binding it to a public
    interface would be a footgun."""
    from ..desktop import LocalServer
    from ..supervisor import ownership, workspace

    host = host or os.environ.get("REELFORGE_WEB_HOST", "127.0.0.1")
    if not is_loopback(host):
        raise ValueError(
            f"refusing to listen on {host!r}: the job API is unauthenticated "
            "and must stay on loopback (127.0.0.1 / localhost / ::1)"
        )
    # `port or ...` would drop an explicit 0 (pick an ephemeral port) and fall
    # back to the env default; only an unset port should consult the env.
    if port is None:
        port = int(os.environ.get("REELFORGE_WEB_PORT", "8787"))
    else:
        port = int(port)
    # Built here, not at import: `create_app()` owns a ThreadPoolExecutor, and a
    # module-level instance leaked that pool (never shut down) for every process
    # that merely imported the module — including the test suite.
    with ownership(workspace()) as (existing, publish):
        if existing:
            print(f'ReelForge is already running at {existing}')
            return 0
        app = create_app(work_root=workspace())
        with LocalServer(app, host, port) as listener:
            publish(app, listener.url)
            print(f'ReelForge is running at {listener.url}', flush=True)
            try:
                while listener._thread.is_alive():
                    time.sleep(.25)
            except KeyboardInterrupt:
                pass
    return 0


if __name__ == "__main__":
    main()
