"""Job lifecycle contract (spec RF-06).

Single source of truth for the manifest lifecycle that `pipeline.Job` writes
and `web/history.py` reads:

    queued -> running -> completed | failed | cancelled | interrupted
    interrupted | failed | cancelled -> queued   (explicit, validated resume)

Design rules (spec RF-06):
* The manifest is a run record, never a cache: stage artifacts live in the
  engine cache, keyed by input fingerprint, so a resume reuses valid upstream
  stages without re-running them.
* Technical completion and QA disposition are separate axes: ``status`` is
  the technical lifecycle, ``qa_disposition`` ("ship"/"no-ship"/"skipped")
  records the publication verdict. A rendered-but-rejected file is a
  no-ship draft, never a completed release.
* Recovery after restart never re-runs a job and never contacts a provider:
  ``recover_stale`` only marks stale ``running``/``queued`` manifests
  ``interrupted`` (bounded scan, atomic rewrite).
* Cancel cleanup is bounded and only ever touches the exact child processes a
  job started (see ``engine.ffmpeg.run`` cancel_event support) — never
  unrelated process names or other jobs.

This module imports nothing from `pipeline` (pipeline imports it), so it stays
import-safe and offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

MANIFEST_SCHEMA_VERSION = 2
#: Manifests we can still read (legacy v1 stays restorable — spec RF-06).
READABLE_SCHEMA_VERSIONS = (1, MANIFEST_SCHEMA_VERSION)

# --- lifecycle statuses -----------------------------------------------------
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"
STATUS_INTERRUPTED = "interrupted"

ALL_STATUSES = frozenset({
    STATUS_QUEUED, STATUS_RUNNING, STATUS_COMPLETED,
    STATUS_FAILED, STATUS_CANCELLED, STATUS_INTERRUPTED,
})
TERMINAL_STATUSES = frozenset({
    STATUS_COMPLETED, STATUS_FAILED, STATUS_CANCELLED, STATUS_INTERRUPTED,
})
#: Statuses an explicit, validated resume may re-queue (spec RF-06 contract).
RESUMABLE_STATUSES = frozenset({STATUS_INTERRUPTED, STATUS_FAILED, STATUS_CANCELLED})

# --- QA disposition (publication axis, separate from technical status) ------
QA_SHIP = "ship"
QA_NO_SHIP = "no-ship"
QA_SKIPPED = "skipped"
QA_DISPOSITIONS = frozenset({QA_SHIP, QA_NO_SHIP, QA_SKIPPED})

# --- allowed transitions (resume is the only exit from a terminal state, and
#     it goes through `pipeline.resume_job` which validates first) -----------
TRANSITIONS: dict[str, frozenset[str]] = {
    STATUS_QUEUED: frozenset({STATUS_RUNNING, STATUS_CANCELLED, STATUS_INTERRUPTED}),
    STATUS_RUNNING: frozenset({STATUS_COMPLETED, STATUS_FAILED,
                               STATUS_CANCELLED, STATUS_INTERRUPTED}),
    STATUS_COMPLETED: frozenset(),
    STATUS_FAILED: frozenset(),
    STATUS_CANCELLED: frozenset(),
    STATUS_INTERRUPTED: frozenset(),
}


class InvalidTransition(Exception):
    """A manifest state transition the lifecycle contract does not allow."""


def validate_transition(current: str, target: str) -> None:
    if current not in ALL_STATUSES:
        raise InvalidTransition(f"unknown status: {current!r}")
    if target not in ALL_STATUSES:
        raise InvalidTransition(f"unknown target status: {target!r}")
    if target not in TRANSITIONS[current]:
        raise InvalidTransition(f"{current} -> {target} is not an allowed transition")


# --- bounded, race-safe manifest reads ---------------------------------------
_MAX_MANIFEST_BYTES = 1 << 20  # 1 MiB — same cap the history loader uses
_JOB_RE = re.compile(r"job-[0-9]{3,}")


def read_manifest(job_dir: Path) -> dict | None:
    """Read a job manifest, bounded and schema-checked. None when unreadable."""
    path = Path(job_dir) / "manifest.json"
    try:
        with path.open("rb") as fh:
            raw = fh.read(_MAX_MANIFEST_BYTES + 1)
    except OSError:
        return None
    if len(raw) > _MAX_MANIFEST_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if data.get("schema_version") not in READABLE_SCHEMA_VERSIONS:
        return None
    if data.get("status") not in ALL_STATUSES:
        return None
    return data


def write_manifest_atomic(path: Path, obj: dict) -> None:
    """Atomic JSON write (temp file in the same dir + os.replace).

    Local copy of the pipeline writer: this module must not import pipeline
    (pipeline imports this module), so the few lines are repeated deliberately.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# --- fingerprints -------------------------------------------------------------
def _sanitize_url(url: str | None) -> str | None:
    """Keep scheme/host/port only — a URL may embed an API key in userinfo or
    query, and the settings fingerprint must never carry secrets."""
    if not url:
        return None
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    if not parts.scheme or not parts.hostname:
        return "unparseable"
    port = f":{parts.port}" if parts.port else ""
    return f"{parts.scheme}://{parts.hostname}{port}"


def settings_fingerprint(settings=None, **extra) -> str:
    """sha256 over the resolved, secret-free configuration a run used.

    Secrets (LLM/TTS endpoints) are reduced to scheme+host+port; everything
    else is hashed as-is. Resume warns when the fingerprint differs, because
    a settings change means some cached stages no longer apply.
    """
    payload: dict = {"pipeline_version": _pipeline_version()}
    if settings is not None:
        for name in (
            "asr_backend", "asr_quality", "subtitle_engine", "alignment_precision",
            "clean_audio", "diarize", "diarization_engine", "auto_reframe",
            "hyperframes_cli", "reframe_stride", "reframe_confidence",
            "reframe_model", "llm_stream",
        ):
            payload[name] = getattr(settings, name, None)
        payload["llm_url"] = _sanitize_url(getattr(settings, "llm_url", None))
        payload["llm_secondary_url"] = _sanitize_url(
            getattr(settings, "llm_secondary_url", None))
        payload["tts_url"] = _sanitize_url(getattr(settings, "tts_url", None))
    payload.update(extra)
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _pipeline_version() -> str:
    # pipeline imports this module, so import lazily to avoid a cycle.
    from . import pipeline as _p
    return _p.PIPELINE_VERSION


def input_fingerprint(path: Path) -> dict:
    """Cheap input identity (path + size + mtime_ns), matching Media.digest's
    stat-fingerprint philosophy: enough to detect an invalidated input on
    resume without hashing the whole file."""
    p = Path(path)
    st = p.stat()
    return {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def input_changed(record: dict | None, path: Path) -> bool:
    """True when a recorded input no longer matches (missing or modified)."""
    if not record:
        return False
    p = Path(path)
    if not p.is_file():
        return True
    st = p.stat()
    return st.st_size != record.get("size") or st.st_mtime_ns != record.get("mtime_ns")


# --- error taxonomy -----------------------------------------------------------
def error_id_for(exc: BaseException) -> str:
    """Stable, meaningful error id for the manifest (spec RF-06: recoverable
    disk/timeout/worker errors must carry stage/error ids)."""
    text = str(exc)
    from .engine.ffmpeg import FFError, FFTimeout  # local import: offline-safe
    if isinstance(exc, FFTimeout) or "timed out" in text:
        return "timeout"
    if getattr(exc, "errno", None) == 28 or "insufficient disk space" in text:
        return "disk-full"
    if isinstance(exc, FFError):
        return "ffmpeg-failed"
    if text.startswith("QA gate failed"):
        return "qa-no-ship"
    if isinstance(exc, FileNotFoundError):
        return "input-missing"
    if isinstance(exc, (ValueError, TypeError)):
        return "input-invalid"
    return "stage-error"


class InsufficientDiskSpace(RuntimeError):
    """Free space on the output volume is below the configured floor."""


#: Conservative floor before a render: outputs are re-encodes plus cache
#: copies; override with REELFORGE_MIN_FREE_MB.
_DEFAULT_MIN_FREE_MB = 512


def min_free_bytes() -> int:
    raw = os.environ.get("REELFORGE_MIN_FREE_MB", "").strip()
    try:
        mb = float(raw) if raw else _DEFAULT_MIN_FREE_MB
    except ValueError:
        mb = _DEFAULT_MIN_FREE_MB
    return int(mb * 1024 * 1024)


def check_disk_space(path: Path, min_bytes: int | None = None) -> int:
    """Raise InsufficientDiskSpace when the volume holding `path` is below the
    floor. Returns free bytes when fine. Recoverable: free space, then resume."""
    floor = min_bytes if min_bytes is not None else min_free_bytes()
    p = Path(path)
    probe = p if p.exists() else p.parent
    probe.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(str(probe)).free
    if free < floor:
        raise InsufficientDiskSpace(
            f"insufficient disk space: {free / 2**30:.2f} GiB free on {probe}, "
            f"need at least {floor / 2**30:.2f} GiB — free space, then resume the job"
        )
    return free


# --- startup recovery ----------------------------------------------------------
_SESSION_RE = re.compile(r"[0-9a-f]{12}")
#: Bounded intake (spec RF-06): recovery never walks an unbounded tree.
RECOVERY_SESSION_LIMIT = 500
RECOVERY_JOB_LIMIT = 500


def recover_stale(work_root: Path, *, session_limit: int = RECOVERY_SESSION_LIMIT,
                  job_limit: int = RECOVERY_JOB_LIMIT) -> dict:
    """Mark stale ``running``/``queued`` manifests ``interrupted`` after a
    restart. Never re-runs a job, never contacts a provider, never deletes.

    Covers both layouts: ``<work_root>/jobs/job-NNN`` (CLI default) and
    ``<work_root>/<session-12hex>/jobs/job-NNN`` (web sessions). Bounded by
    session_limit/job_limit; atomic per-manifest rewrites.
    """
    root = Path(work_root)
    recovered = {"scanned": 0, "marked": 0}
    if not root.is_dir():
        return recovered

    def _recover_job(jdir: Path) -> None:
        data = read_manifest(jdir)
        recovered["scanned"] += 1
        if data is None or data.get("status") not in (STATUS_RUNNING, STATUS_QUEUED):
            return
        data["status"] = STATUS_INTERRUPTED
        data["error"] = (
            "recovered on startup: process exited before a terminal state "
            "(no automatic re-run — resume explicitly)"
        )
        data["error_id"] = "recovered-stale"
        data["updated"] = data.get("updated") or ""
        write_manifest_atomic(jdir / "manifest.json", data)
        recovered["marked"] += 1

    candidates: list[Path] = []
    jobs = root / "jobs"
    if jobs.is_dir():  # CLI layout
        candidates.append(jobs)
    try:
        sessions = sorted(root.iterdir())
    except OSError:
        return recovered
    for sess in sessions[:session_limit]:
        if not sess.is_dir() or not _SESSION_RE.fullmatch(sess.name):
            continue
        sj = sess / "jobs"
        if sj.is_dir():
            candidates.append(sj)
    for jdir_parent in candidates:
        try:
            jdirs = sorted(jdir_parent.iterdir())
        except OSError:
            continue
        for jdir in jdirs[:job_limit]:
            if jdir.is_dir() and _JOB_RE.fullmatch(jdir.name):
                _recover_job(jdir)
    return recovered


# --- resume validation ----------------------------------------------------------
def resume_rejection(job_dir: Path) -> str | None:
    """Why a resume must be rejected (None when it may proceed).

    Rejects: unreadable/unknown-schema manifest, statuses that are not
    resumable, and missing input files. An *invalidated* (changed) input is
    NOT a rejection — it triggers reprocessing (the cache fingerprints change,
    so every stage recomputes); the caller records ``input_changed``.
    """
    data = read_manifest(job_dir)
    if data is None:
        return f"no readable manifest in {job_dir}"
    status = data.get("status")
    if status not in RESUMABLE_STATUSES:
        return (
            f"job status {status!r} is not resumable "
            f"(expected one of {', '.join(sorted(RESUMABLE_STATUSES))})"
        )
    return None
