"""Centralized structured logging: `[stage] message`.

Engine modules log through `get_logger("stage")`. The application layer
(CLI, web worker) calls `setup()` once to choose console presentation and
optional file mirroring. REELFORGE_QUIET suppresses console output.
"""

from __future__ import annotations

import datetime as _dt
import os
import re
import sys
from pathlib import Path

_file: Path | None = None
_quiet: bool = False
_verbose: bool = False
_lock = None  # set in setup(); imported lazily (thread safety is cheap here)
_listeners: list = []  # progress callbacks registered via on_progress()
_stage_listeners: list = []  # callbacks registered via on_stage()


def setup(*, log_file: Path | None = None, quiet: bool | None = None, verbose: bool = False) -> None:
    """Configure output. `quiet=None` defers to $REELFORGE_QUIET."""
    global _file, _quiet, _verbose, _lock
    import threading

    _lock = _lock or threading.Lock()
    _file = log_file
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
    _quiet = bool(os.environ.get("REELFORGE_QUIET")) if quiet is None else bool(quiet)
    _verbose = verbose


class StageLogger:
    """Per-stage logger. All methods print `[stage] message`."""

    def __init__(self, stage: str) -> None:
        self.stage = stage

    def info(self, msg: str) -> None:
        _emit(self.stage, msg)

    def warn(self, msg: str) -> None:
        # No console_only: warn/error must reach the log file on every run,
        # not just quiet ones (console is already gated inside _emit).
        _emit(self.stage, msg)

    def error(self, msg: str) -> None:
        _emit(self.stage, msg)

    def debug(self, msg: str) -> None:
        if _verbose:
            _emit(self.stage, msg)

    def __call__(self, msg: str) -> None:
        self.info(msg)


def get_logger(stage: str) -> StageLogger:
    return StageLogger(stage)


def on_progress(callback) -> None:
    """Register a progress event listener `callback(stage, msg)`.

    The application layer (CLI, web worker) consumes the same structured
    progress events this way; the engine never writes to stdout directly."""
    _listeners.append(callback)


def on_stage(callback) -> None:
    """Register a listener for *stage transitions* `callback(stage)`.

    Distinct from `on_progress`, which carries a free-form message under the
    logger's own tag. `pipeline.Job.stage_done()` is the one place that knows a
    stage really finished, and a progress bar needs exactly that: the message
    stream is all tagged `[run]`, so a message-based listener cannot tell
    "transcribe" from "render" and the bar never moves.
    """
    _stage_listeners.append(callback)


def off_progress(callback) -> None:
    """Remove a progress listener registered with `on_progress` (no-op if absent).

    Long-lived hosts (the web worker, desktop app) register a listener per job;
    without a removal path the module-level lists grow one entry per run.
    """
    try:
        _listeners.remove(callback)
    except ValueError:
        pass


def off_stage(callback) -> None:
    """Remove a stage listener registered with `on_stage` (no-op if absent)."""
    try:
        _stage_listeners.remove(callback)
    except ValueError:
        pass


def emit_stage(stage: str) -> None:
    """Notify stage listeners. Never raises: a listener must not break a run."""
    for _cb in _stage_listeners:
        try:
            _cb(stage)
        except Exception:
            pass


# RF-18: credential-shaped fragments that must never reach a persisted log
# line or a mirrored web client. The patterns cover the shapes our own HTTP
# clients can put into an error message: bearer headers, provider API keys,
# and key=value credential fields.
_BEARER_RE = re.compile(r"\b(Bearer\s+)\S{8,}", re.IGNORECASE)
_API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}|gh[pousr]_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9]{8,}"
    r"|AIza[A-Za-z0-9_\-]{8,}|xox[abprs]-[A-Za-z0-9\-]{8,})"
)
_CRED_KV_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key|password)\s*[=:]\s*(\S+)",
    re.IGNORECASE,
)


def _redact(msg: str) -> str:
    """Mask credential-shaped fragments so logs never persist secrets."""
    msg = _BEARER_RE.sub(lambda m: f"{m.group(1)}[redacted]", msg)
    msg = _API_KEY_RE.sub("[redacted]", msg)
    msg = _CRED_KV_RE.sub(lambda m: f"{m.group(1)}=[redacted]", msg)
    return msg


def _emit(stage: str, msg: str, *, console_only: bool = False) -> None:
    msg = _redact(msg)
    if not _quiet:
        print(f"  [{stage}] {msg}", file=sys.stderr)
    if _file is not None and not console_only:
        line = f"{_dt.datetime.now().isoformat(timespec='seconds')} [{stage}] {msg}\n"
        if _lock is not None:
            with _lock:
                with open(_file, "a", encoding="utf-8") as fh:
                    fh.write(line)
        else:
            with open(_file, "a", encoding="utf-8") as fh:
                fh.write(line)
    for _cb in _listeners:
        try:
            _cb(stage, msg)
        except Exception:
            pass  # listeners must never break the engine
