"""Centralized structured logging: `[stage] message`.

Engine modules log through `get_logger("stage")`. The application layer
(CLI, web worker) calls `setup()` once to choose console presentation and
optional file mirroring. REELFORGE_QUIET suppresses console output.
"""

from __future__ import annotations

import datetime as _dt
import os
import sys
from pathlib import Path

_file: Path | None = None
_quiet: bool = False
_verbose: bool = False
_lock = None  # set in setup(); imported lazily (thread safety is cheap here)
_listeners: list = []  # progress callbacks registered via on_progress()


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
        _emit(self.stage, msg, console_only=not _quiet)

    def error(self, msg: str) -> None:
        _emit(self.stage, msg, console_only=not _quiet)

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


def _emit(stage: str, msg: str, *, console_only: bool = False) -> None:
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
