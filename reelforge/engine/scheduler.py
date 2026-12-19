"""Bounded resource scheduler (RF-09).

One central admission layer for the heavy stages a job runs: CPU
preprocessing, ASR models, alignment, LLM provider requests, TTS sidecar,
Node/Chromium rendering, the EDL encoder and bulk I/O. Each resource class
is a *lane*: a bounded FIFO queue gated by an active-count limit, so

- worker limits are enforced per class (no uncontrolled oversubscription),
- scheduling is fair (strict arrival order — no starvation by later arrivals),
- cancellation is cooperative (a queued waiter wakes on the cancel event),
- resource exhaustion fails/defers WITH A REASON instead of growing a queue
  forever (``SchedulerFull``), and
- permits are released on every terminal path via the context manager.

Lock ordering (see docs/implementation/rf09-design.md §3):

1. Acquire a scheduler permit BEFORE taking a ``Cache.lock``. Cache locks are
   bounded (timeout + stale recovery), so a permit held while waiting on a
   cache lock is always finite — no deadlock cycle.
2. Never hold the scheduler's internal condition across waits or inference:
   the condition guards queue bookkeeping only; ``Condition.wait`` releases
   it for the whole blocking period.

Measurement scope is always labelled: process memory is process-only
(WorkingSetSize / ru_maxrss), GPU usage (when an nvidia-smi probe is
available) is system-wide. Neither is used for admission control beyond the
optional process-memory ceiling; both are recorded for observability.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

RESOURCE_CLASSES = ("cpu", "asr", "align", "llm", "tts", "render", "encoder", "io")

#: Defaults: model/GPU-heavy classes stay at 1 (no VRAM over-commit);
#: encoder and IO tolerate modest parallelism. Config overrides per class.
DEFAULT_LIMITS = {
    "cpu": 2,
    "asr": 1,
    "align": 1,
    "llm": 2,
    "tts": 1,
    "render": 1,
    "encoder": 2,
    "io": 4,
}

DEFAULT_QUEUE_LIMIT = 16

#: Wait slice for cancel/timeout polling. Short enough for responsive
#: cancellation, long enough not to burn CPU while idle.
_WAIT_SLICE = 0.25


class SchedulerError(RuntimeError):
    """Base for scheduler admission failures."""


class SchedulerFull(SchedulerError):
    """The class queue is at its bound — work is deferred with a reason."""


class SchedulerTimeout(SchedulerError):
    """The waiter gave up before admission."""


class SchedulerCancelled(SchedulerError):
    """The waiter was cancelled while queued or blocked."""


class SchedulerMemoryError(SchedulerError):
    """Process memory is over the configured ceiling — admission deferred."""


@dataclass
class _Waiter:
    queued_at: float
    admitted_at: float | None = None


class Permit:
    """One admission slot. Released on every terminal path via ``with``.

    Also usable manually (``release()``), but double release is a no-op.
    """

    __slots__ = ("_lane", "_acquired_at", "_released")

    def __init__(self, lane: _Lane) -> None:
        self._lane = lane
        self._acquired_at = time.monotonic()
        self._released = False

    @property
    def name(self) -> str:
        return self._lane.name

    def __enter__(self) -> Permit:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()

    def release(self) -> None:
        self._lane._release(self)


class _Lane:
    """Bounded FIFO admission lane for one resource class."""

    def __init__(self, name: str, limit: int, queue_limit: int) -> None:
        if limit < 1:
            raise ValueError(f"lane {name!r} limit must be >= 1")
        if queue_limit < 1:
            raise ValueError(f"lane {name!r} queue limit must be >= 1")
        self.name = name
        self.limit = limit
        self.queue_limit = queue_limit
        self._cond = threading.Condition()
        self._waiters: deque[_Waiter] = deque()
        self._active = 0
        # metrics
        self.acquired = 0
        self.queue_wait_ms_sum = 0.0
        self.queue_wait_ms_max = 0.0
        self.hold_ms_sum = 0.0
        self.hold_ms_max = 0.0
        self.full_rejections = 0

    # -- admission ---------------------------------------------------------
    def acquire(self, *, timeout: float | None = None, cancel: threading.Event | None = None) -> Permit:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            if len(self._waiters) >= self.queue_limit:
                self.full_rejections += 1
                raise SchedulerFull(
                    f"{self.name} queue full (limit {self.queue_limit}) — deferred"
                )
            waiter = _Waiter(queued_at=time.monotonic())
            self._waiters.append(waiter)
            try:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise SchedulerCancelled(f"{self.name} permit cancelled while queued")
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise SchedulerTimeout(
                                f"{self.name} permit timed out after {timeout:.1f}s"
                            )
                        slice_s = min(_WAIT_SLICE, remaining)
                    else:
                        slice_s = _WAIT_SLICE
                    # Strict FIFO: only the head waiter may take a slot.
                    if self._waiters[0] is waiter and self._active < self.limit:
                        self._waiters.popleft()
                        self._active += 1
                        self.acquired += 1
                        waited_ms = (time.monotonic() - waiter.queued_at) * 1000.0
                        self.queue_wait_ms_sum += waited_ms
                        self.queue_wait_ms_max = max(self.queue_wait_ms_max, waited_ms)
                        waiter.admitted_at = time.monotonic()
                        return Permit(self)
                    self._cond.wait(slice_s)
            finally:
                # Remove ourselves if we never got admitted (timeout/cancel).
                if waiter.admitted_at is None and waiter in self._waiters:
                    self._waiters.remove(waiter)
                    self._cond.notify_all()

    def _release(self, permit: Permit) -> None:
        with self._cond:
            if permit._released:
                return
            permit._released = True
            if self._active > 0:
                self._active -= 1
            held_ms = (time.monotonic() - permit._acquired_at) * 1000.0
            self.hold_ms_sum += held_ms
            self.hold_ms_max = max(self.hold_ms_max, held_ms)
            self._cond.notify_all()

    def snapshot(self) -> dict:
        with self._cond:
            n = self.acquired
            return {
                "active": self._active,
                "waiting": len(self._waiters),
                "limit": self.limit,
                "queue_limit": self.queue_limit,
                "acquired": n,
                "queue_wait_ms_avg": round(self.queue_wait_ms_sum / n, 1) if n else 0.0,
                "queue_wait_ms_max": round(self.queue_wait_ms_max, 1),
                "hold_ms_avg": round(self.hold_ms_sum / n, 1) if n else 0.0,
                "hold_ms_max": round(self.hold_ms_max, 1),
                "full_rejections": self.full_rejections,
            }


def _process_memory_bytes() -> int | None:
    """Process-only memory footprint, or None when unsupported.

    Windows: WorkingSetSize via psapi.GetProcessMemoryInfo. Elsewhere:
    ru_maxrss from resource.getrusage. Both are process-only measurements;
    the scope label in :func:`Scheduler.snapshot` says so.
    """
    try:
        if os.name == "nt":
            import ctypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return int(pmc.WorkingSetSize) if ok else None
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # type: ignore[attr-defined]  # unix-only module (win32 returns above)
        # Linux reports KiB; macOS reports bytes.
        return int(rss * 1024) if sys.platform != "darwin" else int(rss)
    except Exception:  # noqa: BLE001 - measurement must never break a run
        return None


def _gpu_usage() -> dict | None:
    """System-wide GPU usage via nvidia-smi, or None when unavailable."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        line = out.stdout.strip().splitlines()[0]
        util, used, total = (int(v.strip()) for v in line.split(",")[:3])
        return {
            "utilization_pct": util,
            "memory_used_mib": used,
            "memory_total_mib": total,
            "scope": "system-wide",
        }
    except Exception:  # noqa: BLE001
        return None


@dataclass
class Scheduler:
    """Central admission layer. Lanes are created per resource class."""

    limits: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_LIMITS))
    queue_limit: int = DEFAULT_QUEUE_LIMIT
    memory_ceiling_bytes: int = 0  # 0 = disabled
    memory_reader: Callable[[], int | None] = _process_memory_bytes
    gpu_probe: Callable[[], dict | None] = _gpu_usage
    lanes: dict[str, _Lane] = field(init=False, default_factory=dict)
    _stage_seconds: dict[str, float] = field(init=False, default_factory=dict)
    _stage_counts: dict[str, int] = field(init=False, default_factory=dict)
    _lock: threading.Lock = field(init=False, default_factory=threading.Lock)

    def __post_init__(self) -> None:
        for name in RESOURCE_CLASSES:
            limit = int(self.limits.get(name, DEFAULT_LIMITS[name]))
            self.lanes[name] = _Lane(name, limit, self.queue_limit)

    # -- admission ---------------------------------------------------------
    def acquire(
        self,
        name: str,
        *,
        timeout: float | None = None,
        cancel: threading.Event | None = None,
    ) -> Permit:
        if name not in self.lanes:
            raise SchedulerError(f"unknown resource class {name!r}")
        lane = self.lanes[name]
        # Memory ceiling (process-only): defer admission instead of piling
        # more heavy work onto an already-large process.
        if self.memory_ceiling_bytes > 0:
            mem = self.memory_reader()
            if mem is not None and mem > self.memory_ceiling_bytes:
                raise SchedulerMemoryError(
                    f"process memory {mem // (1 << 20)} MiB over ceiling "
                    f"{self.memory_ceiling_bytes // (1 << 20)} MiB (process-only) — {name} deferred"
                )
        return lane.acquire(timeout=timeout, cancel=cancel)

    def permit(self, name: str, *, timeout: float | None = None,
               cancel: threading.Event | None = None) -> Permit:
        return self.acquire(name, timeout=timeout, cancel=cancel)

    # -- stage metrics -----------------------------------------------------
    def record_stage(self, name: str, seconds: float) -> None:
        """Record one stage elapsed time (seconds) for the job's metrics."""
        with self._lock:
            self._stage_seconds[name] = self._stage_seconds.get(name, 0.0) + float(seconds)
            self._stage_counts[name] = self._stage_counts.get(name, 0) + 1

    # -- observability -----------------------------------------------------
    def snapshot(self) -> dict:
        mem = self.memory_reader()
        gpu = self.gpu_probe()
        with self._lock:
            stages = {
                name: {"seconds": round(self._stage_seconds[name], 2), "calls": self._stage_counts[name]}
                for name in sorted(self._stage_seconds)
            }
        return {
            "lanes": {name: lane.snapshot() for name, lane in self.lanes.items()},
            "memory_ceiling_bytes": self.memory_ceiling_bytes,
            "process_memory_bytes": mem,
            "memory_scope": "process-only" if mem is not None else None,
            "gpu": gpu,
            "stages": stages,
        }


_scheduler: Scheduler | None = None
_scheduler_lock = threading.Lock()


def get_scheduler() -> Scheduler:
    global _scheduler
    with _scheduler_lock:
        if _scheduler is None:
            _scheduler = Scheduler()
        return _scheduler


def _effective_limits(s: Scheduler) -> dict[str, int]:
    """Resolved per-class limits, so partial and full dicts compare equal."""
    return {name: int(s.limits.get(name, DEFAULT_LIMITS[name])) for name in RESOURCE_CLASSES}


def configure_scheduler(**kwargs) -> Scheduler:
    """(Re)create the process-wide scheduler with the given options.

    Idempotent: when the live scheduler already carries the same effective
    configuration it is returned unchanged instead of being replaced.
    Jobs that start concurrently in one process derive identical options
    from the environment, so they must SHARE one scheduler — recreating it
    mid-run hands each thread a fresh set of lanes and lets e.g. the ASR
    lane run two jobs at once (the concurrency integration test caught
    exactly that race). A genuinely different configuration still replaces.
    """
    global _scheduler
    candidate = Scheduler(**kwargs)
    with _scheduler_lock:
        if (
            _scheduler is not None
            and _effective_limits(_scheduler) == _effective_limits(candidate)
            and _scheduler.queue_limit == candidate.queue_limit
            and _scheduler.memory_ceiling_bytes == candidate.memory_ceiling_bytes
        ):
            return _scheduler
        _scheduler = candidate
        return _scheduler


def reset_scheduler() -> None:
    global _scheduler
    with _scheduler_lock:
        _scheduler = None
