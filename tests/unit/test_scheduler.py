"""RF-09: the bounded resource scheduler.

Acceptance properties from the spec:

* worker limits are enforced under concurrency (no oversubscription),
* scheduling is fair (strict FIFO — no starvation by later arrivals),
* cancellation and timeouts wake queued waiters cooperatively,
* exhaustion fails/defers WITH A REASON (``SchedulerFull``) instead of
  growing a queue forever,
* permits are released on every terminal path (including exceptions),
* an independent lane is never blocked by a busy lane (no global lock held
  across waits),
* the process-memory ceiling defers admission instead of overcommitting,
* snapshot metrics record queue waits, holds and stage elapsed times.
"""

from __future__ import annotations

import threading
import time

import pytest

from reelforge.engine.scheduler import (
    DEFAULT_LIMITS,
    RESOURCE_CLASSES,
    Scheduler,
    SchedulerCancelled,
    SchedulerError,
    SchedulerFull,
    SchedulerMemoryError,
    SchedulerTimeout,
    configure_scheduler,
    get_scheduler,
    reset_scheduler,
)


@pytest.fixture(autouse=True)
def _fresh_singleton():
    reset_scheduler()
    yield
    reset_scheduler()


def _spawn(fn):
    t = threading.Thread(target=fn)
    t.start()
    return t


def _join_all(threads, timeout=20):
    for t in threads:
        t.join(timeout=timeout)
    assert not any(t.is_alive() for t in threads), "a scheduler thread deadlocked"


# --------------------------------------------------------------------------
# worker limits under concurrency
# --------------------------------------------------------------------------
def test_lane_limit_serializes_heavy_class():
    """llm limit 1: three concurrent 'provider requests' never overlap."""
    sched = Scheduler(limits={"llm": 1})
    state = {"active": 0, "max_active": 0}
    lock = threading.Lock()

    def worker():
        with sched.acquire("llm", timeout=15):
            with lock:
                state["active"] += 1
                state["max_active"] = max(state["max_active"], state["active"])
            time.sleep(0.05)
            with lock:
                state["active"] -= 1

    threads = [_spawn(worker) for _ in range(3)]
    _join_all(threads)
    assert state["max_active"] == 1
    assert sched.lanes["llm"].snapshot()["acquired"] == 3


def test_every_resource_class_has_a_bounded_lane():
    sched = Scheduler()
    assert set(sched.lanes) == set(RESOURCE_CLASSES)
    for _name, lane in sched.lanes.items():
        assert lane.limit >= 1
        assert lane.queue_limit >= 1


def test_unknown_class_is_rejected():
    sched = Scheduler()
    with pytest.raises(SchedulerError):
        sched.acquire("gpu-unicorn")


# --------------------------------------------------------------------------
# fairness: strict FIFO, no starvation
# --------------------------------------------------------------------------
def test_fifo_admission_order():
    sched = Scheduler(limits={"llm": 1})
    order: list[str] = []
    lock = threading.Lock()

    holder = sched.acquire("llm", timeout=10)  # take the only slot

    def waiter(name: str):
        with sched.acquire("llm", timeout=15):
            with lock:
                order.append(name)

    threads = []
    for name in ("b", "c", "d"):
        threads.append(_spawn(lambda n=name: waiter(n)))
        # wait until this waiter is actually queued, so arrival order is known
        deadline = time.monotonic() + 5
        while sched.lanes["llm"].snapshot()["waiting"] < len(threads):
            assert time.monotonic() < deadline, "waiter never queued"
            time.sleep(0.01)

    holder.release()
    _join_all(threads)
    assert order == ["b", "c", "d"], f"FIFO violated: {order}"


# --------------------------------------------------------------------------
# cancellation, timeout, queue exhaustion
# --------------------------------------------------------------------------
def test_cancelled_waiter_wakes_and_reports_reason():
    sched = Scheduler(limits={"llm": 1})
    holder = sched.acquire("llm", timeout=10)
    cancel = threading.Event()
    result: list[BaseException] = []

    def waiter():
        try:
            sched.acquire("llm", timeout=15, cancel=cancel)
        except BaseException as exc:  # noqa: BLE001
            result.append(exc)

    t = _spawn(waiter)
    time.sleep(0.1)  # let the waiter queue up
    cancel.set()
    t.join(timeout=10)
    assert not t.is_alive(), "cancelled waiter never woke"
    holder.release()
    assert result and isinstance(result[0], SchedulerCancelled)
    assert "llm" in str(result[0])


def test_timeout_waiter_gives_up_with_reason():
    sched = Scheduler(limits={"llm": 1})
    holder = sched.acquire("llm", timeout=10)
    with pytest.raises(SchedulerTimeout) as exc:
        sched.acquire("llm", timeout=0.2)
    assert "0.2" in str(exc.value)
    holder.release()


def test_queue_limit_defers_with_reason():
    """queue_limit 2 with one active permit: two queued waiters, third deferred."""
    sched = Scheduler(limits={"llm": 1}, queue_limit=2)
    holder = sched.acquire("llm", timeout=10)

    queued: list[threading.Thread] = []

    def _hold_briefly():
        # Acquire AND release — a discarded Permit would leak the slot.
        with sched.acquire("llm", timeout=15):
            time.sleep(0.05)

    for _ in range(2):
        queued.append(_spawn(_hold_briefly))
        deadline = time.monotonic() + 5
        while sched.lanes["llm"].snapshot()["waiting"] < len(queued):
            assert time.monotonic() < deadline
            time.sleep(0.01)

    with pytest.raises(SchedulerFull) as exc:
        sched.acquire("llm", timeout=15)  # queue is full -> deferred, not queued
    assert "queue full" in str(exc.value)

    holder.release()
    _join_all(queued)
    snap = sched.lanes["llm"].snapshot()
    assert snap["full_rejections"] == 1


# --------------------------------------------------------------------------
# release on every terminal path; lanes are independent
# --------------------------------------------------------------------------
def test_permit_released_on_exception():
    sched = Scheduler(limits={"asr": 1})
    with pytest.raises(RuntimeError):
        with sched.acquire("asr", timeout=10):
            raise RuntimeError("stage blew up")
    assert sched.lanes["asr"].snapshot()["active"] == 0
    # the lane is still usable afterwards
    with sched.acquire("asr", timeout=10):
        pass
    assert sched.lanes["asr"].snapshot()["active"] == 0


def test_independent_lanes_do_not_block_each_other():
    """Holding an llm permit must not gate the tts lane (no global lock)."""
    sched = Scheduler(limits={"llm": 1, "tts": 1})
    holder = sched.acquire("llm", timeout=10)
    t0 = time.monotonic()
    with sched.acquire("tts", timeout=5):
        pass
    assert time.monotonic() - t0 < 1.0, "tts lane waited on the llm lane"
    holder.release()


# --------------------------------------------------------------------------
# memory ceiling (process-only measurement, labelled)
# --------------------------------------------------------------------------
def test_memory_ceiling_defers_admission():
    sched = Scheduler(limits={"llm": 2}, memory_ceiling_bytes=1024,
                      memory_reader=lambda: 2048)
    with pytest.raises(SchedulerMemoryError) as exc:
        sched.acquire("llm", timeout=5)
    assert "ceiling" in str(exc.value)
    assert sched.lanes["llm"].snapshot()["acquired"] == 0


def test_memory_reader_failure_does_not_block_admission():
    sched = Scheduler(limits={"llm": 2}, memory_ceiling_bytes=1024,
                      memory_reader=lambda: None)
    with sched.acquire("llm", timeout=5):
        pass


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def test_snapshot_records_waits_holds_and_stages():
    sched = Scheduler(limits={"io": 2})
    sched.record_stage("render", 1.5)
    sched.record_stage("render", 0.5)
    with sched.acquire("io", timeout=5):
        time.sleep(0.05)
    snap = sched.snapshot()
    lane = snap["lanes"]["io"]
    assert lane["acquired"] == 1
    assert lane["hold_ms_avg"] >= 40
    assert snap["stages"]["render"] == {"seconds": 2.0, "calls": 2}
    # measurement scope is always labelled
    assert snap["memory_scope"] in ("process-only", None)


# --------------------------------------------------------------------------
# process-wide singleton (what the pipeline uses)
# --------------------------------------------------------------------------
def test_configure_and_reset_singleton():
    sched = configure_scheduler(limits={"cpu": 1})
    assert get_scheduler() is sched
    assert get_scheduler().limits["cpu"] == 1
    reset_scheduler()
    fresh = get_scheduler()
    assert fresh is not sched
    assert fresh.limits == DEFAULT_LIMITS


def test_configure_is_idempotent_for_same_config():
    # Concurrent jobs in one process derive identical options from the
    # environment; they must SHARE one scheduler, not get fresh lanes each
    # (which would oversubscribe the ASR lane).
    reset_scheduler()
    first = configure_scheduler(limits={"asr": 1}, queue_limit=8)
    again = configure_scheduler(limits={"asr": 1}, queue_limit=8)
    assert again is first
    # a partial dict matching the effective defaults still counts as equal
    partial = configure_scheduler(limits={"cpu": 2}, queue_limit=8)
    assert partial is first  # DEFAULT cpu limit is 2, asr untouched
    # a genuinely different config replaces
    changed = configure_scheduler(limits={"asr": 2}, queue_limit=8)
    assert changed is not first
    reset_scheduler()
