# RF-09 — Resource scheduler & retention design spike

Status: design spike (verified experiments + architecture audit). Implementation follows this document.

## 1. Verified experiments (this machine, 2026-12-19)

| Experiment | Result |
|---|---|
| Existing job concurrency | `web/server.py:122` `JobRegistry` runs a single `ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="reelforge-web")` — bounded, per-app, with `prune()` + `shutdown()`. RF-09 extends scheduling inside it; no second uncontrolled queue is introduced. |
| Existing bounded pools | `engine/llm.py:471` `probe_all` uses `ThreadPoolExecutor(min(workers, len(endpoints)))`; `engine/outline.py:345` `plan(concurrency=3)` — both already bounded; RF-09 adds per-class lane limits on top rather than replacing them. |
| Cache lock behaviour (RF-03) | `Cache.lock(name, timeout=60)` is bounded and stale-recovers — a scheduler permit acquired BEFORE a cache lock can never deadlock on an unbounded wait. Lock ordering is tested (unit). |
| Process memory measurement | Windows: `ctypes` → `GetProcessMemoryInfo` `PrivateUsage` (process-only). Non-Windows: `resource.getrusage(RUSAGE_SELF).ru_maxrss` (process-only). No system-wide measurement is claimed; scope is labelled `"process-only"`. |
| GPU measurement | Optional `nvidia-smi --query-gpu=...` subprocess; labelled `"system-wide"` when present, `None` otherwise. Not used for admission control (no reliable per-process attribution without driver support). |
| Disk space | `shutil.disk_usage(root)`; jobs.py already has `min_free_bytes()`/`check_disk_space()` (RF-06) — cache retention uses the same floor concept. |
| History bounding | `JobRegistry.prune(keep=MAX_JOBS=100)` + `web/history.py:58 load_history(limit, offset)` already bounded/paginated; RF-09 adds regression tests only. |

## 2. Resource classes & lane design

Classes: `cpu, asr, align, llm, tts, render, encoder, io`.

Each class is a **lane**: a bounded FIFO queue (`Condition` + waiter deque) gated by an
active-count limit. Properties:

- **Fair FIFO**: waiters are served strictly in arrival order (deque + Condition), so a
  blocked class cannot be starved by later arrivals.
- **Bounded queue**: `queue_limit` (default 16) per class; the `(queue_limit+1)`-th
  waiter gets `SchedulerFull("deferred: <class> queue full (limit N)")` — resource
  exhaustion fails/defers with a reason instead of unbounded oversubscription.
- **Cooperative cancellation**: `acquire(timeout=None, cancel=Event)`; a queued waiter
  wakes on cancel and raises `SchedulerCancelled` — cancellation works while queued or
  blocked.
- **Permit release on all terminal paths**: `Permit` is a context manager; `__exit__`
  releases for success, exception, and return alike.
- **Timeout**: `acquire(timeout=...)` raises `SchedulerTimeout` without consuming a lane slot.

Defaults (config-overridable): `cpu 2, asr 1, align 1, llm 2, tts 1, render 1, encoder 2, io 4`.
ASR/align/render/tts default to 1 because model loads and GPU-heavy stages must not be
over-committed; encoder/io allow modest parallelism.

## 3. Lock ordering & deadlock avoidance

Global rule (documented in scheduler.py, enforced by test):

1. **Scheduler permit before cache lock.** A thread acquires its resource lane first,
   then may take a `Cache.lock`. Cache locks are bounded (`timeout=60`, stale recovery),
   so holding a scheduler permit while waiting on a cache lock is always finite.
2. **Never hold a global lock across long inference/IO.** The scheduler's internal
   `Condition` is only held for queue bookkeeping, never across `acquire` waits or
   provider calls.
3. Test `test_lock_ordering_no_deadlock`: one thread holds an `llm` permit + a cache
   lock; another acquires the same cache lock after the first releases — completes, no
   deadlock, both permits released.
4. **One scheduler per process, configured idempotently.** Concurrent jobs derive the
   same lane configuration from the environment, so `configure_scheduler` returns the
   live scheduler unchanged when the effective configuration matches and only replaces
   it on a genuine change. Recreating it mid-run would hand each thread fresh lanes and
   oversubscribe bounded classes (the concurrency integration test caught that race:
   two `run_short` threads each reconfigured at start → both held an `asr` permit at
   once). Test: `test_configure_is_idempotent_for_same_config`.

## 4. Resource-exhaustion behaviour

- **Queue full** → `SchedulerFull` with reason; caller stage fails/defers with that
  reason recorded (job detail), staged temps are cleaned by the existing failure path
  (`cleanup_temps` + quarantine), and the job is marked failed (resumable).
- **Memory ceiling** (`sched_memory_ceiling_mb`, 0 = off): before admitting, the
  scheduler samples process memory; if over the ceiling it defers (`SchedulerMemoryError`,
  reason recorded) rather than starting more heavy work. Measurement is process-only and
  labelled as such in every record.
- **Cancel while queued/blocked** → `SchedulerCancelled`; the job lifecycle (RF-06)
  already maps cancellation to `cancelled` status and resumability.

## 5. Cache capacity & retention

Added to `engine/cache.py` (schema stays 2; retention is policy, not format):

- `Cache(root, *, max_bytes=None, free_floor_bytes=None, retention_days=None)` — all
  `None` = retention off. `Cache.default()` applies the owner's policy from
  `FeatureSettings` (`REELFORGE_CACHE_*` / settings file); shipped defaults are
  `max_bytes=8 GiB`, `free_floor_bytes=2 GiB`, `retention_days=30`, so retention is
  on by default and the owner can widen or disable it via config.
- **Pins**: `cache.pin(dir)` / `unpin(dir)` persist in `<root>/.pins.json`. Pinned
  entries are never evicted (active job artifacts, approved finals). Source media, user
  scripts, voice references and finals live outside the cache root by construction, so
  eviction can only ever touch derived, recreatable artifacts.
- `usage()` → `{bytes, entries}` (streamed sizes).
- `cleanup(*, dry_run=False)` → evicts LRU (oldest entry mtime) unpinned,
  non-quarantined entries older than `retention_days` until `bytes <= max_bytes` AND
  disk free ≥ `free_floor_bytes`. `dry_run=True` returns the reclaimable byte count
  without deleting (owner preview). Eviction only removes whole stage dirs via the
  existing atomic-delete path.
- `hit()` updates entry recency (dir mtime) and increments hit/miss counters
  (`cache.stats()`), which feed job-detail metrics.
- Owner retention settings live in the user config file / env (config.py below).

## 6. Metrics

`scheduler.snapshot()` → per class: `active, waiting, limit, acquired, queue_wait_ms_avg,
queue_wait_ms_max, hold_ms_avg, hold_ms_max`; plus `process_memory_bytes` (scope
`process-only`), `gpu` (scope `system-wide` or `None`), `memory_ceiling_bytes`.
Pipeline records the snapshot into the job manifest detail at finish (`detail["resources"]`),
so every job carries observed worker activity and resource estimates. Cache `stats()`
(size/hit/miss) is recorded alongside. All measurements state their scope.

## 7. Config additions (config.py `FeatureSettings`)

`cache_max_bytes` (8 GiB), `cache_free_floor_bytes` (2 GiB), `cache_retention_days` (30),
`sched_cpu/asr/align/llm/tts/render/encoder/io` limits, `sched_queue_limit` (16),
`sched_memory_ceiling_mb` (0 = off) — env overrides `REELFORGE_CACHE_*` /
`REELFORGE_SCHED_*`. The `number()` helper gains an `env` parameter (file-only today).

## 8. Wiring map (pipeline call sites)

| Class | Call sites |
|---|---|
| asr | `pipeline._transcribe` → `stages_mod.prepare` (normalize→clean→transcribe→align→diarize) |
| align | inside prepare's alignment stage (same lane as asr by default; separate class kept for config) |
| encoder | `pipeline._render` → `render_mod.render_edl` |
| render | motion `motion.render_video` (Node/Chromium) |
| tts | `tts_mod.plan` (run_job/run_longform), run_motion per-scene TTS |
| llm | `engine/outline.plan` block tasks, `engine/llm` completion request path, motion script generation |
| cpu | proxy generation, signal/scene/candidate detection, reframe YOLO stage |
| io | large artifact writes (`Cache.write_file` in run_motion commit, narration mux) |

`JobRegistry` (web) stays the only job pool; lanes sit inside stage execution, so two
concurrent video jobs share lanes instead of each spawning unbounded work.

## 9. Test plan (spec §RF-09)

- worker limits enforced (lane admits at most `limit` concurrently; `(limit+1)`-th waits)
- two concurrent video jobs respect shared lanes (integration: two run_jobs, encoder lane never exceeds limit)
- per-provider limit (llm lane bounded while outline fan-out runs)
- cancellation while queued/blocked (`SchedulerCancelled`)
- cache pin prevents eviction (pinned old entry survives `cleanup`)
- full disk (free_floor guard: cleanup stops before dropping free space below floor)
- low memory (ceiling defers admission with reason)
- stale entry cleanup (retention_days ages out old entries)
- lock ordering (permit-before-cache-lock, no deadlock)
- job/prior outputs untouched (cleanup never removes pinned/finals; source outside root)
- history bounded/paginated regression tests