"""RF-09 integration: two video jobs run concurrently through the real
pipeline, with bounded lanes and a shared cache.

Acceptance properties from the spec:

* two concurrent jobs complete without corrupting each other (separate job
  dirs, shared cache root exercised through the cache's bounded locks),
* the ASR lane limit is enforced across BOTH jobs — a single model instance
  at a time even though two jobs are in flight,
* the documented lock order (scheduler permit before cache lock) holds with
  no deadlock.

Runs offline: stub ASR/LLM backends, synthetic 6 s clip, FFmpeg required
(skipped when absent, like tests/integration/test_pipeline.py).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from conftest import StubLLM, StubTranscriber

from reelforge import pipeline
from reelforge.engine.scheduler import reset_scheduler

FFMPEG = shutil.which("ffmpeg")

SHORT_REPLY = {
    "hook": "this clutch was insane",
    "clips": [
        {"start": 0.10, "end": 2.90, "why": "hook line lands immediately"},
        {"start": 3.00, "end": 5.90, "why": "reaction payoff"},
    ],
    "sections": [],
}


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    if not FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    out = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


class TrackingTranscriber(StubTranscriber):
    """Stub ASR that records how many instances ran at once (class-wide)."""

    _lock = threading.Lock()
    _active = 0
    _max_active = 0

    def transcribe(self, audio_path, *, language=None):
        with TrackingTranscriber._lock:
            TrackingTranscriber._active += 1
            TrackingTranscriber._max_active = max(
                TrackingTranscriber._max_active, TrackingTranscriber._active)
        try:
            time.sleep(0.05)  # widen the overlap window
            return super().transcribe(audio_path, language=language)
        finally:
            with TrackingTranscriber._lock:
                TrackingTranscriber._active -= 1


@pytest.fixture(autouse=True)
def _fresh_scheduler():
    TrackingTranscriber._active = 0
    TrackingTranscriber._max_active = 0
    reset_scheduler()
    yield
    reset_scheduler()


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_two_concurrent_jobs_respect_asr_lane_and_share_cache(tiny_video, tmp_path, monkeypatch):
    """Two jobs in flight at once: ASR stays serialized (limit 1), both
    finish, and the shared cache root survives concurrent writers."""
    monkeypatch.setenv("REELFORGE_SCHED_ASR", "1")
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "shared-cache"))

    work_a = tmp_path / "work_a"
    work_b = tmp_path / "work_b"
    work_a.mkdir()
    work_b.mkdir()

    words = tuple((f"word{i}", 0.1 + i * 0.55, 0.1 + i * 0.55 + 0.4) for i in range(10))
    tr_a = TrackingTranscriber(words=words, seconds=6.0)
    tr_b = TrackingTranscriber(words=words, seconds=6.0)
    errors: list[BaseException] = []

    def run(out_name: str, work: Path, transcriber) -> None:
        try:
            pipeline.run_short(
                tiny_video,
                tmp_path / out_name,
                transcriber=transcriber,
                llm=StubLLM([SHORT_REPLY]),
                work_dir=work,
                target=5.0,
                no_captions=True,
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=("out_a.mp4", work_a, tr_a)),
        threading.Thread(target=run, args=("out_b.mp4", work_b, tr_b)),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=120)
    if any(t.is_alive() for t in threads):
        # Diagnostic: dump where each hung thread is stuck, so a deadlock
        # names its own lock cycle instead of just timing out.
        import sys
        import traceback

        dumps = []
        for t in threads:
            if t.is_alive():
                frame = sys._current_frames().get(t.ident)
                dumps.append(
                    f"--- {t.name} ---\n"
                    + ("".join(traceback.format_stack(frame)) if frame else "<no frame>")
                )
        pytest.fail("a concurrent job deadlocked:\n" + "\n".join(dumps))
    assert not errors, f"concurrent jobs failed: {errors!r}"

    # The ASR lane limit held across both jobs: never two model instances.
    assert TrackingTranscriber._max_active == 1, (
        f"ASR oversubscribed: {TrackingTranscriber._max_active} concurrent instances")

    # Both jobs completed and wrote their manifests + outputs.
    for out_name, work in (("out_a.mp4", work_a), ("out_b.mp4", work_b)):
        assert (tmp_path / out_name).is_file(), f"{out_name} missing"
        manifests = list(work.rglob("manifest.json"))
        assert manifests, f"no job manifest under {work}"
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        assert manifest["status"] == "completed"
        # RF-09: resource metrics were recorded in the job manifest.
        assert "resources" in manifest.get("details", {})


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_lock_order_scheduler_permit_then_cache_lock(tmp_path, monkeypatch):
    """Documented lock order (RF-09 design §3): scheduler permit BEFORE
    cache lock, no deadlock; cache-lock timeouts never corrupt the lane."""
    from reelforge.engine.cache import Cache, CacheError
    from reelforge.engine.scheduler import Scheduler

    sched = Scheduler(limits={"encoder": 1})
    cache = Cache(tmp_path / "c")

    with sched.acquire("encoder", timeout=5):
        with cache.lock("stage", timeout=5):
            pass  # both held simultaneously — the documented order
    assert sched.lanes["encoder"].snapshot()["active"] == 0

    # A cache lock held by another thread times out with a reason, while the
    # scheduler lane stays usable (the cache lock does not gate admission).
    holder = cache.lock("busy", timeout=5)
    holder.__enter__()
    try:
        with pytest.raises(CacheError):
            with cache.lock("busy", timeout=0.2):
                pass
        with sched.acquire("encoder", timeout=2):
            pass
    finally:
        holder.__exit__(None, None, None)
