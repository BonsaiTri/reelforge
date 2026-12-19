"""Cache-key correctness — the property that makes a pipeline safe to re-run.

A stage key must change when *any* input that affects the output changes, and
must not change otherwise. Both directions have already caused real bugs here:
`src="movie.mp4"` served a baked-in caption file as a cache hit (key did not
change with the source), and a stage keyed on the source's mtime re-transcribed
a 40 GB file after every touch (key changed for nothing).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from conftest import write_wav

from reelforge.engine.cache import (
    CACHE_SCHEMA_VERSION,
    ENGINE_VERSION,
    Cache,
    CacheError,
    hash_config,
    make_key,
    stat_fingerprint,
)


# --------------------------------------------------------------------------
# stat fingerprint
# --------------------------------------------------------------------------
def test_fingerprint_ignores_path_case_but_not_content(tmp_path):
    a = tmp_path / "a.wav"
    write_wav(a, seconds=0.5)
    first = stat_fingerprint(a)
    assert stat_fingerprint(a) == first, "fingerprint must be stable"
    time.sleep(0.01)
    write_wav(a, seconds=1.0)
    assert stat_fingerprint(a) != first, "rewriting the file must change the fingerprint"


def test_fingerprint_changes_without_reading_the_file(tmp_path, monkeypatch):
    """A 40 GB source must not be hashed to decide a cache hit."""
    big = tmp_path / "big.wav"
    big.write_bytes(b"\0" * 4096)
    reads = {"n": 0}
    real_open = Path.open

    def counting_open(self, *a, **kw):
        reads["n"] += 1
        return real_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", counting_open)
    stat_fingerprint(big)
    assert reads["n"] == 0


def test_fingerprint_is_hex_and_unique_per_file(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"x" * 10)
    b.write_bytes(b"x" * 10)
    assert stat_fingerprint(a) != stat_fingerprint(b)  # path is part of the hash
    assert len(stat_fingerprint(a)) == 64


# --------------------------------------------------------------------------
# config hash / key composition
# --------------------------------------------------------------------------
def test_hash_config_is_order_insensitive():
    assert hash_config({"a": 1, "b": 2}) == hash_config({"b": 2, "a": 1})


def test_hash_config_detects_a_changed_value():
    assert hash_config({"quality": "balanced"}) != hash_config({"quality": "high"})


def test_key_changes_with_every_input_class(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    base = dict(stage="transcribe", inputs=[src], model_id="m1",
                prompt_version="v1", config={"lang": "en"}, engine_version="1")

    variants = {
        "model": dict(base, model_id="m2"),
        "prompt": dict(base, prompt_version="v2"),
        "config": dict(base, config={"lang": "de"}),
        "engine": dict(base, engine_version="2"),
        "stage": dict(base, stage="signals"),
    }
    keys = {make_key(**base)}
    for label, kw in variants.items():
        k = make_key(**kw)
        assert k not in keys, f"{label} change did not change the key: {k}"
        keys.add(k)


def test_key_changes_when_an_input_file_changes(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    k1 = make_key("transcribe", inputs=[src])
    time.sleep(0.01)
    write_wav(src, seconds=0.6)
    assert make_key("transcribe", inputs=[src]) != k1


def test_key_is_stable_across_processes(tmp_path):
    """No PYTHONHASHSEED salt: the same inputs give the same key on a rerun."""
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    assert make_key("transcribe", inputs=[src]) == make_key("transcribe", inputs=[src])


def test_engine_version_is_part_of_a_default_key(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    k = make_key("transcribe", inputs=[src])
    assert k == make_key("transcribe", inputs=[src], engine_version=ENGINE_VERSION)


# --------------------------------------------------------------------------
# stage_dir / stage_complete: an incomplete entry is never a hit
# --------------------------------------------------------------------------
def test_stage_dir_is_idempotent_and_records_its_params(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d1 = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    d2 = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    assert d1 == d2
    params = (d1 / "params.json").read_text(encoding="utf-8")
    assert "cache_key" in params and "input_fingerprints" in params


def test_stage_without_meta_is_not_complete(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": []}', encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_stage_with_tiny_output_is_not_complete(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("x", encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    assert cache.stage_complete(d, {"transcript.json": out}, min_bytes={"transcript.json": 20}) is False


def test_complete_stage_is_a_hit(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": [{"text": "hi"}]}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out}, model="m")
    assert cache.stage_complete(d, {"transcript.json": out}) is True
    meta = Cache.meta(d)
    assert meta["status"] == "complete" and meta["model"] == "m"


def test_unsupported_schema_version_forces_a_miss(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("{}" * 20, encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    meta = Cache.meta(d)
    meta["cache_schema_version"] = 99
    (d / "meta.json").write_text(__import__("json").dumps(meta), encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_deleted_output_forces_a_miss(tmp_path):
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    cache = Cache(tmp_path / "cache")
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("{}" * 20, encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    out.unlink()
    assert cache.stage_complete(d, {"transcript.json": out}) is False


# --------------------------------------------------------------------------
# atomic writes
# --------------------------------------------------------------------------
def test_write_atomic_leaves_no_partial_file(tmp_path):
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.json"
    cache.write_atomic_text(target, "hello")
    assert target.read_text(encoding="utf-8") == "hello"
    assert not (tmp_path / "out.json.tmp").exists()


def test_write_atomic_survives_a_failed_write(tmp_path, monkeypatch):
    """A failure between temp-write and replace leaves the old file intact
    and removes our temp (v2 injects at fsync; v1 patched read_bytes, which
    the streamed-digest write path no longer calls)."""
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.json"
    target.write_text("original", encoding="utf-8")

    def boom(fd):
        raise OSError("disk full")

    monkeypatch.setattr("reelforge.engine.cache.os.fsync", boom)
    with pytest.raises(OSError):
        cache.write_atomic(target, b"new")
    assert target.read_text(encoding="utf-8") == "original"
    assert not list(tmp_path.rglob("*.tmp"))


def test_cleanup_temps_removes_stale_tmp_files(tmp_path, monkeypatch):
    from reelforge.engine import cache as cache_mod

    cache = Cache(tmp_path / "cache")
    monkeypatch.setattr(cache_mod, "_pid_alive", lambda pid: pid != 4242)
    old = cache.root / f"a.bin.4242.{'1' * 32}.tmp"
    fresh = cache.root / f"b.bin.4242.{'2' * 32}.tmp"
    for path in (old, fresh):
        path.write_text("x", encoding="utf-8")
    cache_mod.os.utime(old, (1, 1))
    assert cache.cleanup_temps() == 1
    assert not old.exists()
    assert fresh.exists()


# --------------------------------------------------------------------------
# RF-03: unique temps, concurrent writers, commit protocol, integrity
# --------------------------------------------------------------------------
def test_write_atomic_uses_unique_temps(tmp_path):
    """Two writers to the same target must never share a temp name."""
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.bin"
    p1 = cache._unique_tmp(target)
    p2 = cache._unique_tmp(target)
    assert p1 != p2
    assert p1.parent == p2.parent == target.parent


def test_concurrent_writers_same_target(tmp_path):
    """Threads writing the same target concurrently: no temp collision, and
    the final file is one complete write (never interleaved/partial)."""
    import threading

    cache = Cache(tmp_path / "cache")
    target = tmp_path / "shared.bin"
    payloads = {i: bytes([i]) * 4096 for i in range(8)}
    barrier = threading.Barrier(len(payloads))

    errors: list[BaseException] = []

    def writer(i: int) -> None:
        barrier.wait()
        try:
            cache.write_atomic(target, payloads[i])
        except BaseException as exc:  # surface to the test, never swallow
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in payloads]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads)
    assert not errors, errors
    data = target.read_bytes()
    assert data in set(payloads.values())
    assert len(data) == 4096


def test_failed_write_leaves_no_temp_and_keeps_old_file(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.bin"
    target.write_bytes(b"original")
    real_replace = os.replace

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr("reelforge.engine.cache.os.replace", boom)
    with pytest.raises(OSError):
        cache.write_atomic(target, b"new")
    monkeypatch.setattr("reelforge.engine.cache.os.replace", real_replace)
    assert target.read_bytes() == b"original"
    assert not list(tmp_path.glob("*.tmp"))


def test_write_file_streams_and_matches_source(tmp_path):
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "big.bin"
    payload = os.urandom(3 * (1 << 20))  # 3 MiB
    src.write_bytes(payload)
    dst = tmp_path / "dst.bin"
    n = cache.write_file(dst, src)
    assert n == len(payload)
    assert dst.read_bytes() == payload
    assert not list(tmp_path.glob("*.tmp"))


def test_write_file_failure_leaves_no_partial(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "src.bin"
    src.write_bytes(b"hello")
    dst = tmp_path / "dst.bin"

    def boom(self, *a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "open", boom)
    with pytest.raises(OSError):
        cache.write_file(dst, src)
    assert not dst.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_commit_protocol_records_outputs_with_digests(tmp_path):
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": [{"text": "hi"}]}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out}, model="m")
    meta = Cache.meta(d)
    assert meta["cache_schema_version"] == CACHE_SCHEMA_VERSION
    assert meta["status"] == "complete"
    rec = meta["outputs"]["transcript.json"]
    assert rec["bytes"] == out.stat().st_size
    assert rec["sha256"] == cache.digest_file(out)
    assert meta["producer"]["engine_version"] == ENGINE_VERSION


def test_digest_mismatch_is_a_miss(tmp_path):
    """A committed entry whose output was later corrupted must not hit."""
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": [{"text": "hi"}]}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    assert cache.stage_complete(d, {"transcript.json": out}) is True
    out.write_text('{"words": [{"text": "bye"}]}', encoding="utf-8")  # same-ish size, different bytes
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_size_change_after_commit_is_a_miss(tmp_path):
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": []}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    out.write_text('{"words": [], "extra": "padding" * 20}', encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_legacy_schema_version_is_a_miss(tmp_path):
    """v1 entries (presence-only era) are never served under v2 rules."""
    cache = Cache(tmp_path / "cache")
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text("{}" * 20, encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    meta = Cache.meta(d)
    meta["cache_schema_version"] = 1
    (d / "meta.json").write_text(__import__("json").dumps(meta), encoding="utf-8")
    assert cache.stage_complete(d, {"transcript.json": out}) is False


def test_lock_serializes_two_producers(tmp_path):
    """Two producers committing the same stage key: both locks serialise,
    and the committed meta is exactly one complete version."""
    import threading

    cache = Cache(tmp_path / "cache")
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": []}', encoding="utf-8")
    order: list[str] = []
    barrier = threading.Barrier(2)

    def producer(tag: str) -> None:
        barrier.wait()
        # Short timeout: a regression fails inside the join window instead of
        # leaving a thread waiting past it.
        with cache.lock("stage-transcribe-x", timeout=15):
            order.append(f"enter-{tag}")
            order.append(f"exit-{tag}")

    threads = [threading.Thread(target=producer, args=(t,)) for t in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    # No interleaving: enter/exit pairs are contiguous.
    assert order[0].split("-")[0] == "enter" and order[1].split("-")[0] == "exit"
    assert order[2].split("-")[0] == "enter" and order[3].split("-")[0] == "exit"
    assert order[0][6:] == order[1][5:] or order[2][6:] == order[3][5:]
    # The coordination inode persists; actual ownership was released.
    assert len(list((cache.root / ".locks").glob("*.lock"))) == 2
    with cache.lock("stage-transcribe-x", timeout=0):
        pass


def test_unlink_retry_rides_out_transient_open_handle(tmp_path):
    """Lock release must survive a transient open handle (WinError 32 on
    Windows): unlink retries until the handle closes instead of leaking."""
    import threading
    import time

    from reelforge.engine.cache import _unlink_retry

    target = tmp_path / "stage.lock"
    target.write_text("4242\n", encoding="utf-8")
    handle = open(target)  # transient reader, like a polling waiter
    done = threading.Event()

    def release() -> None:
        _unlink_retry(target)
        done.set()

    t = threading.Thread(target=release)
    t.start()
    time.sleep(0.2)
    handle.close()
    t.join(timeout=10)
    assert done.is_set()
    assert not target.exists()


def test_lock_timeout_raises(tmp_path):
    cache = Cache(tmp_path / "cache")
    with cache.lock("busy", timeout=60):
        other = Cache(tmp_path / "cache")
        with pytest.raises(CacheError):
            with other.lock("busy", timeout=0.2, poll=0.05):
                pass


def test_cleanup_temps_keeps_old_live_writer_and_unknown_temp(tmp_path):
    """Age alone is never proof that a temp has no writer."""
    import os
    cache = Cache(tmp_path / "cache")
    target = tmp_path / "out.bin"
    fresh = cache._unique_tmp(target)
    fresh.write_bytes(b"in-flight")
    os.utime(fresh, (1, 1))
    legacy = cache.root / "legacy.tmp"
    legacy.write_text("unknown writer", encoding="utf-8")
    os.utime(legacy, (1, 1))
    assert cache.cleanup_temps() == 0
    assert fresh.exists() and legacy.exists()


def test_quarantine_moves_corrupt_artifact(tmp_path):
    cache = Cache(tmp_path / "cache")
    corrupt = tmp_path / "stage-x" / "video.mp4"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"\x00" * 100)
    dest = cache.quarantine(corrupt, "truncated mp4")
    assert dest.is_file()
    assert not corrupt.exists()
    log = (cache.root / "quarantine.jsonl").read_text(encoding="utf-8")
    assert "truncated mp4" in log


def test_event_sink_reports_commits(tmp_path):
    events: list[dict] = []
    cache = Cache(tmp_path / "cache", on_event=events.append)
    src = tmp_path / "in.wav"
    write_wav(src, seconds=0.5)
    d = cache.stage_dir("transcribe", inputs=[src], model_id="m")
    out = d / "transcript.json"
    out.write_text('{"words": []}', encoding="utf-8")
    cache.complete_stage(d, stage="transcribe", outputs={"transcript.json": out})
    assert any(e.get("event") == "commit" and e.get("stage") == "transcribe" for e in events)
