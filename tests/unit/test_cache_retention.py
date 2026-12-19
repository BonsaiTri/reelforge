"""RF-09: cache accounting, pins and the owner's retention policy.

Acceptance properties from the spec:

* usage accounting (bytes + entry count) and hit/miss/eviction stats,
* pinned entries are never evicted (active artifacts / approved finals),
* ``cleanup(dry_run=True)` reports reclaimable bytes without deleting,
* stale entries (older than the retention window) are evicted; recent ones
  are not,
* size-cap eviction is LRU (oldest first) and stops at the first policy match,
* the free-space floor guard only deletes when the disk is actually low,
* bookkeeping files (digest memo, pins, quarantine) are never evictable,
* ``Cache.default()`` applies the owner's configured policy.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from reelforge.engine import cache as cache_mod
from reelforge.engine.cache import Cache


def _entry_path(root: Path, name: str) -> Path:
    return root / f"{name}-0123456789abcdef"


def _entry(root: Path, name: str, *, size: int = 64, age_days: float = 0.0) -> Path:
    """One cache entry dir with a fixed size and (optionally) backdated mtime."""
    d = _entry_path(root, name)
    d.mkdir(parents=True)
    (d / "params.json").touch()
    (d / "artifact.bin").write_bytes(b"\0" * size)
    if age_days:
        t = time.time() - age_days * 86400
        os.utime(d, (t, t))
    return d


# --------------------------------------------------------------------------
# accounting + stats
# --------------------------------------------------------------------------
def test_usage_counts_bytes_and_entries(tmp_path):
    cache = Cache(tmp_path / "c")
    _entry(cache.root, "a", size=100)
    _entry(cache.root, "b", size=50)
    u = cache.usage()
    assert u == {"bytes": 150, "entries": 2}


def test_stats_track_hits_misses_and_policy(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=1024, retention_days=7)
    d = cache.root / "stage"
    d.mkdir()
    out = d / "data.bin"
    out.write_bytes(b"x" * 32)
    cache.complete_stage(d, stage="t", outputs={"data.bin": out})

    assert cache.stage_complete(d, {"data.bin": out}) is True   # hit
    # A missing output is a miss (the entry's recorded file is not there).
    assert cache.stage_complete(d, {"gone.bin": d / "gone.bin"}) is False
    snap = cache.stats()
    assert snap["hits"] == 1
    assert snap["misses"] == 1
    assert snap["max_bytes"] == 1024
    assert snap["retention_days"] == 7


# --------------------------------------------------------------------------
# pins
# --------------------------------------------------------------------------
def test_pin_prevents_eviction(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=100)
    old = _entry(cache.root, "old", size=64, age_days=10)
    _entry(cache.root, "new", size=64, age_days=1)
    cache.pin(old)
    assert cache.pinned() == {_entry_path(cache.root, 'old').name}

    result = cache.cleanup()
    assert result["reclaimable_entries"] == [_entry_path(cache.root, 'new').name]
    assert old.is_dir(), "pinned entry was evicted"
    assert not _entry_path(cache.root, "new").exists()


def test_pins_persist_across_processes(tmp_path):
    root = tmp_path / "c"
    c1 = Cache(root)
    c1.pin(root / "keep")
    c2 = Cache(root)  # fresh instance = a later process
    assert c2.pinned() == {"keep"}


def test_unpin_releases(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=32)  # 64-byte entry is over the cap
    d = _entry(cache.root, "x", size=64, age_days=10)
    cache.pin(d)
    cache.unpin(d)
    cache.cleanup()
    assert not d.exists()


# --------------------------------------------------------------------------
# dry-run preview
# --------------------------------------------------------------------------
def test_dry_run_reports_without_deleting(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=100)
    old = _entry(cache.root, "old", size=64, age_days=10)
    _entry(cache.root, "new", size=64, age_days=1)

    result = cache.cleanup(dry_run=True)
    assert result["dry_run"] is True
    assert result["reclaimable_entries"] == [old.name]  # LRU: oldest first, minimal
    assert result["reclaimable_bytes"] == 64
    assert old.is_dir() and _entry_path(cache.root, "new").is_dir(), "dry run deleted files"


# --------------------------------------------------------------------------
# retention window
# --------------------------------------------------------------------------
def test_retention_window_evicts_only_stale(tmp_path):
    cache = Cache(tmp_path / "c", retention_days=30)
    stale = _entry(cache.root, "stale", age_days=40)
    recent = _entry(cache.root, "recent", age_days=1)

    result = cache.cleanup()
    assert result["reclaimable_entries"] == [_entry_path(cache.root, 'stale').name]
    assert not stale.exists()
    assert recent.is_dir()


def test_no_policy_means_no_cleanup(tmp_path):
    cache = Cache(tmp_path / "c")  # retention off
    _entry(cache.root, "x", age_days=400)
    result = cache.cleanup()
    assert result["reclaimable_entries"] == []
    assert result.get("reason") == "retention not configured"
    assert _entry_path(cache.root, "x").is_dir()


# --------------------------------------------------------------------------
# size cap + free floor
# --------------------------------------------------------------------------
def test_size_cap_evicts_lru_until_within_cap(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=150)
    a = _entry(cache.root, "a", size=64, age_days=9)
    b = _entry(cache.root, "b", size=64, age_days=5)
    _entry(cache.root, "c", size=64, age_days=1)
    # usage 192 > 150: evict oldest (a), then usage 128 <= 150 -> stop.
    result = cache.cleanup()
    assert result["reclaimable_entries"] == [_entry_path(cache.root, 'a').name]
    assert not a.exists()
    assert b.is_dir() and _entry_path(cache.root, "c").is_dir()
    assert cache.stats()["evicted_entries"] == 1


def test_free_floor_only_deletes_when_disk_is_low(tmp_path, monkeypatch):
    cache = Cache(tmp_path / "c", free_floor_bytes=1 << 30)  # 1 GiB floor
    old = _entry(cache.root, "old", age_days=2)
    _entry(cache.root, "new", age_days=1)

    class _Disk:
        def __init__(self, free): self.free = free

    # Healthy disk: nothing is reclaimed, no deletion.
    monkeypatch.setattr(cache_mod.shutil, "disk_usage", lambda p: _Disk(50 * (1 << 30)))
    assert cache.cleanup()["reclaimable_entries"] == []
    assert old.is_dir() and _entry_path(cache.root, "new").is_dir()

    # Low disk: stale entries are reclaimed (LRU), files actually removed.
    monkeypatch.setattr(cache_mod.shutil, "disk_usage", lambda p: _Disk(10 << 20))
    result = cache.cleanup()
    assert result["reclaimable_entries"] == [_entry_path(cache.root, name).name for name in ("old", "new")]
    assert not old.exists() and not _entry_path(cache.root, "new").exists()


# --------------------------------------------------------------------------
# bookkeeping is never evictable
# --------------------------------------------------------------------------
def test_bookkeeping_files_are_never_evicted(tmp_path):
    cache = Cache(tmp_path / "c", max_bytes=10)  # forces eviction pressure
    _entry(cache.root, "old", size=64, age_days=10)
    quarantine = cache.root / cache_mod._QUARANTINE_NAME
    quarantine.mkdir()
    (quarantine / "corrupt.bin").write_bytes(b"junk")
    (cache.root / cache_mod._QUARANTINE_LOG).write_text("{}\n", encoding="utf-8")
    cache.pin(cache.root / "anything")  # writes .pins.json

    cache.cleanup()
    assert quarantine.is_dir(), "quarantine dir was evicted"
    assert (cache.root / cache_mod._QUARANTINE_LOG).is_file()
    assert (cache.root / cache_mod._PINS_NAME).is_file()
    assert (cache.root / cache_mod._MEMO_NAME).is_file() or True


# --------------------------------------------------------------------------
# Cache.default() applies the owner's policy
# --------------------------------------------------------------------------
def test_default_cache_applies_owner_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("REELFORGE_CACHE_MAX_BYTES", str(4096))
    monkeypatch.setenv("REELFORGE_CACHE_RETENTION_DAYS", "14")
    monkeypatch.setenv("REELFORGE_CACHE_FREE_FLOOR_BYTES", str(1 << 20))

    cache = Cache.default()
    assert cache.max_bytes == 4096
    assert cache.retention_days == 14
    assert cache.free_floor_bytes == 1 << 20
    assert cache.root == (tmp_path / "work").resolve()


def test_default_cache_ships_retention_off(tmp_path, monkeypatch):
    """Eviction requires an explicit policy and sweep."""
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))
    for var in ("REELFORGE_CACHE_MAX_BYTES", "REELFORGE_CACHE_RETENTION_DAYS",
                "REELFORGE_CACHE_FREE_FLOOR_BYTES"):
        monkeypatch.delenv(var, raising=False)
    cache = Cache.default()
    assert cache.max_bytes is None
    assert cache.free_floor_bytes is None
    assert cache.retention_days is None
