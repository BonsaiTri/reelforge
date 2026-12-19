"""Content-addressed work directory.

Every pipeline stage is a pure function `(inputs, params) -> files`. Key the
directory by a hash of those and a re-run is a cache hit. This is what makes
re-rendering after a style tweak take seconds instead of re-running Whisper.

Integrity model (RF-03, cache schema v2):

* Writes go to a **unique** temp file in the destination directory
  (`<name>.<pid>.<uuid>.tmp`), are flushed + fsynced, validated by a streamed
  digest comparison (bounded memory — never whole-file bytes), then replaced
  atomically. Concurrent writers to the same target can never collide, and a
  crash mid-write leaves either the old file or the new one, never a partial.
* A stage directory is a valid cache entry only when its `meta.json` records
  `status: complete` at the supported `CACHE_SCHEMA_VERSION`. The marker is
  written **last**, under a per-entry lock, after every output exists — the
  commit protocol. Readers therefore never observe a half-committed entry.
* Committed stage outputs are digest-verified in bounded chunks regardless
  of size. Older metadata without a digest is a miss under default policy.
  Legacy presence-only consumers do not use this commit protocol.
* Per-entry locks (`Cache.lock`) coordinate producers across threads and
  processes: bounded wait and kernel-managed release on process death.

Cache key (plan rev-18 §5.1)::

    InputFingerprint = sha256(filepath + file_size + mtime_ns)
    CacheKey = sha256(InputFingerprint + stage + model + prompt_version
                      + config_hash + engine_version)

Stat fingerprinting keeps resuming an interrupted job from re-hashing a
multi-gigabyte recording; `digest_file` still provides true content
addressing where that is genuinely needed. Stat fingerprints are an identity
hint, not an integrity proof — digest verification is what proves integrity.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

from .cache_lock import FileLock, LockBusy

_MEMO_NAME = ".digests.json"

#: Bump when the meta.json format changes; unsupported versions are regenerated.
#: v2 (RF-03): commit-marker protocol, per-output size/digest records, producer
#: metadata. v1 entries are treated as safe misses (never migrated blindly).
CACHE_SCHEMA_VERSION = 2

#: Bump when stage implementations change; forces a clean cache miss.
#: "4" (RF-03): cache semantics changed, so existing v3-keyed entries must not
#: be served under the new integrity rules.
ENGINE_VERSION = "4"

#: Chunk size for streaming digests/copies — bounds memory on multi-GB media.
_CHUNK = 1 << 22  # 4 MiB

#: Minimum age before cleaning a temp with a confirmed dead writer.
STALE_TMP_AGE_SECONDS = 60.0
_OWNED_TMP = re.compile(r".+\.([1-9][0-9]*)\.[0-9a-f]{32}\.tmp\Z")
_ENTRY_NAME = re.compile(r"[a-zA-Z0-9_-]+-[0-9a-f]{16}\Z")

_QUARANTINE_NAME = "quarantine"
_QUARANTINE_LOG = "quarantine.jsonl"
_PINS_NAME = ".pins.json"

#: Optional event sink: receives dicts like {"event": "hit", "key": ..., ...}.
EventSink = Callable[[dict], None]


class CacheError(RuntimeError):
    """Cache integrity failure (partial write, corrupt metadata, lock timeout)."""


def stat_fingerprint(path: str | Path) -> str:
    """sha256(filepath + size + mtime_ns) — no file read."""
    p = Path(path).expanduser().resolve()
    st = p.stat()
    return hashlib.sha256(f"{p}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()


def hash_config(params: dict | None) -> str:
    """Canonical hash of a stage's parameters/config."""
    blob = json.dumps(params or {}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_key(
    stage: str,
    *,
    inputs: list[str | Path] | None = None,
    model_id: str | None = None,
    prompt_version: str | None = None,
    config: dict | None = None,
    engine_version: str = ENGINE_VERSION,
) -> str:
    """Fully-qualified stage cache key (plan rev-18 §5.1)."""
    h = hashlib.sha256()
    for path in inputs or []:
        h.update(stat_fingerprint(path).encode("utf-8"))
    h.update(b"\n")
    for part in (stage, model_id or "", prompt_version or "", hash_config(config), engine_version):
        h.update(str(part).encode("utf-8") + b"\x00")
    return h.hexdigest()


def _stream_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _stream_digest_file(path: Path, *, chunk: int = _CHUNK) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


class Cache:
    def __init__(
        self,
        root: str | Path,
        *,
        on_event: EventSink | None = None,
        max_bytes: int | None = None,
        free_floor_bytes: int | None = None,
        retention_days: int | None = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._on_event = on_event
        #: RF-09 retention policy. All None = retention off (behaviour
        #: unchanged): cleanup only ever runs when the owner set a policy.
        self.max_bytes = max_bytes
        self.free_floor_bytes = free_floor_bytes
        self.retention_days = retention_days
        self._pins_path = self.root / _PINS_NAME
        self.hits = 0
        self.misses = 0
        self.evicted_bytes = 0
        self.evicted_entries = 0
        self._memo: dict[str, str] = {}
        self._memo_path = self.root / _MEMO_NAME
        if self._memo_path.is_file():
            try:
                self._memo = json.loads(self._memo_path.read_text())
            except (json.JSONDecodeError, OSError):
                self._memo = {}

    @classmethod
    def default(cls) -> Cache:
        # Apply the same work root and retention policy in source and frozen runs.
        # Lazy import: config pulls engine.encoders at resolution time, and
        # this module must stay importable from anywhere.
        from ..config import FeatureSettings, default_work_dir

        settings = FeatureSettings.from_env()
        return cls(
            default_work_dir(),
            max_bytes=settings.cache_max_bytes,
            free_floor_bytes=settings.cache_free_floor_bytes,
            retention_days=settings.cache_retention_days,
        )

    def _event(self, **fields) -> None:
        if self._on_event is not None:
            try:
                self._on_event(fields)
            except Exception:  # noqa: BLE001 - a sink must never break a run
                pass

    # -- hashing ---------------------------------------------------------
    def fingerprint(self, path: str | Path) -> str:
        """Stat fingerprint (no content read) for cache keys."""
        return stat_fingerprint(path)

    def digest_file(self, path: str | Path) -> str:
        p = Path(path).expanduser().resolve()
        st = p.stat()
        memo_key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
        if memo_key in self._memo:
            return self._memo[memo_key]

        t0 = time.monotonic()
        digest = _stream_digest_file(p)
        self._memo[memo_key] = digest
        self._flush_memo()
        self._event(event="digest", path=str(p), bytes=st.st_size,
                    seconds=round(time.monotonic() - t0, 3))
        return digest

    def _flush_memo(self) -> None:
        tmp: Path | None = None
        try:
            # Atomic: a crash mid-flush must not corrupt the memo (v1 wrote it
            # non-atomically, losing the whole memo on any interruption).
            tmp = self._memo_path.with_name(
                f"{self._memo_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
            )
            tmp.write_text(json.dumps(self._memo, indent=0), encoding="utf-8")
            os.replace(tmp, self._memo_path)
        except OSError:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def key(stage: str, params: dict) -> str:
        blob = json.dumps({"stage": stage, "params": params}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # -- stage directories ----------------------------------------------
    def stage_dir(
        self,
        stage: str,
        *,
        inputs: list[str | Path] | None = None,
        model_id: str | None = None,
        prompt_version: str | None = None,
        config: dict | None = None,
        engine_version: str = ENGINE_VERSION,
    ) -> Path:
        """Stage directory keyed by the input-fingerprint formula above."""
        key = make_key(
            stage,
            inputs=inputs,
            model_id=model_id,
            prompt_version=prompt_version,
            config=config,
            engine_version=engine_version,
        )
        d = self.root / f"{stage}-{key[:16]}"
        d.mkdir(parents=True, exist_ok=True)
        meta = d / "params.json"
        if not meta.exists():
            self.write_atomic_text(
                meta,
                json.dumps(
                    {
                        "stage": stage,
                        "cache_key": key,
                        "cache_key_version": CACHE_SCHEMA_VERSION,
                        "inputs": [str(i) for i in inputs or []],
                        "input_fingerprints": [stat_fingerprint(i) for i in inputs or []],
                        "model_id": model_id,
                        "prompt_version": prompt_version,
                        "config_hash": hash_config(config),
                        "engine_version": engine_version,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        return d

    def dir_for(self, stage: str, params: dict) -> Path:
        d = self.root / f"{stage}-{self.key(stage, params)}"
        d.mkdir(parents=True, exist_ok=True)
        meta = d / "params.json"
        if not meta.exists():
            self.write_atomic_text(meta, json.dumps({"stage": stage, "params": params}, indent=2,
                                                   sort_keys=True, default=str))
        return d

    # -- atomic writes ----------------------------------------------------
    def _unique_tmp(self, p: Path) -> Path:
        """A temp path unique to THIS writer: concurrent writers to the same
        target can never clobber each other's staging file."""
        return p.with_name(f"{p.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")

    def write_atomic(self, path: str | Path, data: bytes) -> None:
        """Write bytes atomically: unique temp in the destination directory,
        flush + fsync, streamed digest validation, atomic replace. A crash
        mid-write leaves either the old file or the new one, never a partial.
        """
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._unique_tmp(p)
        try:
            want = _stream_digest(data)
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            # Streaming validation: compare digests in bounded chunks. The old
            # whole-file read_bytes() comparison loaded the entire artifact
            # twice; that defeated streaming for multi-gigabyte media.
            if _stream_digest_file(tmp) != want:
                raise CacheError(f"post-write validation failed: {p}")
            _replace_retry(tmp, p)
        except BaseException:
            # Remove only OUR temp — never another writer's staging file.
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def write_atomic_text(self, path: str | Path, text: str) -> None:
        self.write_atomic(path, text.encode("utf-8"))

    def write_file(self, target: str | Path, source: str | Path) -> int:
        """Stream `source` into `target` atomically (bounded memory).

        Returns the byte count. This is the RF-03 replacement for the
        `write_atomic(target, video.read_bytes())` pattern: a multi-GB render
        never needs its whole body in RAM to be cached.
        """
        src = Path(source).expanduser().resolve()
        dst = Path(target)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._unique_tmp(dst)
        total = 0
        h = hashlib.sha256()
        try:
            with src.open("rb") as fin, open(tmp, "wb") as fout:
                for blk in iter(lambda: fin.read(_CHUNK), b""):
                    fout.write(blk)
                    h.update(blk)
                    total += len(blk)
                fout.flush()
                os.fsync(fout.fileno())
            want_bytes = src.stat().st_size
            if total != want_bytes or _stream_digest_file(tmp) != h.hexdigest():
                raise CacheError(f"post-write validation failed: {dst}")
            _replace_retry(tmp, dst)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self._event(event="write_file", path=str(dst), bytes=total)
        return total

    def cleanup_temps(self, *, max_age_seconds: float = STALE_TMP_AGE_SECONDS) -> int:
        """Remove leftover temp files from interrupted writes. Returns count.

        Age is a minimum, never proof of death. Preserve live and unknown
        owners, including unrecognized legacy temps owned by other tools.
        """
        n = 0
        cutoff = time.time() - max_age_seconds
        for tmp in self.root.rglob("*.tmp"):
            try:
                st = tmp.stat()
            except OSError:
                continue
            if st.st_mtime > cutoff or not self._tmp_owner_dead(tmp):
                continue
            try:
                tmp.unlink()
                n += 1
            except OSError:
                pass
        return n

    @staticmethod
    def _tmp_owner_dead(tmp: Path) -> bool:
        match = _OWNED_TMP.fullmatch(tmp.name)
        return match is not None and not _pid_alive(int(match[1]))

    # -- stage completion metadata (commit protocol) ----------------------
    @staticmethod
    def _fingerprint(params: dict) -> str:
        blob = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    @contextmanager
    def activity(self, *, timeout: float = 60.0) -> Iterator[None]:
        """Protect the full lifetime of cache reads/writes against eviction."""
        with FileLock(self.root / ".locks" / "activity.lock", timeout=timeout, shared=True):
            yield

    @contextmanager
    def lock(self, name: str, *, timeout: float = 60.0, poll: float = 0.05) -> Iterator[None]:
        """Per-key writer guard on one host; bounded wait, no age-based takeover."""
        key = hashlib.sha256(name.encode()).hexdigest()
        try:
            with self.activity(timeout=timeout):
                with FileLock(self.root / ".locks" / f"{key}.lock", timeout=timeout, poll=poll):
                    yield
        except LockBusy as exc:
            raise CacheError(f"cache lock timeout: {name} ({exc})") from exc

    def complete_stage(
        self,
        d: str | Path,
        *,
        stage: str,
        outputs: Mapping[str, str | Path],
        config: dict | None = None,
        model: str | None = None,
        verify: bool = True,
    ) -> None:
        """Record that a stage directory finished successfully — the commit.

        Called only after every listed output exists (already atomically
        written). Acquires the entry lock, optionally verifies outputs, then
        writes `meta.json` LAST so readers can never observe a half-committed
        entry. Per-output records carry size and a streaming SHA-256 digest
        by default, regardless of output size.
        """
        d = Path(d)
        with self.lock(f"stage-{stage}-{d.name}"):
            records: dict[str, dict] = {}
            for name, out in sorted(outputs.items()):
                p = Path(out)
                st = p.stat()
                rec: dict[str, object] = {"bytes": st.st_size}
                if verify:
                    rec["sha256"] = _stream_digest_file(p)
                records[name] = rec
            meta = {
                "cache_schema_version": CACHE_SCHEMA_VERSION,
                "stage": stage,
                "cache_key_version": CACHE_SCHEMA_VERSION,
                "status": "complete",
                "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "producer": {
                    "engine_version": ENGINE_VERSION,
                    "pid": os.getpid(),
                },
                "model": model,
                "config_fingerprint": self._fingerprint(config or {}),
                "input_fingerprint": self._fingerprint({"outputs": sorted(str(o) for o in outputs)}),
                "outputs": records,
            }
            self.write_atomic_text(d / "meta.json", json.dumps(meta, indent=2) + "\n")
        self._event(event="commit", stage=stage, dir=d.name, outputs=len(outputs))

    @staticmethod
    def meta(d: str | Path) -> dict | None:
        """Read and parse a stage's meta.json (None if absent/corrupt)."""
        path = Path(d) / "meta.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (ValueError, OSError):
            return None

    def stage_complete(
        self,
        d: str | Path,
        outputs: Mapping[str, str | Path],
        *,
        min_bytes: dict[str, int] | None = None,
        verify: str = "auto",
    ) -> bool:
        """Validate an entry and record the hit/miss outcome (RF-09 metrics).

        On a hit, the entry's recency is updated (dir mtime) so LRU eviction
        reflects real access. See :meth:`_stage_valid` for the checks.
        """
        with self.activity():
            return self._check_stage(d, outputs, min_bytes=min_bytes, verify=verify)

    def _check_stage(
        self, d: str | Path, outputs: Mapping[str, str | Path], *,
        min_bytes: dict[str, int] | None, verify: str,
    ) -> bool:
        ok = self._stage_valid(d, outputs, min_bytes=min_bytes, verify=verify)
        if ok:
            self.hits += 1
            # RF-09: record access recency for LRU eviction (one utime syscall).
            try:
                os.utime(d, None)
            except OSError:
                pass
        else:
            self.misses += 1
        return ok

    @staticmethod
    def _stage_valid(
        d: str | Path,
        outputs: Mapping[str, str | Path],
        *,
        min_bytes: dict[str, int] | None = None,
        verify: str = "auto",
    ) -> bool:
        """True iff `d` is a valid, complete cache entry.

        Checks (in order): supported schema version, `status: complete`, every
        listed output present and non-trivial, and — when the entry recorded
        digests — digest integrity. `verify` selects the integrity mode:

        * ``"auto"`` / ``"digest"`` — require and verify a digest for every output.
        * ``"size"``   — presence + size only (legacy behaviour).

        A corrupt, truncated, or digest-mismatched entry is a safe miss, never
        a false hit. Legacy v1 entries miss and are regenerated.
        """
        meta = Cache.meta(d)
        if meta is None:
            return False
        if meta.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
            return False
        if meta.get("status") != "complete":
            return False
        mins = min_bytes or {}
        records = meta.get("outputs")
        if not isinstance(records, dict) or verify not in {"auto", "digest", "size"}:
            return False
        for name, out in outputs.items():
            p = Path(out)
            rec = records.get(name)
            if not isinstance(rec, dict):
                return False
            try:
                size = p.stat().st_size
                if not p.is_file() or size < mins.get(name, 1) or rec.get("bytes") != size:
                    return False
                if verify != "size":
                    want = rec.get("sha256")
                    if not isinstance(want, str) or _stream_digest_file(p) != want:
                        return False
            except OSError:
                return False
        return True

    def quarantine(self, path: str | Path, reason: str) -> Path:
        """Move a corrupt artifact out of the way under a lock, record the
        reason, and let the producer regenerate. Never deletes user source
        media — only cache-internal artifacts are quarantined."""
        p = Path(path).expanduser().resolve()
        qdir = self.root / _QUARANTINE_NAME
        qdir.mkdir(parents=True, exist_ok=True)
        with self.lock(f"quarantine-{p.parent.name}"):
            dest = qdir / f"{p.name}.{uuid.uuid4().hex[:8]}"
            os.replace(p, dest)
            entry = {
                "quarantined_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                "original": str(p),
                "moved_to": str(dest),
                "reason": reason[:400],
            }
            with open(self.root / _QUARANTINE_LOG, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        self._event(event="quarantine", path=str(p), reason=reason[:200])
        return dest

    # -- RF-09: pins, usage, retention --------------------------------------
    def pin(self, d: str | Path) -> None:
        """Mark a cache entry as non-evictable (active job artifact / final).

        Pins persist in ``<root>/.pins.json`` so a later process honours them.
        Eviction only ever touches unpinned, recreatable derived artifacts —
        source media, user scripts, voice references and approved finals live
        outside the cache root by construction.
        """
        name = Path(d).name
        if not name:
            raise CacheError("cannot pin an empty path")
        with self.lock("retention-pins"):
            pins = self.pinned() | {name}
            self.write_atomic_text(self._pins_path, json.dumps(sorted(pins)))

    def unpin(self, d: str | Path) -> None:
        with self.lock("retention-pins"):
            pins = self.pinned() - {Path(d).name}
            self.write_atomic_text(self._pins_path, json.dumps(sorted(pins)))

    def pinned(self) -> set[str]:
        try:
            raw = json.loads(self._pins_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return set()
        if not isinstance(raw, list) or not all(isinstance(item, str) for item in raw):
            raise CacheError("Invalid cache pin registry; refusing eviction")
        return set(raw)

    #: Names under the root that are cache bookkeeping, never evictable entries.
    _BOOKKEEPING = frozenset({_MEMO_NAME, _PINS_NAME, _QUARANTINE_LOG, _QUARANTINE_NAME})

    def _entry_dirs(self) -> list[Path]:
        """Candidate evictable entry directories (stage dirs) under the root."""
        out: list[Path] = []
        try:
            children = sorted(self.root.iterdir())
        except OSError:
            return out
        for child in children:
            if not child.is_dir():
                continue
            if child.name in self._BOOKKEEPING or child.name.startswith("."):
                continue
            if child.is_symlink() or getattr(child, "is_junction", lambda: False)():
                continue
            if _ENTRY_NAME.fullmatch(child.name) and (child / "params.json").is_file():
                out.append(child)
        return out

    def usage(self) -> dict:
        """Cache size accounting: total bytes + entry count (streamed)."""
        total = 0
        entries = 0
        for d in self._entry_dirs():
            entries += 1
            for dirpath, _dirnames, filenames in os.walk(d):
                for fn in filenames:
                    try:
                        total += (Path(dirpath) / fn).stat().st_size
                    except OSError:
                        pass
        return {"bytes": total, "entries": entries}

    def stats(self) -> dict:
        """Hit/miss/eviction counters + current usage (RF-09 metrics)."""
        u = self.usage()
        return {
            "bytes": u["bytes"],
            "entries": u["entries"],
            "hits": self.hits,
            "misses": self.misses,
            "evicted_bytes": self.evicted_bytes,
            "evicted_entries": self.evicted_entries,
            "pinned": len(self.pinned()),
            "max_bytes": self.max_bytes,
            "free_floor_bytes": self.free_floor_bytes,
            "retention_days": self.retention_days,
        }

    def cleanup(self, *, dry_run: bool = False) -> dict:
        """Evict stale, unpinned entries under the retention policy (RF-09).

        Order: oldest entry mtime first (LRU). When ``retention_days`` is set,
        every unpinned entry older than that window is stale under the owner's
        policy and is evicted. Without an age policy, eviction is driven purely
        by size / free-space pressure (``max_bytes`` over, or disk free under
        ``free_floor_bytes``) and stops at the first policy match, so a healthy
        disk is never stripped beyond the policy. An entry is evictable only
        when it is unpinned and not quarantined bookkeeping; ``dry_run=True``
        reports the reclaimable bytes and entries without deleting anything
        (owner preview).
        """
        if self.max_bytes is None and self.free_floor_bytes is None and self.retention_days is None:
            return {"dry_run": dry_run, "reclaimable_bytes": 0, "reclaimable_entries": [],
                    "reason": "retention not configured"}

        try:
            with FileLock(self.root / ".locks" / "activity.lock", timeout=0):
                return self._cleanup_idle(dry_run=dry_run)
        except LockBusy:
            return {"dry_run": dry_run, "reclaimable_bytes": 0, "reclaimable_entries": [],
                    "reason": "cache in use; eviction deferred"}

    def _cleanup_idle(self, *, dry_run: bool) -> dict:
        now = time.time()
        retention_s = None if self.retention_days is None else self.retention_days * 86400
        candidates: list[tuple[float, Path]] = []
        pins = self.pinned()
        for d in self._entry_dirs():
            if d.name in pins:
                continue
            try:
                mtime = d.stat().st_mtime
            except OSError:
                continue
            if retention_s is not None and (now - mtime) < retention_s:
                continue  # too recent to be stale under the owner's retention
            candidates.append((mtime, d))
        candidates.sort(key=lambda t: t[0])  # LRU: oldest first

        free_floor = self.free_floor_bytes or 0
        reclaimable: list[Path] = []
        reclaimable_bytes = 0
        # Compute current usage once; eviction proceeds against the floor.
        current = self.usage()["bytes"]
        for _mtime, d in candidates:
            over_size = self.max_bytes is not None and current > self.max_bytes
            under_floor = free_floor and self._free_bytes() < free_floor
            if retention_s is None and not over_size and not under_floor:
                break  # no age policy and no pressure — nothing to reclaim
            size = self._dir_bytes(d)
            if dry_run:
                reclaimable.append(d)
                reclaimable_bytes += size
                current -= size
                continue
            # Eviction is unconditional w.r.t. the free floor only when the
            # floor is what forced it; deleting stale entries is always safe
            # (unpinned + recreatable), but we stop at the first policy match
            # to keep the reclaim minimal.
            if not self._remove_entry(d):
                continue
            self.evicted_entries += 1
            self.evicted_bytes += size
            reclaimable.append(d)
            reclaimable_bytes += size
            current -= size
        return {
            "dry_run": dry_run,
            "reclaimable_bytes": reclaimable_bytes,
            "reclaimable_entries": [d.name for d in reclaimable],
        }

    def _free_bytes(self) -> int:
        try:
            return shutil.disk_usage(self.root).free
        except OSError:
            return 0

    @staticmethod
    def _dir_bytes(d: Path) -> int:
        total = 0
        for dirpath, _dirnames, filenames in os.walk(d):
            for fn in filenames:
                try:
                    total += (Path(dirpath) / fn).stat().st_size
                except OSError:
                    pass
        return total

    def _remove_entry(self, d: Path) -> bool:
        """Delete one entry directory, retrying transient Windows handles.

        Uses ``shutil.rmtree`` for the directory itself: ``Path.unlink`` on a
        directory raises PermissionError on Windows (directories need rmdir),
        which the retry loop would otherwise exhaust on.
        """
        if not d.is_dir():
            return True
        for attempt in range(_UNLINK_ATTEMPTS):
            try:
                shutil.rmtree(d)
                return True
            except PermissionError:
                if attempt == _UNLINK_ATTEMPTS - 1:
                    return False
                time.sleep(_UNLINK_DELAY)
            except FileNotFoundError:
                return True
            except OSError:
                return False
        return False

    # -- legacy -----------------------------------------------------------
    @staticmethod
    def hit(path: str | Path, *, min_bytes: int = 1) -> bool:
        """Legacy presence/size probe for derived artifacts whose producers
        wrote them atomically. Kept for compatibility; stage entries validated
        through `stage_complete` carry the stronger integrity rules."""
        p = Path(path)
        return p.is_file() and p.stat().st_size >= min_bytes


#: Windows can transiently block removal while file handles close.
_UNLINK_ATTEMPTS = 30
_UNLINK_DELAY = 0.05


#: Windows transiently fails os.replace with ACCESS_DENIED when another
#: writer is replacing the same destination concurrently (the displaced file
#: is delete-pending and its handle release lags). Contended replaces ride
#: out the transient failure instead of surfacing it to callers.
_REPLACE_ATTEMPTS = 12
_REPLACE_DELAY = 0.025


def _replace_retry(src: Path, dst: Path) -> None:
    """os.replace that tolerates transient Windows ACCESS_DENIED races."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_DELAY)


def _unlink_retry(path: Path) -> bool:
    """Best-effort delete that retries transient Windows sharing violations.

    Returns True when the path is gone afterwards.
    """
    for attempt in range(_UNLINK_ATTEMPTS):
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            if attempt == _UNLINK_ATTEMPTS - 1:
                return False
            time.sleep(_UNLINK_DELAY)
        except OSError:
            return True  # vanished, or unreleasable for any other reason
    return False


def _pid_alive(pid: int) -> bool:
    """True when `pid` names a live process — without signalling it.

    ``os.kill(pid, 0)`` is NOT safe on Windows: signal 0 is CTRL_C_EVENT and
    CPython delivers it via GenerateConsoleCtrlEvent, which can interrupt
    unrelated processes. Windows uses a query-only kernel32 probe instead.
    """
    if pid <= 0:
        return False
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            if pid > 0xFFFFFFFF:
                return True
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
            handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not handle:
                # ERROR_INVALID_PARAMETER means no such PID; access denied
                # or any other indeterminate result is not proof of death.
                return ctypes.get_last_error() != 87
            try:
                code = wintypes.DWORD()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == 259  # STILL_ACTIVE
                return True  # unknown: preserve the temp
            finally:
                kernel32.CloseHandle(handle)
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    except (OSError, OverflowError):
        return True  # unknown: preserve the temp
