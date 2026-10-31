"""Content-addressed work directory.

Every pipeline stage is a pure function `(inputs, params) -> files`. Key the
directory by a hash of those and a re-run is a cache hit. This is what makes
re-rendering after a style tweak take seconds instead of re-running Whisper.

Integrity: stage outputs are written atomically (temp file in the destination
directory, flush + fsync, validate, atomic replace). A stage directory is
only a valid cache entry once its `meta.json` records `status: complete`
(`CACHE_SCHEMA_VERSION`), and never partially written.

Cache key (plan rev-18 §5.1)::

    InputFingerprint = sha256(filepath + file_size + mtime_ns)
    CacheKey = sha256(InputFingerprint + stage + model + prompt_version
                      + config_hash + engine_version)

Stat fingerprinting keeps resuming an interrupted job from re-hashing a
multi-gigabyte recording; `digest_file` still provides true content
addressing where that is genuinely needed.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path

_MEMO_NAME = ".digests.json"

#: Bump when the meta.json format changes; unsupported versions are regenerated.
CACHE_SCHEMA_VERSION = 1

#: Bump when stage implementations change; forces a clean cache miss.
ENGINE_VERSION = "3"


def stat_fingerprint(path: str | Path) -> str:
    """sha256(filepath + size + mtime_ns) — no file read."""
    p = Path(path).expanduser().resolve()
    st = p.stat()
    return hashlib.sha256(f"{p}\0{st.st_size}\0{st.st_mtime_ns}".encode("utf-8")).hexdigest()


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


class Cache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._memo: dict[str, str] = {}
        self._memo_path = self.root / _MEMO_NAME
        if self._memo_path.is_file():
            try:
                self._memo = json.loads(self._memo_path.read_text())
            except (json.JSONDecodeError, OSError):
                self._memo = {}

    @classmethod
    def default(cls) -> "Cache":
        env = os.environ.get("REELFORGE_WORK")
        return cls(Path(env) if env else Path.cwd() / "work")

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

        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        digest = h.hexdigest()
        self._memo[memo_key] = digest
        self._flush_memo()
        return digest

    def _flush_memo(self) -> None:
        try:
            self._memo_path.write_text(json.dumps(self._memo, indent=0))
        except OSError:
            pass  # a read-only cache is still a working cache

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
            meta.write_text(json.dumps({"stage": stage, "params": params}, indent=2, sort_keys=True, default=str))
        return d

    # -- atomic writes ----------------------------------------------------
    def write_atomic(self, path: str | Path, data: bytes) -> None:
        """Write bytes atomically: temp file in the destination directory,
        flush + fsync, validate, then an atomic replace. A crash mid-write
        leaves either the old file or the new one, never a partial file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        try:
            with open(tmp, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            if tmp.read_bytes() != data:
                raise CacheError(f"post-write validation failed: {p}")
            os.replace(tmp, p)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise

    def write_atomic_text(self, path: str | Path, text: str) -> None:
        self.write_atomic(path, text.encode("utf-8"))

    def cleanup_temps(self) -> int:
        """Remove leftover *.tmp files (interrupted writes). Returns count."""
        n = 0
        for tmp in self.root.rglob("*.tmp"):
            try:
                tmp.unlink()
                n += 1
            except OSError:
                pass
        return n

    # -- stage completion metadata -----------------------------------------
    @staticmethod
    def _fingerprint(params: dict) -> str:
        blob = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete_stage(
        self,
        d: str | Path,
        *,
        stage: str,
        outputs: dict[str, str | Path],
        config: dict | None = None,
        model: str | None = None,
    ) -> None:
        """Record that a stage directory finished successfully. Called only
        after every listed output exists (already atomically written)."""
        d = Path(d)
        meta = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "stage": stage,
            "input_fingerprint": self._fingerprint({"outputs": [str(o) for o in outputs]}),
            "config_fingerprint": self._fingerprint(config or {}),
            "model": model,
            "output_fingerprint": self._output_fingerprint(d, outputs),
            "status": "complete",
            "completed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        self.write_atomic_text(d / "meta.json", json.dumps(meta, indent=2) + "\n")

    @staticmethod
    def _output_fingerprint(d: Path, outputs: dict[str, str | Path]) -> str:
        h = hashlib.sha256()
        for name, out in sorted(outputs.items()):
            p = Path(out)
            rel = p.name if p.parent == d else str(p)
            st = p.stat()
            h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode())
        return h.hexdigest()

    @staticmethod
    def meta(d: str | Path) -> dict | None:
        """Read and parse a stage's meta.json (None if absent/corrupt)."""
        path = Path(d) / "meta.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def stage_complete(d: str | Path, outputs: dict[str, str | Path], *, min_bytes: dict[str, int] | None = None) -> bool:
        """True iff `d` is a valid, complete cache entry: supported schema
        version, `status: complete`, and every listed output present and
        non-trivial."""
        meta = Cache.meta(d)
        if meta is None:
            return False
        if meta.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
            return False
        if meta.get("status") != "complete":
            return False
        d = Path(d)
        mins = min_bytes or {}
        for name, out in outputs.items():
            p = Path(out)
            if not p.is_file() or p.stat().st_size < mins.get(name, 1):
                return False
        return True

    # -- legacy -----------------------------------------------------------
    @staticmethod
    def hit(path: str | Path, *, min_bytes: int = 1) -> bool:
        p = Path(path)
        return p.is_file() and p.stat().st_size >= min_bytes


class CacheError(RuntimeError):
    """Cache integrity failure (partial write, corrupt metadata)."""
