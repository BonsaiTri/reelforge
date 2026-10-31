"""Content-addressed work directory.

Every pipeline stage is a pure function `(inputs, params) -> files`. Key the
directory by a hash of those and a re-run is a cache hit. This is what makes
re-rendering after a style tweak take seconds instead of re-running Whisper.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

_MEMO_NAME = ".digests.json"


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
    def dir_for(self, stage: str, params: dict) -> Path:
        d = self.root / f"{stage}-{self.key(stage, params)}"
        d.mkdir(parents=True, exist_ok=True)
        meta = d / "params.json"
        if not meta.exists():
            meta.write_text(json.dumps({"stage": stage, "params": params}, indent=2, sort_keys=True, default=str))
        return d

    @staticmethod
    def hit(path: str | Path, *, min_bytes: int = 1) -> bool:
        p = Path(path)
        return p.is_file() and p.stat().st_size >= min_bytes
