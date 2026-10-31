"""Phase J: local asset & SFX index.

A local-first library of memes, SFX and b-roll, addressed by tags rather than
path. Layout under `REELFORGE_ASSET_DIR`:

    memes/
      shocked_pikachu.png
      bruh.mp3
    sfx/
      vine-boom.mp3
      airhorn.wav
    broll/
      keyboard-typing.mp4

Tags come from three places, all optional:

1. the folder name (`sfx/` → tag "sfx"),
2. the filename split on `-`, `_` and spaces (`vine-boom` → "vine", "boom"),
3. a sidecar `tags.txt` / `meta.json` next to the asset.

Remote fetching (yt-dlp) is **strictly opt-in** twice over: it needs
`REELFORGE_ASSET_FETCH=1` *and* an explicit `allow_remote=True`. Downloads are
recorded in a provenance sidecar so an edit can always be traced back.

Indexing is cached in `work/assets.json`, keyed by the directory's file list,
so a re-run does not re-stat thousands of files.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from .. import config as _config
from .cache import Cache

INDEX_VERSION = 1
ASSET_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif",
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac",
    ".mp4", ".webm", ".mov", ".mkv",
}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

_TOKEN_RE = re.compile(r"[^a-z0-9]+")


class AssetError(RuntimeError):
    """Asset lookup or fetch failed."""


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(t for t in _TOKEN_RE.split(text.lower()) if t)


@dataclass(frozen=True)
class Asset:
    """One indexed file."""

    path: Path
    kind: str  # audio | video | image
    tags: tuple[str, ...] = ()
    size: int = 0
    remote: bool = False
    source_url: str = ""

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    def matches(self, query: str) -> int:
        """Score 0..N — zero means no match. Tag hits beat stem hits."""
        wanted = _tokens(query)
        if not wanted:
            return 0
        tags = set(self.tags)
        score = 0
        for tok in wanted:
            if tok in tags:
                score += 3
            elif any(tok in tag or tag in tok for tag in tags):
                score += 2
            elif tok in _tokens(self.stem):
                score += 1
        return score if score >= len(wanted) else 0

    def as_dict(self) -> dict:
        return {
            "path": str(self.path),
            "name": self.name,
            "kind": self.kind,
            "tags": list(self.tags),
            "size": self.size,
            "remote": self.remote,
            "source_url": self.source_url,
        }


def kind_of(path: Path) -> str | None:
    ext = path.suffix.lower()
    if ext in AUDIO_EXTENSIONS:
        return "audio"
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in IMAGE_EXTENSIONS:
        return "image"
    return None


def tags_for(path: Path, root: Path) -> tuple[str, ...]:
    """Folder names + filename tokens + sidecar tags, deduplicated in order."""
    out: list[str] = []
    try:
        rel = path.relative_to(root)
        for part in rel.parts[:-1]:
            out.extend(_tokens(part))
    except ValueError:  # pragma: no cover - path outside root
        pass
    out.extend(_tokens(path.stem))
    for sidecar in (
        path.parent / f"{path.name}.tags",  # impact.wav.tags — keeps the extension
        path.with_suffix(".tags"),  # impact.tags
        path.parent / f"{path.stem}.tags",  # same as above after with_suffix
    ):
        if sidecar.is_file():
            out.extend(_tokens(sidecar.read_text(encoding="utf-8", errors="replace")))
    out.extend(_tokens(_sidecar_meta(path)))
    seen: set[str] = set()
    unique: list[str] = []
    for tag in out:
        if tag not in seen:
            seen.add(tag)
            unique.append(tag)
    return tuple(unique)


def _sidecar_meta(path: Path) -> str:
    meta = path.parent / "meta.json"
    if not meta.is_file():
        return ""
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    entry = data.get(path.name) if isinstance(data, dict) else None
    if isinstance(entry, dict):
        tags = entry.get("tags") or []
        return " ".join(str(t) for t in tags) if isinstance(tags, list) else str(tags)
    if isinstance(entry, list):
        return " ".join(str(t) for t in entry)
    return ""


def scan(root: str | Path | None = None) -> tuple[Asset, ...]:
    """Walk an asset directory and index every supported file."""
    root_path = Path(root).expanduser() if root else _config.asset_dir()
    if root_path is None or not root_path.is_dir():
        return ()
    assets: list[Asset] = []
    for path in sorted(root_path.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        kind = kind_of(path)
        if kind is None:
            continue
        assets.append(
            Asset(
                path=path,
                kind=kind,
                tags=tags_for(path, root_path),
                size=path.stat().st_size,
            )
        )
    return tuple(assets)


def fingerprint(root: str | Path) -> str:
    """Cheap directory fingerprint: relative paths + sizes."""
    root_path = Path(root).expanduser()
    if not root_path.is_dir():
        return "missing"
    blob = "\n".join(f"{p.relative_to(root_path).as_posix()}|{p.stat().st_size}"
                     for p in sorted(root_path.rglob("*")) if p.is_file())
    import hashlib

    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_index(root: str | Path | None = None, *, cache: Cache | None = None) -> tuple[Asset, ...]:
    """Index the asset dir, memoised in `work/assets.json` by fingerprint."""
    root_path = Path(root).expanduser() if root else _config.asset_dir()
    if root_path is None or not root_path.is_dir():
        return ()
    if cache is None:
        return scan(root_path)

    fp = fingerprint(root_path)
    d = cache.dir_for("assets", {"fingerprint": fp, "v": INDEX_VERSION})
    index_path = d / "assets.json"
    if index_path.is_file():
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
            return tuple(
                Asset(path=Path(a["path"]), kind=a["kind"], tags=tuple(a.get("tags") or ()),
                      size=int(a.get("size") or 0), remote=bool(a.get("remote")),
                      source_url=a.get("source_url") or "")
                for a in data.get("assets", [])
            )
        except (OSError, ValueError, KeyError):
            pass  # corrupt index → rebuild

    assets = scan(root_path)
    cache.write_atomic_text(
        index_path,
        json.dumps({"version": INDEX_VERSION, "root": str(root_path),
                    "assets": [a.as_dict() for a in assets]}, indent=1) + "\n",
    )
    return assets


def search(
    query: str,
    *,
    root: str | Path | None = None,
    kind: str | None = None,
    limit: int = 10,
    cache: Cache | None = None,
) -> list[Asset]:
    """Rank assets by tag/filename match. Empty query → whole (filtered) library."""
    assets = load_index(root, cache=cache)
    if kind:
        assets = tuple(a for a in assets if a.kind == kind)
    if not query.strip():
        return sorted(assets, key=lambda a: a.name)[:limit]
    scored = [(a.matches(query), a) for a in assets]
    hits = [(s, a) for s, a in scored if s > 0]
    hits.sort(key=lambda pair: (-pair[0], pair[1].name))
    return [a for _s, a in hits[:limit]]


def pick(
    tags: Sequence[str],
    *,
    kind: str | None = None,
    root: str | Path | None = None,
    cache: Cache | None = None,
    seed: int | None = None,
) -> Asset | None:
    """Deterministically choose one asset for a tag list (stable per seed)."""
    query = " ".join(tags)
    hits = search(query, root=root, kind=kind, limit=32, cache=cache)
    if not hits:
        return None
    if seed is None:
        return hits[0]
    return hits[abs(seed) % len(hits)]


# --------------------------------------------------------------------------
# remote fetch — double opt-in
# --------------------------------------------------------------------------
def fetch_allowed() -> tuple[bool, str]:
    if not _config.asset_fetch_enabled():
        return False, "remote fetching disabled — set REELFORGE_ASSET_FETCH=1 to enable"
    if shutil.which("yt-dlp") is None:
        return False, "yt-dlp not installed"
    return True, ""


def fetch(
    url: str,
    *,
    dest: str | Path | None = None,
    allow_remote: bool = False,
    tags: Sequence[str] = (),
    timeout: float = 900.0,
    runner=None,
) -> Path:
    """Download one URL into the asset library, recording provenance.

    Refuses unless BOTH `allow_remote=True` (explicit caller intent) and
    `REELFORGE_ASSET_FETCH=1` (operator opt-in) are present.
    """
    # Validate the input before probing capabilities: a bogus URL should be
    # reported as a bogus URL, not as "yt-dlp is missing".
    if not _is_fetchable_url(url):
        raise AssetError(f"refusing to fetch {url!r}: only http(s) URLs are allowed")
    if not allow_remote:
        raise AssetError("remote fetch is opt-in: pass allow_remote=True")
    if not _config.asset_fetch_enabled():
        raise AssetError(
            "refusing to fetch: set REELFORGE_ASSET_FETCH=1 to allow downloads"
        )
    if runner is None:
        ok, reason = fetch_allowed()
        if not ok:  # pragma: no cover - depends on the host tool
            raise AssetError(f"refusing to fetch: {reason}")

    root = _config.asset_dir()
    if root is None:
        raise AssetError("REELFORGE_ASSET_DIR is not set — nowhere to store the download")
    if dest:
        target = Path(dest).expanduser().resolve()
    else:
        target = (root / "downloads").resolve()
    # `dest` comes from CLI/API callers, so keep the write inside the library
    # even when it is spelled with `../`.
    if root.resolve() not in target.parents and target != root.resolve():
        raise AssetError(f"refusing to write outside REELFORGE_ASSET_DIR: {target}")
    target.mkdir(parents=True, exist_ok=True)

    if runner is not None:  # injected in tests
        produced = runner(url, target)
    else:  # pragma: no cover - requires yt-dlp + network
        # `--` terminates option parsing: a URL that starts with "-" (or a
        # crafted "url" carrying extra flags) cannot become a yt-dlp argument.
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--no-exec",
            "--no-config-locations",
            "-o", str(target / "%(title).80s.%(ext)s"),
            "--print", "after_move:filepath",
            "--",
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
            raise AssetError("yt-dlp failed: " + " | ".join(tail))
        paths = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
        if not paths:
            raise AssetError("yt-dlp reported success but produced no file")
        produced = Path(paths[-1])

    produced = Path(produced)
    if root.resolve() not in produced.resolve().parents:
        raise AssetError(f"download escaped the asset library: {produced}")
    provenance = produced.with_suffix(".source.json")
    provenance.write_text(
        json.dumps({"url": url, "fetched_at": _now(), "tags": list(tags)}, indent=1) + "\n",
        encoding="utf-8",
    )
    if tags:
        produced.with_suffix(".tags").write_text(" ".join(tags) + "\n", encoding="utf-8")
    return produced


def _now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_fetchable_url(url: str) -> bool:
    """Only plain http(s) URLs may be handed to a downloader."""
    if not isinstance(url, str) or not url or len(url) > 2048:
        return False
    if any(ch in url for ch in ("\x00", "\n", "\r")):
        return False
    parts = urllib.parse.urlsplit(url)
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def describe(assets: Iterable[Asset]) -> str:
    """Human-readable listing for `reelforge assets list`."""
    rows = [f"{a.kind:5s} {a.name:40s} {', '.join(a.tags[:6])}" for a in assets]
    return "\n".join(rows) if rows else "(no assets indexed)"
