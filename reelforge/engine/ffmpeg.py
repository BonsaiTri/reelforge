"""ffmpeg / ffprobe discovery and execution.

ReelForge deliberately does NOT use `shutil.which("ffmpeg")` blindly: the default
Homebrew `ffmpeg` bottle ships without libass/fontconfig, so subtitle burn-in
silently has no `ass` filter. Resolution order: `REELFORGE_FFMPEG` / `REELFORGE_FFPROBE`
override, then the copy the packaged app ships next to itself (the pinned static
build staged by `reelforge.package`), then a keg-only `ffmpeg-full` if one exists,
then `PATH`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

# Keg-only builds we prefer over whatever is on PATH (in order).
_PREFERRED = (
    "/opt/homebrew/opt/ffmpeg-full/bin",
    "/usr/local/opt/ffmpeg-full/bin",
)


def bundled_dir() -> Path | None:
    """Where a packaged build keeps its own FFmpeg, if it ships one.

    A one-click installer must not depend on the user having FFmpeg already,
    so the packaged app looks next to itself first: `<exe dir>/bin` (what the
    Windows/Linux installers lay out), `<exe dir>/_internal/ffmpeg` (where
    PyInstaller puts bundled binaries), and — on a macOS .app bundle —
    `Contents/Resources/bin`, where `reelforge.package` stages the pinned
    static build. AppImages use `$APPDIR/bin`.
    """
    here = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve()
    roots = [here.parent, here.parent / "_internal"]
    if sys.platform == "darwin":
        # .app layout: the executable sits in Contents/MacOS while staged data
        # lives in Contents/Resources (here.parent.parent is the Contents dir).
        roots.append(here.parent.parent / "Resources")
    appdir = os.environ.get("APPDIR")
    if appdir:
        roots.append(Path(appdir) / "bin")
    for root in roots:
        for sub in ("", "bin", "ffmpeg"):
            cand = root / sub
            if (cand / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")).is_file():
                return cand
    return None


def _bundled_candidates(name: str) -> list[Path]:
    d = bundled_dir()
    if d is None:
        return []
    return [d / (name + (".exe" if os.name == "nt" else ""))]


class FFError(RuntimeError):
    """An ffmpeg/ffprobe invocation failed, or the binary is unusable."""


def _find(name: str) -> str:
    override = os.environ.get("REELFORGE_" + name.upper())
    if override:
        p = Path(override).expanduser()
        if not p.is_file():
            raise FFError(f"REELFORGE_{name.upper()}={override} is not a file")
        return str(p)

    # A packaged build ships its own FFmpeg next to the executable and must
    # prefer it: the pinned static build is the one tested with this .app/
    # installer, and a user's system ffmpeg-full (if present) is a fallback,
    # not the source of truth.
    for cand in _bundled_candidates(name):
        if cand.is_file():
            return str(cand)

    for d in _PREFERRED:
        cand = Path(d) / name
        if cand.is_file():
            return str(cand)

    found = shutil.which(name)
    if not found:
        raise FFError(
            f"{name} not found. Install it with:\n"
            "    brew install ffmpeg-full      # includes libass/fontconfig\n"
            "  or set REELFORGE_" + name.upper() + "=/path/to/" + name
        )
    return found


@lru_cache(maxsize=None)
def ffmpeg_bin() -> str:
    return _find("ffmpeg")


@lru_cache(maxsize=None)
def ffprobe_bin() -> str:
    return _find("ffprobe")


#: Renders are long; a hung filtergraph must not hang the job forever.
DEFAULT_TIMEOUT = 3600.0
#: Probing should never take minutes.
PROBE_TIMEOUT = 60.0


@lru_cache(maxsize=None)
def filters() -> frozenset[str]:
    try:
        proc = subprocess.run(
            [ffmpeg_bin(), "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        # Returning an empty set here would make has_filter("ass") False and
        # send the user off to install ffmpeg-full for the wrong reason.
        raise FFError(f"could not list ffmpeg filters: {exc}") from exc
    if proc.returncode != 0:
        raise FFError(
            "`ffmpeg -filters` failed (exit "
            f"{proc.returncode}): {(proc.stderr or '').strip().splitlines()[-1:] }"
        )
    names: set[str] = set()
    for line in proc.stdout.splitlines():
        m = re.match(r"^\s*[TSC.]{2}\s+(\S+)\s", line)
        if m:
            names.add(m.group(1))
    return frozenset(names)


def has_filter(name: str) -> bool:
    return name in filters()


def run(
    cmd,
    *,
    cwd: str | Path | None = None,
    timeout: float | None = DEFAULT_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    argv = [str(c) for c in cmd]
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        # A hung ffmpeg (bad filtergraph, or a `movie=` source that never ends)
        # used to block the pipeline indefinitely. Fail loudly instead.
        joined = " ".join(argv[:6])
        raise FFError(
            f"command timed out after {timeout:.0f}s: {joined} ... "
            "(nested movie/overlay filters can deadlock; check the graph)"
        ) from exc
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-18:]
        raise FFError(
            f"command failed (exit {proc.returncode}):\n  {' '.join(argv[:6])} ...\n"
            + "\n".join("  " + line for line in tail)
        )
    return proc


def ffmpeg(
    args,
    *,
    cwd: str | Path | None = None,
    loglevel: str = "error",
    timeout: float | None = DEFAULT_TIMEOUT,
) -> subprocess.CompletedProcess[str]:
    """Run ffmpeg with sane defaults. `cwd` matters: burning a .ass needs a
    relative path because ffmpeg filter-graph escaping of absolute paths is hell."""
    return run(
        [ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-loglevel", loglevel, *args],
        cwd=cwd,
        timeout=timeout,
    )


def ffprobe(path: str | Path) -> dict:
    proc = run(
        [
            ffprobe_bin(),
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=PROBE_TIMEOUT,
    )
    try:
        return json.loads(proc.stdout or "{}")
    except ValueError as exc:
        # ffprobe exited 0 but emitted truncated/malformed JSON (e.g. a probe
        # killed mid-write): surface a real FFError instead of a raw
        # JSONDecodeError deep in the pipeline.
        raise FFError(
            f"ffprobe returned no parseable JSON for {path}: {exc}"
        ) from exc
