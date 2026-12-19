"""Phase G: HyperFrames kinetic-word subtitle engine.

HyperFrames renders per-segment transparent WebM overlays with headless
Chrome/Node. Requirements from the plan:

* check prerequisites up front (`npx` + a Chrome binary),
* render **per subtitle segment**, never per frame,
* cache each segment by (text, style, resolution) so re-renders are free,
* fall back to the ASS engine (`engine/captions.py`) whenever anything is
  missing — the user must never get a failed render because Node is absent.

The overlay is composited with the same ffmpeg pass that burns ASS, so the
caller treats both engines identically: a list of video filters.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from .cache import Cache

ENGINE_NAME = "hyperframes"
STATUS_OK = "ok"
STATUS_NO_NODE = "no-node"
STATUS_NO_CHROME = "no-chrome"
STATUS_NO_SEGMENTS = "no-segments"
STATUS_FAILED = "failed"

CHROME_CANDIDATES = (
    "chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "msedge",
    "microsoft-edge",
)
CHROME_PATHS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)


class HyperFramesError(RuntimeError):
    """The overlay renderer failed (never raised for missing prerequisites)."""


@dataclass(frozen=True)
class Segment:
    """One subtitle segment: the unit HyperFrames renders and we cache."""

    index: int
    start: float
    end: float
    text: str
    words: tuple[tuple[str, float, float], ...] = ()

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def key(self, *, style: str, width: int, height: int) -> str:
        blob = json.dumps(
            {
                "text": self.text,
                "words": [[w, round(a, 3), round(b, 3)] for w, a, b in self.words],
                "dur": round(self.duration, 3),
                "style": style,
                "wh": [width, height],
            },
            sort_keys=True,
        )
        return sha256(blob.encode()).hexdigest()[:16]

    def as_dict(self) -> dict:
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [list(w) for w in self.words],
        }


@dataclass(frozen=True)
class Plan:
    """What the caller does next: burn these overlays, or fall back to ASS."""

    engine: str
    status: str
    reason: str = ""
    segments: tuple[Segment, ...] = ()
    overlays: tuple[Path, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK and bool(self.overlays)

    @property
    def fell_back(self) -> bool:
        return self.engine != ENGINE_NAME

    def as_dict(self) -> dict:
        return {
            "engine": self.engine,
            "status": self.status,
            "reason": self.reason,
            "segments": len(self.segments),
            "overlays": [str(p) for p in self.overlays],
        }


# --------------------------------------------------------------------------
# prerequisites
# --------------------------------------------------------------------------
def find_chrome() -> str | None:
    env = os.environ.get("HYPERFRAMES_CHROME") or os.environ.get("CHROME_PATH")
    if env and Path(env).expanduser().is_file():
        return str(Path(env).expanduser())
    for cand in CHROME_CANDIDATES:
        hit = shutil.which(cand)
        if hit:
            return hit
    for raw in CHROME_PATHS:
        if Path(raw).is_file():
            return raw
    return None


def prerequisites(cli: str = "npx hyperframes") -> tuple[bool, str]:
    """`(True, "")`, else `(False, "<status>: <detail>")`."""
    parts = cli.split()
    exe = parts[0] if parts else "npx"
    if shutil.which(exe) is None:
        return False, f"{STATUS_NO_NODE}: '{exe}' not found on PATH (install Node.js)"
    if find_chrome() is None:
        return False, f"{STATUS_NO_CHROME}: no Chrome/Chromium/Edge binary found"
    return True, ""


def available(cli: str = "npx hyperframes") -> bool:
    return prerequisites(cli)[0]


# --------------------------------------------------------------------------
# segments
# --------------------------------------------------------------------------
def segments_from_cues(cues: Sequence) -> tuple[Segment, ...]:
    """Convert captions.Cue objects (or dicts) into HyperFrames segments."""
    out: list[Segment] = []
    for i, cue in enumerate(cues):
        if isinstance(cue, dict):
            words = tuple((str(w.get("text", "")), float(w.get("start", 0)), float(w.get("end", 0)))
                          for w in cue.get("words") or ())
            start, end = float(cue.get("start", 0.0)), float(cue.get("end", 0.0))
            text = str(cue.get("text", ""))
        else:  # captions.Cue
            words = tuple((w.text, w.start, w.end) for w in cue.words)
            start, end = float(cue.start), float(cue.end)
            text = cue.text
        if not text.strip() or end <= start:
            continue
        out.append(Segment(index=i, start=start, end=end, text=text.strip(), words=words))
    return tuple(out)


def _overlay_argv(cli: str, *, chrome: str, segment: Segment, style: str, width: int, height: int,
                  out: Path, spec: Path) -> list[str]:
    parts = cli.split()
    if parts and parts[0] == "npx":
        # --yes: npx must not prompt to install the package (a prompt would
        # hang until the per-segment timeout and the whole plan falls back).
        parts = [parts[0], "--yes", *parts[1:]]
    return [
        *parts,
        "render",
        "--input", str(spec),
        "--chrome", chrome,
        "--width", str(width),
        "--height", str(height),
        "--duration", f"{segment.duration:.3f}",
        "--transparent",
        "--codec", "vp9",
        "--run-format", "webm",
        "--output", str(out),
    ]


def _overlay_usable(out: Path) -> bool:
    """A cached overlay is usable only if it exists, is non-trivial, and is a
    decodable video. A size check alone misses a .webm truncated by an
    interrupted render (the CLI writes `out` directly, not atomically)."""
    if not Cache.hit(out, min_bytes=512):
        return False
    from . import ffmpeg as ff

    try:
        ff.ffprobe_bin()
    except ff.FFError:
        return True  # no probe available; trust the size check
    try:
        info = ff.ffprobe(out)
    except Exception:
        return False  # ffprobe could not decode it: treat as a cache miss
    return any(s.get("codec_type") == "video" for s in (info.get("streams") or []))


def render_segment(
    segment: Segment,
    *,
    cache: Cache,
    style: str = "shorts-punchy",
    width: int = 1080,
    height: int = 1920,
    cli: str = "npx hyperframes",
    chrome: str | None = None,
    timeout: float = 180.0,
    runner=None,
) -> Path:
    """Render one segment to a transparent WebM, cached by content key."""
    key = segment.key(style=style, width=width, height=height)
    d = cache.dir_for("hyperframes", {"segment": key, "style": style, "wh": [width, height], "v": 1})
    # Name by content key only: the index made two identical segments write two
    # identical files, so dedupe never happened and the render compiled twice.
    out = d / f"{key}.webm"
    if _overlay_usable(out):
        return out

    spec = d / "segment.json"
    cache.write_atomic_text(spec, json.dumps(segment.as_dict(), indent=1) + "\n")

    argv = _overlay_argv(
        cli, chrome=chrome or find_chrome() or "chrome", segment=segment,
        style=style, width=width, height=height, out=out, spec=spec,
    )
    if runner is not None:  # injected in tests
        runner(argv, out)
        if not _overlay_usable(out):
            raise HyperFramesError(f"hyperframes produced no usable overlay at {out}")
        return out
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except FileNotFoundError as exc:
        raise HyperFramesError(f"hyperframes CLI not runnable: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise HyperFramesError(f"hyperframes timed out after {timeout:.0f}s") from exc
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        joined = "\n".join(tail)
        raise HyperFramesError(f"hyperframes failed (exit {proc.returncode}):\n{joined}")
    if not _overlay_usable(out):
        raise HyperFramesError(f"hyperframes produced no usable overlay at {out}")
    return out


def plan(
    cues: Sequence,
    *,
    cache: Cache,
    style: str = "shorts-punchy",
    width: int = 1080,
    height: int = 1920,
    cli: str = "npx hyperframes",
    runner=None,
    log=None,
) -> Plan:
    """Decide ASS vs HyperFrames and render every segment when possible.

    Any failure degrades to ``Plan(engine="ass", ...)`` — the caller keeps the
    ASS path, and `reason` explains why in the log/manifest.
    """
    segs = segments_from_cues(cues)
    if not segs:
        return Plan(engine="ass", status=STATUS_NO_SEGMENTS, reason="no caption segments", segments=())

    ok, reason = prerequisites(cli)
    if not ok and runner is None:
        if log:
            log(f"hyperframes unavailable — falling back to ASS ({reason})")
        return Plan(engine="ass", status=reason.split(":", 1)[0], reason=reason, segments=segs)

    overlays: list[Path] = []
    try:
        for seg in segs:
            overlays.append(
                render_segment(seg, cache=cache, style=style, width=width, height=height,
                               cli=cli, runner=runner)
            )
    except HyperFramesError as exc:
        if log:
            log(f"hyperframes failed — falling back to ASS ({exc})")
        return Plan(engine="ass", status=STATUS_FAILED, reason=str(exc), segments=segs)
    return Plan(engine=ENGINE_NAME, status=STATUS_OK, segments=segs, overlays=tuple(overlays))


def compose_filter(plan_: Plan, *, first_input: int = 1) -> str | None:
    """Overlay every rendered segment onto the rendered clip.

    Returns a `;`-separated filter graph: the first chain consumes `[base]`
    and the last chain emits `[outv]`.

    The overlays are passed as *real ffmpeg inputs* (`-i seg.webm`), not as
    `movie=` sources inside the graph. Two reasons, both measured:

    * `movie=<path>` needs filter-graph escaping, and an absolute Windows path
      (`C:/…`) is parsed as the option separator — "Failed to av_open_input
      'C'". Passing `-i` sidesteps escaping entirely.
    * `movie=…:loop=0` means *infinite* (AVOption range 0…INT_MAX), so the
      graph never reaches EOF and ffmpeg never writes a frame. A real input
      simply ends, and `eof_action=pass` makes the overlay a passthrough after
      that.
    """
    if not plan_.ok:
        return None
    parts: list[str] = []
    prev = "base"
    last = len(plan_.segments) - 1
    for i, seg in enumerate(plan_.segments):
        nxt = "outv" if i == last else f"v{i}"
        src = f"[{first_input + i}:v]"
        parts.append(
            f"{src}setpts=PTS-STARTPTS+{seg.start:.3f}/TB,format=rgba[ov{i}];"
            f"[{prev}][ov{i}]overlay=0:0:eof_action=pass:format=auto:"
            f"enable='between(t,{seg.start:.3f},{seg.end:.3f})'[{nxt}]"
        )
        prev = nxt
    return ";".join(parts)


def overlay_inputs(plan_: Plan) -> list[Path]:
    """Overlay files to pass to ffmpeg with `-i`, in `compose_filter` order."""
    return list(plan_.overlays) if plan_.ok else []


def overlay_key(plan_: Plan) -> str:
    """Cache key component for a plan: the overlay *contents*, not their count.

    A new caption text with the same number of segments previously reused the
    old burned-in video.
    """
    if not plan_.ok:
        return ""
    h = hashlib.sha256()
    for overlay, seg in zip(plan_.overlays, plan_.segments, strict=False):
        st = Path(overlay).stat()
        h.update(
            f"{seg.start:.3f}|{seg.end:.3f}|{st.st_size}|{st.st_mtime_ns}\n".encode()
        )
    return h.hexdigest()[:16]



def probe_runtime() -> dict:
    """Diagnostics for the manifest / `reelforge probe`."""
    ok, reason = prerequisites()
    return {
        "engine": ENGINE_NAME,
        "available": ok,
        "reason": reason,
        "chrome": find_chrome() or "",
        "python": sys.version.split()[0],
    }
