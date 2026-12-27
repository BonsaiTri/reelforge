"""RF-07 — incremental scene rendering: scene identity, concat compatibility,
corruption repair.

Design rationale lives in ``docs/implementation/rf07-design.md``. The short
version:

* A scene (EDL clip) part's bytes depend only on the source, the clip range,
  that clip's own filter chain, the output geometry, and the encode settings —
  never on the other clips or on timeline position. So the part cache key is
  per-clip (``part_identity``), and reordering or editing unrelated scenes
  reuses every untouched part.
* Concat stream copy is only sound when every part probes to the same video
  and audio signatures (codec, geometry, pix_fmt, frame rate, sample rate,
  channels). ``concat_safe`` probes and falls back to a correct re-encode —
  it never blindly copies.
* A cached part is trusted only when it is present, sizeable, probe-able, and
  its duration matches the clip's expected duration within tolerance. That is
  what lets a corrupted cached segment be repaired without touching anything
  else.
"""

from __future__ import annotations

from pathlib import Path

from . import ffmpeg as ff

#: Bump when the identity rules change, so old cache entries miss cleanly.
PART_SCHEMA_VERSION = 1

#: A cached part whose probed duration differs from the clip's expected
#: duration by more than this is treated as corrupt (truncated tail, partial
#: write). Re-encoded clips land within ~1 frame of expected, so 0.5 s is a
#: safe bound that never false-negatives a healthy part.
DURATION_TOLERANCE_S = 0.5


def part_identity(
    cache,
    source: Path,
    start: float,
    end: float,
    *,
    vf: str,
    aspect: str,
    out_w: int,
    out_h: int,
    crf: int,
    preset: str,
    enc: str | None = None,
) -> dict:
    """Position-independent identity of one scene's rendered part.

    Contains exactly what the part's bytes depend on: the source fingerprint,
    the clip range, the clip's own filter chain (including auto-reframe state
    or its recorded error state), output geometry, and encode settings.
    Timeline placement and global assembly parameters are deliberately NOT in
    this key — they belong to the assembly layer.

    RF-08: `enc` is the hardware encoder name when a non-software encoder is
    in use. It is included ONLY for non-libx264 encoders, so the default
    software path keeps every existing part entry valid while a hardware
    render gets its own, correctly-separated cache identity.
    """
    key = {
        "src": cache.fingerprint(source),
        "start": round(float(start), 3),
        "end": round(float(end), 3),
        "vf": vf,
        "aspect": aspect,
        "w": out_w,
        "h": out_h,
        "crf": crf,
        "preset": preset,
        "v": PART_SCHEMA_VERSION,
    }
    if enc and enc != "libx264":
        key["enc"] = enc
    return key


def video_signature(probe: dict) -> tuple | None:
    """Comparable video-stream signature, or None when no video stream."""
    for s in probe.get("streams") or []:
        if s.get("codec_type") == "video":
            return (
                s.get("codec_name"),
                s.get("width"),
                s.get("height"),
                s.get("pix_fmt"),
                s.get("r_frame_rate"),
            )
    return None


def audio_signature(probe: dict) -> tuple | None:
    """Comparable audio-stream signature, or None when no audio stream."""
    for s in probe.get("streams") or []:
        if s.get("codec_type") == "audio":
            return (
                s.get("codec_name"),
                s.get("sample_rate"),
                s.get("channels"),
            )
    return None


def probe_duration(probe: dict) -> float | None:
    """Container duration in seconds, or None when unparseable."""
    try:
        return float((probe.get("format") or {}).get("duration"))
    except (TypeError, ValueError):
        return None


class PartProbes:
    """Share probe results between validation and concat within one render only."""

    def __init__(self) -> None:
        self._entries: dict[Path, tuple[tuple[int, ...], dict]] = {}

    def __call__(self, path: Path) -> dict:
        try:
            stat = path.stat()
        except OSError:
            # Preserve FFmpeg's error reporting for missing/unreadable parts.
            return ff.ffprobe(path)
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        entry = self._entries.get(path)
        if entry is not None and entry[0] == key:
            return entry[1]
        result = ff.ffprobe(path)
        self._entries[path] = key, result
        return result


def concat_compatible(parts: list[Path], *, probes: PartProbes | None = None) -> tuple[bool, str]:
    """(compatible, reason) for stream-copy concat of `parts`.

    Compatible means: every part probes successfully AND all video signatures
    agree AND all audio signatures agree. Any divergence (or an unprobeable
    part) makes stream copy unsound — the caller must re-encode instead.
    """
    if not parts:
        return False, "no parts"
    ref_v = ref_a = None
    for p in parts:
        try:
            probe = (probes or ff.ffprobe)(p)
        except ff.FFError as exc:
            return False, f"part {p.name} unprobeable: {exc}"
        v, a = video_signature(probe), audio_signature(probe)
        if v is None:
            return False, f"part {p.name} has no video stream"
        if ref_v is None:
            ref_v, ref_a = v, a
        elif v != ref_v or a != ref_a:
            # A missing audio stream (None) is compatible only when EVERY part
            # is missing it too — e.g. a source without audio.
            return False, (
                f"part {p.name} signature diverges from first part "
                f"(video {v!r} != {ref_v!r}, audio {a!r} != {ref_a!r})"
            )
    return True, "all parts share codec/geometry/pix_fmt/fps and audio layout"


def part_usable(part: Path, expected_duration: float, *, probes: PartProbes | None = None) -> bool:
    """True when a cached part is present, probe-able, and duration-consistent.

    Guards against truncated or tail-corrupt cache entries: a part whose
    probed duration strays from the clip's expected duration by more than
    ``DURATION_TOLERANCE_S`` is corrupt and must be re-cut.
    """
    try:
        probe = (probes or ff.ffprobe)(part)
    except ff.FFError:
        return False
    dur = probe_duration(probe)
    if dur is None:
        return False
    return abs(dur - expected_duration) <= DURATION_TOLERANCE_S
