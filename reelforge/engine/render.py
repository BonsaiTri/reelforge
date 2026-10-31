"""ffmpeg render backend: burn captions, cut clips, assemble an EDL."""

from __future__ import annotations

import json
import math
import hashlib
from pathlib import Path

from . import ffmpeg as ff
from .cache import Cache

ASPECTS: dict[str, tuple[int, int] | None] = {
    "source": None,
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
    "4:3": (1440, 1080),
}


def _fontsdir() -> str | None:
    for d in (
        "/System/Library/Fonts/Supplemental",
        "/System/Library/Fonts",
        "/Library/Fonts",
    ):
        if Path(d).is_dir():
            return d
    return None


def _even(n: int) -> int:
    return n if n % 2 == 0 else n - 1


def output_size(src_w: int, src_h: int, aspect: str = "source") -> tuple[int, int]:
    if aspect not in ASPECTS:
        raise ValueError(f"unknown aspect {aspect!r}; choose from {', '.join(ASPECTS)}")
    fixed = ASPECTS[aspect]
    if fixed:
        return fixed
    return _even(src_w), _even(src_h)


def crop_scale(src_w: int, src_h: int, aspect: str = "source", *, width: int | None = None) -> tuple[str, tuple[int, int]]:
    """Filter chain that centre-crops the source to `aspect`, then scales."""
    out_w, out_h = output_size(src_w, src_h, aspect)
    if width:  # preview renders
        ratio = width / out_w
        out_w, out_h = _even(width), _even(int(round(out_h * ratio)))

    if aspect == "source":
        return f"scale={out_w}:{out_h}:flags=lanczos,setsar=1", (out_w, out_h)

    ar = out_w / out_h
    vf = (
        f"crop='min(iw,ih*{ar:.6f})':'min(ih,iw/{ar:.6f})',"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
    )
    return vf, (out_w, out_h)


def _check_libass() -> None:
    if not ff.has_filter("ass"):
        raise ff.FFError(
            "this ffmpeg build has no libass ('ass' filter missing).\n"
            "The default Homebrew bottle is minimal — install the full build:\n"
            "    brew install ffmpeg-full\n"
            "ReelForge picks it up automatically (keg-only), no symlinking needed."
        )


def _ass_vf(*filters: str) -> str:
    """Chain one or more filter fragments (captions, then chapter titles)."""
    return ",".join(filters)


def _ass_filter(ass: Path) -> str:
    # Run ffmpeg from the subtitle's directory: escaping absolute paths in a
    # filter graph is a losing game.
    vf = f"ass=filename={ass.name}"
    if fonts := _fontsdir():
        vf += f":fontsdir={fonts}"
    return vf


def burn(
    source: str | Path,
    ass: str | Path,
    out: str | Path,
    *,
    crf: int = 18,
    preset: str = "medium",
    audio_bitrate: str = "192k",
) -> Path:
    source = Path(source).expanduser().resolve()
    ass = Path(ass).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    _check_libass()

    ff.ffmpeg(
        [
            "-i", source,
            "-vf", _ass_filter(ass),
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", audio_bitrate,
            "-movflags", "+faststart",
            out,
        ],
        cwd=ass.parent,
        loglevel="warning",
    )
    return out


def cut_clip(
    source: Path,
    start: float,
    end: float,
    out: Path,
    *,
    vf: str,
    crf: int,
    preset: str,
) -> Path:
    """Extract one clip. `-ss` before `-i` is the fast path and still frame-accurate
    when re-encoding, because ffmpeg decodes from the preceding keyframe and trims."""
    ff.ffmpeg(
        [
            "-ss", f"{start:.3f}",
            "-to", f"{end:.3f}",
            "-i", source,
            "-vf", vf,
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p", "-r", "30",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            out,
        ],
        loglevel="warning",
    )
    return out


def concat(parts: list[Path], out: Path) -> Path:
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    ff.ffmpeg(
        ["-f", "concat", "-safe", "0", "-i", listing, "-c", "copy", "-movflags", "+faststart", out],
        loglevel="warning",
    )
    return out


def render_edl(
    *,
    source: str | Path,
    edl,
    out: str | Path,
    cache: Cache,
    aspect: str = "source",
    crf: int = 18,
    preset: str = "veryfast",
    ass: str | Path | list[str | Path] | None = None,
    target_lufs: float | None = -14.0,
    preview: bool = False,
    progress=None,
    vf_for_clip=None,
    overlay_graph: str | None = None,
    overlay_cwd: str | Path | None = None,
    overlay_key: str = "",
) -> dict:
    """Cut every clip, join them, then burn captions + normalise loudness once.

    `vf_for_clip(i, clip, base_vf) -> str` lets a caller override the per-clip
    filter chain — that is how `--auto-reframe` swaps the static centre crop for
    a time-varying per-clip crop.

    `overlay_graph` is a pre-built `;`-separated ffmpeg filter graph (see
    `hyperframes.compose_filter`) whose first chain consumes `[base]` and whose
    last chain emits `[base]`; it runs in the same pass as caption burn-in.
    """
    source = Path(source).expanduser().resolve()
    out = Path(out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    ass_list = (
        [Path(a).expanduser().resolve() for a in ass]
        if isinstance(ass, (list, tuple))
        else ([Path(ass).expanduser().resolve()] if ass else [])
    )

    src_w = int(edl.source.get("width") or 1920)
    src_h = int(edl.source.get("height") or 1080)
    preview_w = 640 if preview else None
    vf, (out_w, out_h) = crop_scale(src_w, src_h, aspect, width=preview_w)

    if preview:
        crf = 30
        preset = "ultrafast"

    # `vf_for_clip` is a callable (auto-reframe), so its *result* for the first
    # clip is fingerprinted: a re-planned crop track with the same shape must
    # not serve parts cut with the old crop.
    vf_key = ""
    if vf_for_clip and edl.clips:
        try:
            vf_key = hashlib.sha256(
                vf_for_clip(0, edl.clips[0], vf).encode("utf-8")
            ).hexdigest()[:16]
        except Exception:  # a broken track must not abort the render
            vf_key = "unstable"

    d = cache.dir_for(
        "render",
        {
            "src": Path(source).stat().st_size,
            "clips": [(c.start, c.end) for c in edl.clips],
            "aspect": aspect,
            "w": out_w,
            "crf": crf,
            "preset": preset,
            "ass": [cache.digest_file(a) for a in ass_list],
            "lufs": target_lufs,
            "overlay": overlay_key,
            "vf": vf_key,
            "v": 4,
        },
    )

    parts: list[Path] = []
    for i, clip in enumerate(edl.clips):
        p = d / f"part_{i:02d}.mp4"
        cached = Cache.hit(p, min_bytes=1000)
        if not cached:
            clip_vf = vf_for_clip(i, clip, vf) if vf_for_clip else vf
            cut_clip(source, clip.start, clip.end, p, vf=clip_vf, crf=crf, preset=preset)
        parts.append(p)
        if progress:
            progress(i + 1, len(edl.clips), cached)

    joined = d / "joined.mp4"
    if not Cache.hit(joined, min_bytes=1000):
        concat(parts, joined)

    if overlay_graph:
        # one filter_complex: burn captions into [base], then overlay the
        # HyperFrames segments onto it.
        chain = f"[0:v]{_ass_vf(*[_ass_filter(a) for a in ass_list])}[base]" if ass_list else "[0:v]null[base]"
        args: list = ["-i", joined, "-filter_complex", chain + ";" + overlay_graph,
                      "-map", "[base]"]
        if target_lufs is not None:
            args += ["-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"]
        args += [
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            out,
        ]
        ff.ffmpeg(args, cwd=overlay_cwd or d, loglevel="warning")
    else:
        args = ["-i", joined]
        if ass_list:
            _check_libass()
            args += ["-vf", _ass_vf(*[_ass_filter(a) for a in ass_list])]
        if target_lufs is not None:
            args += ["-af", f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11"]
        args += [
            "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
            "-pix_fmt", "yuv420p",
            # loudnorm upsamples to 192k internally; without -ar the render inherits it.
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-movflags", "+faststart",
            out,
        ]
        cwd = ass_list[0].parent if ass_list else d
        ff.ffmpeg(args, cwd=cwd, loglevel="warning")

    total = sum(c.duration for c in edl.clips)
    return {
        "out": str(out),
        "size": (out_w, out_h),
        "duration": round(total, 3),
        "clips": len(parts),
        "bytes": out.stat().st_size,
        "workdir": str(d),
    }
