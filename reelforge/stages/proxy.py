"""Downscaled analysis proxy: one cheap decode that every vision stage shares."""

from __future__ import annotations

from pathlib import Path

from ..core import ff
from ..core.cache import Cache

ANALYSIS_FPS = 10
ANALYSIS_HEIGHT = 360


def analysis_proxy(media, cache: Cache) -> Path:
    """360p @ 10fps CFR h264. Scene detection and motion are read from this."""
    d = cache.dir_for(
        "proxy",
        {"src": media.digest, "fps": ANALYSIS_FPS, "h": ANALYSIS_HEIGHT, "v": 2},
    )
    out = d / "proxy.mp4"
    if not Cache.hit(out, min_bytes=10_000):
        ff.ffmpeg(
            [
                "-i",
                media.path,
                "-an",
                "-vf",
                f"fps={ANALYSIS_FPS},scale=-2:{ANALYSIS_HEIGHT}:flags=bilinear",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "30",
                "-pix_fmt",
                "yuv420p",
                "-fps_mode",
                "cfr",
                out,
            ],
            cwd=d,
            loglevel="warning",
        )
    return out
