"""Media inspection: one canonical view of the source file.

Everything downstream trusts this and only this. Getting fps/rotation/duration
right here is what stops caption drift and off-by-one cuts later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from . import ffmpeg as ff
from .cache import Cache


@dataclass(frozen=True)
class Media:
    path: Path
    digest: str
    duration: float          # seconds, container
    width: int               # display width  (rotation already applied)
    height: int              # display height
    fps: Fraction            # exact, e.g. 30000/1001
    rotation: int
    vcodec: str
    acodec: str | None
    sample_rate: int | None
    channels: int | None
    raw: dict = field(default_factory=dict, repr=False, compare=False)

    # -- derived ---------------------------------------------------------
    @property
    def has_audio(self) -> bool:
        return self.acodec is not None

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width

    @property
    def fps_float(self) -> float:
        return float(self.fps)

    @property
    def aspect(self) -> str:
        from math import gcd

        g = gcd(self.width, self.height) or 1
        return f"{self.width // g}:{self.height // g}"

    def frame_at(self, t: float) -> int:
        """Floor seconds -> source frame index."""
        return max(0, int(t * self.fps_float))

    def time_at(self, frame: int) -> float:
        """Frame index -> exact seconds."""
        return float(Fraction(frame, 1) / self.fps)

    def snap(self, t: float, *, mode: str = "nearest") -> float:
        """Snap a timestamp to a source frame boundary (EDL hygiene)."""
        f = Fraction(t) * self.fps
        if mode == "floor":
            n = f.numerator // f.denominator
        elif mode == "ceil":
            n = -((-f.numerator) // f.denominator)
        else:
            n = round(f)
        return float(Fraction(n, 1) / self.fps)


def _fraction(value: str | None) -> Fraction:
    if not value or value in {"0/0", "N/A"}:
        return Fraction(0)
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return Fraction(0)


def _rotation(stream: dict) -> int:
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            try:
                return int(float(side["rotation"])) % 360
            except (TypeError, ValueError):
                pass
    try:
        return int(float((stream.get("tags") or {}).get("rotate", 0))) % 360
    except (TypeError, ValueError):
        return 0


def load(path: str | Path, cache: Cache | None = None) -> Media:
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"no such file: {p}")

    cache = cache or Cache.default()
    info = ff.ffprobe(p)
    streams = info.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise ValueError(f"{p.name}: no video stream (audio-only input is not supported yet)")

    fps = _fraction(video.get("avg_frame_rate"))
    if fps <= 0:
        fps = _fraction(video.get("r_frame_rate"))
    if fps <= 0:
        fps = Fraction(30)

    rot = _rotation(video)
    w = int(video.get("width") or 0)
    h = int(video.get("height") or 0)
    if rot in (90, 270):
        w, h = h, w

    duration = 0.0
    for src in (info.get("format") or {}).get("duration"), video.get("duration"), audio and audio.get("duration"):
        try:
            duration = max(duration, float(src))
        except (TypeError, ValueError):
            continue

    return Media(
        path=p,
        digest=cache.digest_file(p),
        duration=duration,
        width=w,
        height=h,
        fps=fps,
        rotation=rot,
        vcodec=str(video.get("codec_name") or "?"),
        acodec=(audio or {}).get("codec_name"),
        sample_rate=int(audio["sample_rate"]) if audio and audio.get("sample_rate") else None,
        channels=int(audio["channels"]) if audio and audio.get("channels") else None,
        raw=info,
    )
