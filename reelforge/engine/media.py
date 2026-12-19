"""Media inspection: one canonical view of the source file.

Everything downstream trusts this and only this. Getting fps/rotation/duration
right here is what stops caption drift and off-by-one cuts later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from . import ffmpeg as ff
from .cache import Cache


@dataclass(frozen=True)
class Media:
    path: Path
    digest: str              # stat fingerprint (path+size+mtime_ns): cheap, stable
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

    def content_digest(self) -> str:
        """True content hash — only when identity (not caching) is required."""
        return Cache.default().digest_file(self.path)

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
    for src in (
        (info.get("format") or {}).get("duration"),
        video.get("duration"),
        audio and audio.get("duration"),
    ):
        try:
            duration = max(duration, float(src))
        except (TypeError, ValueError):
            continue

    return Media(
        path=p,
        digest=cache.fingerprint(p),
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


# --------------------------------------------------------------------------
# mandatory audio normalization (plan rev-18 §2.1)
# --------------------------------------------------------------------------
#: The one audio format every downstream engine accepts identically.
NORMALIZED_SAMPLE_RATE = 16000
NORMALIZED_CHANNELS = 1
NORMALIZED_CODEC = "pcm_s16le"
NORMALIZATION_VERSION = "2"


def normalize_audio(input_media: str | Path, output_wav: str | Path) -> str:
    """Extract + resample any raw container to 16 kHz mono 16-bit PCM WAV.

    Mandatory pre-step for ASR, alignment, cleaning and diarization: OBS
    multi-track MP4s, Discord 48 kHz stereo and spatial audio all collapse to
    a single canonical stream here so no downstream engine sees a shape or
    sample-rate mismatch.
    """
    from . import ffmpeg as ff

    out = Path(output_wav)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff.ffmpeg(
        [
            "-i", str(input_media),
            "-vn", "-ac", str(NORMALIZED_CHANNELS), "-ar", str(NORMALIZED_SAMPLE_RATE),
            "-c:a", NORMALIZED_CODEC,
            str(out),
        ],
        cwd=out.parent,
        loglevel="warning",
    )
    if not out.is_file() or out.stat().st_size < 1000:
        raise ValueError(f"audio normalization produced no usable output for {input_media}")
    return str(out)


def normalized_audio(media: Media, cache: Cache) -> Path:
    """Cached normalization for a Media object (stat-fingerprinted input)."""
    d = cache.stage_dir(
        "audio16k",
        inputs=[media.path],
        config={"ar": NORMALIZED_SAMPLE_RATE, "ac": NORMALIZED_CHANNELS,
                "codec": NORMALIZED_CODEC},
        engine_version=NORMALIZATION_VERSION,
    )
    out = d / "audio.wav"
    # A truncated WAV passes a size check but breaks every consumer that reads
    # it as audio: validate the *format contract* instead of the byte count.
    outputs = {"audio.wav": out}
    with cache.lock(f"produce-{d.name}"):
        if not (cache.stage_complete(d, outputs, min_bytes={"audio.wav": 1000}) and is_normalized(out)):
            with TemporaryDirectory(dir=d) as stage:
                tmp = Path(stage) / "audio.wav"
                normalize_audio(media.path, tmp)
                if not is_normalized(tmp):
                    raise ValueError(f"normalization did not produce 16 kHz mono PCM: {out}")
                cache.write_file(out, tmp)
                cache.complete_stage(d, stage="audio16k", outputs=outputs)
    return out


def is_normalized(path: str | Path) -> bool:
    """True when `path` is a 16 kHz, mono, 16-bit PCM WAV with audio in it."""
    try:
        info = wav_info(path)
    except (OSError, EOFError, ValueError):
        return False
    return (
        info["rate"] == NORMALIZED_SAMPLE_RATE
        and info["channels"] == NORMALIZED_CHANNELS
        and info["sample_width"] == 2
        and info["frames"] > 0
    )


def wav_info(path: str | Path) -> dict:
    """Rate/channels/samples of a (PCM) wav file — used by the tests and by
    alignment to sanity-check that normalization really happened."""
    import wave

    with wave.open(str(path), "rb") as w:
        return {
            "rate": w.getframerate(),
            "channels": w.getnchannels(),
            "sample_width": w.getsampwidth(),
            "frames": w.getnframes(),
            "seconds": w.getnframes() / max(1, w.getframerate()),
        }
