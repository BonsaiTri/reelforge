"""YOLO / OpenCV auto-reframing (Phase I).

16:9 source → 9:16 target throws most of the frame away. A centre crop
beheads the subject the moment they move; this module tracks them.

Design constraints from the plan:

* YOLO detection on a **15-frame stride** at **540p** — cheap on CPU.
* Between detections the crop box is **interpolated linearly**, so the crop
  glides instead of jumping.
* Everything is lazy: importing this module must not import `ultralytics`,
  `cv2` or `torch`. If either is missing, `plan()` returns a `CropTrack`
  with ``status="no-detector"`` and the caller keeps the centre crop.

The output is an ffmpeg filter, not a pile of intermediate frames: the crop
`x`/`y` expressions are piecewise-constant over quantised time steps, which
ffmpeg evaluates per frame.
"""

from __future__ import annotations

import bisect
import json
import math
import os
import shutil
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_STRIDE = 15
DETECTION_HEIGHT = 540
DEFAULT_STEP = 0.25
MAX_PIECEWISE_KEYS = 48  # one if() per key; ffmpeg's av_expr parser broke at 141, accepted 61
MIN_CONFIDENCE = 0.25
HOLD_MARGIN = 0.15  # seconds of padding at both ends of a track

STATUS_OK = "ok"
STATUS_NO_DETECTOR = "no-detector"
STATUS_NO_MEDIA = "no-media"
STATUS_NO_SUBJECT = "no-subject"

DEFAULT_WEIGHTS_FILENAME = "yolov8n.pt"
# The official ultralytics asset release — the same URL the ultralytics
# package itself downloads when it is handed `yolov8n.pt` on first use.
YOLO_WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"


class ReframeError(RuntimeError):
    """Detection failed in a way the caller should surface."""


def default_weights_path() -> Path:
    """Where the model lives for every install.

    The user data dir is writable even when the app runs from Program Files
    (the packaged GUI's CWD is read-only; a CWD-relative `yolov8n.pt` is
    exactly how the packaged app lost its weights).
    """
    from .. import config  # late import: keeps this module dependency-free
    from ..local_pack import asset
    bundled = asset(DEFAULT_WEIGHTS_FILENAME)
    return bundled or Path(config.user_data_dir()) / "models" / DEFAULT_WEIGHTS_FILENAME


def ensure_weights(log=None) -> Path:
    """Return a path to `yolov8n.pt`, downloading it on first use.

    The download is atomic (partial file + rename) so a killed first run
    never leaves a half-weights file that ultralytics would load as a
    broken model. Raises `ReframeError` on any failure — callers degrade
    to the static centre crop instead of crashing.
    """
    dest = default_weights_path()
    if dest.is_file():
        return dest
    # RF-19: first-use downloads are external-only. In strict-offline / LAN
    # mode refuse with the exact remedy instead of silently fetching (~6 MB
    # from github.com) or silently degrading without explanation.
    from . import network

    mode = network.current_mode()
    if network.gate_blocks(mode, provisioned=False):
        raise ReframeError(network.provisioning_remediation(
            f"YOLO detection weights ({DEFAULT_WEIGHTS_FILENAME})", dest,
            f"download {YOLO_WEIGHTS_URL} to {dest}, or run once with "
            f"REELFORGE_NETWORK_MODE=external to fetch them automatically"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    if log:
        log(f"downloading {DEFAULT_WEIGHTS_FILENAME} -> {dest} (~6 MB)")
    total = 0
    last_log = [0.0]

    def _progress(n: int) -> None:
        if log:
            now = time.monotonic()
            if now - last_log[0] >= 2.0:
                last_log[0] = now
                log(f"weights {n / (1024 * 1024):.0f} MB ...")

    try:
        with urllib.request.urlopen(
            urllib.request.Request(YOLO_WEIGHTS_URL, headers={"User-Agent": "reelforge"}),
            timeout=600,
        ) as resp:
            with open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    fh.write(chunk)
                    total += len(chunk)
                    _progress(total)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise ReframeError(
            f"could not download {DEFAULT_WEIGHTS_FILENAME}: {type(exc).__name__}: {exc}"
        ) from exc
    if total < 1_000_000:  # yolov8n.pt is ~6.2 MB; anything smaller is a proxy/error page
        tmp.unlink(missing_ok=True)
        raise ReframeError(
            f"downloaded weights are {total} bytes — refusing to keep {DEFAULT_WEIGHTS_FILENAME}"
        )
    os.replace(tmp, dest)
    return dest


@dataclass(frozen=True)
class CropSample:
    """One detection: subject centre in source pixels, at time `t`."""

    t: float
    cx: float
    cy: float
    conf: float = 1.0

    def as_dict(self) -> dict:
        return {
            "t": round(self.t, 3),
            "cx": round(self.cx, 1),
            "cy": round(self.cy, 1),
            "conf": round(self.conf, 3),
        }


@dataclass(frozen=True)
class CropTrack:
    """A smoothed subject path plus the geometry needed to cut with it."""

    samples: tuple[CropSample, ...]
    src_w: int
    src_h: int
    out_w: int
    out_h: int
    status: str = STATUS_OK
    reason: str = ""
    stride: int = DEFAULT_STRIDE
    detector: str = "yolo"

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK and bool(self.samples)

    @property
    def duration(self) -> float:
        return self.samples[-1].t if self.samples else 0.0

    def position(self, t: float) -> tuple[float, float]:
        """Linearly interpolated crop *top-left* at time `t`, clamped to frame."""
        return position_at(self.samples, t, self.src_w, self.src_h, self.out_w, self.out_h)

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "reason": self.reason,
            "detector": self.detector,
            "stride": self.stride,
            "src": [self.src_w, self.src_h],
            "out": [self.out_w, self.out_h],
            "samples": [s.as_dict() for s in self.samples],
        }


# --------------------------------------------------------------------------
# geometry — pure functions, the whole testable core
# --------------------------------------------------------------------------
def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def window_size(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """Largest window with the target aspect ratio that fits inside the source.

    The window is what gets cropped; scaling to (out_w, out_h) happens after.
    A 9:16 target on a 16:9 source therefore crops a 1080x1920-shaped strip out
    of the *height* — never a rectangle taller than the frame itself.
    """
    ar = out_w / out_h if out_h else 1.0
    crop_h = src_h
    crop_w = int(round(crop_h * ar))
    if crop_w > src_w:
        crop_w = src_w
        crop_h = int(round(crop_w / ar))
    crop_w -= crop_w % 2
    crop_h -= crop_h % 2
    return max(2, crop_w), max(2, crop_h)


def crop_top_left(
    cx: float, cy: float, src_w: int, src_h: int, out_w: int, out_h: int
) -> tuple[float, float]:
    """Centre the crop window on (cx, cy), then clamp inside the source."""
    crop_w, crop_h = window_size(src_w, src_h, out_w, out_h)
    x = _clamp(cx - crop_w / 2.0, 0.0, max(0.0, src_w - crop_w))
    y = _clamp(cy - crop_h / 2.0, 0.0, max(0.0, src_h - crop_h))
    return x, y


def position_at(
    samples: Sequence[CropSample],
    t: float,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    ts: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Interpolate the subject path at `t` and convert to a clamped top-left.

    `ts` (the sample times, precomputed by a caller that samples many points)
    lets the segment lookup run in O(log n) instead of a linear scan per call.
    """
    if not samples:
        return crop_top_left(src_w / 2.0, src_h / 2.0, src_w, src_h, out_w, out_h)
    if t <= samples[0].t:
        cx, cy = samples[0].cx, samples[0].cy
    elif t >= samples[-1].t:
        cx, cy = samples[-1].cx, samples[-1].cy
    else:
        if ts is None:
            ts = [s.t for s in samples]
        # bisect_right: first index with ts[i] > t, so the segment is [i-1, i]
        # and samples[i-1].t <= t < samples[i].t.
        i = bisect.bisect_right(ts, t)
        a, b = samples[i - 1], samples[i]
        span = b.t - a.t
        k = 0.0 if span <= 1e-9 else (t - a.t) / span
        cx = a.cx + (b.cx - a.cx) * k
        cy = a.cy + (b.cy - a.cy) * k
    return crop_top_left(cx, cy, src_w, src_h, out_w, out_h)


def smooth(samples: Sequence[CropSample], *, window: int = 3) -> tuple[CropSample, ...]:
    """Moving-average the path so a single bad detection does not jerk the crop."""
    if window <= 1 or len(samples) < 3:
        return tuple(samples)
    half = window // 2
    out: list[CropSample] = []
    for i, s in enumerate(samples):
        lo, hi = max(0, i - half), min(len(samples), i + half + 1)
        chunk = samples[lo:hi]
        out.append(
            CropSample(
                t=s.t,
                cx=sum(c.cx for c in chunk) / len(chunk),
                cy=sum(c.cy for c in chunk) / len(chunk),
                conf=s.conf,
            )
        )
    return tuple(out)


def quantise(
    samples: Sequence[CropSample],
    *,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    step: float = DEFAULT_STEP,
) -> list[tuple[float, float, float]]:
    """Sample the interpolated path every `step` seconds over [start, end].

    Consecutive identical positions are collapsed, which keeps the ffmpeg
    expression short for static shots (the common case in gameplay footage).
    Times are relative to the *clip* start, so the same track serves any clip.
    """
    step = max(0.05, float(step))
    ts = [s.t for s in samples]
    keys: list[tuple[float, float, float]] = []
    t = start
    guard = 0
    while t < end or not keys:
        x, y = position_at(samples, t, src_w, src_h, out_w, out_h, ts=ts)
        local = t - start
        if not keys or abs(keys[-1][1] - x) > 0.4 or abs(keys[-1][2] - y) > 0.4:
            keys.append((round(local, 3), round(x, 2), round(y, 2)))
        t += step
        guard += 1
        if guard > 200_000:  # pragma: no cover - absurd inputs only
            break
    return keys


def _decimate_keys(
    keys: list[tuple[float, float, float]], max_keys: int = MAX_PIECEWISE_KEYS
) -> list[tuple[float, float, float]]:
    """Keep the per-clip key list under the ffmpeg expression depth limit.

    Depth grows with the key count (one nested `if()` per key). 61 keys
    renders fine; 141 keys makes ffmpeg fail with `Missing ')' or too many
    args` (av_expr parser limit). We keep the first and last key and sample
    the rest evenly, so a 35 s clip at 0.25 s steps (141 keys) becomes 48
    keys at ~0.73 s effective resolution. X and Y stay in sync because the
    decimation happens on the combined (t, x, y) list.
    """
    n = len(keys)
    if n <= max_keys:
        return keys
    idxs = [0] + [
        round(i * (n - 1) / (max_keys - 1)) for i in range(1, max_keys - 1)
    ] + [n - 1]
    out: list[tuple[float, float, float]] = []
    for i in idxs:
        k = keys[i]
        if not out or k != out[-1]:
            out.append(k)
    return out


def _piecewise(keys: Sequence[tuple[float, float]]) -> str:
    """`if(lt(t,1.0),A,if(lt(t,2.0),B,C))` — ffmpeg's crop expression dialect."""
    if not keys:
        return "0"
    expr = f"{keys[-1][1]:.1f}"
    for t, value in reversed(list(keys[:-1])):
        expr = f"if(lt(t,{t:.3f}),{value:.1f},{expr})"
    return expr


def crop_filter(
    track: CropTrack, *, start: float, end: float, step: float = DEFAULT_STEP
) -> str:
    """ffmpeg filter fragment for one clip: moving crop + scale to target size."""
    keys = quantise(
        track.samples,
        start=start,
        end=end,
        src_w=track.src_w,
        src_h=track.src_h,
        out_w=track.out_w,
        out_h=track.out_h,
        step=step,
    )
    keys = _decimate_keys(keys)
    xs = _piecewise([(t, x) for t, x, _y in keys])
    ys = _piecewise([(t, y) for t, _x, y in keys])
    crop_w, crop_h = window_size(track.src_w, track.src_h, track.out_w, track.out_h)
    return (
        f"crop=w={crop_w}:h={crop_h}:x='{xs}':y='{ys}',"
        f"scale={track.out_w}:{track.out_h}:flags=lanczos,setsar=1"
    )


def static_filter(src_w: int, src_h: int, out_w: int, out_h: int) -> str:
    """Centre crop — the fallback when tracking is unavailable."""
    crop_w, crop_h = window_size(src_w, src_h, out_w, out_h)
    x, y = crop_top_left(src_w / 2.0, src_h / 2.0, src_w, src_h, out_w, out_h)
    return (
        f"crop=w={crop_w}:h={crop_h}:x={x:.0f}:y={y:.0f},"
        f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
    )


# --------------------------------------------------------------------------
# detector availability
# --------------------------------------------------------------------------
def detector_available() -> tuple[bool, str]:
    """`(False, reason)` when ultralytics/cv2 are missing.

    A missing *weight file* is not a failure here: `ensure_weights` downloads
    it on first use, so this stays a cheap import probe (doctor runs it
    before the app starts).
    """
    try:
        import cv2  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the install
        return False, f"opencv unavailable ({type(exc).__name__}); pip install opencv-python"
    try:
        import ultralytics  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on the install
        return False, f"ultralytics unavailable ({type(exc).__name__}); pip install reelforge[reframe]"
    return True, ""


class _YoloDetector:
    """Thin lazy wrapper so a missing torch never leaks out of `detect()`."""

    def __init__(self, model_path: str | Path | None = None, *, conf: float = MIN_CONFIDENCE) -> None:
        self.model_path = str(model_path or default_weights_path())
        self.conf = conf
        self._model = None

    def _ensure(self):
        if self._model is None:
            # ultralytics writes its settings next to its config dir; point
            # that at the user data dir so a read-only packaged-app CWD can
            # never break first use.
            from .. import config

            os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(config.user_data_dir()) / "yolo"))
            from ultralytics import YOLO

            if self.model_path == str(default_weights_path()) and not Path(self.model_path).is_file():
                ensure_weights()  # raises ReframeError (actionable) on failure
            self._model = YOLO(self.model_path)
        return self._model

    def best(self, frame) -> tuple[float, float, float] | None:
        """Return the highest-confidence person centre in frame pixels."""
        model = self._ensure()
        res = model.predict(frame, conf=self.conf, verbose=False, classes=[0])[0]
        if getattr(res, "boxes", None) is None or len(res.boxes) == 0:
            return None
        best = None
        for box, conf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True):
            x1, y1, x2, y2 = box
            cand = ((x1 + x2) / 2.0, (y1 + y2) / 2.0, float(conf))
            if best is None or cand[2] > best[2]:
                best = cand
        return best


def detect(
    video: str | Path,
    *,
    out_w: int,
    out_h: int,
    stride: int = DEFAULT_STRIDE,
    detection_height: int = DETECTION_HEIGHT,
    detector=None,
    max_seconds: float | None = None,
) -> list[CropSample]:
    """Run YOLO every `stride` frames at `detection_height`, return samples."""
    import cv2

    video = Path(video).expanduser()
    if not video.is_file():
        raise ReframeError(f"video not found: {video}")
    det = detector or _YoloDetector()

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ReframeError(f"could not open video: {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        scale = detection_height / src_h if src_h else 1.0
        samples: list[CropSample] = []
        idx = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if idx % max(1, stride) == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = idx / fps
                if max_seconds is not None and t > max_seconds:
                    break
                resized = scale < 1
                small = cv2.resize(frame, (int(src_w * scale), detection_height)) if resized else frame
                hit = det.best(small)
                if hit is not None:
                    # Detections are in `small` pixels; map back to source
                    # pixels only when we actually downscaled (when the source
                    # is shorter than detection_height we must not divide -
                    # that used to pull the crop center toward the top-left).
                    if resized:
                        cx, cy = hit[0] / scale, hit[1] / scale
                    else:
                        cx, cy = float(hit[0]), float(hit[1])
                    samples.append(CropSample(t=t, cx=cx, cy=cy, conf=hit[2]))
            idx += 1
        return samples
    finally:
        cap.release()


def plan(
    video: str | Path,
    *,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
    stride: int = DEFAULT_STRIDE,
    detection_height: int = DETECTION_HEIGHT,
    detector=None,
    cache=None,
) -> CropTrack:
    """Detect + smooth + cache a subject path. Never raises for a missing stack."""
    d = None
    if cache is not None:
        # Fingerprint, not a content hash: a 40 GB source must not be read just
        # to ask whether a crop track is cached.
        d = cache.dir_for(
            "reframe",
            {"src": cache.fingerprint(Path(video)), "out": [out_w, out_h],
             "stride": stride, "h": detection_height,
             "conf": getattr(detector, "conf", MIN_CONFIDENCE),
             "model": getattr(detector, "model_path", None), "v": 3},
        )
        hit = Path(d) / "track.json"
        if hit.is_file():
            track = _read_track(hit)
            # Only a *successful* detection is worth remembering. A transient
            # failure (GPU busy, weights half-downloaded) used to be cached
            # forever, silently degrading every later render to a static crop.
            if track is not None and track.status == STATUS_OK:
                return track

    ok, reason = detector_available()
    if not ok:
        return CropTrack(samples=(), src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
                         status=STATUS_NO_DETECTOR, reason=reason, stride=stride)
    # NOTE: the yolov8n.pt download is NOT done here. It happens in
    # `_YoloDetector._ensure()` on the first real detection, so a mocked
    # `detect` (unit tests) or an explicit custom `detector` never triggers a
    # network call. A failed download raises ReframeError out of `detect()`
    # and is mapped to STATUS_NO_DETECTOR below.
    if not Path(video).expanduser().is_file():
        return CropTrack(samples=(), src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
                         status=STATUS_NO_MEDIA, reason=f"video not found: {video}", stride=stride)
    try:
        raw = detect(video, out_w=out_w, out_h=out_h, stride=stride,
                     detection_height=detection_height, detector=detector)
    except ReframeError as exc:
        # A weights-download failure (or an unreadable video) is a detector
        # problem, not a "nobody in the shot" problem — report it as such.
        return CropTrack(samples=(), src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
                         status=STATUS_NO_DETECTOR, reason=str(exc), stride=stride)
    except Exception as exc:  # pragma: no cover - depends on weights/GPU
        return CropTrack(samples=(), src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
                         status=STATUS_NO_SUBJECT, reason=str(exc), stride=stride)

    track = CropTrack(samples=smooth(raw), src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h,
                      status=STATUS_OK if raw else STATUS_NO_SUBJECT,
                      reason="" if raw else "no person detected", stride=stride)

    if cache is not None and d is not None and track.status == STATUS_OK:
        cache.write_atomic_text(Path(d) / "track.json", json.dumps(track.as_dict(), indent=1) + "\n")
    return track


def _read_track(path: Path) -> CropTrack | None:
    """Read a cached track, treating a corrupt file as a miss."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return CropTrack(
            samples=tuple(CropSample(**s) for s in data.get("samples", [])),
            src_w=int(data["src"][0]),
            src_h=int(data["src"][1]),
            out_w=int(data["out"][0]),
            out_h=int(data["out"][1]),
            status=data.get("status", STATUS_OK),
            reason=data.get("reason", ""),
            stride=int(data.get("stride", DEFAULT_STRIDE)),
            detector=data.get("detector", "yolo"),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def yolo_weights_present(model_path: str | Path | None = None) -> bool:
    """Weights are never bundled — report whether they exist locally (the
    default location is the user data dir, where `ensure_weights` writes).
    A `yolo` CLI on PATH also counts: ultralytics resolves stock model ids
    through its own cache in that case."""
    p = Path(model_path if model_path is not None else default_weights_path()).expanduser()
    return p.is_file() or bool(shutil.which("yolo"))

