"""Phase I: auto-reframing geometry, interpolation and graceful fallback.

Everything here is pure CPU maths — no ultralytics, no video decode. The two
hard requirements from the plan are that detection runs on a 15-frame stride
and that the crop box is interpolated linearly between detections.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from reelforge.engine import reframe as rf


# --- geometry -------------------------------------------------------------
def test_window_keeps_target_aspect_and_fits_source():
    for src, out in (((1920, 1080), (1080, 1920)), ((1920, 1080), (1080, 1080)),
                     ((1080, 1920), (1920, 1080))):
        w, h = rf.window_size(src[0], src[1], out[0], out[1])
        assert w <= src[0] and h <= src[1], (src, out, w, h)
        assert math.isclose(w / h, out[0] / out[1], rel_tol=0.01), (src, out, w, h)
        assert w % 2 == 0 and h % 2 == 0


def test_vertical_target_crops_height_not_width():
    w, h = rf.window_size(1920, 1080, 1080, 1920)
    assert h == 1080 and 600 < w < 620  # a 9:16 strip out of a 16:9 frame


def test_crop_top_left_clamps_to_frame():
    assert rf.crop_top_left(-500, -900, 1920, 1080, 1080, 1920) == (0.0, 0.0)
    x, _y = rf.crop_top_left(5000, 5000, 1920, 1080, 1080, 1920)
    assert x == pytest.approx(1920 - rf.window_size(1920, 1080, 1080, 1920)[0])


def test_static_filter_matches_centre_crop():
    vf = rf.static_filter(1920, 1080, 1080, 1920)
    assert vf.startswith("crop=w=608:h=1080")
    assert "scale=1080:1920" in vf


# --- interpolation (the 15-frame stride requirement) ----------------------
def test_position_at_interpolates_linearly_between_detections():
    samples = (rf.CropSample(0.0, 400.0, 500.0), rf.CropSample(4.0, 1200.0, 500.0))
    x0, _ = rf.position_at(samples, 0.0, 1920, 1080, 1080, 1920)
    x2, _ = rf.position_at(samples, 2.0, 1920, 1080, 1080, 1920)
    x4, _ = rf.position_at(samples, 4.0, 1920, 1080, 1080, 1920)
    assert x4 > x2 > x0 >= 0
    assert x2 == pytest.approx((x0 + x4) / 2.0, abs=1.0)


def test_position_at_holds_outside_the_detected_range():
    samples = (rf.CropSample(1.0, 900.0, 540.0), rf.CropSample(2.0, 1100.0, 540.0))
    assert rf.position_at(samples, -30.0, 1920, 1080, 1080, 1920) == rf.position_at(
        samples, 1.0, 1920, 1080, 1080, 1920
    )
    assert rf.position_at(samples, 99.0, 1920, 1080, 1080, 1920) == rf.position_at(
        samples, 2.0, 1920, 1080, 1080, 1920
    )


def test_position_at_without_samples_falls_back_to_centre():
    assert rf.position_at((), 3.0, 1920, 1080, 1080, 1920) == rf.crop_top_left(
        960, 540, 1920, 1080, 1080, 1920
    )


def test_quantise_is_clip_relative_and_deduplicates():
    samples = (rf.CropSample(0.0, 960.0, 540.0), rf.CropSample(10.0, 960.0, 540.0))
    keys = rf.quantise(samples, start=5.0, end=6.0, src_w=1920, src_h=1080, out_w=1080, out_h=1920, step=0.25)
    assert keys[0][0] == 0.0  # local time, not source time
    assert len(keys) == 1, "a static subject must not emit a key every 250 ms"


def test_quantise_tracks_motion():
    samples = (rf.CropSample(0.0, 500.0, 540.0), rf.CropSample(2.0, 1500.0, 540.0))
    keys = rf.quantise(samples, start=0.0, end=2.0, src_w=1920, src_h=1080, out_w=1080, out_h=1920, step=0.25)
    assert len(keys) > 4
    assert keys[-1][1] > keys[0][1]


def test_smooth_removes_a_single_outlier():
    samples = [rf.CropSample(float(i), 900.0, 540.0) for i in range(5)]
    samples[2] = rf.CropSample(2.0, 3000.0, 540.0)  # bad detection
    out = rf.smooth(samples, window=3)
    assert out[2].cx < 2000


def test_crop_filter_emits_piecewise_expression():
    track = rf.CropTrack(
        samples=(rf.CropSample(0.0, 960.0, 540.0), rf.CropSample(2.0, 1400.0, 540.0)),
        src_w=1920,
        src_h=1080,
        out_w=1080,
        out_h=1920,
    )
    vf = rf.crop_filter(track, start=0.0, end=2.0)
    assert "crop=w=608:h=1080" in vf
    assert vf.count("if(lt(t,") >= 2
    assert "scale=1080:1920:flags=lanczos" in vf


# --- detection stride -----------------------------------------------------
def test_detect_uses_a_15_frame_stride(tmp_path, monkeypatch):
    """The detector must be called once per stride, not once per frame."""
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    calls: list[int] = []

    class FakeDetector:
        def best(self, frame):
            calls.append(1)
            return (960.0, 540.0, 0.9)

    class FakeCap:
        def __init__(self, *a, **k):
            self.i = -1
            self.frames = 150

        def isOpened(self):
            return True

        def get(self, prop):
            return {
                cv2.CAP_PROP_FPS: 30.0,
                cv2.CAP_PROP_FRAME_WIDTH: 1920.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 1080.0,
            }.get(prop, 0.0)

        def grab(self):
            self.i += 1
            return self.i < self.frames

        def retrieve(self):
            return True, np.zeros((1080, 1920, 3), dtype=np.uint8)

        def release(self):
            return None

    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: FakeCap())
    video = tmp_path / "fake.mp4"
    video.write_bytes(b"\x00" * 64)

    samples = rf.detect(video, out_w=1080, out_h=1920, stride=rf.DEFAULT_STRIDE, detector=FakeDetector())
    assert len(calls) == 10, f"150 frames / stride 15 = 10 detections, got {len(calls)}"
    assert rf.DEFAULT_STRIDE == 15
    assert samples[0].t == pytest.approx(0.0)
    assert samples[1].t == pytest.approx(0.5)


def test_detect_rejects_missing_video(tmp_path):
    with pytest.raises(rf.ReframeError):
        rf.detect(tmp_path / "nope.mp4", out_w=1080, out_h=1920)


# --- fallback -------------------------------------------------------------
def test_plan_without_detector_returns_status_not_exception(monkeypatch, tmp_path):
    monkeypatch.setattr(rf, "detector_available", lambda: (False, "ultralytics unavailable (ImportError)"))
    track = rf.plan(tmp_path / "x.mp4", src_w=1920, src_h=1080, out_w=1080, out_h=1920)
    assert track.status == rf.STATUS_NO_DETECTOR
    assert not track.ok
    assert "ultralytics" in track.reason


def test_plan_caches_track_and_reuses_it(tmp_path, monkeypatch):
    from reelforge.engine.cache import Cache

    monkeypatch.setattr(rf, "detector_available", lambda: (True, ""))
    monkeypatch.setattr(
        rf,
        "detect",
        lambda *a, **k: [rf.CropSample(0.0, 900.0, 540.0, 0.9), rf.CropSample(1.0, 1000.0, 540.0, 0.8)],
    )
    video = tmp_path / "v.mp4"
    video.write_bytes(b"\x00" * 128)
    cache = Cache(tmp_path / "cache")

    first = rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)
    assert first.ok and len(first.samples) == 2

    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("detector re-ran despite a cache hit")

    monkeypatch.setattr(rf, "detect", boom)
    second = rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)
    assert second.samples == first.samples
    d = cache.dir_for(
        "reframe",
        {"src": cache.fingerprint(video), "out": [1080, 1920], "stride": 15,
         "h": rf.DETECTION_HEIGHT, "conf": rf.MIN_CONFIDENCE, "model": None, "v": 3},
    )
    assert json.loads((Path(d) / "track.json").read_text())["status"] == "ok"


def test_a_failed_detection_is_not_cached_forever(tmp_path, monkeypatch):
    """A transient GPU/weights failure used to poison every later render."""
    from reelforge.engine.cache import Cache

    monkeypatch.setattr(rf, "detector_available", lambda: (True, ""))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"\x00" * 128)
    cache = Cache(tmp_path / "cache")

    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(rf, "detect", boom)
    first = rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)
    assert first.status == rf.STATUS_NO_SUBJECT

    monkeypatch.setattr(
        rf, "detect",
        lambda *a, **k: [rf.CropSample(0.0, 900.0, 540.0, 0.9)],
    )
    second = rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)
    assert second.ok, "the retry was served the cached failure"


def test_a_corrupt_track_file_is_a_miss(tmp_path, monkeypatch):
    from reelforge.engine.cache import Cache

    monkeypatch.setattr(rf, "detector_available", lambda: (True, ""))
    monkeypatch.setattr(rf, "detect", lambda *a, **k: [rf.CropSample(0.0, 900.0, 540.0, 0.9)])
    video = tmp_path / "v.mp4"
    video.write_bytes(b"\x00" * 128)
    cache = Cache(tmp_path / "cache")
    rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)

    d = cache.dir_for(
        "reframe",
        {"src": cache.fingerprint(video), "out": [1080, 1920], "stride": 15,
         "h": rf.DETECTION_HEIGHT, "conf": rf.MIN_CONFIDENCE, "model": None, "v": 3},
    )
    (Path(d) / "track.json").write_text("{not json", encoding="utf-8")

    track = rf.plan(video, src_w=1920, src_h=1080, out_w=1080, out_h=1920, cache=cache)
    assert track.ok, "a corrupt cached track must be ignored, not raise"


def test_track_serialises_for_the_manifest():
    track = rf.CropTrack(
        samples=(rf.CropSample(0.0, 960.0, 540.0, 0.5),), src_w=1920, src_h=1080, out_w=1080, out_h=1920
    )
    payload = json.loads(json.dumps(track.as_dict()))
    assert payload["samples"][0]["cx"] == 960.0
    assert payload["src"] == [1920, 1080]


def test_crop_filter_caps_expression_depth_at_48_keys():
    # Regression: a 35 s clip at 0.25 s steps produced 141 nested if() keys
    # per axis, which breaks ffmpeg's av_expr parser ("Missing ')' or too
    # many args"). Keys must be decimated to MAX_PIECEWISE_KEYS, keeping the
    # first and last key so clip start/end framing is exact.
    samples = tuple(
        rf.CropSample(i * 0.25, 960.0 + 0.5 * i, 540.0) for i in range(142)
    )
    track = rf.CropTrack(
        samples=samples, src_w=1920, src_h=1080, out_w=1080, out_h=1920
    )
    vf = rf.crop_filter(track, start=0.0, end=35.0)
    n = vf.count("if(lt(t,")
    assert n <= 2 * (rf.MAX_PIECEWISE_KEYS - 1), "depth cap violated"
    assert n >= rf.MAX_PIECEWISE_KEYS - 1, "too much detail dropped"
    # Both axes must start at the first key (t=0.000).
    assert vf.count("lt(t,0.000),") == 2
