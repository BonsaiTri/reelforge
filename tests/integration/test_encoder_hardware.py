"""RF-08 — hardware encoder validation against real FFmpeg.

An encoder listing is not a capability test: this file probes the encoders
actually available on this machine, and when a hardware encoder probes as
working it renders a small clip through it and verifies the output's
properties (codec, dimensions, duration, audio) — the spec's "hardware-
altered output still passes frame/format/audio checks". When no hardware
encoder works here the hardware test skips with the probe reason, so the
suite never claims acceleration on an untested device. Skipped entirely
when FFmpeg is absent (offline CI runs the unit suite)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from reelforge import edl as edl_mod
from reelforge.engine import encoders as enc
from reelforge.engine import render as render_mod
from reelforge.engine.cache import Cache

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="needs ffmpeg + ffprobe")


def _run(argv, *, timeout=180):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def _base_clip(path: Path, *, seconds=2.0):
    args = [FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=30:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(path)]
    proc = _run(args)
    assert proc.returncode == 0, proc.stderr
    return path


def _streams(path: Path):
    proc = _run([FFPROBE, "-v", "error", "-print_format", "json",
                 "-show_format", "-show_streams", str(path)])
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _edl(*spans):
    clips = [edl_mod.Clip(start=a, end=b) for a, b in spans]
    # width/height matter: render_edl defaults a missing source size to
    # 1920x1080, which would silently upscale the 320x180 fixture.
    return edl_mod.Edl(source={"path": "base.mp4", "width": 320, "height": 180},
                       clips=tuple(clips))


def _render(base: Path, out: Path, tmp: Path, encoder=None):
    render_mod.render_edl(
        source=base, edl=_edl((0.0, 2.0)), out=out,
        cache=Cache(tmp / "cache"),
        crf=28, preset="veryfast", encoder=encoder,
    )
    assert out.is_file() and out.stat().st_size > 1_000, "render produced no output"
    return _streams(out)


def _assert_output_checks(info, *, duration=2.0):
    kinds = [s["codec_type"] for s in info["streams"]]
    assert "video" in kinds and "audio" in kinds, f"lost a stream: {kinds}"
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert v["codec_name"] == "h264", v["codec_name"]
    assert int(v["width"]) == 320 and int(v["height"]) == 180
    assert abs(float(info["format"]["duration"]) - duration) < 0.5


@needs_ffmpeg
def test_software_encoder_renders_baseline(tmp_path):
    """The historical libx264 path (encoder=None) still renders correctly."""
    base = _base_clip(tmp_path / "base.mp4")
    info = _render(base, tmp_path / "out_sw.mp4", tmp_path)
    _assert_output_checks(info)


@needs_ffmpeg
def test_hardware_encoder_renders_and_passes_output_checks(tmp_path):
    """Only runs when a real hardware encoder probes working on this
    machine — acceptance: measured compatible encoder path, correct output,
    recorded fallback."""
    choice = enc.select_encoder("auto")
    if not choice.is_hardware:
        pytest.skip(f"no hardware encoder probed working here ({choice.reason})")
    base = _base_clip(tmp_path / "base.mp4")
    info = _render(base, tmp_path / "out_hw.mp4", tmp_path, encoder=choice)
    _assert_output_checks(info)


@needs_ffmpeg
def test_explicit_software_mode_never_uses_hardware(tmp_path):
    """`software` mode must render with libx264 even when hardware works."""
    choice = enc.select_encoder("software")
    assert not choice.is_hardware
    base = _base_clip(tmp_path / "base.mp4")
    info = _render(base, tmp_path / "out_forced_sw.mp4", tmp_path, encoder=choice)
    _assert_output_checks(info)
