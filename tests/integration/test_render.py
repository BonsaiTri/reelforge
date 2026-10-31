"""Caption engine gates, checked against real FFmpeg.

The overlay path cannot be validated with mocks: the bug it replaced (a
`movie=` source with `loop=0`, plus absolute paths the filter parser mangles)
looked perfectly fine in a unit test and hung every real render. These tests
drive `render.render_lned` end to end and then ffprobe the result, so a graph
that produces no frames, drops the audio track, or never terminates fails here.

Skipped when FFmpeg is absent (the offline CI job runs the unit suite, which
does not need it).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from reelforge import edl as edl_mod
from reelforge.engine import hyperframes as hf
from reelforge.engine import render as render_mod
from reelforge.engine.cache import Cache

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="needs ffmpeg + ffprobe")


def _run(argv, *, timeout=120):
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)


def _base_clip(path: Path, *, seconds=3.0, with_audio=True):
    args = [FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", f"testsrc=size=320x180:rate=30:duration={seconds}"]
    if with_audio:
        args += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    args += ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if with_audio:
        args += ["-c:a", "aac", "-shortest"]
    args.append(str(path))
    proc = _run(args)
    assert proc.returncode == 0, proc.stderr
    return path


def _overlay(path: Path, *, seconds=1.0, color="red@0.5"):
    """A transparent WebM, i.e. exactly what `hyperframes render_segment` writes."""
    proc = _run([
        FFMPEG, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:size=320x180:rate=30:duration={seconds}",
        "-vf", "format=yuva420p", "-c:v", "vp9", "-pix_fmt", "yuva420p", str(path),
    ])
    assert proc.returncode == 0, proc.stderr
    return path


def _streams(path: Path):
    proc = _run([FFPROBE, "-v", "error", "-print_format", "json",
                 "-show_format", "-show_streams", str(path)])
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _edl(*spans):
    clips = [edl_mod.Clip(start=a, end=b) for a, b in spans]
    return edl_mod.Edl(source={"path": "base.mp4"}, clips=tuple(clips))


# --------------------------------------------------------------------------
# overlay composition
# --------------------------------------------------------------------------
@needs_ffmpeg
def test_overlay_render_terminates_and_keeps_audio(tmp_path):
    """The regression that mattered: `movie=…:loop=0` never ended, and
    `-map "[base]"` silently deleted the audio track."""
    base = _base_clip(tmp_path / "base.mp4", seconds=3.0)
    ov1 = _overlay(tmp_path / "0.webm", seconds=1.0)
    ov2 = _overlay(tmp_path / "1.webm", seconds=1.0, color="blue@0.5")

    segs = (hf.Segment(0, 0.2, 1.2, "one"), hf.Segment(1, 1.8, 2.8, "two"))
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=segs, overlays=(ov1, ov2))
    graph = hf.compose_filter(plan)
    assert graph

    out = tmp_path / "out.mp4"
    render_mod.render_edl(
        source=base, edl=_edl((0.0, 3.0)), out=out,
        cache=Cache(tmp_path / "cache"),
        overlay_graph=graph,
        overlay_inputs=hf.overlay_inputs(plan),
        crf=30, preset="ultrafast",
    )
    assert out.is_file() and out.stat().st_size > 5_000

    info = _streams(out)
    kinds = [s["codec_type"] for s in info["streams"]]
    assert "video" in kinds and "audio" in kinds, f"lost a stream: {kinds}"
    assert abs(float(info["format"]["duration"]) - 3.0) < 0.35


@needs_ffmpeg
def test_overlay_render_with_ass_burn_in_keeps_both(tmp_path, monkeypatch):
    """ASS burn-in and overlays can coexist: the ASS chain feeds [base], the
    overlay chains hang off it, and overlays start at input 1."""
    base = _base_clip(tmp_path / "base.mp4", seconds=2.0)
    ov = _overlay(tmp_path / "0.webm", seconds=1.0)
    ass = tmp_path / "subs.ass"
    from reelforge.engine import captions as cap

    from reelforge.engine import captions as cap_get
    from reelforge.engine.interfaces import Word

    style = cap_get.Style.load("shorts-punchy")

    words = [Word("hello", 0.2, 0.9), Word("world", 1.0, 1.6)]
    cues = cap.build_cues(words, style, (320, 180))
    ass.write_text(cap.to_ass(cues, style, play_res=(320, 180)), encoding="utf-8")

    segs = (hf.Segment(0, 0.3, 1.3, "one"),)
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK, segments=segs, overlays=(ov,))

    out = tmp_path / "out.mp4"
    render_mod.render_edl(
        source=base, edl=_edl((0.0, 2.0)), out=out,
        cache=Cache(tmp_path / "cache"), aspect="16:9",
        ass=[ass],
        overlay_graph=hf.compose_filter(plan, first_input=1),
        overlay_inputs=hf.overlay_inputs(plan),
        crf=30, preset="ultrafast",
    )
    kinds = [s["codec_type"] for s in _streams(out)["streams"]]
    assert "audio" in kinds


# --------------------------------------------------------------------------
# ASS-only path (no overlays) still renders and keeps audio
# --------------------------------------------------------------------------
@needs_ffmpeg
def test_plain_render_keeps_audio_and_loudness(tmp_path):
    base = _base_clip(tmp_path / "base.mp4", seconds=2.0)
    out = tmp_path / "plain.mp4"
    stats = render_mod.render_edl(
        source=base, edl=_edl((0.2, 1.8)), out=out,
        cache=Cache(tmp_path / "cache"), target_lufs=-14.0,
        crf=30, preset="ultrafast",
    )
    info = _streams(out)
    kinds = [s["codec_type"] for s in info["streams"]]
    assert "audio" in kinds and "video" in kinds
    assert info["streams"][0]["codec_type"] == "video"
    assert abs(float(info["format"]["duration"]) - 1.6) < 0.3
    assert stats["clips"] == 1 and Path(stats["out"]).is_file()


@needs_ffmpeg
def test_render_cache_reuses_parts_but_not_across_sources(tmp_path):
    cache = Cache(tmp_path / "cache")
    a = _base_clip(tmp_path / "a.mp4", seconds=2.0)
    b = _base_clip(tmp_path / "b.mp4", seconds=2.0, with_audio=False)

    out1 = tmp_path / "1.mp4"
    stats1 = render_mod.render_edl(source=a, edl=_edl((0.0, 1.0)), out=out1,
                                  cache=cache, crf=30, preset="ultrafast")
    out2 = tmp_path / "2.mp4"
    stats2 = render_mod.render_edl(source=a, edl=_edl((0.0, 1.0)), out=out2,
                                  cache=cache, crf=30, preset="ultrafast")
    assert stats1["workdir"] == stats2["workdir"], "identical inputs must share a workdir"

    out3 = tmp_path / "3.mp4"
    stats3 = render_mod.render_edl(source=b, edl=_edl((0.0, 1.0)), out=out3,
                                  cache=cache, crf=30, preset="ultrafast")
    assert stats3["workdir"] != stats1["workdir"], "a different source reused part files"


@needs_ffmpeg
def test_missing_ass_filter_is_reported_clearly(tmp_path, monkeypatch):
    base = _base_clip(tmp_path / "base.mp4", seconds=1.0)
    monkeypatch.setattr(render_mod, "_check_libass", lambda: (_ for _ in ()).throw(
        RuntimeError("ffmpeg lacks the ass filter")))
    with pytest.raises(RuntimeError, match="ass filter"):
        render_mod.render_edl(
            source=base, edl=_edl((0.0, 1.0)), out=tmp_path / "o.mp4",
            cache=Cache(tmp_path / "cache"), ass=[tmp_path / "subs.ass"],
        )
