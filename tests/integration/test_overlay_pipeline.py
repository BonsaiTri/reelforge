"""The overlay path, wired through the real pipeline.

`test_render.py` proves `render_edl` handles overlays. This proves the pipeline
*builds* them: that `--subtitle-engine hyperframes` reaches the renderer with
real inputs, keeps the audio, and records what it did in the manifest. Node and
Chrome are not required here — only the render step is exercised, with overlay
files produced by FFmpeg exactly as `hyperframes render_segment` would.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import StubLLM, StubTranscriber

from reelforge import pipeline
from reelforge.engine import hyperframes as hf
from reelforge.engine.cache import Cache

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

SHORT_REPLY = {
    "hook": "the clutch",
    "title": "one round",
    "rationale": "fast and loud",
    "clips": [
        {"start": 0.10, "end": 2.90, "why": "opening"},
        {"start": 3.00, "end": 5.90, "why": "closer"},
    ],
}


def _make_webm(path: Path, *, seconds=1.0):
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", f"color=c=red@0.5:size=320x180:rate=30:duration={seconds}",
         "-vf", "format=yuva420p", "-c:v", "vp9", str(path)],
        check=True, capture_output=True, timeout=120,
    )
    return path


@pytest.fixture
def clip(tmp_path: Path) -> Path:
    out = tmp_path / "src.mp4"
    subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=6",
         "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)],
        check=True, capture_output=True, timeout=180,
    )
    return out


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="needs ffmpeg + ffprobe")
def test_pipeline_uses_overlays_when_the_engine_is_available(clip, tmp_path, monkeypatch):
    work = tmp_path / "work"
    monkeypatch.setenv("REELFORGE_WORK", str(work))
    words = tuple((f"w{i}", 0.1 + i * 0.55, 0.5 + i * 0.55) for i in range(10))

    # Stand in for npx+Chrome: two transparent segments, cached like the real ones.
    def fake_plan(cues, *, cache: Cache, style, width, height, cli="", runner=None, log=None):
        segs = tuple(
            hf.Segment(i, c.start, min(c.end, c.start + 1.0), c.text)
            for i, c in enumerate(list(cues)[:2])
        )
        overlays = []
        for i, seg in enumerate(segs):
            p = cache.dir_for("hyperframes", {"seg": seg.text, "i": i}) / f"{i}.webm"
            p.parent.mkdir(parents=True, exist_ok=True)
            overlays.append(_make_webm(p, seconds=seg.duration))
        return hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK, segments=segs,
                       overlays=tuple(overlays))

    monkeypatch.setattr(hf, "plan", fake_plan)

    out = tmp_path / "out.mp4"
    edl, job = pipeline.run_short(
        clip, out,
        transcriber=StubTranscriber(words=words, seconds=6.0),
        llm=StubLLM([SHORT_REPLY]),
        work_dir=work,
        target=5.0,
        subtitle_engine="hyperframes",
    )

    assert out.is_file() and out.stat().st_size > 10_000
    info = json.loads(
        subprocess.run(
            [FFPROBE, "-v", "error", "-print_format", "json", "-show_streams", str(out)],
            capture_output=True, text=True, timeout=60,
        ).stdout
    )
    kinds = [s["codec_type"] for s in info["streams"]]
    assert "audio" in kinds, f"the overlay path dropped the audio track: {kinds}"

    manifest = json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "hyperframes" in manifest["completed_stages"]
    subs = manifest["details"]["subtitles"]
    assert subs["engine"] == "hyperframes"
    assert subs["overlays"] >= 1
    assert subs["tracks"] == [], "libass tracks must not also be burned"


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_pipeline_falls_back_to_ass_and_says_so(clip, tmp_path, monkeypatch):
    work = tmp_path / "work"
    monkeypatch.setenv("REELFORGE_WORK", str(work))
    words = tuple((f"w{i}", 0.1 + i * 0.55, 0.5 + i * 0.55) for i in range(10))

    monkeypatch.setattr(
        hf, "plan",
        lambda *a, **kw: hf.Plan(engine="ass", status=hf.STATUS_NO_NODE,
                                 reason="node not found"),
    )

    out = tmp_path / "out.mp4"
    edl, job = pipeline.run_short(
        clip, out,
        transcriber=StubTranscriber(words=words, seconds=6.0),
        llm=StubLLM([SHORT_REPLY]),
        work_dir=work,
        target=5.0,
        subtitle_engine="hyperframes",
    )
    assert out.is_file()
    manifest = json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))
    subs = manifest["details"]["subtitles"]
    assert subs["engine"] == "ass", "a failed overlay render must fall back to ASS, not fail"
    assert subs["tracks"], "the ASS fallback burned nothing"
