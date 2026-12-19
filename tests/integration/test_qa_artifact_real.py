"""RF-16 artifact gate against real FFmpeg fixtures (spec RF-16).

A valid synthetic MP4 gets a schema-valid, shipping report; a truncated
container FAILs decode even though the header still probes cleanly. Skipped
when FFmpeg is absent (offline CI runs the unit suite).
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from reelforge.engine import qa as qa_mod

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")


def _make_clip(tmp_path: Path, seconds: float = 2.0) -> Path:
    out = tmp_path / "clip.mp4"
    r = subprocess.run(
        [FFMPEG, "-y", "-loglevel", "error",
         "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
         "-t", f"{seconds}",
         "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
         "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-ar", "48000", "-ac", "2",
         str(out)],
        capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-400:]
    return out


@needs_ffmpeg
def test_valid_output_ships_with_schema_valid_report(tmp_path):
    clip = _make_clip(tmp_path)
    report = tmp_path / "qa_report.json"
    result = qa_mod.run_qa(clip, report_path=report,
                           artifact_state="rendered_unapproved")
    assert result.ok, result.lines()
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    assert data["qa_verdict"] == "ship"
    assert data["artifact_state"] == "rendered_unapproved"
    by_name = {c.name: c for c in result.checks}
    assert by_name["decode"].status == qa_mod.PASS
    assert by_name["audio"].status == qa_mod.PASS
    for check in data["checks"]:
        assert check["timestamp"]
        assert check["check_id"]


@needs_ffmpeg
def test_truncated_container_fails_despite_readable_header(tmp_path):
    clip = _make_clip(tmp_path, seconds=3.0)
    data = clip.read_bytes()
    truncated = tmp_path / "truncated.mp4"
    truncated.write_bytes(data[: len(data) // 2])  # keep moov-adjacent head
    result = qa_mod.run_qa(truncated)
    assert not result.ok
    by_name = {c.name: c for c in result.checks}
    assert by_name["decode"].status == qa_mod.FAIL
    assert result.verdict == "no-ship"


@needs_ffmpeg
def test_fps_check_against_real_probe(tmp_path):
    clip = _make_clip(tmp_path, seconds=1.0)
    good = qa_mod.run_qa(clip, expected_fps=30.0)
    fps = next(c for c in good.checks if c.name == "fps")
    assert fps.status == qa_mod.PASS
    bad = qa_mod.run_qa(clip, expected_fps=60.0)
    fps = next(c for c in bad.checks if c.name == "fps")
    assert fps.status == qa_mod.FAIL
    assert not bad.ok
