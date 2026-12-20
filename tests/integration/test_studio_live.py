"""Opt in: a real LAN director, loopback Ming, local CTC, HyperFrames, FFmpeg and QA."""

import os

import pytest

from reelforge.studio import Brief, digest, load
from reelforge.studio.director import plan
from reelforge.studio.finish import export


@pytest.mark.integration
@pytest.mark.skipif(os.getenv("REELFORGE_IT") != "1", reason="Set REELFORGE_IT=1 with studio services ready")
def test_produce_and_selective_edit(tmp_path):
    root = tmp_path / "live"
    brief = Brief(
        topic="A pendulum",
        script=["The pendulum swings to the left.", "Gravity pulls it back to the center."],
    )
    project = plan(root, brief)
    assert [s.narration for s in project.scenes] == brief.script
    project.aspect = "9:16"
    project.fps = 24
    first = export(root, project, preview=True)
    original = digest(first)
    before = load(root / "preview-release.json")
    assert before["ok"] and before["sha"] == original
    assert not (root / "film.mp4").exists()
    voices = {f: f.stat().st_mtime_ns for f in root.glob("voice/*/source.wav")}
    assert len(voices) == 2
    project.scenes[0].title = "The first swing" if project.scenes[0].title != "The first swing" else "Gravity"
    logs = []
    second = export(root, project, preview=True, log=logs.append)
    assert "Scene 2: cache hit" in logs and "Scene 1: HyperFrames" in logs
    assert digest(second) != original
    assert all(p.stat().st_mtime_ns == stamp for p, stamp in voices.items())
    assert load(root / "preview-release.json")["frames"] == before["frames"]
