"""Tests for pipeline.run_motion (RF-04)."""
import json
from unittest.mock import MagicMock, patch

import pytest

from reelforge.engine.motion import MotionScene, MotionScript


def _script():
    return MotionScript(
        title="Test Film",
        scenes=[
            MotionScene(text="Opening narration line here.", visual="Intro"),
            MotionScene(text="Middle narration content goes.", visual="Beat"),
            MotionScene(text="Closing narration wraps up now.", visual="Outro"),
        ],
    )


def test_dry_run_skips_tts_prereq_render_mux_qa(tmp_path):
    from reelforge.pipeline import run_motion
    llm = MagicMock()
    with patch("reelforge.pipeline.motion.generate_script", return_value=_script()), \
         patch("reelforge.pipeline.motion.prerequisites") as prereq, \
         patch("reelforge.pipeline.tts_mod.TTS") as tts_cls, \
         patch("reelforge.pipeline.motion.render_video") as rv, \
         patch("reelforge.pipeline.motion.mux") as mx, \
         patch("reelforge.pipeline._qa_gate") as qa:
        _, job = run_motion(
            "test prompt", tmp_path / "out.mp4",
            llm=llm, dry_run=True, work_dir=tmp_path / "work", quiet=True,
        )
    prereq.assert_not_called()
    tts_cls.assert_not_called()
    rv.assert_not_called()
    mx.assert_not_called()
    qa.assert_not_called()
    assert job.status == "completed"
    assert job.dry_run is True
    manifest = json.loads(job.manifest_path.read_text())
    assert manifest["status"] == "completed"
    assert "script" in manifest["completed_stages"]
    assert "hyperframes" in manifest["completed_stages"]
    assert not (tmp_path / "out.mp4").exists()


@pytest.mark.parametrize("explicit_url,expected_primary,expected_secondary", [
    ("http://custom:8080", "http://custom:8080", None),
    (None, "http://primary:8080", "http://secondary:8080"),
])
def test_explicit_llm_url_precedence(tmp_path, monkeypatch, explicit_url,
                                     expected_primary, expected_secondary):
    from reelforge.pipeline import run_motion
    monkeypatch.setenv("REELFORGE_LLM_STREAM", "1")
    monkeypatch.setenv("REELFORGE_LLM_URL", "http://primary:8080")
    monkeypatch.setenv("REELFORGE_LLM_SECONDARY_URL", "http://secondary:8080")
    with patch("reelforge.pipeline.LLM") as LLM_cls, \
         patch("reelforge.pipeline.motion.generate_script", return_value=_script()), \
         patch("reelforge.pipeline.motion.prerequisites", return_value=(True, "ok")), \
         patch("reelforge.pipeline.tts_mod.TTS"), \
         patch("reelforge.pipeline.motion.render_video"), \
         patch("reelforge.pipeline.motion.assemble_narration"), \
         patch("reelforge.pipeline.motion.mux"):
        run_motion(
            "test", tmp_path / "o.mp4", llm_url=explicit_url,
            dry_run=True, work_dir=tmp_path / "w", quiet=True,
        )
    LLM_cls.assert_called_once_with(
        llm_url=expected_primary, stream=True, llm_secondary_url=expected_secondary,
    )


def test_prerequisites_false_raises_no_tts(tmp_path):
    from reelforge.pipeline import PipelineError, run_motion
    with patch("reelforge.pipeline.motion.prerequisites", return_value=(False, "no-node")), \
         patch("reelforge.pipeline.motion.generate_script", return_value=_script()), \
         patch("reelforge.pipeline.tts_mod.TTS") as tts_cls:
        with pytest.raises(PipelineError, match="prerequisites"):
            run_motion(
                "test", tmp_path / "o.mp4", llm=MagicMock(),
                work_dir=tmp_path / "w", quiet=True,
            )
    tts_cls.assert_not_called()
