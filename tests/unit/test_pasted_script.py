"""Tests for pasted-script motion pipeline (script_text path)."""
import json
import struct
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from reelforge.engine.motion import (
    MAX_SCRIPT_CHARS,
    MAX_TTS_CHUNK,
    OUTRO_TAIL_SECONDS,
    TAIL_SECONDS,
    script_from_text,
)


def _make_wav(path: Path, duration_s: float = 0.5):
    """Write a minimal valid PCM WAV file."""
    rate = 16000
    n = int(rate * duration_s)
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n}h", *([0] * n)))


def test_script_from_text_rejects_too_long():
    with pytest.raises(ValueError):
        script_from_text("a" * (MAX_SCRIPT_CHARS + 1))


def test_script_from_text_rejects_oversized_token():
    with pytest.raises(ValueError):
        script_from_text("x" * (MAX_TTS_CHUNK + 1))


def test_script_from_text_preserves_urls_and_decimals():
    text = "Visit https://example.com/page and note the price is 3.14 dollars."
    script = script_from_text(text)
    joined = " ".join(s.text for s in script.scenes)
    assert "https://example.com/page" in joined
    assert "3.14" in joined


def test_script_from_text_rejects_non_speakable():
    with pytest.raises(ValueError):
        script_from_text("\x00\x01\x02")


def test_dry_run_skips_all_external(tmp_path):
    from reelforge.pipeline import run_motion

    llm = MagicMock()
    with patch("reelforge.pipeline.motion.prerequisites") as prereq, \
         patch("reelforge.pipeline.tts_mod.TTS") as tts_cls, \
         patch("reelforge.pipeline.motion.render_video") as rv, \
         patch("reelforge.pipeline.motion.assemble_narration") as an, \
         patch("reelforge.pipeline.motion.mux") as mx:
        result, job = run_motion(
            "", tmp_path / "out.mp4",
            script_text="Hello world.",
            voice_backend="windows",
            dry_run=True,
            work_dir=tmp_path / "work",
            llm=llm,
            quiet=True,
        )
    prereq.assert_not_called()
    tts_cls.assert_not_called()
    rv.assert_not_called()
    an.assert_not_called()
    mx.assert_not_called()
    assert result is None
    assert job.dry_run is True
    assert job.status == "completed"


def test_dry_run_writes_script_json_no_sentinel(tmp_path, capsys):
    from reelforge.pipeline import run_motion

    sentinel = "SENTINEL_XYZ_98765"
    script_text = sentinel + " Hello world."
    with patch("reelforge.pipeline.motion.prerequisites"), \
         patch("reelforge.pipeline.tts_mod.TTS"), \
         patch("reelforge.pipeline.motion.render_video"), \
         patch("reelforge.pipeline.motion.assemble_narration"), \
         patch("reelforge.pipeline.motion.mux"):
        _, job = run_motion(
            "", tmp_path / "out.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=True,
            work_dir=tmp_path / "work",
            quiet=False,
        )

    script_json = job.job_dir / "script.json"
    assert script_json.exists()
    data = json.loads(script_json.read_text(encoding="utf-8"))
    scene_texts = [s["text"] for s in data["scenes"]]
    assert sentinel in scene_texts[0]

    manifest_text = job.manifest_path.read_text(encoding="utf-8")
    assert sentinel not in manifest_text

    captured = capsys.readouterr()
    assert sentinel not in captured.out
    assert sentinel not in captured.err

    assert not (tmp_path / "out.mp4").exists()

def test_rejects_both_prompt_and_script(tmp_path):
    from reelforge.pipeline import PipelineError, run_motion

    with pytest.raises(PipelineError):
        run_motion(
            "some prompt", tmp_path / "out.mp4",
            script_text="Hello.",
            voice_backend="windows",
            dry_run=True,
            work_dir=tmp_path / "work",
            quiet=True,
        )


def test_rejects_windows_with_tts_url(tmp_path):
    from reelforge.pipeline import PipelineError, run_motion

    with pytest.raises(PipelineError):
        run_motion(
            "", tmp_path / "out.mp4",
            script_text="Hello.",
            voice_backend="windows",
            tts_url="http://tts:8080",
            dry_run=True,
            work_dir=tmp_path / "work",
            quiet=True,
        )


def test_real_path_chunks_and_scene_times(tmp_path):
    from reelforge.pipeline import run_motion

    script_text = "First scene narration. Second scene narration here."
    chunks_received: list[tuple[str, Path]] = []

    def fake_synthesize(self, text, out, *, cancel_event=None):
        chunks_received.append((text, Path(out)))
        _make_wav(Path(out), duration_s=0.5)

    with patch("reelforge.pipeline.motion.prerequisites", return_value=(True, "ok")), \
         patch("reelforge.engine.windows_voice.WindowsVoiceSynthesizer.synthesize",
               new=fake_synthesize), \
         patch("reelforge.pipeline.motion.render_video"), \
         patch("reelforge.pipeline.motion.assemble_narration"), \
         patch("reelforge.pipeline.motion.mux"):
        result, job = run_motion(
            "", tmp_path / "out.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=False,
            work_dir=tmp_path / "work",
            run_qa=False,
            quiet=True,
        )

    assert result is None
    assert job.status == "completed"

    # All scene texts delivered in order
    script_json = json.loads((job.job_dir / "script.json").read_text())
    expected_texts = [s["text"] for s in script_json["scenes"]]
    received_texts = [t for t, _ in chunks_received]
    assert len(received_texts) == len(expected_texts)
    for exp, got in zip(expected_texts, received_texts, strict=True):
        assert exp == got

    # Scene times equal WAV duration + tail
    scenes = script_json["scenes"]
    n = len(scenes)
    for i, scene in enumerate(scenes):
        wav_path = job.job_dir / f"scene-{i:02d}.wav"
        with wave.open(str(wav_path), "r") as w:
            wav_dur = w.getnframes() / w.getframerate()
        tail = OUTRO_TAIL_SECONDS if i == n - 1 else TAIL_SECONDS
        assert abs(scene["duration"] - (wav_dur + tail)) < 0.05


def test_script_from_text_drops_markup_and_commands():
    text = (
        "Title: Docker in 5 Minutes\n"
        "[Visual]: Terminal open, clean font.\n"
        "First, verify Docker is installed and running by opening your terminal and typing:\n"
        "Bash\n"
        "docker --version\n"
        "docker ps\n"
        "```bash\n"
        "docker run -d --name my-web -p 8080:80 nginx\n"
        "```\n"
        "-d runs it detached in the background so it does not hijack your terminal.\n"
        "--name my-web\n"
        "-p 8080:80 maps port 8080 on your computer to port 80 inside the container.\n"
        "Open your browser and go to http://localhost:8080.\n"
    )
    script = script_from_text(text)
    joined = " ".join(s.text for s in script.scenes)
    assert "docker --version" not in joined
    assert "docker ps" not in joined
    assert "docker run" not in joined
    assert "[Visual]" not in joined
    assert "Bash" not in joined
    assert "--name my-web" not in joined
    assert "Docker in 5 Minutes" in joined
    assert "-d runs it detached" in joined
    assert "-p 8080:80 maps" in joined
    assert "http://localhost:8080" in joined


def test_script_from_text_drops_fenced_block_without_header():
    text = "Welcome to the tutorial.\n```\ndocker stop my-web\n```\nNow clean up the container."
    joined = " ".join(s.text for s in script_from_text(text).scenes)
    assert "docker stop" not in joined
    assert "Welcome to the tutorial" in joined
    assert "Now clean up the container" in joined


def test_script_from_text_only_markup_raises():
    with pytest.raises(ValueError):
        script_from_text("[Visual]: nothing spoken\n```\ndocker ps\n```")


def test_script_from_text_drops_dollar_prompt():
    text = "Install it now.\n$ sudo apt-get install docker\nThen verify the install."
    joined = " ".join(s.text for s in script_from_text(text).scenes)
    assert "apt-get" not in joined
    assert "Install it now" in joined


def test_run_motion_tts_cache_hits_on_rerun(tmp_path):
    from reelforge.pipeline import run_motion

    script_text = "First scene narration. Second scene narration here."
    call_count = 0

    def fake_synthesize(self, text, out, *, cancel_event=None):
        nonlocal call_count
        call_count += 1
        _make_wav(Path(out), duration_s=0.5)

    with patch("reelforge.pipeline.motion.prerequisites", return_value=(True, "ok")), \
         patch("reelforge.engine.windows_voice.WindowsVoiceSynthesizer.synthesize",
               new=fake_synthesize), \
         patch("reelforge.pipeline.motion.render_video"), \
         patch("reelforge.pipeline.motion.assemble_narration"), \
         patch("reelforge.pipeline.motion.mux"):
        _, job1 = run_motion(
            "", tmp_path / "out1.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=False,
            work_dir=tmp_path / "work",
            run_qa=False,
            quiet=True,
        )
        _, job2 = run_motion(
            "", tmp_path / "out2.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=False,
            work_dir=tmp_path / "work",
            run_qa=False,
            quiet=True,
        )

    assert job1.status == "completed"
    assert job2.status == "completed"

    script_json = json.loads((job1.job_dir / "script.json").read_text())
    n_scenes = len(script_json["scenes"])
    assert call_count == n_scenes

    for i in range(n_scenes):
        wav_path = job2.job_dir / f"scene-{i:02d}.wav"
        assert wav_path.exists()
        with wave.open(str(wav_path), "r") as w:
            dur = w.getnframes() / w.getframerate()
        assert abs(dur - 0.5) < 0.05


def test_script_from_text_merges_short_chunks():
    text = ("Short one.\nAnother short one here.\n"
            "This is a much longer sentence that should stay its own scene because it "
            "carries the main idea of the paragraph and gives the visuals something to "
            "focus on for a while.")
    script = script_from_text(text)
    joined = " ".join(s.text for s in script.scenes)
    assert "Short one. Another short one here." in joined
    assert len(script.scenes) == 2

def test_script_from_text_keeps_long_chunks_separate():
    long_a = ("This first sentence is deliberately long and exceeds one hundred and "
              "twenty characters so the merge pass must leave it alone as its own scene.")
    long_b = ("This second sentence is also deliberately long and exceeds one hundred "
              "and twenty characters so it must remain its own scene as well.")
    script = script_from_text(long_a + " " + long_b)
    assert len(script.scenes) == 2

def test_script_from_text_merge_respects_max_chunk():
    a = "word " * 30  # 150 chars incl trailing space, trimmed by chunker
    b = "more " * 60
    script = script_from_text(a.strip() + ". " + b.strip())
    assert all(len(s.text) <= MAX_TTS_CHUNK for s in script.scenes)


def test_run_motion_render_cache_hits_on_rerun(tmp_path):
    from reelforge.pipeline import run_motion

    script_text = "First scene narration. Second scene narration here."
    render_call_count = 0

    def fake_synthesize(self, text, out, *, cancel_event=None):
        _make_wav(Path(out), duration_s=0.5)

    def fake_render_video(project, out, log=None):
        nonlocal render_call_count
        render_call_count += 1
        Path(out).write_bytes(b"fake-mp4")

    def fake_assemble_narration(wavs_offsets, total_seconds, out, log=None):
        _make_wav(Path(out), duration_s=total_seconds)

    with patch("reelforge.pipeline.motion.prerequisites", return_value=(True, "ok")), \
         patch("reelforge.engine.windows_voice.WindowsVoiceSynthesizer.synthesize",
               new=fake_synthesize), \
         patch("reelforge.pipeline.motion.render_video", side_effect=fake_render_video), \
         patch("reelforge.pipeline.motion.assemble_narration", side_effect=fake_assemble_narration), \
         patch("reelforge.pipeline.motion.mux"):
        _, job1 = run_motion(
            "", tmp_path / "out1.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=False,
            work_dir=tmp_path / "work",
            run_qa=False,
            quiet=True,
        )
        _, job2 = run_motion(
            "", tmp_path / "out2.mp4",
            script_text=script_text,
            voice_backend="windows",
            dry_run=False,
            work_dir=tmp_path / "work",
            run_qa=False,
            quiet=True,
        )

    assert render_call_count == 1
    assert job1.status == "completed"
    assert job2.status == "completed"
    for job in (job1, job2):
        video = job.job_dir / "video.mp4"
        assert video.exists()
        assert video.read_bytes() == b"fake-mp4"
