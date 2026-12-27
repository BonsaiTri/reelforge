"""Phase C/D gate: the whole pipeline runs offline, with stubs, end to end.

Two layers:

* `test_stages_*` drive `engine.stages.prepare` directly — normalization,
  cleaning, diarization fallbacks — with no FFmpeg and no models.
* `test_run_short_end_to_end` drives the real `pipeline.run_short` (probe ->
  transcribe -> proxy -> signals -> scenes -> candidates -> LLM -> EDL ->
  captions -> render) against a 6 s synthetic clip, with a stub ASR backend and
  a stub LLM. FFmpeg is required for that one; it is skipped when absent.

Nothing here touches the network: `tests/conftest.py` blocks it for everything
except loopback, and discovery is never reached because injected backends bypass
`LLM.__init__(discover=...)`.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import StubLLM, StubTranscriber, stub_words, write_wav

from reelforge import edl as edl_mod
from reelforge import pipeline
from reelforge.config import FeatureSettings
from reelforge.engine import stages
from reelforge.engine.cache import Cache

FFMPEG = shutil.which("ffmpeg")


# --------------------------------------------------------------------------
# stage bundle (no FFmpeg)
# --------------------------------------------------------------------------
def _media_stub(path: Path, *, duration=3.0, width=1920, height=1080):
    from reelforge.engine.media import Media

    return Media(
        path=path,
        digest="stub-digest",
        duration=duration,
        width=width,
        height=height,
        fps=__import__("fractions").Fraction(30, 1),
        rotation=0,
        vcodec="h264",
        acodec="aac",
        sample_rate=48000,
        channels=2,
        raw={},
    )


def test_prepare_uses_injected_backend_and_reports_stages(tmp_path, monkeypatch):
    wav = write_wav(tmp_path / "a.wav", seconds=3.0)
    media = _media_stub(tmp_path / "clip.mp4")
    cache = Cache(tmp_path / "cache")
    tr = StubTranscriber()

    monkeypatch.setattr(stages.stt, "extract_audio", lambda m, c: wav)
    prepared = stages.prepare(
        media,
        cache,
        settings=FeatureSettings(),  # all optional stages off
        transcriber=tr,
        log=lambda *_: None,
    )

    assert prepared.transcript.words and len(prepared.transcript.words) == len(stub_words())
    assert prepared.audio == wav
    assert prepared.info["transcribe"]["backend"] == "stub"
    assert prepared.info["transcribe"]["words"] == len(stub_words())
    # optional stages report "disabled" rather than silently vanishing
    assert prepared.info["clean"]["status"] == "disabled"
    assert prepared.info["diarization"]["status"] == "disabled"


def test_prepare_honours_feature_settings_from_env(tmp_path, monkeypatch):
    wav = write_wav(tmp_path / "a.wav")
    media = _media_stub(tmp_path / "clip.mp4")
    cache = Cache(tmp_path / "cache")
    monkeypatch.setattr(stages.stt, "extract_audio", lambda m, c: wav)

    settings = FeatureSettings.from_env()
    prepared = stages.prepare(
        media,
        cache,
        settings=settings,
        transcriber=StubTranscriber(),
        clean_audio=True,  # requested, but DeepFilterNet is not installed
        log=lambda *_: None,
    )
    status = prepared.info["clean"]["status"]
    # Either it cleaned the file or it reported why not — never a crash.
    assert status in {"ok", "no-cleaner", "failed"}
    assert prepared.transcript.words


def test_prepare_without_speech_is_a_hard_error(tmp_path, monkeypatch):
    wav = write_wav(tmp_path / "a.wav")
    media = _media_stub(tmp_path / "clip.mp4")
    cache = Cache(tmp_path / "cache")
    monkeypatch.setattr(stages.stt, "extract_audio", lambda m, c: wav)

    with pytest.raises(pipeline.PipelineError):
        stages.prepare(
            media,
            cache,
            settings=FeatureSettings(),
            transcriber=StubTranscriber(words=()),
            log=lambda *_: None,
        )


# --------------------------------------------------------------------------
# full pipeline (FFmpeg)
# --------------------------------------------------------------------------
SHORT_REPLY = {
    "hook": "this clutch was insane",
    "clips": [
        {"start": 0.10, "end": 2.90, "why": "hook line lands immediately"},
        {"start": 3.00, "end": 5.90, "why": "reaction payoff"},
    ],
    "sections": [],
}


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    if not FFMPEG:
        pytest.skip("ffmpeg not on PATH")
    out = tmp_path / "tiny.mp4"
    subprocess.run(
        [
            FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=30:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_run_short_end_to_end(tiny_video: Path, tmp_path: Path, monkeypatch):
    """The real pipeline, stubbed at the two expensive boundaries."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("REELFORGE_WORK", str(work))

    # The stub transcript must cover the whole 6 s clip so candidate scoring
    # sees words where the LLM windows land.
    words = tuple(
        (f"word{i}", 0.1 + i * 0.55, 0.1 + i * 0.55 + 0.4) for i in range(10)
    )
    transcriber = StubTranscriber(words=words, seconds=6.0)
    llm = StubLLM([SHORT_REPLY])

    out = tmp_path / "out.mp4"
    edl, job = pipeline.run_short(
        tiny_video,
        out,
        transcriber=transcriber,
        llm=llm,
        work_dir=work,
        target=5.0,  # 6 s source: scale the short-form envelope down
        no_captions=True,  # captions covered separately; keeps this fast
    )

    assert isinstance(edl, edl_mod.Edl)
    assert not (tmp_path / "out.edl.json.captions.json").exists()
    assert len(edl.clips) == 2
    assert out.is_file() and out.stat().st_size > 10_000

    # The job manifest records every stage that actually ran.
    manifest = json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed"
    for stage in ("probe", "transcribe", "proxy", "signals", "scenes", "candidates", "plan", "edl", "render"):
        assert stage in manifest["completed_stages"], manifest["completed_stages"]
    assert manifest["details"]["asr"]["transcribe"]["backend"] == "stub"
    assert transcriber.calls, "ASR backend was never called"
    assert llm.prompts, "planner LLM was never called"


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_run_short_dry_run_writes_edl_without_rendering(tiny_video: Path, tmp_path: Path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("REELFORGE_WORK", str(work))
    words = tuple((f"w{i}", 0.1 + i * 0.55, 0.5 + i * 0.55) for i in range(10))

    out = tmp_path / "dry.mp4"
    edl, job = pipeline.run_short(
        tiny_video,
        out,
        transcriber=StubTranscriber(words=words, seconds=6.0),
        llm=StubLLM([SHORT_REPLY]),
        work_dir=work,
        target=5.0,
        language="en",
        model="stub-asr-v1",
        dry_run=True,
    )
    assert not out.exists()
    assert Path(job.edl).is_file()
    assert json.loads(Path(job.edl).read_text(encoding="utf-8"))["clips"]
    assert (tmp_path / "dry.edl.json.captions.json").is_file()

    # The timing travels with the EDL, independently of the original work cache.
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "fresh-work"))
    monkeypatch.setattr(pipeline.stt, "extract_audio", lambda *a: pytest.fail("ASR not needed"))
    monkeypatch.setattr(pipeline.render_mod, "render_edl", lambda **kw: {"size": (640, 360), "duration": 5.7})
    from reelforge.cli import main

    assert main(["render", job.edl, "-o", str(out), "--lang", "en", "--model", "stub-asr-v1", "--no-qa"]) == 0
    # RF-16: plan-only runs record media QA as NOT APPLICABLE — never
    # fabricated check results.
    manifest = json.loads((job.job_dir / "manifest.json").read_text(encoding="utf-8"))
    qa = manifest["details"]["qa"]
    assert qa["applicable"] is False
    assert qa["status"] == "plan_only"
    assert manifest["qa_disposition"] == "skipped"


@pytest.mark.skipif(not FFMPEG, reason="needs ffmpeg")
def test_rerun_reuses_cached_stages(tiny_video: Path, tmp_path: Path, monkeypatch):
    """Same inputs, second run: ASR/model work must not repeat."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("REELFORGE_WORK", str(work))
    words = tuple((f"w{i}", 0.1 + i * 0.55, 0.5 + i * 0.55) for i in range(10))

    first = StubTranscriber(words=words, seconds=6.0)
    pipeline.run_short(tiny_video, tmp_path / "a.mp4", transcriber=first,
                       llm=StubLLM([SHORT_REPLY]), work_dir=work, target=5.0, no_captions=True)
    assert len(first.calls) == 1

    second = StubTranscriber(words=words, seconds=6.0)
    pipeline.run_short(tiny_video, tmp_path / "b.mp4", transcriber=second,
                       llm=StubLLM([SHORT_REPLY]), work_dir=work, target=5.0, no_captions=True)
    assert second.calls == [], "cache miss on rerun — transcribe stage key is unstable"
