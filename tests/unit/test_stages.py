"""Stage wiring: the flags must actually change what the pipeline consumes.

Every test here exists because the flag was once accepted, reported as done in
the manifest, and then had no effect on the audio the ASR backend read.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import StubTranscriber, write_wav

from reelforge.config import FeatureSettings
from reelforge.engine import audio_clean, stages
from reelforge.engine.cache import Cache


def _media(path: Path, *, duration=2.0):
    from fractions import Fraction

    from reelforge.engine.media import Media

    return Media(
        path=path, digest="d", duration=duration, width=320, height=180,
        fps=Fraction(30, 1), rotation=0, vcodec="h264", acodec="aac",
        sample_rate=48000, channels=2, raw={},
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    wav = write_wav(tmp_path / "norm.wav", seconds=2.0)
    monkeypatch.setattr(stages.stt, "extract_audio", lambda media, cache: wav)
    return wav


def test_asr_reads_the_denoised_wav_when_cleaning_ran(env, tmp_path, monkeypatch):
    """--clean-audio must change the bytes ASR sees, not just the manifest."""
    cleaned = write_wav(tmp_path / "clean.wav", seconds=2.0)
    monkeypatch.setattr(
        audio_clean, "clean_stage",
        lambda audio, **kw: audio_clean.CleanReport(
            audio_clean.STATUS_OK, path=cleaned, reason="", seconds=2.0, engine="fake"
        ),
    )
    seen = {}

    class Recorder(StubTranscriber):
        def transcribe(self, audio_path, *, language=None):
            seen["path"] = Path(audio_path)
            return super().transcribe(audio_path, language=language)

    prepared = stages.prepare(
        _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
        transcriber=Recorder(), settings=FeatureSettings(clean_audio=True),
    )
    assert seen["path"] == cleaned, "ASR was given the raw WAV; --clean-audio had no effect"
    assert prepared.audio == cleaned
    assert prepared.info["clean"]["status"] == audio_clean.STATUS_OK


def test_asr_reads_the_raw_wav_when_cleaning_is_off(env, tmp_path):
    captured = {}

    class Recorder(StubTranscriber):
        def transcribe(self, audio_path, *, language=None):
            captured["path"] = Path(audio_path)
            return super().transcribe(audio_path, language=language)

    prepared = stages.prepare(
        _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
        transcriber=Recorder(), settings=FeatureSettings(clean_audio=False),
    )
    assert captured["path"] == prepared.audio
    assert prepared.info["clean"]["status"] == audio_clean.STATUS_DISABLED


def test_a_cleaner_that_writes_nothing_falls_back_to_the_raw_wav(env, tmp_path, monkeypatch):
    """A cleaner that lies about success must not make ASR fail on a missing file."""
    missing = tmp_path / "nope.wav"
    monkeypatch.setattr(
        audio_clean, "clean_stage",
        lambda audio, **kw: audio_clean.CleanReport(
            audio_clean.STATUS_OK, path=missing, reason="", seconds=0.0, engine="fake"
        ),
    )
    prepared = stages.prepare(
        _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
        transcriber=StubTranscriber(), settings=FeatureSettings(clean_audio=True),
    )
    assert prepared.audio.is_file()
    assert prepared.info["clean"]["status"] == audio_clean.STATUS_FAILED
    assert len(prepared.transcript.words) > 0


def test_diarization_labels_ride_on_word_provenance(env, tmp_path):
    from reelforge.engine import diarization as diar

    report = diar.DiarizationReport(
        status=diar.STATUS_OK,
        turns=(diar.Turn(0.0, 1.0, "S1"), diar.Turn(1.0, 2.0, "S2")),
        engine="fake",
    )
    import reelforge.engine.diarization as real

    original = real.diarize_stage

    def fake(transcript, audio, **kw):
        return real.with_speakers(transcript, report), report.as_dict()

    try:
        real.diarize_stage = fake  # type: ignore[assignment]
        import reelforge.engine.stages as st

        st.diar_mod = real
        prepared = stages.prepare(
            _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
            transcriber=StubTranscriber(), settings=FeatureSettings(diarize=True),
        )
    finally:
        real.diarize_stage = original  # type: ignore[assignment]
    speakers = {w.provenance.split("@")[-1] for w in prepared.transcript.words if "@" in w.provenance}
    assert speakers, "diarization ran but no word carried a speaker label"
    assert prepared.info["diarization"]["status"] == diar.STATUS_OK


def test_empty_transcript_fails_loudly(env, tmp_path):
    from reelforge.pipeline import PipelineError

    with pytest.raises(PipelineError, match="no words"):
        stages.prepare(
            _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
            transcriber=StubTranscriber(words=()),
            settings=FeatureSettings(),
        )


def test_prepare_records_the_audio_it_used(env, tmp_path):
    prepared = stages.prepare(
        _media(tmp_path / "m.mp4"), Cache(tmp_path / "c"),
        transcriber=StubTranscriber(), settings=FeatureSettings(),
    )
    assert prepared.info["audio"] == str(prepared.audio)
    assert prepared.info["transcribe"]["words"] == len(prepared.transcript.words)
    json.dumps(prepared.info)  # manifest-safe
