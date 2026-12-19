"""Phase H: diarization logic (offline — no whisperx/pyannote needed)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelforge.engine import diarization as dz
from reelforge.engine.cache import Cache
from reelforge.engine.interfaces import Transcript, Word

from conftest import write_wav  # noqa: E402


def _words():
    return [
        Word("so", 0.10, 0.30, 0.98),
        Word("here", 0.32, 0.60, 0.98),
        Word("is", 1.20, 1.30, 0.98),
        Word("the", 1.32, 1.46, 0.98),
        Word("plan", 1.48, 1.90, 0.98),
        Word("ok", 3.00, 3.40, 0.98),
    ]


def _turns():
    return dz.normalise_turns([(0.0, 1.0, "S1"), (1.1, 2.2, "S2"), (2.9, 3.6, "S1")])


# --- turn normalisation --------------------------------------------------
def test_normalise_turns_accepts_tuples_dicts_objects_and_sorts():
    class Obj:
        start, end, speaker = 5.0, 6.0, "S9"

    turns = dz.normalise_turns(
        [
            (2.0, 3.0, "S2"),
            {"start": 0.0, "end": 1.0, "speaker": "S1"},
            Obj(),
        ]
    )
    assert [t.speaker for t in turns] == ["S1", "S2", "S9"]
    assert [t.start for t in turns] == [0.0, 2.0, 5.0]


def test_normalise_turns_drops_empty_and_merges_same_speaker_gaps():
    turns = dz.normalise_turns(
        [(0.0, 1.0, "S1"), (1.02, 2.0, "S1"), (2.5, 2.5, "S1"), (3.0, 4.0, "S2")]
    )
    assert len(turns) == 2
    assert turns[0] == dz.Turn(0.0, 2.0, "S1")
    assert turns[1].speaker == "S2"


def test_normalise_turns_keeps_same_speaker_after_long_gap():
    turns = dz.normalise_turns([(0.0, 1.0, "S1"), (5.0, 6.0, "S1")])
    assert len(turns) == 2


def test_normalise_turns_handles_missing_speaker():
    turns = dz.normalise_turns([{"start": 0.0, "end": 1.0}])
    assert turns[0].speaker is None


# --- attribution ---------------------------------------------------------
def test_speaker_at_picks_max_overlap_then_nearest():
    turns = _turns()
    assert dz.speaker_at(turns, 0.2, 0.5) == "S1"
    assert dz.speaker_at(turns, 1.4, 1.6) == "S2"
    # a word sitting in the silence between turns snaps to the nearest one
    assert dz.speaker_at(turns, 2.4, 2.5) in {"S1", "S2"}
    assert dz.speaker_at([], 0.0, 1.0) is None


def test_assign_speakers_tags_provenance_without_mutating_words():
    words = _words()
    tagged = dz.assign_speakers(words, _turns())
    assert len(tagged) == len(words)
    assert tagged[0].provenance.endswith("@S1")
    assert tagged[2].provenance.endswith("@S2")
    assert words[0].provenance == "measured", "input words must not be mutated"
    assert tagged[0].text == words[0].text and tagged[0].start == words[0].start


def test_assign_speakers_no_turns_is_a_passthrough():
    words = _words()
    assert dz.assign_speakers(words, ()) == tuple(words)


def test_turns_from_words_round_trips_speaker_labels():
    tagged = dz.assign_speakers(_words(), _turns())
    turns = dz.turns_from_words(tagged)
    assert [t.speaker for t in turns] == ["S1", "S2", "S1"]
    # word-derived turns are trimmed to the words themselves, not the diarizer spans
    assert turns[0].start == tagged[0].start and turns[0].end == tagged[1].end
    assert turns[1].start == tagged[2].start and turns[1].end == tagged[4].end


def test_turns_from_words_handles_untagged_words():
    turns = dz.turns_from_words([Word("a", 0.0, 0.5), Word("b", 0.6, 1.0)])
    assert len(turns) == 1 and turns[0].speaker is None


def test_with_speakers_returns_new_transcript_with_report():
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    report = dz.DiarizationReport(status=dz.STATUS_OK, turns=_turns(), engine="whisperx")
    out = dz.with_speakers(tr, report)
    assert "@S1" in out.words[0].provenance
    assert out.alignment["diarization"]["status"] == "ok"
    assert tr.words[0].provenance == "measured"


def test_with_speakers_is_noop_on_failure():
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    out = dz.with_speakers(tr, dz.DiarizationReport(status=dz.STATUS_NO_DIARIZER))
    assert out is tr


def test_report_exposes_speaker_counts():
    report = dz.DiarizationReport(status=dz.STATUS_OK, turns=_turns(), speakers=("S1", "S2"))
    assert report.speakers == ("S1", "S2")
    assert report.multi_speaker
    assert not dz.DiarizationReport(status=dz.STATUS_OK, turns=()).multi_speaker


# --- availability --------------------------------------------------------
def test_diarizer_available_reports_missing_package(monkeypatch):
    ok, reason = dz.diarizer_available("whisperx")
    if ok:  # only when whisperx happens to be installed
        assert reason == ""
    else:
        assert "not installed" in reason or reason.startswith(dz.STATUS_NO_TOKEN)


def test_diarizer_available_engine_none(monkeypatch):
    ok, reason = dz.diarizer_available("none")
    assert not ok and "disabled" in reason


def test_diarizer_available_with_token_is_ready(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "whisperx", types.ModuleType("whisperx"))
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    ok, reason = dz.diarizer_available("whisperx")
    assert ok and reason == ""


def test_diarizer_available_no_token_is_honest(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "whisperx", types.ModuleType("whisperx"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    ok, reason = dz.diarizer_available("whisperx")
    assert not ok
    assert reason.startswith(dz.STATUS_NO_TOKEN)


# --- stage ---------------------------------------------------------------
def test_diarize_stage_disabled_returns_transcript_untouched(tmp_path):
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    wav = write_wav(tmp_path / "a.wav")
    out, report = dz.diarize_stage(
        tr, wav, cache=Cache(tmp_path / "c"), engine="whisperx", enabled=False
    )
    assert out is tr
    assert report["status"] == dz.STATUS_DISABLED


def test_diarize_stage_missing_audio_reports_no_audio(tmp_path):
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    out, report = dz.diarize_stage(
        tr, tmp_path / "nope.wav", cache=Cache(tmp_path / "c"), enabled=True
    )
    assert out is tr
    assert report["status"] == dz.STATUS_NO_AUDIO


def test_diarize_stage_uses_injected_runner_and_caches(tmp_path, monkeypatch):
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    wav = write_wav(tmp_path / "a.wav", seconds=4.0)
    calls = []

    def runner(path, **kwargs):
        calls.append(path)
        return [(0.0, 1.0, "S1"), (1.1, 2.2, "S2"), (2.9, 3.6, "S1")]

    cache = Cache(tmp_path / "c")
    out, report = dz.diarize_stage(
        tr, wav, cache=cache, engine="whisperx", enabled=True, runner=runner
    )
    assert report["status"] == dz.STATUS_OK
    assert len(calls) == 1
    assert "@S2" in out.words[2].provenance

    out2, report2 = dz.diarize_stage(
        tr, wav, cache=cache, engine="whisperx", enabled=True, runner=runner
    )
    assert calls == [calls[0]], "second run must hit the diarization cache"
    assert report2["status"] == dz.STATUS_OK
    assert [w.text for w in out2.words] == [w.text for w in tr.words]


def test_diarize_stage_degrades_when_runner_fails(tmp_path):
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    wav = write_wav(tmp_path / "a.wav", seconds=4.0)

    def runner(path, **kwargs):
        raise dz.DiarizationError("model download failed")

    out, report = dz.diarize_stage(
        tr, wav, cache=Cache(tmp_path / "c"), enabled=True, runner=runner
    )
    assert out is tr
    assert report["status"] == dz.STATUS_FAILED
    assert "model download failed" in report["reason"]


def test_diarize_stage_json_is_serialisable(tmp_path):
    tr = Transcript(language="en", duration=4.0, words=_words(), segments=(), path=Path("t.json"))
    wav = write_wav(tmp_path / "a.wav", seconds=4.0)
    _out, report = dz.diarize_stage(
        tr, wav, cache=Cache(tmp_path / "c"), enabled=True,
        runner=lambda p, **k: [(0.0, 1.0, "S1")],
    )
    json.dumps(report)
    assert report["speakers"] == ["S1"]
