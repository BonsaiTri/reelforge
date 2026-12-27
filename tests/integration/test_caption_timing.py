"""Offline edit → saved EDL render: only a timing miss may run ASR."""
from __future__ import annotations

import json
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from reelforge import caption_timing, cli, commands, pipeline
from reelforge.config import FeatureSettings
from reelforge.edl import Clip, Edl
from reelforge.engine import director, llm, media, render, stages, transcribe
from reelforge.engine.cache import Cache, hash_config


@pytest.fixture
def edit(tmp_path, work_dir, monkeypatch, transcriber):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"media")
    m = media.Media(source, "stat", 3.0, 640, 360, Fraction(30), 0, "h264", "aac", 48000, 2)
    edl = Edl({"path": str(source), "duration": m.duration}, (Clip(0.0, 3.0),))
    path = tmp_path / "cut.edl.json"
    tr = transcriber.transcribe(source)
    settings = FeatureSettings()
    monkeypatch.setattr(FeatureSettings, "from_env", staticmethod(lambda: settings))
    monkeypatch.setattr(media, "load", lambda *a: m)
    monkeypatch.setattr(commands, "_prepare", lambda *a: SimpleNamespace(
        media=m, candidates=[], transcript=tr, settings=settings,
    ))
    monkeypatch.setattr(llm, "LLM", Mock())
    monkeypatch.setattr(director, "plan_short", lambda **kw: edl)
    render_edl = Mock(return_value={"size": (640, 360), "duration": 3.0})
    monkeypatch.setattr(render, "render_edl", render_edl)
    assert cli.main(["edit", str(source), "--edl", str(path)]) == 0
    render_edl.reset_mock()

    def forbidden(*a, **kw):
        pytest.fail("unexpected planner, audio extraction or ASR on saved render")

    for mod, attr in [(llm, "LLM"), (pipeline, "LLM"), (stages, "prepare"),
                      (transcribe, "extract_audio"), (transcribe, "purge_vram")]:
        monkeypatch.setattr(mod, attr, forbidden)
    return SimpleNamespace(path=path, timing=tmp_path / "cut.edl.json.captions.json", source=source,
                           output=tmp_path / "final.mp4", render=render_edl, transcript=tr)


def _cli_render(edit, *options):
    return cli.main(["render", str(edit.path), "-o", str(edit.output), "--no-qa", *options])


@pytest.mark.parametrize("adapter", ["pipeline", "cli"])
def test_edit_reuses_source_timing_after_recut_and_restyle(edit, adapter):
    assert edit.timing.is_file()
    edl = Edl.load(edit.path)
    assert "words" not in edit.path.read_text()
    replace(edl, clips=(Clip(1.5, 3.0),)).save(edit.path)
    if adapter == "pipeline":
        pipeline.render_from_edl(edit.path, edit.output, aspect="1:1", run_qa=False)
    else:
        assert _cli_render(edit, "--preset", "doc-clean", "--aspect", "1:1") == 0
    ass = edit.render.call_args.kwargs["ass"][0].read_text().lower()
    assert "chat" in ass and "clutch" not in ass
    assert "dialogue: 0,0:00:00." in ass  # cue shifted from the second half of the source


@pytest.mark.parametrize("adapter", ["pipeline", "cli"])
def test_no_captions_skips_asr_even_without_timing(edit, adapter):
    edit.timing.unlink(missing_ok=True)
    if adapter == "pipeline":
        pipeline.render_from_edl(edit.path, edit.output, no_captions=True, run_qa=False)
    else:
        assert _cli_render(edit, "--no-captions") == 0
    assert edit.render.call_args.kwargs["ass"] is None


@pytest.mark.parametrize("reason", ["legacy", "truncated", "checksum", "schema", "empty", "text",
                                     "negative", "overlap", "outside", "nan", "source", "language", "model"])
def test_render_from_edl_falls_back_before_rendering_invalid_timing(edit, reason, monkeypatch, capsys):
    options = {}
    if reason == "legacy":
        edit.timing.unlink(missing_ok=True)
    elif reason == "truncated":
        edit.timing.write_text("{")
    elif reason == "source":
        edit.source.write_bytes(b"changed media")
    elif reason in ("language", "model"):
        options[reason] = "other"
    else:
        data = json.loads(edit.timing.read_text())
        if reason == "checksum":
            data["words"].pop()
        elif reason == "schema":
            data["schema_version"] = 2
        elif reason == "empty":
            data["words"] = []
        elif reason == "text":
            data["words"][0]["text"] = "  "
        elif reason == "negative":
            data["words"][0]["start"] = -1
        elif reason == "overlap":
            data["words"][1]["start"] = 0.1
        elif reason == "outside":
            data["words"][-1]["end"] = 100
        elif reason == "nan":
            data["words"][0]["start"] = float("nan")
        if reason != "checksum":
            del data["checksum"]
            data["checksum"] = hash_config(data)
        edit.timing.write_text(json.dumps(data))

    def extract(*args):
        assert "ASR" in capsys.readouterr().err
        return edit.source

    monkeypatch.setattr(transcribe, "extract_audio", extract)
    fallback = Mock(return_value=edit.transcript)
    monkeypatch.setattr(transcribe, "transcribe", fallback)
    pipeline.render_from_edl(edit.path, edit.output, run_qa=False, **options)
    fallback.assert_called_once()
    assert "clutch" in edit.render.call_args.kwargs["ass"][0].read_text().lower()
    if reason == "legacy":
        assert not edit.timing.exists()


@pytest.mark.parametrize("options", [["--asr-backend", "whisperx"], ["--asr-quality", "fast"],
                                      ["--clean-audio"], ["--alignment", "fine"], ["--diarize"]])
def test_cli_render_respects_asr_overrides(edit, options, monkeypatch, capsys):
    prepare = Mock(return_value=stages.Prepared(edit.transcript, edit.source))
    monkeypatch.setattr(stages, "prepare", prepare)
    monkeypatch.setattr(transcribe, "purge_vram", Mock())
    assert _cli_render(edit, *options) == 0
    prepare.assert_called_once()
    assert "ASR" in capsys.readouterr().err
    assert "clutch" in edit.render.call_args.kwargs["ass"][0].read_text().lower()


def test_unusable_replacement_warns_and_removes_stale_timing(edit, capsys):
    # Decoded audio can include trailing padding not present in the container duration.
    words = edit.transcript.words
    padded = replace(edit.transcript, words=(*words[:-1], replace(words[-1], end=3.008)))
    request = caption_timing.request_fingerprint(FeatureSettings(), None, None)
    assert edit.timing.is_file()
    caption_timing.save(edit.path, Cache.default(), media.load(edit.source), padded, request)
    assert not edit.timing.exists()
    assert "timing" in capsys.readouterr().err


def test_legacy_render_without_transcribed_words_cannot_silently_ship(edit, monkeypatch):
    edit.timing.unlink(missing_ok=True)
    monkeypatch.setattr(transcribe, "extract_audio", lambda *a: edit.source)
    monkeypatch.setattr(transcribe, "transcribe", lambda *a, **kw: replace(edit.transcript, words=()))
    with pytest.raises(pipeline.PipelineError, match="captions"):
        pipeline.render_from_edl(edit.path, edit.output, run_qa=False)
    edit.render.assert_not_called()
