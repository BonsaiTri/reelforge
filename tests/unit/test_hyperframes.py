"""Phase G: HyperFrames segment caching + ASS fallback (offline)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from reelforge.engine import hyperframes as hf
from reelforge.engine.cache import Cache
from reelforge.engine.captions import build_cues
from reelforge.engine.transcribe import Word


def _words():
    return [
        Word("this", 0.10, 0.32, 0.99),
        Word("clutch", 0.34, 0.72, 0.99),
        Word("was", 0.74, 0.86, 0.99),
        Word("insane", 0.88, 1.30, 0.99),
        Word("chat", 1.60, 1.88, 0.99),
    ]


def _cues():
    return build_cues(_words(), None, (1080, 1920))


# --- segments -------------------------------------------------------------
def test_segments_are_built_from_cues():
    cues = _cues()
    segs = hf.segments_from_cues(cues)
    assert len(segs) == len(cues)
    assert segs[0].text
    assert segs[0].duration > 0
    assert all(s.key(style="s", width=1080, height=1920) for s in segs)


def test_segments_from_dicts_and_empty_cues():
    segs = hf.segments_from_cues(
        [
            {"start": 0.0, "end": 1.0, "text": "hello", "words": [{"text": "hello", "start": 0.0, "end": 1.0}]},
            {"start": 1.0, "end": 1.0, "text": "empty"},
            {"start": 2.0, "end": 3.0, "text": "   "},
        ]
    )
    assert len(segs) == 1
    assert segs[0].words == (("hello", 0.0, 1.0),)


def test_segment_key_tracks_text_and_style():
    a = hf.Segment(0, 0.0, 1.0, "hello", ())
    b = hf.Segment(0, 0.0, 1.0, "hello!", ())
    assert a.key(style="s", width=1080, height=1920) == a.key(style="s", width=1080, height=1920)
    assert a.key(style="s", width=1080, height=1920) != b.key(style="s", width=1080, height=1920)
    assert a.key(style="s", width=1080, height=1920) != a.key(style="t", width=1080, height=1920)
    assert a.key(style="s", width=1080, height=1920) != a.key(style="s", width=720, height=1280)


def test_segment_key_ignores_index_and_absolute_time():
    a = hf.Segment(0, 0.0, 1.0, "hello", (("hello", 0.0, 1.0),))
    b = hf.Segment(7, 42.0, 43.0, "hello", (("hello", 0.0, 1.0),))
    assert a.key(style="s", width=1080, height=1920) == b.key(style="s", width=1080, height=1920)


# --- prerequisites / fallback --------------------------------------------
def test_missing_node_falls_back_to_ass(monkeypatch, tmp_path):
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (False, "no-node: 'npx' not found on PATH"))
    plan = hf.plan(_cues(), cache=Cache(tmp_path / "c"), style="s", width=1080, height=1920)
    assert plan.engine == "ass"
    assert plan.status == hf.STATUS_NO_NODE
    assert plan.fell_back
    assert not plan.overlays
    assert len(plan.segments) == len(_cues())


def test_missing_chrome_falls_back_to_ass(monkeypatch, tmp_path):
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (False, "no-chrome: no Chrome binary found"))
    plan = hf.plan(_cues(), cache=Cache(tmp_path / "c"))
    assert plan.engine == "ass"
    assert plan.status == hf.STATUS_NO_CHROME


def test_no_segments_still_falls_back():
    plan = hf.plan([], cache=Cache(Path("./work-test-cache")))
    assert plan.status == hf.STATUS_NO_SEGMENTS
    assert plan.engine == "ass"


def test_prerequisites_reports_missing_node_first(monkeypatch):
    monkeypatch.setattr(hf.shutil, "which", lambda name: None)
    ok, reason = hf.prerequisites("npx hyperframes")
    assert not ok and reason.startswith(hf.STATUS_NO_NODE)


def test_find_chrome_prefers_the_env_override(monkeypatch, tmp_path):
    fake = tmp_path / "chrome"
    fake.write_text("#!/bin/sh\n")
    monkeypatch.setenv("HYPERFRAMES_CHROME", str(fake))
    assert hf.find_chrome() == str(fake)


# --- rendering + caching -------------------------------------------------
def test_each_segment_renders_once_then_hits_the_cache(monkeypatch, tmp_path):
    """Per-segment rendering, and a second plan never re-invokes the CLI."""
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (True, ""))
    cache = Cache(tmp_path / "cache")
    calls: list[list[str]] = []

    def runner(argv, out: Path):
        calls.append(argv)
        out.write_bytes(b"\x00" * 2048)

    cues = _cues()
    plan = hf.plan(cues, cache=cache, style="shorts-punchy", width=1080, height=1920, runner=runner)
    assert plan.ok and plan.engine == hf.ENGINE_NAME
    assert len(calls) == len(plan.segments) == len(cues)
    assert all("--duration" in c and "--transparent" in c for c in calls)

    calls.clear()
    again = hf.plan(cues, cache=cache, style="shorts-punchy", width=1080, height=1920, runner=runner)
    assert again.overlays == plan.overlays
    assert calls == [], "a cache hit must not shell out again"


def test_runner_failure_falls_back_to_ass(monkeypatch, tmp_path):
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (True, ""))

    def runner(argv, out):
        raise hf.HyperFramesError("chrome crashed")

    plan = hf.plan(_cues(), cache=Cache(tmp_path / "c"), runner=runner)
    assert plan.engine == "ass"
    assert plan.status == hf.STATUS_FAILED
    assert "chrome crashed" in plan.reason


def test_short_output_is_treated_as_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (True, ""))

    def runner(argv, out: Path):
        out.write_bytes(b"")  # no usable overlay

    plan = hf.plan(_cues(), cache=Cache(tmp_path / "c"), runner=runner)
    assert plan.engine == "ass"


# --- filter graphs -------------------------------------------------------
def test_compose_filter_keys_each_overlay_in_its_window():
    segs = (hf.Segment(0, 0.0, 1.0, "a"), hf.Segment(1, 2.0, 2.5, "b"))
    plan = hf.Plan(
        engine=hf.ENGINE_NAME,
        status=hf.STATUS_OK,
        segments=segs,
        overlays=(Path("/x/0.webm"), Path("/x/1.webm")),
    )
    graph = hf.compose_filter(plan)
    assert graph is not None
    assert "[base][ov0]" in graph
    assert "[v0][ov1]" in graph
    assert graph.rstrip().endswith("[base]")
    assert "enable='between(t,2.000,2.500)'" in graph
    assert "movie=0.webm" in graph and "movie=1.webm" in graph, "relative names, not absolute paths"


def test_compose_filter_returns_none_when_nothing_rendered():
    assert hf.compose_filter(hf.Plan(engine="ass", status=hf.STATUS_NO_NODE)) is None


def test_overlay_dir_is_the_dir_ffmpeg_must_run_in():
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=(hf.Segment(0, 0, 1, "a"),), overlays=(Path("/x/y/0.webm"),))
    assert hf.overlay_dir(plan) == Path("/x/y")
    assert hf.overlay_dir(hf.Plan(engine="ass", status=hf.STATUS_NO_NODE)) is None


def test_plan_serialises_for_the_manifest():
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=(hf.Segment(0, 0, 1, "a"),), overlays=(Path("/x/0.webm"),))
    payload = json.loads(json.dumps(plan.as_dict()))
    assert payload["engine"] == "hyperframes"
    assert payload["segments"] == 1
