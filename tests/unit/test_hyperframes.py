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
    # The fake overlay below is 2048 zero bytes, not decodable video; keep
    # this test focused on caching by stubbing the probe to report a video
    # stream (the undecodable case is covered by a dedicated test below).
    import reelforge.engine.ffmpeg as _ff
    monkeypatch.setattr(_ff, "ffprobe", lambda path: {"streams": [{"codec_type": "video"}]})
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


def test_undecodable_overlay_is_not_cached(monkeypatch, tmp_path):
    """A file that exists but has no decodable video stream is a cache miss,
    so the segment re-renders instead of reusing a truncated .webm."""
    monkeypatch.setattr(hf, "prerequisites", lambda cli="": (True, ""))
    import reelforge.engine.ffmpeg as _ff
    monkeypatch.setattr(_ff, "ffprobe", lambda path: {"streams": []})
    cache = Cache(tmp_path / "cache")
    calls: list[list[str]] = []

    def runner(argv, out: Path):
        calls.append(argv)
        out.write_bytes(b"\x00" * 2048)  # present, but not decodable video

    # Every plan re-renders: the probe never reports a video stream.
    for _ in range(2):
        plan = hf.plan(_cues(), cache=cache, runner=runner)
        assert plan.engine == "ass"
    assert len(calls) == 2 * len(_cues())


# --- filter graphs -------------------------------------------------------
def test_compose_filter_consumes_overlays_as_inputs_not_movie_sources():
    """`movie=` cannot work here: it needs a relative path (the filter parser
    splits absolute Windows paths on the colon) and `loop=0` means *loop
    forever*, which hangs ffmpeg. Overlays must be plain `-i` inputs."""
    segs = (hf.Segment(0, 0.0, 1.0, "a"), hf.Segment(1, 2.0, 2.5, "b"))
    plan = hf.Plan(
        engine=hf.ENGINE_NAME,
        status=hf.STATUS_OK,
        segments=segs,
        overlays=(Path("/x/0.webm"), Path("/x/1.webm")),
    )
    graph = hf.compose_filter(plan)
    assert graph is not None
    assert "movie=" not in graph, "movie= is unescapable on Windows and loop=0 hangs"
    assert "loop=0" not in graph
    # overlay i arrives as input stream i+1
    assert graph.startswith("[1:v]setpts=PTS-STARTPTS+0.000/TB,format=rgba[ov0]")
    assert "[2:v]setpts=PTS-STARTPTS+2.000/TB" in graph
    assert "[base][ov0]" in graph and "[v0][ov1]" in graph
    assert graph.rstrip().endswith("[outv]")
    assert "enable='between(t,2.000,2.500)'" in graph
    assert "eof_action=pass" in graph, "a short overlay must not truncate the base"


def test_compose_filter_first_input_offset_is_configurable():
    """When ASS is burned too, input 0 is split and overlays start at 1;
    a caller passing only overlays can start at 0."""
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=(hf.Segment(0, 0, 1, "a"),), overlays=(Path("/x/0.webm"),))
    assert hf.compose_filter(plan, first_input=3).startswith("[3:v]")


def test_overlay_inputs_are_the_rendered_files_in_order():
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=(hf.Segment(0, 0, 1, "a"), hf.Segment(1, 2, 3, "b")),
                   overlays=(Path("/x/0.webm"), Path("/x/1.webm")))
    assert hf.overlay_inputs(plan) == [Path("/x/0.webm"), Path("/x/1.webm")]
    assert hf.overlay_inputs(hf.Plan(engine="ass", status=hf.STATUS_NO_NODE)) == []


def test_overlay_key_tracks_content_not_count(tmp_path):
    """Re-planning with different caption text used to reuse the old video."""
    a, b = tmp_path / "0.webm", tmp_path / "1.webm"
    a.write_bytes(b"A" * 100)
    b.write_bytes(b"B" * 100)
    segs = (hf.Segment(0, 0, 1, "a"),)
    plan1 = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK, segments=segs, overlays=(a,))
    k1 = hf.overlay_key(plan1)
    b.write_bytes(b"B" * 200)  # same count, different content
    plan2 = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK, segments=segs, overlays=(b,))
    assert hf.overlay_key(plan2) != k1
    assert hf.overlay_key(hf.Plan(engine="ass", status=hf.STATUS_NO_NODE)) == ""


def test_compose_filter_returns_none_when_nothing_rendered():
    assert hf.compose_filter(hf.Plan(engine="ass", status=hf.STATUS_NO_NODE)) is None


def test_plan_serialises_for_the_manifest():
    plan = hf.Plan(engine=hf.ENGINE_NAME, status=hf.STATUS_OK,
                   segments=(hf.Segment(0, 0, 1, "a"),), overlays=(Path("/x/0.webm"),))
    payload = json.loads(json.dumps(plan.as_dict()))
    assert payload["engine"] == "hyperframes"
    assert payload["segments"] == 1
