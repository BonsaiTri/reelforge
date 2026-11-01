"""Regression tests for longform planning (engine/director.py).

Primary regression: a keep-span longer than the format's max_clip used to be
split into adjacent pieces, then re-fused by the merge step, producing an EDL
clip wider than max_clip -> `ValueError: clip 0: 1540.5s is longer than the
300s maximum` when planning a 25-minute source in longform mode.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from reelforge import format as format_mod
from reelforge.engine import director as df
from reelforge.engine import trim as trim_mod
from reelforge.engine.interfaces import Transcript, Word


class StubLLM:
    """LLM stub: keeps the ENTIRE block (worst case for the clip-width cap)
    and returns one chapter. Mirrors the degraded path that keeps whole
    blocks, which is what a 25-minute source hit in the field."""

    def json(self, messages, validate=None, attempts=1):
        user = messages[-1]["content"]
        m = re.search(r"Section: ([\d.]+)s - ([\d.]+)s", user)
        if m:
            a, b = float(m.group(1)), float(m.group(2))
            obj = {
                "gist": "synthetic block",
                "quality": 3.0,
                "segments": [{"start": a, "end": b, "why": "keep all"}],
            }
        else:
            obj = {"chapters": [{"title": "Synthetic chapter", "first_section": 0}]}
        return validate(obj) if validate else obj


def _media(duration: float = 1540.5) -> SimpleNamespace:
    return SimpleNamespace(
        path=Path("test media/2025-12-08 00-43-10.mp4"),
        duration=duration,
        fps_float=30.0,
        width=1920,
        height=1080,
    )


def _transcript(duration: float = 1540.5) -> Transcript:
    words = tuple(
        Word(text="word", start=t, end=t + 0.3) for t in range(0, int(duration), 5)
    )
    return Transcript(
        language="en",
        duration=duration,
        words=words,
        segments=(),
        path=Path("test.wav"),
        backend="stub",
        model="stub",
    )


def test_merge_close_never_exceeds_max_len():
    spans = [
        trim_mod.Span(0.0, 200.0),
        trim_mod.Span(200.2, 400.0),   # 0.2s gap -> merges
        trim_mod.Span(400.2, 650.0),   # 0.2s gap -> merges into 650s
    ]
    out = df._merge_close(spans, max_len=300.0)
    assert all(s.duration <= 300.0 for s in out)
    assert out[0].start == 0.0
    assert out[-1].end == 650.0
    # nothing was lost (merge absorbs the two 0.2s gaps)
    assert abs(sum(s.duration for s in out) - 650.0) < 1e-6


def test_split_then_merge_roundtrip_stays_under_cap():
    """The old order (split, then unguarded merge) re-fused the pieces."""
    span = trim_mod.Span(0.0, 1540.5)
    fmt = format_mod.get("longform")
    pieces = df._split_long(span, fmt.max_clip)
    assert len(pieces) > 1
    merged = df._merge_close(pieces, max_len=fmt.max_clip)
    assert all(s.duration <= fmt.max_clip for s in merged)
    assert abs(sum(s.duration for s in merged) - 1540.5) < 1e-6


def test_plan_longform_keeps_clips_under_max_clip():
    """Full plan_longform on a 1540.5s source where every block is kept
    wholesale (the field failure). Every resulting clip must satisfy the
    format's max_clip, and the whole source must survive."""
    fmt = format_mod.get("longform")
    fmt = format_mod.resolve_target(fmt, 1540.5)
    edl = df.plan_longform(
        media=_media(1540.5),
        transcript=_transcript(1540.5),
        llm=StubLLM(),
        fmt=fmt,
        silence=[],
        output={"aspect": "source"},
        verbose=False,
    )
    assert len(edl.clips) >= 1540.5 / fmt.max_clip
    assert all(c.duration <= fmt.max_clip + 1e-6 for c in edl.clips)
    assert all(c.duration >= fmt.min_clip - 1e-6 for c in edl.clips)
    # the whole video was retained (nothing over max_total, so no pruning)
    assert abs(edl.duration - 1540.5) < 0.5


def test_plan_longform_recap_respects_its_own_cap():
    fmt = format_mod.get("recap")
    edl = df.plan_longform(
        media=_media(1540.5),
        transcript=_transcript(1540.5),
        llm=StubLLM(),
        fmt=fmt,
        silence=[],
        output={},
        verbose=False,
    )
    assert all(c.duration <= fmt.max_clip + 1e-6 for c in edl.clips)
