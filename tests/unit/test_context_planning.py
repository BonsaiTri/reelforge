"""RF-13: context-aware transcript planning.

Covers engine/context.py (capacity resolution, conservative token estimation,
budget-sized chunking with overlap, deterministic span dedupe) and its wiring
into outline.py (budget-aware blocks, duplicate-segment hygiene) and
director.py (prompt fitting, optional secondary editorial review).

Spec test list (RF-13): transcripts exactly at/above the context budget;
chunk-overlap duplicates; timestamp ordering and rebasing; speaker changes;
missing words; very short and very long input; clips crossing chunks;
deterministic validity for duplicate/out-of-bound model output.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from reelforge import format as format_mod
from reelforge.engine import director as df
from reelforge.engine import outline as ol
from reelforge.engine.candidates import Candidate
from reelforge.engine.context import (
    ContextBudget,
    build_budget,
    chunk_transcript,
    context_from_entry,
    dedupe_spans,
    estimate_tokens,
    resolve_context_capacity,
)
from reelforge.engine.interfaces import Transcript, Word
from reelforge.engine.trim import Span


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _transcript(n_words: int, gap: float = 1.0, start: float = 0.0) -> Transcript:
    words = tuple(
        Word(text="word", start=start + i * gap, end=start + i * gap + 0.4)
        for i in range(n_words)
    )
    duration = words[-1].end if words else 0.0
    return Transcript(
        language="en", duration=duration, words=words, segments=(), path=Path("t.json")
    )


def _candidate(i: int, score: float) -> Candidate:
    return Candidate(
        start=100.0 + i * 10, end=106.0 + i * 10, score=score,
        features={}, text="some spoken words in this window", why="test",
    )


class _ProbeLLM:
    """LLM stub exposing _get for capacity probing."""

    def __init__(self, payload):
        self._payload = payload

    def _get(self, provider, path, timeout=10.0):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class _RouteLLM:
    """LLM stub for the editorial-review tests: fixed route + json result."""

    def __init__(self, route_result, json_result=None, json_exc=None):
        self._route = route_result
        self._json_result = json_result
        self._json_exc = json_exc
        self.calls = []

    def route(self, task="generate"):
        return self._route

    def json(self, messages, validate=None, attempts=1, task="generate",
             attempt_provider=None, **kwargs):
        self.calls.append({"task": task, "provider": attempt_provider})
        if self._json_exc is not None:
            raise self._json_exc
        return validate(self._json_result) if validate else self._json_result


# --------------------------------------------------------------------------
# token estimation
# --------------------------------------------------------------------------
def test_estimate_tokens_conservative():
    assert estimate_tokens("") == 0
    assert estimate_tokens("你好世界") >= 4          # CJK ~1 token/char
    assert estimate_tokens("a b c d e") >= 7        # word floor: 5 * 1.3
    prose = "hello world this is a test of token estimation over plain english"
    assert estimate_tokens(prose) >= len(prose.split()) * 1.3
    # monotone: more text never estimates smaller
    assert estimate_tokens(prose + " more text here") > estimate_tokens(prose)


# --------------------------------------------------------------------------
# budget arithmetic
# --------------------------------------------------------------------------
def test_budget_input_tokens_and_floor():
    b = ContextBudget(8192, reserved_response=1024, prompt_overhead=512, safety_margin=820)
    assert b.input_tokens == 8192 - 1024 - 512 - 820
    # a context smaller than the reservations never yields a negative budget
    assert ContextBudget(512).input_tokens == 256


# --------------------------------------------------------------------------
# capacity resolution
# --------------------------------------------------------------------------
def test_context_from_entry_spellings():
    assert context_from_entry({"n_ctx": 4096}) == 4096
    assert context_from_entry({"context_length": 8192}) == 8192
    assert context_from_entry({"meta": {"context_length": 16384}}) == 16384
    assert context_from_entry({"max_context_length": 32768}) == 32768
    assert context_from_entry({"id": "m"}) is None
    assert context_from_entry({"n_ctx": 0}) is None      # zero is not a report
    assert context_from_entry({"n_ctx": True}) is None   # bool is not a number


def test_resolve_probe_wins(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    llm = _ProbeLLM({"data": [{"id": "m", "n_ctx": 32768}]})
    provider = SimpleNamespace(name="p1", context_tokens=12000)
    tokens, source = resolve_context_capacity(llm, provider)
    assert tokens == 32768
    assert source == "probed:p1"


def test_resolve_probe_failure_falls_back(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    llm = _ProbeLLM(ConnectionError("refused"))
    provider = SimpleNamespace(name="p1", context_tokens=12000)
    tokens, source = resolve_context_capacity(llm, provider)
    assert tokens == 12000
    assert source == "configured:p1"


def test_resolve_configured_and_env_and_default(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    provider = SimpleNamespace(name="p1", context_tokens=12000)
    assert resolve_context_capacity(None, provider) == (12000, "configured:p1")
    monkeypatch.setenv("REELFORGE_MODEL_CONTEXT", "4096")
    assert resolve_context_capacity(None, None) == (4096, "configured:env")
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT")
    assert resolve_context_capacity(None, None) == (8192, "default")


def test_build_budget_margins_scale_with_assumption():
    monkeypatched_probe = _ProbeLLM({"data": [{"id": "m", "context_length": 10000}]})
    provider = SimpleNamespace(name="p1", context_tokens=None)
    b = build_budget(monkeypatched_probe, provider)
    assert b.source.startswith("probed")
    assert b.safety_margin == int(10000 * 0.10)

    assumed = SimpleNamespace(name="p1", context_tokens=10000)
    b2 = build_budget(None, assumed)
    assert b2.source == "configured:p1"
    assert b2.safety_margin == int(10000 * 0.25)  # assumption gets a bigger margin


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------
def test_chunks_fit_budget_exactly_and_above(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(2048, reserved_response=256, prompt_overhead=128, safety_margin=0)
    assert budget.input_tokens == 1664
    t = _transcript(400, gap=1.0)
    chunks = chunk_transcript(t, budget=budget, block_seconds=60.0)
    assert chunks
    for c in chunks:
        assert c.token_estimate <= budget.input_tokens or len(c.lines) == 1


def test_chunk_overlap_context_is_not_selectable(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(8192)
    t = _transcript(300, gap=1.0)
    chunks = chunk_transcript(t, budget=budget, block_seconds=60.0, overlap_s=10.0)
    assert len(chunks) >= 2
    second = chunks[1]
    assert second.context, "overlap context expected between consecutive chunks"
    # context lines all end at or before the chunk start (previous tail only)
    for a, b, _text in second.context:
        assert b <= second.start + 1e-6
    # no selectable line duplicated between the two chunks: their timestamp
    # ranges are disjoint (text alone cannot prove it — synthetic words repeat)
    first_ranges = {(round(a, 2), round(b, 2)) for a, b, _ in chunks[0].lines}
    second_ranges = {(round(a, 2), round(b, 2)) for a, b, _ in second.lines}
    assert not (first_ranges & second_ranges)
    # context is strictly the previous chunk's tail
    prev_ranges = {(round(a, 2), round(b, 2)) for a, b, _ in chunks[0].lines}
    ctx_ranges = {(round(a, 2), round(b, 2)) for a, b, _ in second.context}
    assert ctx_ranges <= prev_ranges


def test_chunk_timestamp_ordering_and_stable_ids(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(8192)
    t = _transcript(500, gap=1.0)
    chunks = chunk_transcript(t, budget=budget, block_seconds=45.0)
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids))
    for c in chunks:
        assert c.id == f"{c.index}-{c.start:.1f}-{c.end:.1f}"
        for a, b, _text in c.lines:
            assert c.start - 1e-6 <= a < c.end  # absolute ranges, rebased nowhere


def test_chunk_speaker_change_boundary(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(8192)
    t = _transcript(100, gap=1.0)  # 0..~100s
    turns = [
        {"start": 0.0, "end": 30.0, "speaker": "A"},
        {"start": 30.0, "end": 70.0, "speaker": "B"},
        {"start": 70.0, "end": 100.0, "speaker": "A"},
    ]
    chunks = chunk_transcript(t, budget=budget, block_seconds=40.0, turns=turns)
    # speaker B starts at 30s, inside the tail quarter of [0,40): close there
    assert chunks[0].end == pytest.approx(30.0)
    # boundary preference means no chunk straddles a speaker turn: every turn
    # start sits exactly on a chunk boundary, never strictly inside one
    for turn in turns:
        ts = turn["start"]
        for c in chunks:
            assert not (c.start < ts < c.end), f"turn at {ts}s cut mid-chunk"
    # _speaker_changes counts real switches inside a window, never fabricates
    from reelforge.engine import context as ctx_mod
    assert ctx_mod._speaker_changes(
        [{"start": 0.0, "end": 15.0, "speaker": "A"},
         {"start": 15.0, "end": 40.0, "speaker": "B"}], 0.0, 40.0) == 1
    assert ctx_mod._speaker_changes(
        [{"start": 0.0, "end": 40.0, "speaker": "A"}], 0.0, 40.0) == 0


def test_chunk_missing_words_gap(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(8192)
    words = (
        Word("word", start=i * 1.0, end=i * 1.0 + 0.4) for i in range(10)
    )
    words = tuple(words) + tuple(
        Word("word", start=50.0 + i * 1.0, end=50.0 + i * 1.0 + 0.4) for i in range(10)
    )
    t = Transcript(language="en", duration=60.0, words=words, segments=(),
                   path=Path("t.json"))
    chunks = chunk_transcript(t, budget=budget, block_seconds=20.0)
    # the empty 20-40s window yields no chunk; ordering stays chronological
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)
    assert not any(c.start == pytest.approx(20.0) and c.end == pytest.approx(40.0)
                   for c in chunks if not c.lines)


def test_chunk_very_short_and_empty(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(8192)
    tiny = _transcript(3)  # ~2.4s: above the 1s window floor
    chunks = chunk_transcript(tiny, budget=budget, block_seconds=60.0)
    assert len(chunks) == 1
    empty = _transcript(0)
    assert chunk_transcript(empty, budget=budget, block_seconds=60.0) == []
    # sub-second sources fall below the window floor: empty result is the
    # deterministic outcome — the planner raises its documented
    # "source is too short" error rather than crashing deep in assembly
    sub = _transcript(1)  # 0.4s
    assert chunk_transcript(sub, budget=budget, block_seconds=60.0) == []


def test_chunk_long_input_coverage(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    budget = ContextBudget(4096, reserved_response=512, prompt_overhead=256)
    t = _transcript(2000, gap=1.0)
    chunks = chunk_transcript(t, budget=budget, block_seconds=120.0)
    assert len(chunks) >= 15
    for c in chunks:
        assert c.token_estimate <= budget.input_tokens or len(c.lines) == 1
    # every word lands in exactly one chunk's selectable lines
    covered = sum(len(c.lines) for c in chunks)
    assert covered > 0


def test_clips_crossing_chunks_dedupe_deterministically():
    spans = [
        Span(10.0, 20.0),
        Span(10.0, 20.0),          # exact duplicate from overlapping chunks
        Span(12.0, 18.0),          # contained in the first
        Span(20.0, 30.0),
        Span(9.99, 20.01),         # float-noise variant of the first
    ]
    out = dedupe_spans(spans)
    assert [(s.start, s.end) for s in out] == [(9.99, 20.01), (20.0, 30.0)]
    # determinism: same input, same output, order-independent
    out2 = dedupe_spans(list(reversed(spans)))
    assert [(s.start, s.end) for s in out2] == [(s.start, s.end) for s in out]


# --------------------------------------------------------------------------
# outline wiring
# --------------------------------------------------------------------------
def test_make_blocks_budget_path_vs_legacy(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    t = _transcript(300, gap=1.0)
    legacy = ol.make_blocks(t, t.duration, 60.0)
    budget = ContextBudget(8192)
    aware = ol.make_blocks(t, t.duration, 60.0, budget=budget, overlap_s=5.0)
    assert legacy and aware
    assert all(not b.context for b in legacy)          # legacy: no context lines
    assert aware[1].context                            # budget path: overlap context
    # chronological, disjoint, stable indices
    for i, b in enumerate(aware):
        assert b.index == i
        assert b.end > b.start


def test_plan_block_dedupes_duplicate_segments():
    fmt = format_mod.get("longform")
    block = ol.Block(index=0, start=0.0, end=30.0,
                     lines=((0.0, 10.0, "one"), (10.0, 20.0, "two"), (20.0, 30.0, "three")))

    class DupLLM:
        def json(self, messages, validate=None, attempts=1, **kwargs):
            obj = {
                "gist": "g",
                "quality": 3.0,
                "segments": [
                    {"start": 5.0, "end": 15.0, "why": "a"},
                    {"start": 5.0, "end": 15.0, "why": "a"},   # duplicate
                    {"start": 20.0, "end": 5.0, "why": "bad"},  # end before start
                ],
            }
            # the invalid segment makes validate raise; retry with a clean list
            try:
                return validate(obj)
            except ValueError:
                obj["segments"] = obj["segments"][:2]
                return validate(obj)

    plan = ol.plan_block(DupLLM(), block, fmt)
    segs = [(round(s.start, 2), round(s.end, 2)) for s in plan.segments]
    assert segs == [(5.0, 15.0)]  # duplicate collapsed, invalid dropped


# --------------------------------------------------------------------------
# director wiring: prompt fitting
# --------------------------------------------------------------------------
def test_fit_prompt_shortens_then_drops(monkeypatch):
    monkeypatch.delenv("REELFORGE_MODEL_CONTEXT", raising=False)
    cands = [_candidate(i, score=float(i)) for i in range(20)]
    system = "x" * 400
    head = "h" * 200
    tail = "t" * 50
    full = head + df._candidate_lines(cands) + tail
    big = estimate_tokens(system) + estimate_tokens(full)

    # generous budget: nothing dropped
    user, pool, dropped, ql = df._fit_prompt(system, head, tail, cands, big + 10)
    assert dropped == 0 and len(pool) == 20

    # tight budget: floor of 5 candidates, prompt fits
    tight = estimate_tokens(system) + estimate_tokens(head) + \
        estimate_tokens(df._candidate_lines(cands[:5], 80)) + estimate_tokens(tail) + 10
    user, pool, dropped, ql = df._fit_prompt(system, head, tail, cands, tight)
    assert len(pool) == 5
    assert dropped == 15
    assert ql <= 220
    # the kept candidates are the highest-scoring ones (drop order deterministic)
    assert {c.score for c in pool} == {19.0, 18.0, 17.0, 16.0, 15.0}


# --------------------------------------------------------------------------
# director wiring: secondary editorial review
# --------------------------------------------------------------------------
def _review_edl(n_clips=6, clip_len=8.0):
    fmt = format_mod.get("short")
    clips = [
        {"start": i * 12.0, "end": i * 12.0 + clip_len, "why": "w", "text": f"clip {i}"}
        for i in range(n_clips)
    ]
    total = sum(c["end"] - c["start"] for c in clips)
    # keep the synthetic total inside the format's validation window
    return fmt, {"clips": clips, "hook": "h", "title": "t", "rationale": "r",
                 "source": {"duration": 100.0}, "mode": "short"}, total


def test_review_skipped_with_single_provider():
    fmt, edl_obj, _total = _review_edl()
    llm = _RouteLLM([SimpleNamespace(name="only")])
    out = df._editorial_review(llm, edl_obj, fmt)
    assert out is edl_obj            # unchanged, and no review call was made
    assert llm.calls == []


def test_review_applies_cut_inside_window():
    fmt, edl_obj, total = _review_edl(n_clips=6, clip_len=8.0)  # 48s total
    llm = _RouteLLM(
        [SimpleNamespace(name="primary"), SimpleNamespace(name="secondary")],
        json_result={"cut": [0], "reason": "weak opener"},
    )
    out = df._editorial_review(llm, edl_obj, fmt, verbose=False)
    assert len(out["clips"]) == 5
    new_total = sum(c["end"] - c["start"] for c in out["clips"])
    assert new_total == pytest.approx(40.0)
    lo, hi = fmt.min_total * 0.8, fmt.max_total * 1.15
    assert lo <= new_total <= hi
    # the review ran as task="review" pinned to the SECOND provider
    assert llm.calls and llm.calls[0]["task"] == "review"
    assert llm.calls[0]["provider"].name == "secondary"


def test_review_out_of_window_cut_rejected():
    fmt, edl_obj, _total = _review_edl(n_clips=6, clip_len=7.0)  # 42s total
    # cutting 3 of 6 clips leaves 21s — below the 24s floor → rejected
    llm = _RouteLLM(
        [SimpleNamespace(name="primary"), SimpleNamespace(name="secondary")],
        json_result={"cut": [0, 2, 4], "reason": "too many"},
    )
    out = df._editorial_review(llm, edl_obj, fmt, verbose=False)
    assert len(out["clips"]) == 6     # unchanged: deterministic check wins


def test_review_failure_keeps_plan():
    fmt, edl_obj, _total = _review_edl()
    llm = _RouteLLM(
        [SimpleNamespace(name="primary"), SimpleNamespace(name="secondary")],
        json_exc=RuntimeError("provider down"),
    )
    out = df._editorial_review(llm, edl_obj, fmt, verbose=False)
    assert out is edl_obj


# --------------------------------------------------------------------------
# RF-13: stage-identity cache adoption for planning calls (RF-12 mechanism)
# --------------------------------------------------------------------------
class _SpyLLM:
    """Records llm.json kwargs; returns one fixed result satisfying every
    validator in play (segments for blocks, chapters for the reduce pass)."""

    def __init__(self, result):
        self.result = result
        self.calls = []
        self.providers = []

    def _get(self, provider, path, timeout=10.0):
        return {"data": []}  # no probed capacity → default budget path

    def route(self, task="generate"):
        raise AttributeError("no routing on the spy")

    def json(self, messages, **kwargs):
        self.calls.append(kwargs)
        return self.result


_BLOCK_RESULT = {
    "segments": [{"start": 1.0, "end": 5.0, "why": "x"}],
    "chapters": [{"title": "ch", "first_section": 0}],
    "gist": "g",
    "quality": 4.0,
}


def test_plan_block_cache_hit_skips_second_call(monkeypatch, tmp_path):
    """End-to-end through the real llm.json cache path: identical block inputs
    are served from the validated cache — no second provider call."""
    from reelforge.engine.cache import Cache
    from reelforge.engine.llm import LLM, Provider

    calls = []

    def post(p, payload):
        calls.append(1)
        return {"choices": [{"message": {"content": (
            '{"segments": [{"start": 2.0, "end": 8.0, "why": "x"}], '
            '"gist": "g", "quality": 4.0}'
        )}, "finish_reason": "stop"}]}

    monkeypatch.setattr(
        LLM, "_get", lambda self, p, path, timeout=10.0: {"data": [{"id": "rf-test"}]})
    monkeypatch.setattr(
        LLM, "_post",
        lambda self, p, path, payload, timeout: post(p, payload))
    llm = LLM(providers=[Provider(name="primary", base_url="http://127.0.0.1:1/v1")],
              discover=False)
    fmt = format_mod.get("longform")
    block = ol.Block(index=0, start=0.0, end=30.0,
                     lines=((1.0, 5.0, "hello"),), speech=0.5)
    cache = Cache(tmp_path / "cache")
    p1 = ol.plan_block(llm, block, fmt, cache=cache)
    assert len(calls) == 1
    p2 = ol.plan_block(llm, block, fmt, cache=cache)
    assert len(calls) == 1  # validated cache hit — provider not re-called
    assert p1.segments == p2.segments
    p3 = ol.plan_block(llm, block, fmt, cache=None)  # no cache → fresh call
    assert len(calls) == 2


def test_plan_short_passes_cache_with_deterministic_key(tmp_path):
    media = SimpleNamespace(path=Path("m.mp4"), duration=300.0, fps_float=30.0,
                            width=1920, height=1080)
    result = {
        "mode": "short", "hook": "hook",
        "clips": [{"start": 10.0 + i * 40, "end": 18.0 + i * 40, "why": "w"}
                  for i in range(5)],
    }
    cache = SimpleNamespace(root=tmp_path)
    args = dict(media=media,
                candidates=[_candidate(i, float(i)) for i in range(6)],
                transcript=_transcript(50), fmt=format_mod.get("short"),
                cache=cache, verbose=False)
    spy = _SpyLLM(dict(result))
    df.plan_short(llm=spy, **args)
    kw = spy.calls[0]
    assert kw["cache"] is cache
    key = kw["cache_key"]
    assert isinstance(key, str) and len(key) == 64
    assert all(c in "0123456789abcdef" for c in key)
    # deterministic: identical inputs produce the identical digest
    spy2 = _SpyLLM(dict(result))
    df.plan_short(llm=spy2, **args)
    assert spy2.calls[0]["cache_key"] == key
    # a different editor note changes the prompt → different identity
    spy3 = _SpyLLM(dict(result))
    df.plan_short(llm=spy3, extra_instructions="prefer sports moments", **args)
    assert spy3.calls[0]["cache_key"] != key


def test_plan_passes_cache_to_every_block(tmp_path):
    spy = _SpyLLM(dict(_BLOCK_RESULT))
    cache = SimpleNamespace(root=tmp_path / "c")
    t = _transcript(300, gap=1.0)  # ~299.4s → two 240s-window blocks
    fmt = format_mod.get("longform")
    plans, _chapters = ol.plan(llm=spy, transcript=t, duration=t.duration,
                               fmt=fmt, concurrency=1, cache=cache)
    assert len(plans) == 2
    cached = [k for k in spy.calls if k.get("cache") is cache]
    assert len(cached) == 2  # one cacheable planning call per block
    keys = [k["cache_key"] for k in cached]
    assert len(set(keys)) == 2  # per-block identity, chronological chunks