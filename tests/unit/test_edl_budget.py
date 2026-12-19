"""Deterministic EDL budget fitting (spec RF-02) — pure Python, offline.

`fit_to_budget` must be repeatable (no randomness, no LLM), preserve source
bounds/ordering/disjointness, rebase chapter markers, and fail with an
explicit reason + user-approved options instead of silently dropping or
trimming content.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reelforge import duration as dur
from reelforge import edl as edl_mod
from reelforge.edl import Clip, Edl, Section


def _fmt(min_total: float, max_total: float):
    return SimpleNamespace(min_total=min_total, max_total=max_total)


def _edl(clips, *, mode="short", sections=()):
    return Edl(source={"duration": 100.0}, clips=tuple(clips), mode=mode,
               sections=tuple(sections))


# ---------------------------------------------------------------- validation
def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        edl_mod.fit_to_budget(_edl([Clip(0, 5)]), fmt=_fmt(5, 10),
                              source_duration=0)
    with pytest.raises(ValueError):
        edl_mod.fit_to_budget(_edl([]), fmt=_fmt(5, 10), source_duration=100)
    with pytest.raises(ValueError):
        edl_mod.fit_to_budget(_edl([Clip(5, 5)]), fmt=_fmt(5, 10),
                              source_duration=100)
    with pytest.raises(ValueError):
        edl_mod.fit_to_budget(_edl([Clip(float("nan"), 5)]), fmt=_fmt(5, 10),
                              source_duration=100)


# ---------------------------------------------------------------- no-op
def test_within_budget_is_a_no_op():
    edl = _edl([Clip(0, 30, score=1.0), Clip(40, 60, score=0.5)])
    # band [36, 54] ∩ envelope [20, 70] → total 50 sits inside → no edit
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(20, 70), source_duration=100,
                                policy=dur.DurationPolicy(requested=45.0,
                                                           tolerance=0.2))
    assert fit.ok
    assert fit.steps == ()
    assert fit.edl.clips == edl.clips
    assert fit.duration == pytest.approx(50.0)


# ---------------------------------------------------------------- over budget
def test_over_budget_drops_lowest_score_clip_when_remaining_fits():
    edl = _edl([Clip(0, 30, score=1.0), Clip(40, 60, score=0.2),
                Clip(70, 90, score=0.8)])
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(20, 70), source_duration=100,
                                policy=dur.DurationPolicy(requested=55.0,
                                                           tolerance=0.2))
    # band [44, 66]; total 80 → drop score-0.2 clip (60s left) → still > 66
    # → trim tail clip to reach 66.
    assert fit.ok
    assert any("drop clip" in s for s in fit.steps)
    assert fit.duration <= 66.0 + 1e-6
    assert fit.duration >= 44.0 - 1e-6


def test_over_budget_trims_from_tail_backwards_respecting_floor():
    # single clip: cannot drop, must trim; floor for short mode is min(1,1)=1s
    edl = _edl([Clip(0, 50, score=1.0)])
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(10, 20), source_duration=100)
    assert fit.ok
    assert any("trim" in s for s in fit.steps)
    assert len(fit.edl.clips) == 1
    assert fit.edl.clips[0].duration >= 1.0
    assert fit.duration == pytest.approx(20.0)


def test_trim_never_goes_below_floor_and_fails_when_stuck():
    # two clips at the 1s floor (short mode min_clip=1): dropping either
    # leaves 1s < lo=1.5, trimming has no room → clean failure, not a
    # silent floor violation.
    edl = _edl([Clip(0, 1, score=0.1), Clip(10, 11, score=0.2)])
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(1.5, 1.8), source_duration=100)
    assert not fit.ok
    assert "floor" in fit.reason
    assert fit.options  # user-approved ways forward are always offered


# ---------------------------------------------------------------- under budget
def test_under_budget_extends_tail_into_free_source_time():
    edl = _edl([Clip(10, 20, score=1.0)])  # 10s
    # tolerance 0 → band collapses to exactly the requested 35s
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(30, 60), source_duration=100,
                                policy=dur.DurationPolicy(requested=35.0,
                                                           tolerance=0.0))
    assert fit.ok
    assert any("extend tail" in s for s in fit.steps)
    assert fit.edl.clips[-1].end <= 100.0
    assert fit.duration == pytest.approx(35.0)


def test_under_budget_extends_head_start_when_tail_exhausted():
    # tail clip already ends at source end (room=0) → head start moves back
    edl = _edl([Clip(5, 13, score=1.0), Clip(80, 100, score=0.5)])  # 28s
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(30, 60), source_duration=100)
    assert fit.ok
    assert any("extend head" in s for s in fit.steps)
    assert fit.edl.clips[0].start >= 0.0
    assert fit.duration == pytest.approx(30.0)


def test_under_budget_fails_when_source_cannot_reach():
    edl = _edl([Clip(0, 10, score=1.0)])  # 10s, source exhausted at 10
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(40, 60), source_duration=10)
    assert not fit.ok
    assert "source cannot reach" in fit.reason
    assert fit.options


# ---------------------------------------------------------------- strict band
def test_strict_band_incompatible_with_envelope_fails_cleanly():
    # target 10 ±5% → [9.5, 10.5]; envelope floor 12 → lo > hi → impossible
    edl = _edl([Clip(0, 20, score=1.0)])
    fit = edl_mod.fit_to_budget(
        edl, fmt=_fmt(12, 30), source_duration=100,
        policy=dur.DurationPolicy(requested=10.0),
    )
    assert not fit.ok
    assert "incompatible" in fit.reason
    assert len(fit.options) >= 3


def test_strict_band_intersects_envelope():
    # target 20 ±10% → [18, 22]; envelope [12, 30] → window [18, 22]
    edl = _edl([Clip(0, 25, score=1.0)])  # 25s > 22 → trim to 22
    fit = edl_mod.fit_to_budget(
        edl, fmt=_fmt(12, 30), source_duration=100,
        policy=dur.DurationPolicy(requested=20.0, tolerance=0.10),
    )
    assert fit.ok
    assert fit.duration == pytest.approx(22.0)


# ---------------------------------------------------------------- invariants
def test_output_preserves_order_bounds_and_disjointness():
    # total 55 > hi=50, but dropping either clip would land below lo=45
    # → forced trim, so two clips survive and disjointness is checkable
    edl = _edl([Clip(0, 30, score=0.9), Clip(35, 60, score=0.1)])
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(45, 50), source_duration=100)
    assert fit.ok
    clips = fit.edl.clips
    assert len(clips) == 2
    for a, b in zip(clips, clips[1:], strict=False):
        assert a.end <= b.start  # ordering + disjoint
    for c in clips:
        assert 0.0 <= c.start < c.end <= 100.0
        assert c.duration >= 1.0 - 1e-9  # floor respected
    assert fit.duration == pytest.approx(50.0)


def test_sections_rebased_monotonically_and_in_range():
    edl = _edl(
        [Clip(0, 30, score=0.9), Clip(35, 60, score=0.1)],
        sections=(Section("intro", 5.0), Section("middle", 40.0),
                  Section("outro", 80.0)),
    )
    fit = edl_mod.fit_to_budget(edl, fmt=_fmt(45, 50), source_duration=100)
    assert fit.ok
    secs = fit.edl.sections
    assert len(secs) == 3
    ats = [s.at for s in secs]
    assert ats == sorted(ats)
    assert all(0.0 <= at <= fit.duration + 1e-6 for at in ats)


def test_fit_is_deterministic():
    edl = _edl([Clip(0, 30, score=0.9), Clip(35, 60, score=0.1)])
    a = edl_mod.fit_to_budget(edl, fmt=_fmt(45, 50), source_duration=100)
    b = edl_mod.fit_to_budget(edl, fmt=_fmt(45, 50), source_duration=100)
    assert a.steps == b.steps
    assert a.edl.clips == b.edl.clips
    assert a.duration == b.duration


def test_fit_never_mutates_input_edl():
    edl = _edl([Clip(0, 30, score=0.9), Clip(35, 60, score=0.1)])
    before = edl.clips
    edl_mod.fit_to_budget(edl, fmt=_fmt(45, 50), source_duration=100)
    assert edl.clips == before
