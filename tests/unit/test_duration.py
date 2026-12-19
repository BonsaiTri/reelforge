"""Duration budget primitives (spec RF-02) — pure Python, offline.

Covers: frame quantization, policy validation, tolerance evaluation with the
documented one-frame upper slack, and the user-approved option list used when
a strict target cannot be met.
"""

from __future__ import annotations

import math

import pytest

from reelforge import duration as dur


# ---------------------------------------------------------------- quantization
def test_frames_for_rounds_to_nearest_frame():
    assert dur.frames_for(5.2333, 30) == 157
    assert dur.frames_for(5.25, 30) == 158  # .5 rounds to even → 158
    assert dur.frames_for(0.0, 30) == 0


def test_frames_for_rejects_invalid_input():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            dur.frames_for(bad, 30)
    with pytest.raises(ValueError):
        dur.frames_for(5.0, 0)


def test_quantize_snaps_to_frame_grid():
    assert dur.quantize(5.2333, 30) == pytest.approx(157 / 30)
    assert dur.quantize(5.2667, 30) == pytest.approx(158 / 30)


# ---------------------------------------------------------------- policy
def test_policy_defaults_and_band():
    p = dur.DurationPolicy(requested=60.0)
    assert p.mode == "strict"
    assert p.tolerance == dur.STRICT_TOLERANCE
    lo, hi = p.band()
    assert lo == pytest.approx(60.0 * (1 - dur.STRICT_TOLERANCE))
    assert hi == pytest.approx(60.0 * (1 + dur.STRICT_TOLERANCE))


def test_policy_rejects_invalid_fields():
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=0)
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=-5.0)
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=float("nan"))
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=30.0, mode="relaxed")
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=30.0, tolerance=-0.1)
    with pytest.raises(ValueError):
        dur.DurationPolicy(requested=30.0, fps=0)


def test_policy_band_lower_edge_clamps_at_zero():
    p = dur.DurationPolicy(requested=1.0, tolerance=1.5)  # half > requested
    lo, hi = p.band()
    assert lo == 0.0
    assert hi == pytest.approx(2.5)


# ---------------------------------------------------------------- evaluate
def test_evaluate_within_tolerance_exact():
    p = dur.DurationPolicy(requested=30.0, tolerance=0.05)
    r = dur.evaluate(30.0, p)
    assert r.within_tolerance
    assert r.deviation == pytest.approx(0.0)
    assert r.frames == 900


def test_evaluate_inside_band_passes():
    p = dur.DurationPolicy(requested=30.0, tolerance=0.05)
    assert dur.evaluate(31.4, p).within_tolerance   # +4.7%
    assert dur.evaluate(28.6, p).within_tolerance   # -4.7%


def test_evaluate_outside_band_fails():
    p = dur.DurationPolicy(requested=30.0, tolerance=0.05)
    assert not dur.evaluate(32.0, p).within_tolerance
    assert not dur.evaluate(28.0, p).within_tolerance
    assert dur.evaluate(32.0, p).deviation > 0


def test_evaluate_upper_edge_gets_one_frame_slack():
    """A cut landing exactly on the upper edge may round up by a frame."""
    p = dur.DurationPolicy(requested=30.0, tolerance=0.05, fps=30)
    hi = 30.0 * 1.05  # 31.5 s → 945 frames
    at_edge = (dur.frames_for(hi, 30) + 1) / 30  # one frame above the edge
    assert dur.evaluate(at_edge, p).within_tolerance


def test_evaluate_lower_edge_gets_no_slack():
    p = dur.DurationPolicy(requested=30.0, tolerance=0.05, fps=30)
    lo = 30.0 * 0.95  # 28.5 s → 855 frames
    below = (dur.frames_for(lo, 30) - 1) / 30  # one frame below the edge
    assert not dur.evaluate(below, p).within_tolerance


def test_evaluate_rejects_invalid_actual():
    p = dur.DurationPolicy(requested=30.0)
    for bad in (0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            dur.evaluate(bad, p)


def test_report_line_is_readable():
    p = dur.DurationPolicy(requested=30.0)
    line = dur.evaluate(31.0, p).line()
    assert "requested 30.00s" in line
    assert "deviation" in line


# ---------------------------------------------------------------- options
def test_impossible_options_always_lists_approvable_ways():
    opts = dur.impossible_options()
    assert len(opts) >= 3
    assert any("explicit approval" in o for o in opts)


def test_impossible_options_with_actual_leads_with_it():
    opts = dur.impossible_options(47.3)
    assert opts[0].startswith("accept the actual 47.3s")
    assert len(opts) == 4