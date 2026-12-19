"""Deterministic duration policy — spec RF-02.

Separates the REQUESTED duration (seconds, from the user or the format) from
the ACTUAL duration (what the EDL plan or the rendered file really is), with an
explicit mode, tolerance and integer-frame quantization at the output frame
rate.

Design rules (documented policy):

- All tolerance comparisons happen in INTEGER FRAME space at the output frame
  rate. A renderer can only emit whole frames, so comparing raw floats against
  a second-space window would either reject compliant renders (container
  rounding) or accept truncated ones. Frame counting is exact rational
  arithmetic — no cumulative floating-point drift.
- Frame quantization slack: the upper window edge gains ONE frame, because a
  cut targeted at the edge may round up by a final partial frame. The lower
  edge gets no slack (truncation below the window is a real miss).
- ``strict`` mode is the shipped-output gate (generated shorts, ±5% proposed
  tolerance); ``flexible`` mode reports deviation without failing.
- An impossible target (source shorter than the request, or a request outside
  the format envelope) is never silently "fixed": it fails with an explicit
  reason and the user-approved options.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Proposed tolerance for strict generated shorts (spec RF-02): ±5%.
STRICT_TOLERANCE = 0.05

MODES = ("strict", "flexible")


@dataclass(frozen=True)
class DurationPolicy:
    """What the user/format asked for, and how strictly it is enforced."""

    requested: float          # seconds, must be finite and > 0
    mode: str = "strict"      # "strict" | "flexible"
    tolerance: float = STRICT_TOLERANCE  # relative, e.g. 0.05 = ±5%
    fps: float = 30.0         # output frame rate used for quantization

    def __post_init__(self) -> None:
        if not math.isfinite(self.requested) or self.requested <= 0:
            raise ValueError(
                f"requested duration must be finite and positive, got {self.requested!r}"
            )
        if self.mode not in MODES:
            raise ValueError(f"duration mode must be one of {MODES}, got {self.mode!r}")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError(f"tolerance must be finite and >= 0, got {self.tolerance!r}")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError(f"fps must be finite and positive, got {self.fps!r}")

    def band(self) -> tuple[float, float]:
        """Allowed output-duration window in seconds (raw, pre-quantization)."""
        half = self.tolerance * self.requested
        return (max(0.0, self.requested - half), self.requested + half)


def frames_for(seconds: float, fps: float) -> int:
    """Integer frame count for a duration at `fps` (nearest frame).

    Raises ValueError on non-finite/negative input — callers must validate
    before reaching the timeline boundary.
    """
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"duration must be finite and >= 0, got {seconds!r}")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be finite and positive, got {fps!r}")
    return int(round(seconds * fps))


def quantize(seconds: float, fps: float) -> float:
    """Snap a duration to the output frame grid (the timeline boundary)."""
    return frames_for(seconds, fps) / fps


@dataclass(frozen=True)
class DurationReport:
    requested: float
    actual: float
    frames: int
    deviation: float          # signed relative deviation, (actual-requested)/requested
    within_tolerance: bool
    mode: str
    tolerance: float

    def line(self) -> str:
        lo, hi = (max(0.0, self.requested * (1 - self.tolerance)),
                  self.requested * (1 + self.tolerance))
        return (
            f"requested {self.requested:.2f}s, actual {self.actual:.2f}s "
            f"({self.frames} frames), deviation {self.deviation:+.2%}, "
            f"window [{lo:.2f}-{hi:.2f}]s, within tolerance: {self.within_tolerance}"
        )


def evaluate(actual: float, policy: DurationPolicy) -> DurationReport:
    """Compare an actual duration against a policy, in integer frame space.

    The upper window edge gains one frame of quantization slack (a cut at the
    edge may round up by a final partial frame); the lower edge gets none.
    """
    # DurationPolicy validates its own fields at construction (__post_init__).
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError(f"actual duration must be finite and positive, got {actual!r}")
    frames = frames_for(actual, policy.fps)
    lo, hi = policy.band()
    q_lo = frames_for(lo, policy.fps)
    q_hi = frames_for(hi, policy.fps) + 1  # quantization slack, documented above
    within = q_lo <= frames <= q_hi
    deviation = (actual - policy.requested) / policy.requested
    return DurationReport(
        requested=policy.requested,
        actual=actual,
        frames=frames,
        deviation=deviation,
        within_tolerance=within,
        mode=policy.mode,
        tolerance=policy.tolerance,
    )


def impossible_options(actual: float | None = None) -> tuple[str, ...]:
    """Explicit user-approved ways forward when a strict target cannot be met.

    ReelForge never auto-trims user narration or silently ships a different
    length: the choice belongs to the user.
    """
    opts = [
        "ship at the achieved duration instead (explicit approval)",
        "approve shortening the content to meet the target",
        "provide a longer source so the target is reachable",
    ]
    if actual is not None:
        opts.insert(0, f"accept the actual {actual:.1f}s runtime with flexible duration")
    return tuple(opts)
