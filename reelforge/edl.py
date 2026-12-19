"""The Edit Decision List — the contract between the LLM and the renderer.

The LLM only ever produces this. It is validated before a single frame is decoded,
because a plausible-but-wrong timeline caught here costs milliseconds, and caught
after a 1080p render costs minutes.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

MAX_CLIP = 45.0
MIN_CLIP = 1.0


def _limits_for(mode: str) -> tuple[float, float]:
    """Clip limits depend on the edit format: a long-form clip may run minutes."""
    try:
        from .format import FORMATS

        fmt = FORMATS.get(mode)
        if fmt:
            return fmt.min_clip, fmt.max_clip
    except ImportError:  # pragma: no cover
        pass
    return MIN_CLIP, MAX_CLIP


@dataclass(frozen=True)
class Clip:
    start: float
    end: float
    why: str = ""
    score: float = 0.0
    text: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(frozen=True)
class Section:
    """A titled chapter marker, positioned in the FINAL timeline."""
    title: str
    at: float
    duration: float = 3.0


@dataclass(frozen=True)
class Edl:
    source: dict
    clips: tuple[Clip, ...]
    output: dict = field(default_factory=dict)
    hook: str = ""
    title: str = ""
    rationale: str = ""
    mode: str = "short"
    sections: tuple[Section, ...] = ()

    @property
    def duration(self) -> float:
        return sum(c.duration for c in self.clips)

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, indent=2)

    def save(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        # Atomic write: a crash mid-save must not leave a truncated JSON that
        # Edl.load later chokes on (matches Cache.write_atomic_text).
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(self.to_json())
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: str | Path) -> Edl:
        return from_obj(json.loads(Path(path).expanduser().read_text()))


def from_obj(obj: dict, *, mode: str | None = None) -> Edl:
    """Validate a dict (usually LLM output) into an Edl. Raises ValueError.

    Clip limits are taken from the edit format named by `mode`, so loading a
    long-form EDL back off disk does not trip over short-form assumptions.
    """
    if not isinstance(obj, dict):
        raise ValueError(f"EDL must be an object, got {type(obj).__name__}")

    min_clip, max_clip = _limits_for(mode or str(obj.get("mode") or "short"))

    raw_clips = obj.get("clips")
    if not isinstance(raw_clips, list) or not raw_clips:
        raise ValueError("EDL needs a non-empty 'clips' array")

    source = obj.get("source") or {}
    src_duration = float(source.get("duration") or 0.0)

    clips: list[Clip] = []
    for i, c in enumerate(raw_clips):
        if not isinstance(c, dict):
            raise ValueError(f"clip {i} is not an object")
        try:
            start = float(c["start"])
            end = float(c["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"clip {i} needs numeric 'start' and 'end' ({exc})") from exc
        if end <= start:
            raise ValueError(f"clip {i}: end ({end}) must be after start ({start})")
        if start < 0:
            raise ValueError(f"clip {i}: start ({start}) is negative")
        if src_duration and end > src_duration + 0.5:
            raise ValueError(
                f"clip {i}: end ({end:.2f}s) is past the end of the source ({src_duration:.2f}s)"
            )
        # The planner may keep clips as short as 1.0 s after silence trimming
        # (director.plan_longform filters at min(fmt.min_clip, 1.0)), so the
        # validation must match that floor or valid plans are rejected.
        dur = end - start
        floor = min(min_clip, 1.0)
        if dur < floor:
            raise ValueError(f"clip {i}: {dur:.2f}s is shorter than the {floor:g}s minimum")
        if dur > max_clip:
            raise ValueError(f"clip {i}: {dur:.1f}s is longer than the {max_clip:g}s maximum")
        clips.append(
            Clip(
                start=round(start, 3),
                end=round(end, 3),
                why=str(c.get("why") or "")[:400],
                score=float(c.get("score") or 0.0),
                text=str(c.get("text") or ""),
            )
        )

    sections: list[Section] = []
    total = sum(c.duration for c in clips)
    for i, s in enumerate(obj.get("sections") or []):
        if not isinstance(s, dict) or not s.get("title"):
            raise ValueError(f"section {i} needs a 'title'")
        at = float(s.get("at") or 0.0)
        if at < 0 or (total and at > total + 0.5):
            raise ValueError(
                f"section {i} ({s['title']!r}) is at {at:.2f}s but the edit is only {total:.2f}s long"
            )
        sections.append(
            Section(str(s["title"])[:90], round(at, 3), float(s.get("duration") or 3.0))
        )
    if sections and [s.at for s in sections] != sorted(s.at for s in sections):
        raise ValueError("sections must be in increasing timeline order")

    # Order matters for the edit, so we do not sort -- but overlaps are nonsense.
    ordered = sorted(clips, key=lambda c: c.start)
    for a, b in zip(ordered, ordered[1:], strict=False):
        if b.start < a.end - 0.01:
            raise ValueError(
                f"clips overlap: [{a.start:.2f}-{a.end:.2f}] and [{b.start:.2f}-{b.end:.2f}]"
            )

    # Source-ordered formats (recap, longform) render chronologically. A
    # non-chronological clip list is a plausible-but-wrong LLM edit, so reject
    # it here -- before a render -- rather than letting it play out of order.
    mode_eff = mode or str(obj.get("mode") or "short")
    try:
        from .format import FORMATS

        fmt = FORMATS.get(mode_eff)
        if fmt is not None and fmt.ordering == "source":
            starts = [c.start for c in clips]
            if starts != sorted(starts):
                raise ValueError("clips must be in source (chronological) order for this format")
    except ImportError:  # pragma: no cover
        pass

    return Edl(
        source=source,
        clips=tuple(clips),
        output=obj.get("output") or {},
        hook=str(obj.get("hook") or ""),
        title=str(obj.get("title") or ""),
        rationale=str(obj.get("rationale") or ""),
        mode=str(obj.get("mode") or "short"),
        sections=tuple(sections),
    )


# ------------------------------------------------------------- budget fitting

@dataclass(frozen=True)
class FitResult:
    """Outcome of `fit_to_budget`: the repaired EDL (or None) plus an audit trail.

    `ok=False` means the target is unreachable within the documented policy;
    `reason` says exactly why and `options` lists the user-approved ways
    forward. Nothing is ever silently dropped or trimmed.
    """

    edl: Edl | None
    ok: bool
    steps: tuple[str, ...] = ()
    reason: str = ""
    options: tuple[str, ...] = ()

    @property
    def duration(self) -> float:
        return self.edl.duration if self.edl is not None else 0.0


def _cumulative(clips: list[Clip]) -> list[float]:
    """Prefix sums of clip durations — the final-timeline boundaries."""
    out = [0.0]
    for c in clips:
        out.append(out[-1] + c.duration)
    return out


def _rebase_sections(old_clips: list[Clip], new_clips: list[Clip],
                     sections: tuple[Section, ...]) -> tuple[Section, ...]:
    """Re-anchor chapter markers after clips were dropped or trimmed.

    A section whose old position falls inside a surviving clip keeps the same
    offset within that clip (source identity preserved); a section inside a
    dropped clip falls back to proportional scaling. Positions are clamped to
    the new total and order is preserved (the mapping is monotonic).
    """
    if not sections:
        return ()
    old_cum = _cumulative(old_clips)
    new_cum = _cumulative(new_clips)
    old_total, new_total = old_cum[-1], new_cum[-1]
    new_starts = {c.start: i for i, c in enumerate(new_clips)}
    rebased: list[Section] = []
    for s in sections:
        # locate the old clip containing s.at
        i = max(j for j in range(len(old_clips)) if old_cum[j] <= s.at + 1e-9)
        anchor_start = old_clips[i].start
        if anchor_start in new_starts:
            j = new_starts[anchor_start]
            at = new_cum[j] + (s.at - old_cum[i])
        elif old_total > 0:
            at = s.at * new_total / old_total
        else:
            at = s.at
        at = min(max(at, 0.0), new_total)
        rebased.append(Section(s.title, round(at, 3), s.duration))
    return tuple(rebased)


def fit_to_budget(edl: Edl, *, fmt, source_duration: float, policy=None) -> FitResult:
    """Deterministically fit an EDL to its duration budget (spec RF-02).

    No randomness, no LLM calls: every step is a documented, repeatable edit.

    Budget window: for a strict policy the tolerance band around the requested
    duration, intersected with the format envelope (a short format never ships
    below its editorial floor); otherwise the format envelope governs and the
    policy is informational (longform keep-policy unchanged).

    Over budget: drop the lowest-score clip while that keeps the total inside
    the window, else trim clip ends from the edit tail backwards (the hook and
    high-value early clips survive), respecting the min-clip floor and source
    bounds. Under budget: extend the tail clip into free source time, then the
    head clip's start backwards (both preserve disjointness and ordering).

    Raises ValueError on invalid inputs (non-finite/negative source duration,
    non-finite or reversed clip ranges, empty clip lists).
    """
    from . import duration as dur_mod

    if not math.isfinite(source_duration) or source_duration <= 0:
        raise ValueError(
            f"source_duration must be finite and positive, got {source_duration!r}"
        )
    if not edl.clips:
        raise ValueError("cannot fit an EDL with no clips")
    for c in edl.clips:
        if not (math.isfinite(c.start) and math.isfinite(c.end)) or c.end <= c.start:
            raise ValueError(f"clip [{c.start}, {c.end}] is not a valid finite range")

    min_clip, max_clip = _limits_for(edl.mode)
    floor = min(min_clip, 1.0)

    # Budget window.
    if policy is not None and policy.mode == "strict":
        lo, hi = policy.band()
        lo = max(lo, fmt.min_total)
        hi = min(hi, fmt.max_total) if fmt.max_total else hi
        if lo > hi:
            return FitResult(
                None, False,
                reason=(
                    f"target {policy.requested:.1f}s ±{policy.tolerance:.0%} "
                    f"[{lo:.2f}-{hi:.2f}]s is incompatible with the {edl.mode!r} "
                    f"format envelope [{fmt.min_total:.2f}-{fmt.max_total:.2f}]s"
                ),
                options=dur_mod.impossible_options(),
            )
    else:
        lo = fmt.min_total
        hi = fmt.max_total if fmt.max_total else math.inf

    steps: list[str] = []
    clips = list(edl.clips)
    total = sum(c.duration for c in clips)

    def _fail(reason: str) -> FitResult:
        from . import duration as _dm
        return FitResult(None, False, tuple(steps), reason=reason,
                         options=_dm.impossible_options(total))

    # --- over budget -------------------------------------------------------
    while total > hi and clips:
        deficit = total - hi
        # 1) drop the lowest-score clip, but only if the result stays >= lo.
        if len(clips) > 1:
            idx = min(range(len(clips)), key=lambda i: (clips[i].score, i))
            if total - clips[idx].duration >= lo:
                removed = clips.pop(idx)
                steps.append(
                    f"drop clip [{removed.start:.2f}-{removed.end:.2f}] "
                    f"(score {removed.score:.2f}): {total:.2f}s > {hi:.2f}s budget"
                )
                total = sum(c.duration for c in clips)
                continue
        # 2) trim from the edit tail backwards, respecting the floor.
        trimmed = False
        for i in range(len(clips) - 1, -1, -1):
            c = clips[i]
            room = c.duration - floor
            if room <= 0:
                continue
            cut = min(deficit, room)
            new_end = round(c.end - cut, 3)
            clips[i] = replace(c, end=new_end)
            steps.append(
                f"trim clip [{c.start:.2f}-{c.end:.2f}] end to {new_end:.2f}s: "
                f"{total:.2f}s > {hi:.2f}s budget"
            )
            total = sum(c.duration for c in clips)  # recompute: no cumulative drift
            trimmed = True
            break
        if not trimmed:
            return _fail(
                f"cannot reach {hi:.2f}s: every clip is at the {floor:g}s floor "
                f"(total {total:.2f}s)"
            )

    # --- under budget ------------------------------------------------------
    while total < lo:
        grow = lo - total
        extended = False
        # 1) extend the tail clip into free source time (bounded by max_clip).
        c = clips[-1]
        room = source_duration - c.end
        cap = max_clip - c.duration
        add = min(room, cap, grow)
        if add > 0.001:
            clips[-1] = replace(c, end=round(c.end + add, 3))
            steps.append(
                f"extend tail clip [{c.start:.2f}-{c.end:.2f}] to "
                f"{round(c.end + add, 3):.2f}s: {total:.2f}s < {lo:.2f}s budget"
            )
            total = sum(c.duration for c in clips)  # recompute: no cumulative drift
            extended = True
        # 2) extend the head clip's start backwards (keeps ordering + disjoint).
        if not extended:
            c = clips[0]
            cap = max_clip - c.duration
            add = min(c.start, cap, grow)
            if add > 0.001:
                clips[0] = replace(c, start=round(c.start - add, 3))
                steps.append(
                    f"extend head clip start {c.start:.2f}s to "
                    f"{round(c.start - add, 3):.2f}s: {total:.2f}s < {lo:.2f}s budget"
                )
                total = sum(c.duration for c in clips)  # recompute: no cumulative drift
                extended = True
        if not extended:
            return _fail(
                f"source cannot reach {lo:.2f}s: only {total:.2f}s available "
                f"within source bounds ({source_duration:.2f}s) and clip limits "
                f"(max {max_clip:g}s/clip)"
            )

    new_edl = replace(
        edl,
        clips=tuple(clips),
        sections=_rebase_sections(list(edl.clips), clips, edl.sections),
    )
    return FitResult(new_edl, True, tuple(steps))


def outline(edl: Edl, *, limit: int = 400) -> str:
    """Human-readable cue sheet, with chapter markers where they land."""
    lines = [f"{'#':>4}  {'at':>8}  {'in':>9}  {'out':>9}  {'dur':>7}  why"]
    marks = {round(s.at, 2): s.title for s in edl.sections}
    t = 0.0
    for i, c in enumerate(edl.clips, 1):
        if i > limit:
            lines.append(f"{'':>4}  ... {len(edl.clips) - limit} more clips")
            break
        lines.append(
            f"{i:>4}  {t:8.2f}  {c.start:9.2f}  {c.end:9.2f}  {c.duration:7.2f}  {c.why[:64]}"
        )
        t += c.duration
        for at, title in list(marks.items()):
            if abs(at - t) < 0.05:
                lines.append(f"      -- {title} --")
                marks.pop(at)
    lines.append(
        f"{'':>4}  {'':>8}  {'':>9}  {'':>9}  {edl.duration:7.2f}  "
        f"total ({len(edl.clips)} clips, {len(edl.sections)} chapters)"
    )
    return "\n".join(lines)
