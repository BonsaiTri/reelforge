"""The Edit Decision List — the contract between the LLM and the renderer.

The LLM only ever produces this. It is validated before a single frame is decoded,
because a plausible-but-wrong timeline caught here costs milliseconds, and caught
after a 1080p render costs minutes.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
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
    def load(cls, path: str | Path) -> "Edl":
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
    for a, b in zip(ordered, ordered[1:]):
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
