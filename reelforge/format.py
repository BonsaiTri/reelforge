"""Edit formats: the difference between cutting a short and cutting a long-form video.

Short mode is a *selection* problem — pick a few disjoint windows, drop everything
else. Long-form is a *cut-list* problem — keep almost everything in source order and
remove what does not earn its runtime. Those need different planning, different
candidate generation, and different render budgets, so the format is a first-class
object rather than a set of flags scattered through the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Format:
    name: str
    # duration envelope, seconds (0 = unbounded)
    target: float          # 0 means "decide from the source"
    min_total: float
    max_total: float
    # clip shape
    min_clip: float
    max_clip: float
    max_clips: int
    # editorial policy
    ordering: str          # "narrative" (reorder freely) | "source" (chronological)
    plan: str              # "select" (pick highlights) | "cutlist" (keep, minus removals)
    chapters: bool
    hook: bool
    style: str             # default caption preset
    aspect: str
    trim_silence: bool     # remove dead air inside retained spans
    block_seconds: float   # LLM planning block size

    def scaled(self, target: float) -> "Format":
        """A copy with the duration envelope re-centred on an explicit target."""
        return replace(
            self,
            target=target,
            min_total=max(5.0, target * 0.75),
            max_total=target * 1.35,
        )

    @property
    def is_short(self) -> bool:
        return self.plan == "select" and self.max_clip <= 60


FORMATS: dict[str, Format] = {
    # 6% of the source. Hook first, escalate, land a punch.
    "short": Format(
        name="short",
        target=60.0,
        min_total=30.0,
        max_total=150.0,
        min_clip=1.0,
        max_clip=45.0,
        max_clips=12,
        ordering="narrative",
        plan="select",
        chapters=False,
        hook=True,
        style="shorts-punchy",
        aspect="source",
        trim_silence=False,
        block_seconds=0.0,  # single-call planning
    ),
    # 2-10 min: chronological highlight reel with chapter labels.
    "recap": Format(
        name="recap",
        target=240.0,
        min_total=90.0,
        max_total=900.0,
        min_clip=3.0,
        max_clip=90.0,
        max_clips=60,
        ordering="source",
        plan="select",
        chapters=True,
        hook=True,
        style="shorts-punchy",
        aspect="source",
        trim_silence=True,
        block_seconds=180.0,
    ),
    # 10+ min: keep most of the source, remove dead air and weak stretches.
    "longform": Format(
        name="longform",
        target=0.0,  # derived from the source (see resolve_target)
        min_total=300.0,
        max_total=0.0,
        # plan_longform's real floor is min(min_clip, 1.0) (it keeps short
        # post-trim segments); the validator must accept what the planner can emit.
        min_clip=1.0,
        max_clip=300.0,
        max_clips=200,
        ordering="source",
        plan="cutlist",
        chapters=True,
        hook=False,
        style="doc-clean",
        aspect="source",
        trim_silence=True,
        block_seconds=240.0,
    ),
}


def get(name: str, *, target: float | None = None) -> Format:
    if name not in FORMATS:
        raise ValueError(f"unknown format {name!r}; choose from {', '.join(FORMATS)}")
    fmt = FORMATS[name]
    if target:
        fmt = fmt.scaled(float(target))
    return fmt


def resolve_target(fmt: Format, source_duration: float) -> Format:
    """Long-form has no fixed target: default to keeping ~75% of the source."""
    if fmt.target:
        return fmt
    target = min(source_duration * 0.75, max(5.0, source_duration - 1.0))
    target = max(target, min(fmt.min_total, source_duration * 0.5))
    return replace(
        fmt,
        target=target,
        min_total=min(fmt.min_total, target * 0.75),
        max_total=max(target * 1.35, target + 1.0),
    )
