"""The director: turning ranked material into an EDL.

Two planners, because short and long form are different problems:

- `plan_short`  — narrative selection. Pick a few disjoint windows, reorder for a
  hook and an escalation. One LLM call, whole-candidate-set in the prompt.
- `plan_longform` — scalable assembly. Block-wise keep-spans (map), chapters
  (reduce), then deterministic pruning to a duration budget. Source order is
  preserved; nothing is reordered.

Both end in the same validated EDL, so the renderer never knows the difference.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..edl import Clip, Edl, Section, from_obj
from ..format import Format
from .llm import LLM
from . import outline as outline_mod
from . import trim as trim_mod
from .candidates import Candidate
from .transcribe import Transcript
from .trim import Span

SYSTEM = """You are a senior short-form video editor. You are given ranked candidate \
clip windows from one long source video, with timestamped transcript text.

Your job: choose and order clips into ONE short that a human would actually watch.

Rules:
- Pick between {min_clips} and {max_clips} clips. Total runtime must land between \
{min_total}s and {max_total}s. Current target: ~{target}s.
- Start with the single most arresting moment (the hook). Do not warm up.
- Every clip must be a complete beat: begin a little before the action, end shortly \
after the payoff. Never end mid-word, mid-sentence, or mid-reaction.
- Clips must not overlap. Order them for escalation, then land a final punch.
- You may trim inside a candidate window but may not invent timestamps outside them.
- Prefer moments where something is *said* or *happens*, not just loud.
- 'why' must be under 14 words, concrete, and reference what actually occurs.

Return ONLY JSON, exactly this schema:
{{"hook": "on-screen hook line, <= 60 chars",
  "title": "short title",
  "rationale": "2 sentences on the edit",
  "clips": [{{"start": 123.4, "end": 131.2, "why": "player rages after a whiffed shot", "text": "short quote from the clip"}}]}}"""


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _candidate_lines(candidates: list[Candidate]) -> str:
    lines = []
    for i, c in enumerate(candidates, 1):
        quote = " ".join(c.text.split())[:220]
        f = c.features
        lines.append(
            f"[{i}] {c.start:.1f}s-{c.end:.1f}s ({c.duration:.1f}s) score={c.score:+.2f} "
            f"loud={f.get('rms_max', 0):.0f}dB motion={f.get('motion_mean', 0):.1f} "
            f"speech={f.get('speech', 0):.1f}w/s cuts={int(f.get('cuts', 0))}\n"
            f"    said: {quote or '(no speech)'}"
        )
    return "\n".join(lines)


def _source_dict(media) -> dict:
    return {
        "path": str(media.path),
        "duration": media.duration,
        "fps": media.fps_float,
        "width": media.width,
        "height": media.height,
    }


def _split_long(span: Span, max_len: float) -> list[Span]:
    if span.duration <= max_len:
        return [span]
    n = int(span.duration // max_len) + 1
    step = span.duration / n
    return [Span(span.start + i * step, span.start + (i + 1) * step) for i in range(n)]


def _merge_close(
    spans: list[Span], gap: float = 0.4, max_len: float | None = None
) -> list[Span]:
    """Merge close spans, then re-split anything the merge made too long.

    Split pieces are exactly adjacent (0.0 s gap), so an unguarded merge fuses
    them back into the original long span and hands the EDL a clip wider than
    the format's max_clip (ValueError at validation time). Passing max_len
    keeps the "every span <= max_len" invariant no matter how many times the
    planner merges.
    """
    merged = trim_mod.merge(spans, gap=gap)
    if max_len is not None:
        merged = [piece for s in merged for piece in _split_long(s, max_len)]
    return merged


# --------------------------------------------------------------------------
# short: narrative selection
# --------------------------------------------------------------------------
def plan_short(
    *,
    media,
    candidates: list[Candidate],
    transcript: Transcript,
    llm: LLM,
    fmt: Format,
    output: dict | None = None,
    extra_instructions: str = "",
    verbose: bool = True,
) -> Edl:
    if not candidates:
        raise ValueError("no candidate windows to choose from")

    system = SYSTEM.format(
        min_clips=5,
        max_clips=fmt.max_clips,
        min_total=f"{fmt.min_total:.0f}",
        max_total=f"{fmt.max_total:.0f}",
        target=f"{fmt.target:.0f}",
    )
    user = (
        f"Source: {media.width}x{media.height}, {media.duration:.0f}s total, "
        f"{transcript.language}, {len(transcript.words)} words transcribed.\n\n"
        f"Candidate windows (ranked by signal; order here is not narrative order):\n\n"
        f"{_candidate_lines(candidates)}\n"
    )
    if extra_instructions:
        user += f"\nEditor's note: {extra_instructions}\n"
    user += "\nReturn the JSON."

    def validate(obj: dict) -> dict:
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
        obj["source"] = _source_dict(media)
        obj["mode"] = "short"
        if output:
            obj["output"] = output
        edl = from_obj(obj)
        lo, hi = fmt.min_total * 0.8, fmt.max_total * 1.15
        if not (lo <= edl.duration <= hi):
            raise ValueError(
                f"total runtime {edl.duration:.1f}s is outside the allowed "
                f"{lo:.0f}-{hi:.0f}s ({len(edl.clips)} clips). Adjust clip count or lengths."
            )
        return obj

    result = llm.json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        validate=validate,
        attempts=4,
    )
    if verbose:
        print(f"  [llm] hook: {str(result.get('hook', ''))[:70]!r}")
    return from_obj(result)


# --------------------------------------------------------------------------
# long form / recap: block-wise keep-spans + chapters + budget pruning
# --------------------------------------------------------------------------
def plan_longform(
    *,
    media,
    transcript: Transcript,
    llm: LLM,
    fmt: Format,
    silence: list[Span],
    output: dict | None = None,
    extra_instructions: str = "",
    concurrency: int = 3,
    verbose: bool = True,
    signals=None,
    content_type: str = "general",
) -> Edl:
    def progress(done: int, total: int, block, plan) -> None:
        if not verbose:
            return
        kept = sum(s.duration for s in plan.segments)
        tag = "kept" if not plan.degraded else "KEPT (degraded)"
        print(
            f"  [plan {done}/{total}] {block.start:6.0f}-{block.end:6.0f}s "
            f"{tag} {kept:5.0f}s q={plan.quality:.0f}  {plan.gist[:52]}"
        )

    retain = min(1.0, fmt.target / max(1.0, media.duration))
    plans, chapters = outline_mod.plan(
        llm=llm,
        transcript=transcript,
        duration=media.duration,
        fmt=fmt,
        concurrency=concurrency,
        progress=progress,
        retain=retain,
        signals=signals,
        content_type=content_type,
    )

    # Keep-spans in source order.
    # Keep-spans in source order. Merge close spans first, then split so no
    # clip exceeds the format's max_clip — merging after a bare split would
    # re-fuse the adjacent pieces into the original long span.
    segs: list[Span] = []
    for p in plans:
        segs.extend(p.segments)
    segs = _merge_close(sorted(segs, key=lambda s: s.start), max_len=fmt.max_clip)

    # Remove dead air inside the retained spans (the cheapest quality win there is).
    if fmt.trim_silence and silence:
        trimmed: list[Span] = []
        for s in segs:
            trimmed.extend(trim_mod.subtract(s.start, s.end, silence, min_keep=fmt.min_clip * 0.5))
        segs = _merge_close(sorted(trimmed, key=lambda s: s.start), max_len=fmt.max_clip)

    segs = [s for s in segs if s.duration >= min(fmt.min_clip, 1.0)]
    if not segs:
        raise ValueError("planning produced no retained footage")

    # Prune to the duration budget, dropping the weakest material first.
    quality_by_time = [(p.start, p.end, p.quality) for p in plans]

    def quality_of(span: Span) -> float:
        best = 0.0
        for a, b, q in quality_by_time:
            overlap = min(b, span.end) - max(a, span.start)
            if overlap > 0:
                best = max(best, q * overlap / max(1e-6, span.duration))
        return best

    total = sum(s.duration for s in segs)

    # Top up: an over-eager planner must not turn a long-form edit into a short.
    # Fill from the complement (the gaps it removed), best-quality first.
    topped = 0.0
    if fmt.min_total and total < fmt.min_total:
        gaps = trim_mod.subtract(0.0, media.duration, segs, min_keep=2.0)
        pool = [piece for gap in gaps for piece in _split_long(gap, fmt.max_clip)]
        pool.sort(key=lambda sp: quality_of(sp), reverse=True)
        for piece in pool:
            if total >= fmt.target * 0.95:
                break
            segs.append(piece)
            total += piece.duration
            topped += piece.duration
        if topped:
            segs = _merge_close(sorted(segs, key=lambda sp: sp.start), max_len=fmt.max_clip)
            total = sum(sp.duration for sp in segs)
            if verbose:
                print(
                    f"  [plan] planning under-delivered; restored {topped:.0f}s of "
                    f"cut material to reach the {fmt.target:.0f}s budget"
                )

    dropped = 0
    if fmt.max_total and total > fmt.max_total:
        ranked = sorted(segs, key=lambda s: (quality_of(s), s.duration))
        keep_ids = set(id(s) for s in segs)
        replacements: dict[int, Span] = {}
        for s in ranked:
            if total <= fmt.target:
                break
            sid = id(s)
            if sid not in keep_ids:
                continue
            if len(keep_ids) > 1 and total - s.duration >= fmt.target:
                keep_ids.discard(sid)
                total -= s.duration
                dropped += 1
            else:
                cut = min(total - fmt.target, s.duration - fmt.min_clip)
                if cut <= 0:
                    continue
                replacements[sid] = Span(s.start, s.end - cut)
                total -= cut
        segs = [replacements.get(id(s), s) for s in segs if id(s) in keep_ids]
    elif fmt.max_total and total < fmt.min_total and verbose:
        print(
            f"  [plan] warning: only {total:.0f}s of usable footage "
            f"(target {fmt.target:.0f}s) — the source is thin"
        )

    if verbose and dropped:
        print(f"  [plan] pruned {dropped} weak segments to reach the {fmt.target:.0f}s budget")

    # Assemble the final timeline and place chapter markers.
    clips: list[Clip] = []
    timeline = 0.0
    starts: list[tuple[float, float]] = []   # (source_start, timeline_start)
    for s in segs:
        clips.append(Clip(round(s.start, 3), round(s.end, 3), why="", score=round(quality_of(s), 2)))
        starts.append((s.start, timeline))
        timeline += s.duration

    sections: list[Section] = []
    for ch in chapters:
        at = None
        for (src_a, tl_a), clip in zip(starts, clips):
            if src_a + clip.duration > ch.source_start:
                at = tl_a + max(0.0, ch.source_start - src_a)
                break
        if at is None:
            continue
        sections.append(Section(ch.title, round(at, 3), 3.2))

    obj = {
        "source": _source_dict(media),
        "clips": [{"start": c.start, "end": c.end, "score": c.score} for c in clips],
        "sections": [{"title": s.title, "at": s.at, "duration": s.duration} for s in sections],
        "mode": fmt.name,
        "title": "",
        "rationale": "",
        "output": output or {},
    }
    edl = from_obj(obj)
    if verbose:
        print(
            f"  [plan] {len(edl.clips)} clips, {edl.duration:.0f}s of {media.duration:.0f}s "
            f"({edl.duration / media.duration * 100:.0f}% retained), {len(edl.sections)} chapters"
        )
    return edl


def plan_from_file(path: str | Path) -> Edl:
    return Edl.load(path)


def dump_raw(edl: Edl, path: str | Path) -> None:
    Path(path).write_text(json.dumps(json.loads(edl.to_json()), indent=2))
