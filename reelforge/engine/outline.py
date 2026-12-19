"""Hierarchical planning for long form.

A 3-hour source cannot be handed to a model in one prompt, and should not be: the
cost and latency scale with the transcript, and quality collapses on a wall of text.
So the timeline is cut into blocks, each block is judged on its own, and a single
reduce step turns those judgments into chapters and a duration budget.

The asymmetry is deliberate: in cut-list mode a block that fails to plan is KEPT
(failure means "we couldn't tell, leave it alone"), whereas highlighting a block
that fails means losing material. Long-form planning must never quietly delete
footage because a model had a bad turn.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from ..format import Format
from .context import ContextBudget, build_budget, chunk_transcript
from .llm import LLM, stage_identity
from .transcribe import Transcript
from .trim import Span, speech_ratio

MAX_BLOCK_CHARS = 4500


@dataclass(frozen=True)
class Block:
    index: int
    start: float
    end: float
    lines: tuple[tuple[float, float, str], ...] = ()   # (start, end, text)
    speech: float = 0.0
    #: RF-13: tail of the previous chunk — background context for reference
    #: resolution only; segments may NEVER be selected from these timestamps.
    context: tuple[tuple[float, float, str], ...] = ()

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class BlockPlan:
    index: int
    start: float
    end: float
    gist: str = ""
    quality: float = 3.0
    segments: list[Span] = field(default_factory=list)
    degraded: bool = False   # kept wholesale because planning failed


@dataclass(frozen=True)
class Chapter:
    title: str
    source_start: float


def signal_hints(signals, start: float, end: float, top: int = 6) -> list[tuple[float, str]]:
    """Loudest / busiest moments in a block.

    This is what stops the planner from judging action footage on an incoherent
    transcript: even when the words are gibberish, 18s of screaming and camera
    shake is visible here.
    """
    if signals is None:
        return []
    hz = signals.hz
    a, b = int(start * hz), int(min(len(signals.rms_db), end * hz))
    if b - a < 3:
        return []

    hints: list[tuple[float, str]] = []
    for arr, label in ((signals.rms_db, "loud"), (signals.motion, "motion"), (signals.flux, "spike")):
        seg = arr[a:b]
        if seg.size < 3:
            continue
        thresh = float(np.percentile(seg, 92))
        i = 0
        while i < len(seg) and len(hints) < top * 3:
            if seg[i] >= thresh:
                j = i
                while j < len(seg) and seg[j] >= thresh:
                    j += 1
                mid = (i + j) / 2
                hints.append((start + mid / hz, label))
                i = j
            else:
                i += 1
    hints.sort()
    # Keep the list short and readable: merge hints within 3s of each other.
    squeezed: list[tuple[float, str]] = []
    for t, label in hints:
        if squeezed and abs(t - squeezed[-1][0]) < 3.0:
            if label not in squeezed[-1][1]:
                squeezed[-1] = (squeezed[-1][0], squeezed[-1][1] + "/" + label)
            continue
        squeezed.append((t, label))
    return squeezed[:top]


# --------------------------------------------------------------------------
# blocking
# --------------------------------------------------------------------------
def timed_lines(transcript: Transcript, start: float, end: float, max_words: int = 16):
    """Sentence-ish lines with timestamps, so the model can pick real boundaries."""
    lines: list[tuple[float, float, str]] = []
    buf: list = []
    for w in transcript.words:
        if w.end <= start or w.start >= end:
            continue
        buf.append(w)
        ends_sentence = w.text.rstrip().endswith((".", "!", "?", "…"))
        if len(buf) >= max_words or (ends_sentence and len(buf) >= 4):
            lines.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
            buf = []
    if buf:
        lines.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
    return lines


def make_blocks(
    transcript: Transcript,
    duration: float,
    block_seconds: float,
    *,
    budget: ContextBudget | None = None,
    overlap_s: float = 10.0,
    turns: list[dict] | None = None,
) -> list[Block]:
    if block_seconds <= 0:
        block_seconds = max(60.0, duration)
    if budget is not None:
        # RF-13: budget-aware chunking — token-capped pieces split at word
        # boundaries, overlap context lines, speaker-turn preference. Stable
        # source IDs come from Chunk.id (index + absolute range).
        chunks = chunk_transcript(
            transcript,
            budget=budget,
            block_seconds=block_seconds,
            overlap_s=overlap_s,
            turns=turns,
        )
        return [
            Block(
                index=c.index,
                start=c.start,
                end=c.end,
                lines=c.lines,
                context=c.context,
                speech=speech_ratio(transcript.words, c.start, c.end),
            )
            for c in chunks
        ]
    blocks: list[Block] = []
    t = 0.0
    i = 0
    while t < duration - 1.0:
        end = min(duration, t + block_seconds)
        lines = timed_lines(transcript, t, end)
        # Trim a block that is mostly text-free: no point asking about silence.
        chars = sum(len(line[2]) for line in lines)
        while chars > MAX_BLOCK_CHARS and len(lines) > 1:
            lines = lines[: max(1, len(lines) * 3 // 4)]
            chars = sum(len(line[2]) for line in lines)
        blocks.append(
            Block(
                index=i,
                start=t,
                end=end,
                lines=tuple(lines),
                speech=speech_ratio(transcript.words, t, end),
            )
        )
        t = end
        i += 1
    return blocks


# --------------------------------------------------------------------------
# map: one bounded call per block
# --------------------------------------------------------------------------
_BLOCK_SYSTEM = """You are editing a long-form video. You get ONE section of the \
transcript with timestamps in seconds, plus the moments where the audio or picture \
actually spikes.

The finished video must keep roughly {retain:.0f}% of the original runtime. This is a \
LONG-FORM edit, not a highlight reel: keep the shape of the video, cut only what \
clearly does not earn its place. When in doubt, KEEP.

Content type: {ct}. {ct_note}

Return ONLY JSON:
{{"gist": "one sentence: what happens here",
 "quality": 0-5,
 "segments": [{{"start": 12.5, "end": 41.0, "why": "concrete reason, <= 12 words"}}]}}

Rules:
- segments are the parts to KEEP, in order, inside this section only.
- Prefer FEW, LONG segments. Collapse consecutive good material into one segment
  rather than narrating every beat.
- Keep whole thoughts: never start or end mid-sentence, mid-word, or mid-reaction.
- Cut: repetition, false starts, dead air, mic checks, admin/tangents, failed attempts.
- Keep: anything where something happens, is explained, escalates, or pays off —
  including moments whose transcript looks like noise but where the signals spike.
- quality: 5 = unmissable, 3 = ordinary keep, 1 = filler, 0 = cut everything."""


def _fmt_lines(block: Block) -> str:
    return "\n".join(f"{a:.1f}-{b:.1f}: {text}" for a, b, text in block.lines)


def plan_block(
    llm: LLM,
    block: Block,
    fmt: Format,
    *,
    retain: float = 0.75,
    signals=None,
    content_type: str = "general",
    cache=None,
) -> BlockPlan:
    if not block.lines:
        # No speech at all: in cut-list mode keep it (B-roll and gameplay are valid),
        # but flag it so the assembler can decide by duration budget.
        return BlockPlan(block.index, block.start, block.end, "no speech", 2.0,
                         [Span(block.start, block.end)])

    notes = {
        "gaming": "Non-speech moments are often the payoff (action, kills, reactions).",
        "talking": "Speech is the content; tangents and admin are the filler.",
        "general": "",
    }
    hints = signal_hints(signals, block.start, block.end)
    hint_line = (
        "\nPeaks (seconds, kind): " + ", ".join(f"{t:.1f} {k}" for t, k in hints) if hints else ""
    )
    context_part = ""
    if block.context:
        # RF-13: previous-chunk tail, explicitly NOT selectable.
        ctx_lines = "\n".join(f"{a:.1f}-{b:.1f}: {text}" for a, b, text in block.context)
        context_part = (
            "\n\nBackground from the previous section (context only — NEVER select "
            "segments from these timestamps):\n" + ctx_lines
        )
    user = (
        f"Section: {block.start:.1f}s - {block.end:.1f}s "
        f"({block.duration:.0f}s, speech coverage {block.speech * 100:.0f}%)\n"
        f"{hint_line}\n\n"
        f"{_fmt_lines(block)}\n"
        f"{context_part}\n\nReturn the JSON."
    )
    system = _BLOCK_SYSTEM.format(
        retain=retain * 100, ct=content_type, ct_note=notes.get(content_type, "")
    )

    def validate(obj: dict) -> dict:
        if not isinstance(obj, dict):
            raise ValueError("expected a JSON object")
        if "segments" not in obj:
            raise ValueError("missing 'segments' array")
        for i, s in enumerate(obj["segments"] or []):
            a, b = float(s["start"]), float(s["end"])
            if b <= a:
                raise ValueError(f"segment {i}: end must be after start")
            if a < block.start - 1.0 or b > block.end + 1.0:
                raise ValueError(
                    f"segment {i} [{a}-{b}] lies outside the section [{block.start}-{block.end}]"
                )
        obj["segments"] = [
            {"start": max(block.start, float(s["start"])), "end": min(block.end, float(s["end"])),
             "why": str(s.get("why") or "")[:200]}
            for s in obj["segments"]
        ]
        # RF-13 deterministic hygiene: a model that repeats a segment must not
        # get it twice. Sort chronologically, drop duplicates after clamping.
        obj["segments"].sort(key=lambda s: (s["start"], s["end"]))
        deduped, seen = [], set()
        for s in obj["segments"]:
            key = (round(s["start"], 2), round(s["end"], 2))
            if key not in seen:
                seen.add(key)
                deduped.append(s)
        obj["segments"] = deduped
        return obj

    try:
        # RF-13: validated block plans are cacheable — the prompt fully
        # determines the result (chunk timestamps, lines, context, hints).
        cache_key = (
            stage_identity("outline.plan_block", system, user, retain, content_type)
            if cache is not None else None
        )
        obj = llm.json(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            validate=validate,
            attempts=2,
            cache=cache,
            cache_key=cache_key,
        )
    except Exception as exc:
        # Keep the footage. A failed plan must not delete content.
        plan = BlockPlan(
            block.index, block.start, block.end, f"unplanned ({type(exc).__name__})", 3.0,
            [Span(block.start, block.end)], degraded=True,
        )
        return plan

    segs = [Span(s["start"], s["end"]) for s in obj["segments"] if s["end"] > s["start"]]
    kept = sum(s.duration for s in segs)
    # Guard: a model that deletes most of a long-form section is almost always wrong.
    # Fall back to the whole section rather than silently dropping the footage.
    if block.duration > 60 and kept < block.duration * 0.15:
        return BlockPlan(
            block.index, block.start, block.end,
            f"{str(obj.get('gist') or '')[:200]} [over-cut, restored]",
            float(obj.get("quality") or 3.0),
            [Span(block.start, block.end)],
            degraded=True,
        )
    return BlockPlan(
        index=block.index,
        start=block.start,
        end=block.end,
        gist=str(obj.get("gist") or "")[:240],
        quality=float(obj.get("quality") or 3.0),
        segments=segs,
    )


# --------------------------------------------------------------------------
# reduce: chapters + budget
# --------------------------------------------------------------------------
_REDUCE_SYSTEM = """You are structuring a long-form video edit. You get a list of \
timestamped sections with a one-line summary and a quality score.

Return ONLY JSON:
{{"chapters": [{{"title": "short chapter title, 2-6 words", "first_section": 0}}]}}

Rules:
- Chapters group CONSECUTIVE sections. Aim for one chapter per {n} sections or per \
meaningful change of topic.
- Titles must be concrete and specific to what happens there, never "Introduction" \
or "Part 1".
- first_section is the section index that starts the chapter. The first chapter must \
start at section 0.
- Do not invent chapters beyond the sections given."""


def plan_chapters(llm: LLM, plans: list[BlockPlan], fmt: Format) -> list[Chapter]:
    if not plans:
        return []

    def fallback() -> list[Chapter]:
        out = []
        for p in plans:
            words = (p.gist or "").split()[:5]
            out.append(Chapter(" ".join(words) or f"Section {p.index + 1}", p.start))
        return out

    target_n = max(2, min(len(plans), round(sum(p.end - p.start for p in plans) / 240.0) or 1))
    lines = "\n".join(
        f"[{p.index}] {p.start:.0f}s quality={p.quality:.0f} {p.gist or '(no summary)'}"
        for p in plans
    )

    def validate(obj: dict) -> dict:
        chapters = obj.get("chapters")
        if not isinstance(chapters, list) or not chapters:
            raise ValueError("needs a non-empty 'chapters' array")
        idxs = []
        for c in chapters:
            if not isinstance(c, dict) or not c.get("title"):
                raise ValueError("each chapter needs a 'title'")
            i = int(c.get("first_section", idxs[-1] + 1 if idxs else 0))
            if not (0 <= i < len(plans)):
                raise ValueError(f"first_section {i} is out of range 0-{len(plans) - 1}")
            idxs.append(i)
        if idxs != sorted(idxs):
            raise ValueError("chapters must be in increasing section order")
        return obj

    try:
        obj = llm.json(
            [
                {"role": "system", "content": _REDUCE_SYSTEM.format(n=target_n)},
                {"role": "user", "content": lines + "\n\nReturn the JSON."},
            ],
            validate=validate,
            attempts=2,
        )
        chapters = [
            Chapter(str(c["title"])[:80], plans[int(c.get("first_section") or 0)].start)
            for c in obj["chapters"]
        ]
        return chapters or fallback()
    except Exception as exc:
        print(f"  [plan] chapter titles fell back to section gists ({type(exc).__name__})")
        return fallback()


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------
def plan(
    *,
    llm: LLM,
    transcript: Transcript,
    duration: float,
    fmt: Format,
    concurrency: int = 3,
    progress=None,
    retain: float = 0.75,
    signals=None,
    content_type: str = "general",
    budget: ContextBudget | None = None,
    turns: list[dict] | None = None,
    cache=None,
) -> tuple[list[BlockPlan], list[Chapter]]:
    if budget is None:
        # RF-13: resolve the real context capacity once per planning run.
        providers = getattr(llm, "providers", None) or []
        budget = build_budget(llm, providers[0] if providers else None)
    blocks = make_blocks(transcript, duration, fmt.block_seconds, budget=budget, turns=turns)
    if not blocks:
        # make_blocks yields nothing below ~2s; failing deep in the assembly
        # with "no retained footage" would point at the wrong cause.
        raise ValueError(
            f"source is too short for long-form planning ({duration:.1f}s)"
        )
    done = 0

    def work(b: Block) -> BlockPlan:
        nonlocal done
        p = plan_block(llm, b, fmt, retain=retain, signals=signals, content_type=content_type,
                       cache=cache)
        done += 1
        if progress:
            progress(done, len(blocks), b, p)
        return p

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        plans = list(pool.map(work, blocks))

    chapters = plan_chapters(llm, plans, fmt) if fmt.chapters else []
    return plans, chapters
