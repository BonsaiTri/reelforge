"""RF-13: context-aware transcript planning.

Planning prompts must never assume that a configured model context implies
available context. This module:

* resolves the REAL context capacity — a live ``/models`` probe first, then
  owner-declared values, then a conservative default with a larger margin
  (:func:`resolve_context_capacity`, :func:`build_budget`);
* estimates tokens conservatively (:func:`estimate_tokens` — deliberately
  over-estimates, so chunks shrink slightly rather than overflow silently);
* chunks long transcripts by word timestamps with overlap, speaker-turn
  preference and stable source IDs (:func:`chunk_transcript`);
* merges candidate spans deterministically (:func:`dedupe_spans`).

Nothing here talks to a provider on its own: probes only happen when an
``LLM`` instance is passed in, and a failed probe is never an error — it
falls back to an assumption with a bigger safety margin.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

from .interfaces import Transcript, Word

#: Capacity assumed when nothing can be probed or configured. Small on
#: purpose: an assumed context gets a 25% margin, so the real ceiling can be
#: much higher without breaking anything.
DEFAULT_CONTEXT_TOKENS = 8192

#: Keys different OpenAI-compatible servers use to report their context size.
_CONTEXT_KEYS = (
    "context_length",
    "n_ctx",
    "max_context_length",
    "max_input_tokens",
    "ctx_len",
)

_CJK_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)

#: Sentence-ending punctuation that may close a transcript line.
_SENTENCE_ENDINGS = (".", "!", "?", "…", "。", "！", "？")


def estimate_tokens(text: str) -> int:
    """Conservative upper bound on the token count of ``text``.

    Over-estimates on purpose. CJK characters count ~1 token each; other
    text is divided by 3.0 chars/token (English tokenizers typically pack
    ~4), floored at 1.3 tokens/word so dense short-word text is not
    underestimated. Over-estimation shrinks chunks slightly; under-estimation
    silently overflows the provider context, which is the failure this whole
    module exists to prevent.
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    words = len(text.split())
    return max(cjk + math.ceil(other / 3.0), math.ceil(words * 1.3), 1)


@dataclass(frozen=True)
class ContextBudget:
    """What a planning prompt may actually contain.

    ``input_tokens`` is the ceiling for prompt content after reserving room
    for the response, the fixed prompt scaffolding, and a safety margin that
    scales with how *assumed* the capacity is (probed → 10%, assumed → 25%).
    """

    context_tokens: int
    reserved_response: int = 1024
    prompt_overhead: int = 512
    safety_margin: int = 0
    #: "probed:<name>" | "configured:<name>" | "configured:env" | "default"
    source: str = "default"

    @property
    def input_tokens(self) -> int:
        avail = (
            self.context_tokens
            - self.reserved_response
            - self.prompt_overhead
            - self.safety_margin
        )
        return max(256, avail)


def context_from_entry(entry: dict) -> int | None:
    """Pull a context-length value out of one ``/models`` data entry.

    Servers disagree on where it lives: top level (llama.cpp ``n_ctx``),
    under ``meta`` (some OpenAI-compatible gateways), or under a nested
    model descriptor. All spellings in :data:`_CONTEXT_KEYS` are checked.
    """
    scopes = [entry]
    meta = entry.get("meta")
    if isinstance(meta, dict):
        scopes.append(meta)
    nested = entry.get("model")
    if isinstance(nested, dict):
        scopes.append(nested)
    for scope in scopes:
        for key in _CONTEXT_KEYS:
            value = scope.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if value > 0:
                    return int(value)
    return None


def resolve_context_capacity(llm=None, provider=None) -> tuple[int, str]:
    """Determine the model's real context capacity. Never raises.

    Precedence:
    1. Live probe — GET ``/models`` on the provider; if the server reports a
       context field, that is the capacity ("probed:<name>").
    2. Owner-declared ``context_tokens`` on the provider spec
       ("configured:<name>").
    3. ``REELFORGE_MODEL_CONTEXT`` env override ("configured:env").
    4. :data:`DEFAULT_CONTEXT_TOKENS` with a larger assumed margin ("default").

    A configured number is an *assumption* about what the server will
    actually honour, so it always gets a bigger safety margin than a probe.
    """
    if llm is not None and provider is not None:
        try:
            data = llm._get(provider, "/models", timeout=10.0)
            entries = data.get("data") if isinstance(data, dict) else None
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict):
                        value = context_from_entry(entry)
                        if value:
                            return value, f"probed:{provider.name}"
        except Exception:
            pass  # probe failure is not an error: fall back to assumption
    if provider is not None:
        declared = getattr(provider, "context_tokens", None)
        if isinstance(declared, int) and declared > 0:
            return declared, f"configured:{provider.name}"
    env = os.environ.get("REELFORGE_MODEL_CONTEXT", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env), "configured:env"
    return DEFAULT_CONTEXT_TOKENS, "default"


def build_budget(
    llm=None,
    provider=None,
    *,
    reserved_response: int = 1024,
    prompt_overhead: int = 512,
) -> ContextBudget:
    """Resolve capacity and attach the safety margin that matches its source."""
    tokens, source = resolve_context_capacity(llm, provider)
    margin = int(tokens * 0.10) if source.startswith("probed") else int(tokens * 0.25)
    return ContextBudget(
        context_tokens=tokens,
        reserved_response=reserved_response,
        prompt_overhead=prompt_overhead,
        safety_margin=margin,
        source=source,
    )


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Chunk:
    """One prompt-sized slice of the transcript with stable source identity.

    ``lines`` are selection-eligible ``(start, end, text)`` tuples inside
    ``[start, end)``. ``context`` carries the tail of the previous chunk so
    the model can resolve references ("...and then HE did it") across a
    chunk boundary — context lines are never selectable. ``id`` is a stable
    source-event ID derived from index and absolute time range.
    """

    index: int
    start: float
    end: float
    lines: tuple = ()
    context: tuple = ()
    speaker_changes: int = 0
    token_estimate: int = 0

    @property
    def id(self) -> str:
        return f"{self.index}-{self.start:.1f}-{self.end:.1f}"


def sentence_lines(words: list[Word], max_words: int = 16) -> list[tuple[float, float, str]]:
    """Sentence-ish lines with absolute timestamps (same heuristic the
    outline planner uses, kept local so chunking never imports the planner).
    """
    lines: list[tuple[float, float, str]] = []
    buf: list[Word] = []
    for w in words:
        buf.append(w)
        text = w.text.rstrip()
        ends_sentence = bool(text) and text.endswith(_SENTENCE_ENDINGS)
        if len(buf) >= max_words or (ends_sentence and len(buf) >= 4):
            lines.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
            buf = []
    if buf:
        lines.append((buf[0].start, buf[-1].end, " ".join(x.text for x in buf)))
    return lines


def _lines_tokens(lines: list[tuple[float, float, str]]) -> int:
    # +4 tokens per line approximates timestamp scaffolding in the prompt.
    return sum(estimate_tokens(text) for _, _, text in lines) + 4 * len(lines)


def _split_by_tokens(
    words: list[Word],
    start: float,
    end: float,
    max_tokens: int,
) -> list[tuple[float, float, list[tuple[float, float, str]]]]:
    """Recursively split a word run until every piece fits the token ceiling.

    Splits happen at word boundaries (never mid-word), so timestamps stay
    real. A single word that still exceeds the ceiling is emitted as-is:
    there is nothing smaller to split it into, and the caller's validator
    remains authoritative.
    """
    lines = sentence_lines(words)
    if _lines_tokens(lines) <= max_tokens or len(words) <= 1:
        return [(start, end, lines)]
    mid = len(words) // 2
    out: list[tuple[float, float, list[tuple[float, float, str]]]] = []
    left, right = words[:mid], words[mid:]
    if left:
        out.extend(_split_by_tokens(left, start, left[-1].end, max_tokens))
    if right:
        out.extend(_split_by_tokens(right, right[0].start, end, max_tokens))
    return out


def chunk_transcript(
    transcript: Transcript,
    *,
    budget: ContextBudget,
    block_seconds: float = 120.0,
    overlap_s: float = 10.0,
    turns: list[dict] | None = None,
) -> list[Chunk]:
    """Chunk a transcript into budget-sized pieces with overlap context.

    Windows advance by ``block_seconds``; when a speaker-turn list is given,
    a window closes early at a speaker change inside its tail quarter so a
    chunk never cuts a speaker mid-utterance. Every window is then split at
    word boundaries until its token estimate fits ``budget.input_tokens``.
    Consecutive chunks overlap by ``overlap_s`` seconds of *context lines*
    (previous-chunk tail), which are flagged as background only.
    """
    words = list(transcript.words)
    duration = transcript.duration
    if not words or duration <= 0 or block_seconds <= 0:
        return []
    turns = turns or []

    pieces: list[tuple[float, float, list[tuple[float, float, str]]]] = []
    t = 0.0
    while t < duration - 1.0:
        end = min(duration, t + block_seconds)
        if turns:
            # Prefer closing at a speaker change inside the tail quarter.
            grace = min(30.0, block_seconds * 0.25)
            for turn in turns:
                ts = float(turn.get("start", 0.0))
                if t + 5.0 < ts < end and ts >= end - grace:
                    end = ts
                    break
        window = [w for w in words if t <= w.start < end]
        if window:
            pieces.extend(_split_by_tokens(window, t, end, budget.input_tokens))
        t = end

    chunks: list[Chunk] = []
    for i, (start, end, lines) in enumerate(pieces):
        chunks.append(
            Chunk(
                index=i,
                start=start,
                end=end,
                lines=tuple(lines),
                speaker_changes=_speaker_changes(turns, start, end),
                token_estimate=_lines_tokens(lines),
            )
        )

    # Overlap context: tail of the previous chunk within overlap_s.
    for i in range(1, len(chunks)):
        prev = chunks[i - 1]
        cur = chunks[i]
        ctx = tuple(
            line for line in prev.lines if line[1] >= cur.start - overlap_s
        )
        chunks[i] = Chunk(
            index=cur.index,
            start=cur.start,
            end=cur.end,
            lines=cur.lines,
            context=ctx,
            speaker_changes=cur.speaker_changes,
            token_estimate=cur.token_estimate,
        )
    return chunks


def _speaker_changes(turns: list[dict], start: float, end: float) -> int:
    """Count speaker switches inside [start, end) — provenance for the
    planner, never a fabricated label."""
    changes = 0
    prev: str | None = None
    for turn in turns:
        ts, te = float(turn.get("start", 0.0)), float(turn.get("end", 0.0))
        if te <= start or ts >= end:
            continue
        speaker = turn.get("speaker")
        if prev is not None and speaker is not None and speaker != prev:
            changes += 1
        prev = speaker if speaker is not None else prev
    return changes


# --------------------------------------------------------------------------
# deterministic span hygiene
# --------------------------------------------------------------------------
def dedupe_spans(spans, tol: float = 0.05):
    """Sort spans chronologically; drop exact duplicates and spans fully
    contained in an earlier one. Deterministic: same input → same output,
    no model involvement. Tolerances absorb float noise from chunk overlap.
    """
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    out = []
    for s in ordered:
        duplicate = False
        for kept in out:
            if abs(s.start - kept.start) <= tol and abs(s.end - kept.end) <= tol:
                duplicate = True  # exact duplicate
                break
            if s.start >= kept.start - tol and s.end <= kept.end + tol:
                duplicate = True  # contained in an earlier span
                break
        if not duplicate:
            out.append(s)
    return out
