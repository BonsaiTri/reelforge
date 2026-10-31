"""Cut-list primitives: dead air, filler words, and the arithmetic of removing spans.

These are the only editorial decisions that do not need a model. They also do most
of the work in long form: silence and filler are usually 10-25% of raw footage, and
removing them is the difference between "a VOD" and "an edit".
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.cache import Cache
from ..stages.transcribe import Word

FILLERS = {
    "um", "uh", "erm", "er", "ah", "eh", "hmm", "mm", "uhh", "umm",
    "like,", "you know,", "i mean,", "sort of,", "kind of,",
}


@dataclass(frozen=True)
class Span:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _rms_envelope(wav: Path, hop_s: float = 0.02) -> tuple[np.ndarray, float]:
    with wave.open(str(wav), "rb") as w:
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    hop = max(1, int(sr * hop_s))
    n = max(1, len(x) // hop)
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return rms, hop_s


def silence_spans(
    wav: Path,
    *,
    cache: Cache,
    threshold_db: float = -38.0,
    min_silence: float = 0.65,
    pad: float = 0.10,
) -> list[Span]:
    """Regions quieter than `threshold_db` for at least `min_silence` seconds.

    Padding is subtracted from the kept side, so we never clip the start of a word
    that whispers in just above the noise floor.
    """
    d = cache.dir_for(
        "silence",
        {
            "wav": cache.digest_file(wav),
            "thr": threshold_db,
            "min": min_silence,
            "pad": pad,
            "v": 2,
        },
    )
    out = d / "silence.json"

    if not Cache.hit(out, min_bytes=3):
        rms, hop = _rms_envelope(wav)
        db = 20 * np.log10(np.maximum(rms, 1e-7))
        quiet = db < threshold_db

        spans: list[Span] = []
        i = 0
        n = len(quiet)
        while i < n:
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < n and quiet[j]:
                j += 1
            start, end = i * hop, j * hop
            if end - start >= min_silence:
                spans.append(Span(start + pad, end - pad))
            i = j

        import json

        out.write_text(json.dumps([[s.start, s.end] for s in spans if s.end > s.start]))

    import json

    return [Span(a, b) for a, b in json.loads(out.read_text())]


def filler_spans(words: tuple[Word, ...] | list[Word]) -> list[Span]:
    """Standalone filler words. Only whole tokens: 'like' inside a sentence stays."""
    spans: list[Span] = []
    for i, w in enumerate(words):
        token = w.text.strip().lower().strip(".,!?")
        if token not in FILLERS:
            continue
        # A filler embedded in a sentence ("it was, like, huge") is prosody, not noise.
        prev_ok = i == 0 or words[i - 1].end < w.start - 0.12
        next_ok = i == len(words) - 1 or words[i + 1].start > w.end + 0.12
        if prev_ok or next_ok:
            spans.append(Span(w.start, w.end))
    return spans


def merge(spans: list[Span], gap: float = 0.05) -> list[Span]:
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: s.start)
    out = [Span(ordered[0].start, ordered[0].end)]
    for s in ordered[1:]:
        last = out[-1]
        if s.start <= last.end + gap:
            out[-1] = Span(last.start, max(last.end, s.end))
        else:
            out.append(Span(s.start, s.end))
    return out


def subtract(start: float, end: float, cuts: list[Span], *, min_keep: float = 0.25) -> list[Span]:
    """Remove `cuts` from [start, end], returning the surviving pieces."""
    if end <= start:
        return []
    kept: list[Span] = []
    cursor = start
    for c in merge(cuts):
        if c.end <= cursor:
            continue
        if c.start >= end:
            break
        if c.start > cursor:
            kept.append(Span(cursor, min(c.start, end)))
        cursor = max(cursor, min(c.end, end))
    if cursor < end:
        kept.append(Span(cursor, end))
    return [s for s in kept if s.duration >= min_keep]


def speech_ratio(words, start: float, end: float) -> float:
    """Fraction of a window covered by actual words. Low means dead air or B-roll."""
    span = max(0.001, end - start)
    spoken = sum(
        max(0.0, min(w.end, end) - max(w.start, start))
        for w in words
        if w.end > start and w.start < end
    )
    return min(1.0, spoken / span)
