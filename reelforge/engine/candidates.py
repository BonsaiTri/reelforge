"""Candidate clip windows: where the file is loud, busy, and talked-about.

Produces ranked windows to hand to the director. Deterministic and inspectable --
if the reel is bad you can usually see why here, before blaming the LLM.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cache import Cache
from .signals import Signals
from .transcribe import Transcript

# How much each signal counts, per content type.
PROFILES: dict[str, dict[str, float]] = {
    "gaming": {"rms_max": 0.34, "flux_max": 0.26, "motion_mean": 0.14, "rms_mean": 0.14, "speech": 0.12},
    "talking": {"speech": 0.36, "rms_max": 0.20, "flux_max": 0.16, "rms_mean": 0.18, "motion_mean": 0.10},
    "generic": {"rms_max": 0.26, "flux_max": 0.22, "motion_mean": 0.20, "rms_mean": 0.16, "speech": 0.16},
}


@dataclass(frozen=True)
class Candidate:
    start: float
    end: float
    score: float
    features: dict
    text: str
    why: str

    @property
    def duration(self) -> float:
        return self.end - self.start


def _z(values: list[float]) -> list[float]:
    a = np.asarray(values, dtype=np.float64)
    std = a.std()
    return list((a - a.mean()) / std) if std > 1e-9 else [0.0] * len(a)


def _speech_density(transcript: Transcript, start: float, end: float) -> float:
    words = [w for w in transcript.words if start <= w.start < end]
    span = max(0.5, end - start)
    return len(words) / span


def _text_in(transcript: Transcript, start: float, end: float) -> str:
    return " ".join(w.text for w in transcript.words if start <= w.start < end)


def _windows(scenes: list[tuple[float, float]], duration: float, min_len: float, max_len: float) -> list[tuple[float, float]]:
    """Scene-aligned windows, plus a sliding grid so long scenes still get sampled."""
    out: dict[tuple[int, int], tuple[float, float]] = {}

    def add(a: float, b: float) -> None:
        a = max(0.0, round(a, 2))
        b = min(duration, round(b, 2))
        if b - a >= min_len:
            out[(int(a * 10), int(b * 10))] = (a, b)

    for s, e in scenes:
        if e - s < min_len:
            continue
        if e - s <= max_len:
            add(s, e)
        else:
            step = max_len * 0.55
            t = s
            while t < e - min_len:
                add(t, min(e, t + max_len))
                t += step

    # Sliding grid at two scales, to catch action inside a single long shot.
    for length in (max_len, max(max_len * 1.8, 12.0)):
        step = length * 0.5
        t = 0.0
        while t < duration - min_len:
            add(t, t + length)
            t += step

    return list(out.values())


def _transcript_digest(transcript: Transcript) -> str:
    """Content hash of the transcript *words*.

    The cache key must fingerprint the words themselves, not the source audio:
    the audio is unchanged when you swap --model / --asr-quality, but the words
    (and the `text` / `speech` features computed from them) are not.
    """
    h = hashlib.sha256()
    h.update(f"{transcript.language}|{transcript.model}|{transcript.backend}".encode("utf-8"))
    for w in transcript.words:
        h.update(f"{w.text}|{w.start:.3f}|{w.end:.3f}|{w.provenance}\0".encode("utf-8"))
    return h.hexdigest()[:16]


def build(
    *,
    signals: Signals,
    transcript: Transcript,
    scenes: list[tuple[float, float]],
    duration: float,
    cache: Cache,
    profile: str = "gaming",
    min_len: float = 5.0,
    max_len: float = 20.0,
    top: int = 24,
    source_digest: str = "",
) -> list[Candidate]:
    d = cache.dir_for(
        "candidates",
        {
            "signals": signals.n,
            "scenes": len(scenes),
            "profile": profile,
            "min": min_len,
            "max": max_len,
            "top": top,
            "src": source_digest,
            "tr": _transcript_digest(transcript),
            "v": 3,
        },
    )
    out = d / "candidates.json"
    if Cache.hit(out, min_bytes=10):
        return [
            Candidate(c["start"], c["end"], c["score"], c["features"], c["text"], c["why"])
            for c in json.loads(out.read_text())
        ]

    weights = PROFILES.get(profile, PROFILES["generic"])
    raw = _windows(scenes, duration, min_len, max_len)

    rows = []
    for a, b in raw:
        feats = signals.window(a, b)
        feats["speech"] = _speech_density(transcript, a, b)
        feats["cuts"] = sum(1 for s, _ in scenes if a <= s < b)
        rows.append({"start": a, "end": b, "features": feats})

    if not rows:
        return []

    for key in {k for row in rows for k in row["features"]}:
        zs = _z([row["features"][key] for row in rows])
        for row, z in zip(rows, zs):
            row["features"][f"z_{key}"] = round(z, 3)

    for row in rows:
        f = row["features"]
        row["score"] = float(sum(w * f.get(f"z_{k}", 0.0) for k, w in weights.items()))

    rows.sort(key=lambda r: r["score"], reverse=True)

    # Greedy non-maximum suppression: near-duplicate windows waste the reel.
    picked: list[dict] = []
    for row in rows:
        if len(picked) >= top:
            break
        clash = False
        for p in picked:
            overlap = min(row["end"], p["end"]) - max(row["start"], p["start"])
            if overlap > 0.25 * min(row["end"] - row["start"], p["end"] - p["start"]):
                clash = True
                break
        if not clash:
            picked.append(row)

    picked.sort(key=lambda r: r["start"])

    candidates: list[Candidate] = []
    for row in picked:
        f = row["features"]
        drivers = sorted(
            ((k, f.get(f"z_{k}", 0.0)) for k in weights), key=lambda kv: kv[1], reverse=True
        )[:2]
        why = ", ".join(f"{k} z={z:+.2f}" for k, z in drivers if z > 0) or "baseline"
        candidates.append(
            Candidate(
                start=row["start"],
                end=row["end"],
                score=round(row["score"], 3),
                features={k: round(v, 3) for k, v in f.items() if not k.startswith("z_")},
                text=_text_in(transcript, row["start"], row["end"]),
                why=why,
            )
        )

    out.write_text(
        json.dumps([c.__dict__ for c in candidates], indent=1, ensure_ascii=False)
    )
    return candidates
