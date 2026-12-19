"""RF-15 — Editorial QA: a versioned rubric, deterministic detectors, and
bounded focused repair.

The technical QA gate (``engine/qa.py``) decides ship/no-ship from measured
facts. This module adds the editorial layer on top of it and keeps the two
strictly separate:

* every finding carries exactly one classification — ``hard_technical_failure``
  (delegated to the QA gate), ``editorial_suggestion`` (advisory),
  ``not_applicable``, or ``missing_evidence``;
* an unavailable judge can only ever produce ``missing_evidence`` — never a
  pass, never a score;
* deterministic detectors never fabricate visual observations: subject
  framing is reported only from supplied detector signals;
* the model rubric judges ONLY supplied evidence and states its limit;
* repair is bounded (attempts + wall budget + persistence rule) and never
  overwrites an approved output until the replacement passed re-run QA.

Editorial verdicts are advisory: they do not flip the ship/no-ship
disposition until calibrated (spec RF-15).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

RUBRIC_VERSION = 1

# --- finding classifications (exactly one per finding) ---------------------
CLASS_HARD = "hard_technical_failure"
CLASS_SUGGESTION = "editorial_suggestion"
CLASS_NA = "not_applicable"
CLASS_MISSING = "missing_evidence"

SEVERITIES = ("info", "low", "medium", "high")

# --- dimension method classes ---------------------------------------------
METHOD_DETERMINISTIC = "deterministic"
METHOD_MEASURABLE = "measurable"
METHOD_MODEL = "model_rubric"
METHOD_HUMAN = "human"


@dataclass(frozen=True)
class Dimension:
    key: str
    label: str
    method: str
    subjective: bool  # True -> 1-5 rubric scale when a judge is available


DIMENSIONS: dict[str, Dimension] = {d.key: d for d in (
    Dimension("hook", "Opening / hook", METHOD_MODEL, True),
    Dimension("relevance", "Relevance of selected clips", METHOD_MODEL, True),
    Dimension("coherent_context", "Coherent context / complete thoughts", METHOD_MODEL, True),
    Dimension("pacing", "Pacing (clip lengths, dead air)", METHOD_DETERMINISTIC, True),
    Dimension("repetition", "Repetition (ranges, text, composition)", METHOD_DETERMINISTIC, True),
    Dimension("captions", "Caption bounds, fit, timing", METHOD_MEASURABLE, False),
    Dimension("speech_completeness", "Speech completeness vs script", METHOD_DETERMINISTIC, False),
    Dimension("subject_framing", "Subject framing / tracked content", METHOD_HUMAN, True),
    Dimension("audio_consistency", "Audio consistency (loudness/peak/silence)", METHOD_MEASURABLE, False),
    Dimension("visual_variety", "Visual variety / scene design", METHOD_MODEL, True),
    Dimension("runtime", "Runtime adherence", METHOD_MEASURABLE, False),
)}

MODEL_DIMENSIONS = ("hook", "relevance", "coherent_context", "visual_variety")


@dataclass(frozen=True)
class Finding:
    """One traceable editorial observation."""

    code: str                      # stable, e.g. "ED-PACE-001"
    dimension: str
    classification: str            # CLASS_* — exactly one
    severity: str                  # SEVERITIES
    reason: str
    scene_id: str | None = None    # e.g. "clip-3", "scene-02"
    t_start: float | None = None   # exact final-timeline range
    t_end: float | None = None
    evidence: dict = field(default_factory=dict)
    repair: dict | None = None     # bounded repair spec (stage/scene/action)

    def as_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# deterministic detectors
# ---------------------------------------------------------------------------

SUBSECOND_CLIP = 0.8      # s — below MIN_CLIP (1.0) territory; abrupt cut risk
DEAD_AIR_S = 2.0          # s — narration gap that reads as dead air
LENGTH_RATIO = 4.0        # max clip length vs. mean clip length
FLASH_CUE_S = 0.3         # s — caption shorter than this flashes
OVERLAP_TOL = 0.5         # s — source-range overlap tolerance


def _f(code: str, dim: str, sev: str, reason: str, **kw) -> Finding:
    return Finding(code=code, dimension=dim, classification=CLASS_SUGGESTION,
                   severity=sev, reason=reason, **kw)


def detect_pacing(edl, tracks=None, *, dead_air_s: float = DEAD_AIR_S) -> list[Finding]:
    """Clip-length distribution, abrupt cuts, and narration dead air.

    ``tracks`` is an iterable of ``(start, end)`` narration segments on the
    FINAL timeline (or None when the job has no narration).
    """
    out: list[Finding] = []
    clips = list(edl.clips)
    if not clips:
        return out
    durations = [c.duration for c in clips]
    mean = sum(durations) / len(durations)

    for i, (c, d) in enumerate(zip(clips, durations, strict=True)):
        if d < SUBSECOND_CLIP:
            out.append(_f(
                "ED-PACE-001", "pacing", "medium",
                f"clip {i} is {d:.2f}s — a sub-second cut reads as an abrupt flash",
                scene_id=f"clip-{i}", t_start=c.start, t_end=c.end,
                evidence={"duration_s": round(d, 3)},
                repair={"stage": "plan", "scene": f"clip-{i}",
                        "action": "extend or drop the clip", "bounded": True},
            ))
        elif mean > 0 and d > LENGTH_RATIO * mean:
            out.append(_f(
                "ED-PACE-002", "pacing", "low",
                f"clip {i} is {d:.2f}s — {d / mean:.1f}x the mean clip length",
                scene_id=f"clip-{i}", t_start=c.start, t_end=c.end,
                evidence={"duration_s": round(d, 3), "mean_s": round(mean, 3)},
                repair={"stage": "plan", "scene": f"clip-{i}",
                        "action": "split the clip", "bounded": True},
            ))

    if tracks:
        segs = sorted((float(start), float(end)) for start, end in tracks)
        prev_end = 0.0
        for start, end in segs:
            if start - prev_end > dead_air_s:
                out.append(_f(
                    "ED-PACE-003", "pacing", "low",
                    f"{start - prev_end:.2f}s of silence before the narration "
                    f"segment at {start:.2f}s",
                    t_start=round(prev_end, 3), t_end=round(start, 3),
                    evidence={"gap_s": round(start - prev_end, 3)},
                ))
            prev_end = max(prev_end, end)
    return out


def detect_repetition(edl) -> list[Finding]:
    """Duplicate source ranges and repeated clip text."""
    out: list[Finding] = []
    clips = list(edl.clips)
    for i in range(len(clips)):
        for j in range(i + 1, len(clips)):
            a, b = clips[i], clips[j]
            overlap = min(a.end, b.end) - max(a.start, b.start)
            if overlap > OVERLAP_TOL:
                out.append(_f(
                    "ED-REP-001", "repetition", "medium",
                    f"clips {i} and {j} reuse overlapping source ranges "
                    f"({overlap:.2f}s overlap)",
                    scene_id=f"clip-{i}", t_start=max(a.start, b.start),
                    t_end=min(a.end, b.end),
                    evidence={"overlap_s": round(overlap, 3),
                              "clips": [i, j]},
                    repair={"stage": "plan", "scene": f"clip-{j}",
                            "action": "replace the duplicated range", "bounded": True},
                ))
    texts: dict[str, list[int]] = {}
    for i, c in enumerate(clips):
        t = (c.text or "").strip().lower()
        if t:
            texts.setdefault(t, []).append(i)
    for _t, idxs in texts.items():
        if len(idxs) >= 3:
            out.append(_f(
                "ED-REP-002", "repetition", "low",
                f"identical clip text appears {len(idxs)} times (clips "
                f"{', '.join(str(i) for i in idxs)})",
                evidence={"count": len(idxs), "clips": idxs},
            ))
    return out


def detect_captions(cues, duration: float) -> list[Finding] | None:
    """Caption timeline bounds and flash cues. Returns None when there are no
    captions at all (the caller records not_applicable / missing_evidence)."""
    if cues is None:
        return None
    out: list[Finding] = []
    for k, cue in enumerate(cues):
        if cue.end > duration + 0.05 or cue.start < -0.05:
            out.append(_f(
                "ED-CAP-001", "captions", "medium",
                f"caption {k} lies outside the timeline ([{cue.start:.2f}, "
                f"{cue.end:.2f}] vs duration {duration:.2f}s)",
                scene_id=f"caption-{k}", t_start=cue.start, t_end=cue.end,
                evidence={"start": cue.start, "end": cue.end, "duration": duration},
                repair={"stage": "subtitles", "scene": f"caption-{k}",
                        "action": "re-time or drop the caption", "bounded": True},
            ))
        elif cue.duration < FLASH_CUE_S:
            out.append(_f(
                "ED-CAP-002", "captions", "low",
                f"caption {k} is on screen for only {cue.duration:.2f}s — too brief to read",
                scene_id=f"caption-{k}", t_start=cue.start, t_end=cue.end,
                evidence={"duration_s": round(cue.duration, 3)},
            ))
        if not (cue.text or "").strip():
            out.append(_f(
                "ED-CAP-003", "captions", "high",
                f"caption {k} has no text",
                scene_id=f"caption-{k}", t_start=cue.start, t_end=cue.end,
            ))
    return out


def detect_speech_completeness(script_text: str, tracks, total_seconds: float) -> list[Finding] | None:
    """Narration coverage vs. the pasted script. Returns None when the job has
    no voice-over (not applicable) — never a fabricated pass."""
    if tracks is None:
        return None
    out: list[Finding] = []
    if not script_text.strip():
        return out
    segs = sorted((float(start), float(end)) for start, end in tracks)
    if not segs:
        out.append(_f(
            "ED-VOX-001", "speech_completeness", "high",
            "a voice-over script was supplied but no narration segments were produced",
            evidence={"script_chars": len(script_text.strip())},
            repair={"stage": "tts", "scene": None,
                    "action": "synthesize the narration", "bounded": True},
        ))
        return out
    if segs[0][0] > 1.0:
        out.append(_f(
            "ED-VOX-002", "speech_completeness", "low",
            f"narration starts {segs[0][0]:.2f}s into the video — the opening is silent",
            t_start=0.0, t_end=round(segs[0][0], 3),
            evidence={"first_offset_s": round(segs[0][0], 3)},
        ))
    if total_seconds > 0:
        last_end = max(end for _, end in segs)
        if last_end > total_seconds + 0.5:
            out.append(_f(
                "ED-VOX-003", "speech_completeness", "high",
                f"narration extends past the end of the video "
                f"({last_end:.2f}s > {total_seconds:.2f}s)",
                t_start=round(total_seconds, 3), t_end=round(last_end, 3),
                evidence={"narration_end_s": round(last_end, 3),
                          "video_end_s": round(total_seconds, 3)},
            ))
    return out


def mirror_qa(qa_result) -> list[Finding]:
    """Mirror technical QA outcomes into the editorial report.

    Technical failures stay HARD findings (delegated, never re-judged);
    warnings become suggestions. A missing technical check is reported as
    missing evidence — an unavailable check is never a pass.
    """
    out: list[Finding] = []
    if qa_result is None:
        out.append(Finding(
            code="ED-QA-000", dimension="runtime", classification=CLASS_MISSING,
            severity="info",
            reason="no technical QA result was supplied — runtime/audio checks "
                   "could not be mirrored",
        ))
        return out
    dim_for = {"duration_adherence": "runtime", "loudness": "audio_consistency",
               "true_peak": "audio_consistency", "sync": "audio_consistency",
               "narration": "speech_completeness", "blackdetect": "pacing",
               "decode": "runtime", "streams": "runtime"}
    for check in qa_result.checks:
        dim = dim_for.get(check.name, "runtime")
        if check.status == "fail":
            out.append(Finding(
                code=f"ED-QA-{check.name.upper()}", dimension=dim,
                classification=CLASS_HARD, severity="high",
                reason=f"technical QA failure: {check.name} — {check.detail}",
                evidence={"check": check.name, "detail": check.detail},
            ))
        elif check.status == "warn":
            out.append(_f(
                f"ED-QAW-{check.name.upper()}", dim, "low",
                f"technical QA warning: {check.name} — {check.detail}",
                evidence={"check": check.name, "detail": check.detail},
            ))
    return out


def framing_findings(signals) -> list[Finding]:
    """Subject framing from supplied detector signals ONLY. With no signals the
    finding is missing evidence — visual observations are never fabricated
    from script or metadata alone."""
    if signals is None:
        return [Finding(
            code="ED-FRM-000", dimension="subject_framing",
            classification=CLASS_MISSING, severity="info",
            reason="no subject/detector signals were supplied for this job — "
                   "framing cannot be judged without them; owner viewing required",
        )]
    out: list[Finding] = []
    low_conf = getattr(signals, "low_confidence", None) or []
    for s in low_conf:
        out.append(_f(
            "ED-FRM-001", "subject_framing", "medium",
            f"low-confidence framing signal at {getattr(s, 't', 0.0):.2f}s",
            t_start=getattr(s, "t", None),
            evidence={"signal": str(s)},
        ))
    return out


# ---------------------------------------------------------------------------
# model rubric (LLM over supplied evidence only)
# ---------------------------------------------------------------------------

REVIEW_SYSTEM_PROMPT = (
    "You are an editorial reviewer for short-form video edits. You have NOT "
    "inspected any video frames. Judge only from the evidence supplied in the "
    "user message. Never describe visual content beyond what the evidence "
    "states; if a dimension cannot be judged from the evidence, set its score "
    "to null and explain why in the reason. Return a JSON object with one key "
    "per requested dimension, each {\"score\": 1-5 or null, \"reason\": string, "
    "\"refs\": [optional timeline ranges]}."
)


def build_review_evidence(edl, transcript=None, tracks=None) -> dict:
    """Compact, honest evidence payload for the model rubric."""
    clips = [
        {"index": i, "start": round(c.start, 2), "end": round(c.end, 2),
         "duration": round(c.duration, 2), "text": (c.text or "")[:200],
         "why": (c.why or "")[:160]}
        for i, c in enumerate(edl.clips)
    ]
    payload = {
        "hook": edl.hook or "",
        "title": edl.title or "",
        "mode": edl.mode,
        "total_seconds": round(edl.duration, 2),
        "sections": [{"title": s.title, "at": round(s.at, 2)} for s in edl.sections],
        "clips": clips,
        "transcript_excerpt": (transcript.text[:1200] if transcript else ""),
        "narration_segments": len(list(tracks)) if tracks else 0,
        "frames_inspected": False,
    }
    return payload


def _validate_review(payload, requested) -> dict:
    """Strict validation: int 1-5 or null per requested dimension."""
    if not isinstance(payload, dict):
        raise ValueError("review payload must be an object")
    out: dict[str, dict] = {}
    for dim in requested:
        entry = payload.get(dim)
        if not isinstance(entry, dict):
            raise ValueError(f"dimension {dim!r} missing or not an object")
        score = entry.get("score")
        if score is not None:
            if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
                raise ValueError(f"dimension {dim!r}: score must be an int 1-5 or null")
        reason = entry.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"dimension {dim!r}: reason must be a non-empty string")
        refs = entry.get("refs") or []
        out[dim] = {"score": score, "reason": reason.strip(), "refs": refs}
    return out


def review_with_llm(llm, edl, transcript=None, tracks=None, *,
                    dimensions=MODEL_DIMENSIONS, deadline_s: float = 60.0):
    """Run the model rubric. Returns (scores, findings). Any failure — no LLM,
    transport error, invalid payload — yields missing-evidence findings, never
    a fabricated score."""
    findings: list[Finding] = []
    scores: dict[str, int | None] = {}
    if llm is None:
        for dim in dimensions:
            findings.append(Finding(
                code=f"ED-MDL-{dim.upper()}", dimension=dim,
                classification=CLASS_MISSING, severity="info",
                reason=f"no LLM judge available — {dim} not reviewed "
                       "(missing evidence, not a pass)",
            ))
        return scores, findings
    evidence = build_review_evidence(edl, transcript=transcript, tracks=tracks)
    user = (
        "Editorial evidence (no frames were inspected):\n"
        + json.dumps(evidence, ensure_ascii=False)
        + f"\n\nJudge dimensions: {', '.join(dimensions)}."
    )
    try:
        payload = llm.json(
            [{"role": "system", "content": REVIEW_SYSTEM_PROMPT},
             {"role": "user", "content": user}],
            validate=lambda p: _validate_review(p, dimensions),
            attempts=2, deadline_s=deadline_s, temperature=0.1,
        )
    except Exception as exc:  # noqa: BLE001 — judge failure must never pass
        for dim in dimensions:
            findings.append(Finding(
                code=f"ED-MDL-{dim.upper()}", dimension=dim,
                classification=CLASS_MISSING, severity="info",
                reason=f"LLM review unavailable ({type(exc).__name__}: {exc}) — "
                       f"{dim} not reviewed",
            ))
        return scores, findings
    for dim, entry in payload.items():
        if entry["score"] is None:
            findings.append(Finding(
                code=f"ED-MDL-{dim.upper()}", dimension=dim,
                classification=CLASS_MISSING, severity="info",
                reason=f"judge withheld a score: {entry['reason']}",
            ))
        else:
            scores[dim] = entry["score"]
            refs = entry.get("refs") or []
            t_start = None
            if refs and isinstance(refs[0], (list, tuple)) and len(refs[0]) == 2:
                try:
                    t_start = float(refs[0][0])
                except (TypeError, ValueError):
                    t_start = None
            if entry["score"] <= 2:
                findings.append(_f(
                    f"ED-MDL-{dim.upper()}", dim, "medium",
                    f"editorial review scored {dim} {entry['score']}/5: {entry['reason']}",
                    t_start=t_start,
                    evidence={"score": entry["score"], "refs": refs},
                    repair={"stage": "plan", "scene": None,
                            "action": f"address {dim} in the edit plan",
                            "bounded": True},
                ))
    return scores, findings


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

VERDICT_HARD = "hard_failure"
VERDICT_REVIEW = "review_recommended"
VERDICT_PARTIAL = "partially_reviewed"
VERDICT_CLEAR = "editorially_clear"


@dataclass
class EditorialReport:
    rubric_version: int = RUBRIC_VERSION
    findings: list[Finding] = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if any(f.classification == CLASS_HARD for f in self.findings):
            return VERDICT_HARD
        if any(f.classification == CLASS_SUGGESTION and f.severity in ("medium", "high")
               for f in self.findings):
            return VERDICT_REVIEW
        if any(f.classification == CLASS_MISSING for f in self.findings):
            return VERDICT_PARTIAL
        return VERDICT_CLEAR

    @property
    def hard_failures(self) -> list[Finding]:
        return [f for f in self.findings if f.classification == CLASS_HARD]

    @property
    def suggestions(self) -> list[Finding]:
        return [f for f in self.findings if f.classification == CLASS_SUGGESTION]

    def as_dict(self) -> dict:
        return {
            "rubric_version": self.rubric_version,
            "verdict": self.verdict,
            "scores": self.scores,
            "notes": self.notes,
            "findings": [f.as_dict() for f in self.findings],
            "counts": {
                "hard": len(self.hard_failures),
                "suggestions": len(self.suggestions),
                "missing_evidence": sum(1 for f in self.findings
                                        if f.classification == CLASS_MISSING),
                "not_applicable": sum(1 for f in self.findings
                                      if f.classification == CLASS_NA),
            },
        }

    def summary(self) -> str:
        c = self.as_dict()["counts"]
        return (f"editorial {self.verdict} (v{self.rubric_version}: {c['hard']} hard, "
                f"{c['suggestions']} suggestions, {c['missing_evidence']} missing evidence)")

    def lines(self) -> list[str]:
        return [
            f"  {f.classification:22} {f.code:16} {f.severity:6} "
            f"{f.scene_id or '-':10} {f.reason}"
            for f in self.findings
        ]

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        import json as _json
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(_json.dumps(self.as_dict(), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        tmp.replace(p)
        return p


def run_editorial_review(
    edl,
    *,
    cues=None,
    transcript=None,
    tracks=None,
    script_text: str | None = None,
    signals=None,
    qa_result=None,
    llm=None,
    deadline_s: float = 60.0,
) -> EditorialReport:
    """Run every detector + the model rubric and classify the result.

    ``tracks`` is ``[(start, end), ...]`` narration segments on the final
    timeline (None = no narration); ``cues`` None = no captions were produced;
    ``qa_result`` is the technical QA result to mirror. Deterministic detectors
    never need network access.
    """
    report = EditorialReport()
    report.findings.extend(detect_pacing(edl, tracks))
    report.findings.extend(detect_repetition(edl))

    cap = detect_captions(cues, edl.duration)
    if cap is None:
        if cues is None:
            report.findings.append(Finding(
                code="ED-CAP-000", dimension="captions", classification=CLASS_NA,
                severity="info",
                reason="no captions were produced for this job — caption bounds "
                       "not applicable",
            ))
    else:
        report.findings.extend(cap)

    vox = detect_speech_completeness(script_text or "", tracks, edl.duration)
    if vox is None:
        report.findings.append(Finding(
            code="ED-VOX-000", dimension="speech_completeness",
            classification=CLASS_NA, severity="info",
            reason="no voice-over script for this job — speech completeness "
                   "not applicable",
        ))
    else:
        report.findings.extend(vox)

    report.findings.extend(mirror_qa(qa_result))
    report.findings.extend(framing_findings(signals))

    scores, model_findings = review_with_llm(
        llm, edl, transcript=transcript, tracks=tracks, deadline_s=deadline_s,
    )
    report.scores = scores
    report.findings.extend(model_findings)
    return report


# ---------------------------------------------------------------------------
# bounded focused repair
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RepairSpec:
    code: str
    dimension: str
    stage: str
    scene: str | None
    action: str

    def as_dict(self) -> dict:
        return asdict(self)


def repair_specs(findings) -> list[RepairSpec]:
    """Map findings to the MINIMAL affected stage/scene. Findings without a
    bounded repair spec are not repairable here (recorded as suggestions)."""
    out: list[RepairSpec] = []
    seen: set[str] = set()
    for f in findings:
        spec = f.repair
        if not spec or f.classification != CLASS_SUGGESTION:
            continue
        if f.code in seen:
            continue
        seen.add(f.code)
        out.append(RepairSpec(
            code=f.code, dimension=f.dimension,
            stage=str(spec.get("stage", "plan")),
            scene=spec.get("scene"),
            action=str(spec.get("action", "")),
        ))
    return out


@dataclass
class RepairOutcome:
    attempts: int = 0
    applied: list[str] = field(default_factory=list)
    stopped_reason: str = ""
    log: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.stopped_reason.startswith("failure")

    def as_dict(self) -> dict:
        return asdict(self)


def run_repairs(
    findings,
    *,
    runner: Callable[[RepairSpec, int], Path | None],
    validate: Callable[[Path], bool],
    max_attempts: int = 1,
    budget_s: float | None = None,
    log=None,
) -> RepairOutcome:
    """Bounded repair loop (spec RF-15).

    ``runner(spec, attempt)` produces a CANDIDATE artifact path (or None when
    the repair is not applicable). ``validate(candidate)`` must re-run the
    final QA on the candidate. Rules:

    * attempts are bounded by ``max_attempts`` and ``budget_s``;
    * a finding code that persists after an attempt stops the loop (no
      recursive rerender);
    * the approved output is NEVER overwritten until the candidate validated —
      replacement is the caller's job only after ``validate`` returns True,
      and the previous approved file must be retained by the caller.
    """
    log = log or (lambda msg: None)
    outcome = RepairOutcome()
    specs = repair_specs(findings)
    if not specs:
        outcome.stopped_reason = "no bounded repair specs"
        return outcome
    deadline = time.monotonic() + budget_s if budget_s else None
    codes = {s.code for s in specs}
    for attempt in range(1, max_attempts + 1):
        if deadline is not None and time.monotonic() > deadline:
            outcome.stopped_reason = "budget_exhausted"
            outcome.log.append(f"repair stopped: wall budget exhausted "
                               f"({budget_s}s)")
            return outcome
        progressed = False
        for spec in specs:
            candidate = runner(spec, attempt)
            outcome.attempts += 1
            if candidate is None:
                outcome.log.append(f"{spec.code}: repair not applicable "
                                   f"(stage={spec.stage})")
                continue
            if not validate(candidate):
                outcome.log.append(f"{spec.code}: candidate failed re-run QA — "
                                   f"approved output kept")
                outcome.stopped_reason = "failure:candidate_failed_qa"
                return outcome
            outcome.applied.append(spec.code)
            codes.discard(spec.code)
            progressed = True
            outcome.log.append(f"{spec.code}: repair applied (attempt {attempt})")
        if not codes:
            outcome.stopped_reason = "all findings resolved"
            return outcome
        if not progressed:
            outcome.stopped_reason = "issue_persisted"
            outcome.log.append(f"repair stopped: findings persist "
                               f"({', '.join(sorted(codes))})")
            return outcome
    outcome.stopped_reason = "attempts_exhausted"
    return outcome
