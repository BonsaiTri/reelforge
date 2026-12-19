# RF-15 — Editorial QA and focused repair (design)

Status: implemented 2026-12-19. Evidence: `PROGRESS.md` RF-15 section.

## Problem

Technical QA (RF-02/RF-05/RF-16 lineage) proves a file decodes, matches its
duration policy, and hits loudness targets. It cannot say whether the result is
coherent, well-paced, or faithful to the script. RF-15 adds a versioned
editorial layer that keeps those two things strictly separate.

## Design

1. **Versioned rubric** (`engine/editorial.py`, `RUBRIC_VERSION = 1`):
   eleven dimensions — hook, relevance, coherent_context, pacing, repetition,
   captions, speech_completeness, subject_framing, audio_consistency,
   visual_variety, runtime — each with a fixed method class:
   `deterministic` (local computation), `measurable` (mirrors a technical
   measurement), `model_rubric` (LLM judgment over supplied evidence only),
   `human` (owner/reviewer viewing). Subjective dimensions use a 1–5 scale;
   objective dimensions report measurements, never scores pretending to be
   judgment.

2. **Four report classifications** — every finding carries exactly one:
   `hard_technical_failure` (delegated to the existing QA gate, never
   re-judged here), `editorial_suggestion` (advisory), `not_applicable`
   (dimension does not apply to this job), `missing_evidence` (the required
   input or judge is unavailable). An unavailable judge can only produce
   `missing_evidence` — never a pass, never a score.

3. **Findings are traceable**: stable codes (`ED-PACE-001` …), dimension,
   severity (info/low/medium/high), scene id, exact timeline range
   (`t_start`/`t_end`), reason, an evidence dict, and an optional bounded
   repair spec. Source context and the user's pasted script are never
   modified by the review.

4. **Deterministic detectors** (no network, no LLM):
   - pacing: sub-second/abrupt clips, extreme length ratios, dead air between
     narration tracks, narration overrun;
   - repetition: overlapping source ranges between clips, repeated clip text;
   - captions: cues outside the timeline, flash cues (< 0.3 s), empty text;
   - speech completeness: narration coverage vs. the pasted script (counts,
     offsets within total duration);
   - runtime/audio consistency: mirror of the technical QA result — if the
     check is absent the finding is `missing_evidence`, not a pass;
   - subject framing: only from supplied detector signals; with none, the
     finding is `missing_evidence`. Visual observations are never fabricated
     from script/metadata alone.

5. **Model rubric** (LLM) covers hook, relevance, coherent context, visual
   variety. The judge receives only supplied evidence (EDL texts, hook,
   sections, transcript excerpt, narration stats) and an explicit constraint:
   no video frames were inspected — do not describe visuals beyond the
   evidence. Responses are schema-validated (int 1–5, reason, time refs);
   invalid or failed responses degrade to `missing_evidence`.

6. **Report verdict**: `hard_failure` (QA fails — delegated),
   `review_recommended` (medium/high suggestions), `partially_reviewed`
   (any dimension lacks evidence), else `editorially_clear`. Editorial
   verdicts never flip the ship/no-ship disposition until calibrated
   (spec: no single subjective aggregate as a hard gate).

7. **Bounded repair** (`run_repairs`): each finding maps to the minimal
   affected stage/scene and its genuine downstream dependencies. The loop is
   bounded by attempt count (`REELFORGE_REPAIR_ATTEMPTS`, default 1), a wall
   budget (`REELFORGE_REPAIR_BUDGET_S`, default 300), and a persistence rule:
   if the same finding code survives an attempt, the loop stops. Repairs run
   on a CANDIDATE artifact; the approved output is replaced only after the
   candidate passes re-run QA, and the previous approved file is retained
   (`*.prev`). Repair is disabled by default (`REELFORGE_REPAIR=0`).

## Boundaries

- No new editor UI; findings surface through the job manifest
  (`editorial_report.json`, job detail) and `reelforge review`.
- Technical QA remains the only hard gate; the editorial layer is advisory.
- Benchmark set (authorized talking-head/podcast/gaming/tutorial/motion media):
  UNMEASURED on this machine — no authorized benchmark source; deterministic
  tests use synthetic fixtures only, and no private media is committed.