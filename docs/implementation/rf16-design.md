# RF-16 — Technical QA and output publication gate (design)

Spec: `ReelForge-Master-Implementation-Spec.md` §RF-16. Builds on `engine/qa.py`
and the existing ship/no-ship semantics (RF-02/RF-05/RF-06). Existing verdict
meanings and audio thresholds are preserved; all additions are additive.

## 1. Report contract (versioned, additive)

`qa_report.json` gains additive fields — old consumers keep working:

```json
{
  "schema_version": 2,
  "video": "...", "verdict": "ship|no-ship", "qa_verdict": "ship|no-ship",
  "ok": true,
  "artifact_state": "approved|rendered_unapproved|missing",
  "checks": [
    {"name": "...", "status": "pass|warn|fail|skip|unverified", "detail": "...",
     "check_id": "qa.<name>", "applicability": "applicable|not_applicable",
     "required": true, "measurement": {...}, "timestamp": "", "reason": ""}
  ]
}
```

- New status `unverified`: a required check whose measurement was impossible.
  `QaResult.ok` now also fails when ANY `required` check is `unverified`
  (spec: "Do not treat an unverified required check as pass"). Existing checks
  never emit `unverified`, so prior verdicts are unchanged.
- `artifact_state` on the manifest (`details.artifact_state`):
  - `missing` — output absent/zero-byte (QA never runs);
  - `rendered_unapproved` — file exists, QA not passed (default during QA);
  - `approved` — QA ship verdict recorded.
- Dry-run records `details.qa = {applicable: false, status: "plan_only",
  reason: "dry run — no media rendered"}` — media QA is NOT APPLICABLE, never
  fabricated.

## 2. New/extended checks

| Check | Rule | Required when |
|---|---|---|
| `streams` (existing) | probe failure / missing stream → FAIL | always |
| `fps` (NEW in check_streams) | output fps vs source fps within max(0.5, 1%) → else FAIL | `expected_fps` supplied |
| `caption_bounds` (NEW) | every cue inside the FINAL output timeline `[0, duration]` (±0.05 s); no empty/whitespace cues; UNVERIFIED if cues given but no bounds | cues supplied |
| `duration` (existing) | RF-02 policy band; strict mode FAIL outside band | policy set |
| `loudness`/`true_peak` (existing) | measurement unavailable + required → FAIL (already the case) | `loudness_required` |
| `sync` (existing) | stream duration agreement max(0.3 s, 1%) | always |
| `blackdetect` (existing) | near-black outside intentional `windows` | always; windows = intentional blacks |
| `narration` (existing) | final duration ≥ narration end − 0.5 s | voice-over produced |

Caption bounds use the FINAL timeline `[0, Edl.duration]` — the output file
always starts at zero; the EDL clip span is source selection (RF-02's concern)
and its min-start is not an output boundary (a first synthetic overlay cue at
source t=0 proved the clip-span lower bound rejected valid renders).
Per-clip placement inside gaps is still the EDL/RF-02 concern; this gate
catches text burned outside the final timeline (invisible or frozen over end).

## 3. Pipeline wiring

- `_finish` builds caption cues ONCE (before QA) and passes them to both the
  technical gate and the RF-15 editorial review.
- `_qa_gate` verifies the output file exists and is non-zero BEFORE QA
  (`artifact_state: missing` + PipelineError otherwise), passes
  `expected_fps` from the resolved source `Media.fps_float` (when available)
  and `artifact_state="rendered_unapproved"`; records `approved` only on ship.
- `run_motion` keeps its existing gate (no source-fps expectation — the
  composition defines its own cadence); recorded, not silently changed.

## 4. Tests (spec list)

good output (schema + required verified); invalid/truncated container; decode
pass but wrong duration; missing expected audio; bad loudness; wrong dims; fps
mismatch; intentional black window vs unwanted black; sync offset; incomplete
narration; plan-only (dry run manifest); required check unavailable
(UNVERIFIED blocks); missing/stale artifact; failed repair keeps approved
artifact (covered by RF-15 wiring tests).

## 5. Limits (recorded)

- Text overflow/safe-zone: NOT implemented as a hard gate — no reliable text
  measurement exists in the pipeline (would need OCR/render-time metrics);
  reported as not-applicable rather than faked.
- "Missing essential overlay" detection: not implemented — overlay presence is
  a pipeline-construction fact, not a probeable property; recorded.
- Provenance: source digest is already in the manifest (`source` field +
  artifact fingerprints); stale detection is bounded to existence/size checks
  at the gate (full mtime-vs-manifest comparison deferred to RF-18 audit).