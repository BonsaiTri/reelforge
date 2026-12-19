# RF-10 — Reproducible performance benchmark suite (design)

Spec: master spec §RF-10. Baseline recorded early (this machine, 2026-12-19);
final measurements repeat the same protocol after later tasks (RF-11+).

## 1. Runner

`reelforge/bench.py` + CLI `reelforge bench`:

- `reelforge bench [--workloads B1,B5] [--samples N] [--out DIR] [--live]`
- Outputs per run: `results.json` (raw samples + aggregates), `results.csv`
  (one row per sample), `REPORT.md` (comparison table). Raw results preserved.
- Every workload record carries: build id, OS/CPU/GPU/RAM, FFmpeg/ffprobe
  versions, backend/model identity (stub vs live, disclosed), per-stage wall
  time (`Job.stage_times`, additive manifest field added with RF-10), cache
  hit/miss counters, LLM call counts, output size/resolution/duration/audio,
  QA disposition, effective scheduler limits.

## 2. Determinism and isolation

- Fixtures are FFmpeg-synthetic (testsrc2 + sine) — same content hash on any
  machine with the same FFmpeg build; hashes recorded per run.
- Default backends are deterministic stubs (fixed transcript words, fixed plan
  reply). Render comparisons (B5/B6/B8) use a fixed EDL — no LLM in the loop.
  `--live` opts into real providers and is disclosed in every record.
- Every run gets its own `REELFORGE_WORK` cache root under the bench output
  dir. The user cache is never read, written or deleted. Cold = fresh root per
  sample; warm = the root is kept and re-run.
- Scheduler limits are recorded per sample (effective config), so baseline and
  candidate runs are comparable.

## 3. Workload mapping

| ID | Fixture | Entry point | Measurements |
|---|---|---|---|
| B1 | 60 s synthetic clip | `run_short` cold, stubs | ASR/plan/render/QA stage times, wall |
| B2 | 120 s synthetic clip | `run_longform` cold, stubs | stage scaling, wall |
| B3 | 4-scene pasted motion script | `run_motion` `script_text`, silent TTS stub | composition render, mux, QA; TTS synthesis `unmeasured` (no provider reachable) |
| B4 | 8-scene pasted motion script | `run_motion` `script_text`, silent TTS stub | memory, disk, duration, scene scaling |
| B5 | exact rerun of B1 | `run_short` warm | warm wall, calls avoided (LLM calls == 0), cache hits |
| B6 | fixed EDL, one clip changed | `render_from_edl` ×2 | regenerated dependency count (cache miss delta), wall |
| B7 | 3 queued B1-style jobs | threads + scheduler | effective throughput, queue delay, peak process memory |
| B8 | fixed EDL | `render_from_edl` software vs hardware | end-to-end latency, size/bitrate, fidelity (duration/audio) |
| B9 | stub LLM fails at plan once | `run_short` → `resume_job` | recovery wall, attempts, preserved stage outputs |

TTS stub for B3/B4: silent WAVs via the same TTS interface, monkeypatched for
the bench process only and disclosed — provider-real TTS timing is
`unmeasured` until a provider is reachable (RF-14).

B9 resume injects the same stubs by wrapping `pipeline.run_short` for the
resume call only (resume_job takes no backend injection); disclosed.

## 4. Measurement rules

- ≥3 samples per scenario by default (`--samples`); report median + min/max
  and disclose sample count. Heavy workloads may run with fewer samples — the
  count is always in the record.
- Peak memory: process-only sampler thread (WorkingSetSize/ru_maxrss), 0.25 s
  interval, labelled process-only. GPU: system-wide probe when available,
  else `unmeasured` with reason.
- A result is only a win if output correctness holds (duration, audio present,
  QA ship) — the runner records correctness fields next to timings.
- Unmeasurable items → `"unmeasured"` + reason string, never a guess.

## 5. Baseline evidence

Baseline run outputs are preserved under
`docs/implementation/benchmarks/baseline-2026-12-19/` (public synthetic
fixtures only; no private media).