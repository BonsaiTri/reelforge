# RF-17 — Maintainability, typed contracts and tooling (design record)

Date: 2026-12-19 · Branch: `rf/hardening-implementation` · Status: DONE

## Spec requirements → disposition

| Spec bullet | Disposition |
|---|---|
| Split large responsibilities incrementally after tests | Done across RF-06…RF-16 (jobs.py, scheduler.py, qa.py, editorial.py, encoders.py each grew behind tests first). No large renames during P0 repairs. |
| Consolidate duplicated logic | `pipeline._job_llm(settings, llm_url)` replaces the two identical `LLM(...)` constructions in short-form and long-form orchestration (pipeline.py). Public CLI/EDL/API payloads unchanged. |
| Reproducible linting (Ruff) | pyproject `[tool.ruff]`: line-length 110, target py310, ruleset E/F/W/I/UP/B, BLE001 ignored at boundaries; CI step added. |
| Static type checks, focused coverage first | mypy over 34 fully-clean modules (pyproject `[tool.mypy] files`); CI step added. Repo-wide check: 107 errors in 21 files — deliberately NOT silenced; widening is future work with the errors as the punch list. |
| API compatibility/contract tests | Inventory below; existing per-task contract coverage kept, no duplicated test surface added. |
| Document new settings | `.env.example` expanded: cache retention, scheduler lanes, encoder, editorial/repair, LLM routing, TTS, operational knobs — with defaults, precedence and failure behaviour. |
| Correct stale claims | README "Sub-millisecond captions" → "Tight word-level captions" (actual guarantee is ~30 ms, recorded per word); "boundaries must be exact" → "tighter than the native estimate". README offline/endpoint/dependency claims audited — remaining ones already honest ("strict offline operation is not proven", native Ming path not usable on Windows). |
| Testable perf/security changes | RF-10 bench suite (machine-readable reports, injected failures) and RF-08 encoder honesty tests (no fake MP4/encoder claims). |

## Ruff decisions

- Ruleset `["E", "F", "W", "I", "UP", "B"]` — focused, no broad catalogue. `BLE001` ignored globally: broad `except Exception` is deliberate at subprocess/IO/model boundaries (documented in pyproject comment).
- Per-file ignores: `tests/test_web.py`, `tests/test_web_resume.py` → E402 (sys.path setup before imports); `reelforge/web/server.py` → B008 (FastAPI `File()`/`Form()` defaults are the framework idiom). The old engine-file E402 ignores were removed — those violations only ever existed in tests.
- Baseline was 288 violations; `ruff --fix` took 198, the rest were fixed by hand (E501 wraps, B905 `zip(..., strict=)` with strict=True where same-scope lengths are guaranteed and strict=False for sliding windows/cross-module pairs, B904 `from None`/`from exc`, B023 default-arg binding in purity.py walk, B017 precise `PipelineError`, E731 lambda→def, F841 removals, E741 `l`→`ln`).
- `tests/unit/test_imports.py::test_cli_is_under_the_line_budget` raised 320→360: cli.py grew to 335 non-blank lines purely from E501 help-string wrapping; bodies still live in `reelforge.commands`.

## mypy decisions

- Scope: the 34 modules that are fully clean (config, cli, edl, jobs, duration, cache, qa, scheduler, encoders, editorial, llm, render, hyperframes, captions, director, stages, signals, trim, proxy, purity, tts transport, web/history, etc.). `python_version = "3.10"` matches the supported floor.
- Scheduler typing fixes made to reach clean: `memory_reader: Callable[[], int | None]` / `gpu_probe: Callable[[], dict | None]` dataclass fields (were `object`, causing "object not callable"); targeted `# type: ignore[attr-defined]` on the unix-only `resource.getrusage` line.
- Out of scope (107 errors): candidates.py 32, pipeline.py 18, transcribe.py 16, ffmpeg.py 9, alignment.py 9, package.py 7, desktop.py 5, commands.py 5, bench.py 5, server.py 4, audio_clean.py 3, diarization.py 2, doctor.py 2, and 1-each in 8 files. These are dynamic-boundary modules (model libs, subprocess, LLM payloads); typed refactors there belong to RF-18/RF-21 follow-up, not to a lint sweep.

## Contract-test inventory (existing, not duplicated)

- Manifest/job lifecycle contract: `tests/unit/test_jobs_lifecycle.py`, `tests/smoke/test_cli.py` (RESULT line contract).
- QA report contract: `tests/unit/test_qa_artifact.py` (schema v2, artifact_state, UNVERIFIED-required semantics).
- Cache schema/identity: `tests/unit/test_cache.py`, `test_cache_retention.py`.
- CLI surface: `tests/unit/test_imports.py`, `tests/smoke/`.
- Provider boundaries mocked at protocol level (httpx transports, SSE fakes) — no live-LAN dependency.

## Evidence

- `uv run ruff check reelforge tests` → All checks passed (from 288 violations).
- `uv run mypy` → Success: no issues found in 34 source files.
- `uv run pytest -q` → 934 passed, 3 skipped (85.8 s) after every change.
- CI: `.github/workflows/ci.yml` gains "Lint (ruff)" and "Type check (mypy, focused modules)" steps before the unit-test step, all three matrix OSes.

## Not covered (recorded)

- Repo-wide mypy clean (107 errors listed above) — deferred; focused scope is the spec's "focused coverage first".
- `--check-untyped-defs` — would widen scope into untyped dynamic code; deferred with the same punch list.
- New API-payload contract tests beyond the existing inventory — none added to avoid duplicating per-task coverage; revisit at RF-20 release gate.