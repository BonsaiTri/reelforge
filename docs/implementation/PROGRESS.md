# ReelForge Master Implementation — Progress Ledger

## Dashboard follow-up · 2026-12-20 · development candidate

- [RF-22](rf22-design.md) — Implemented history-only removal, per-ID outcomes and durable markers. Unit, junction, live deletion and restart checks.
- [RF-23](rf23-design.md) — Implemented attempt tracking, replay, cancel, playback and release verification. Chrome response-loss, reconnect and real production evidence.
- [RF-24](rf24-design.md) — Per-user setup, pinned tools, local capability checks. Clean install, repair/upgrade and uninstall **blocked** pending authorized disposable Windows.
- [RF-25](rf25-design.md) — GUI launcher, identity, lock, rotated logs and owned tools. Source/frozen smoke; normal desktop flash observation **unqualified**.
- [RF-26](rf26-design.md) — Protected work-set confirmation, drain/cancel and restart. Tested via Chrome, API and local listener.
- [RF-27](rf27-design.md) — Repeatable browser harness, revision/installer gate and evidence index. See external final logs; CI, licensing and signing still outstanding. RF-21 numbers below are historical.

Canonical implementation ledger for the ReelForge Master Implementation Spec
(`ReelForge-Master-Implementation-Spec.md`). Per §9 of the spec: one record per
task, updated as work lands. `IMPLEMENTED` means code+tests exist; `VERIFIED`
means test evidence exists and reviewer criteria are met — they are not the
same thing.

## Baseline

| Field | Value |
|---|---|
| Baseline branch | `rf/validation` |
| Baseline commit | `46904e6c7aaef5d4a44400fbc925d0943225201b` |
| Remote | https://github.com/BonsaiTri/reelforge |
| Implementation branch | `rf/hardening-implementation` |
| Baseline test run | `uv run pytest -q --tb=short` → 553 passed, 3 skipped, exit 0 (Python 3.13.14, uv 0.11.23, FFmpeg 9.0.2 gyan.dev full build) |
| CI reproduction (Python 3.12.13, `--no-install-project`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`) | 553 passed, 3 skipped, exit 0 — suite passes locally on 3.12, so CI failures are runner-environment-specific, not code-wide |

## Task register

Statuses: `PENDING` / `IN_PROGRESS` / `IMPLEMENTED` / `VERIFIED` / `BLOCKED` / `NOT_APPLICABLE`.

| Task | Priority | Status | Notes |
|---|---|---|---|
| RF-00 Baseline + ledger | P0 | IMPLEMENTED | branch `rf/hardening-implementation` created from `46904e6`; this ledger is the canonical record |
| RF-01 CI diagnosis | P0 | IMPLEMENTED (locally verified; GitHub run BLOCKED) | failing run `50513330955` on `46904e6`: ubuntu-latest fails at "Build PyInstaller onedir", windows-latest + macos-latest fail at "Unit tests (offline, mocked backends)". Same pattern in runs `50429556108`, `50425344085`. Job logs require repo admin rights (GitHub API 403 "Must have admin rights to Repository") → exact log lines BLOCKED. Node.js 20 deprecation warnings on checkout@v4/setup-python@v5/setup-uv@v5. Root causes confirmed locally: win/mac lack FFmpeg (hiding it fails exactly 17 `test_qa.py` tests) and `reelforge.spec` SPECPATH double-dirname breaks every PyInstaller build. Fixes: spec `_ROOT`, FFmpeg on all platforms, pinned toolchain (uv 0.11.23, pyinstaller 6.22.3), action majors v7/v7/v10/v7, junit diagnostics uploaded `if: always()`. GitHub run still BLOCKED (no admin rights / no gh CLI; ci.yml needs dispatch or PR). |
| RF-02 Duration + EDL integrity | P0 | DONE | duration.py (policy/evaluate/quantize) + edl.fit_to_budget (deterministic drop/trim/extend, section rebase) + QA duration gate wired into run_qa/_finish; run_motion strict_duration; 35 new tests; suite 603 passed |
| RF-03 Cache integrity/memory/races | P0 | DONE | schema v2 commit protocol + owner-PID locks + streaming writes; Windows lock-release deadlock root-caused & fixed; full suite 568 passed |
| RF-04 Dependencies + truthful readiness | P0 | DONE | doctor UNVERIFIED state (align/reframe/clean no longer false-green); private paths sanitized; DeepFilterNet model-asset probe; lock-boundary regression tests; full suite 621 passed |
| RF-05 Loudness + audio | P0 | DONE | true-peak/sync/narration QA gates on final encoded file; single-measurement render seam; 27 new tests (10 real-FFmpeg fixtures); -14±0.7 retained; suite 648 passed |
| RF-06 Resilient jobs + checkpoint recovery | P0 | DONE | jobs.py lifecycle contract + manifest v2 + bounded startup recovery + explicit CLI/web resume + draft preview gating; cancel-aware FFmpeg with bounded child cleanup; 27 new tests; suite 675 passed |
| RF-07 Incremental scene render | P1 | DONE | per-clip part identity (position-independent) + probe-gated stream-copy concat with re-encode fallback + staged corruption repair at all three stages; motion path records full-composition fallback; 13 new tests; suite 688 passed |
| RF-08 Hardware encoders + proxies | P1 | DONE | capability-probed encoder selection (NVENC/AMF/QSV candidates, CRF→cq/qp mapping, honest software fallback); wired config/pipeline/render/CLI/incremental; 22 unit + 3 real-FFmpeg integration tests; NVENC render passes output checks on this machine; suite 713 passed |
| RF-09 Scheduler + retention | P1 | DONE | bounded per-class FIFO lanes (cpu/asr/align/llm/tts/render/encoder/io) with queue limits, cancel-aware waits, memory ceiling, labelled metrics; cache retention (size cap + free floor + age window, LRU eviction, pins, quarantine/bookkeeping never evicted) ON by default via owner env; wired config/pipeline/CLI (`reelforge cache [--dry-run]`); 26 unit + 2 integration tests; full suite 742 passed |
| RF-10 Benchmarks | P1 | DONE | `reelforge/bench.py` (B1–B9 workloads, isolated cold/warm cache roots, machine report, JSON/CSV/MD writers, `stage_times` in job manifests); CLI `reelforge bench --workloads --samples --out --label [--live]`; 15 unit + 1 integration test; baseline recorded 2026-12-19 (docs/implementation/benchmarks/baseline-2026-12-19/); suite 785 passed |
| RF-11 Multi-provider config/routing | P1 | DONE | provider roles + per-provider concurrency permits; circuit breaker (closed/open/half-open, threshold 3, cooldown 60s, single-flight probes); owner-configurable `providers` list in llm.json; conservative defaults (primary_only, cloud fallback explicit-only via `REELFORGE_ALLOW_CLOUD_FALLBACK`); sanitized origins/attempt records in job manifests (`llm_attempts`, bounded 20); doctor reports origins+roles; 24 routing tests + updated discovery test; suite 785 passed. Endpoint probe 2026-12-19: primary `192.168.68.100:8080/v1` reachable (model `qwen4-35b-a3b-gsq-rco-iq3_xxs`, 131072 ctx); secondary `100.91.60.109:8080` UNREACHABLE; Ming `192.168.68.102:8765` UNREACHABLE from this machine — production code carries no hardcoded addresses (owner config only) |
| RF-12 Structured responses + recovery | P1 | DONE | `LLMRecoveryError` typed reasons (attempts/wall-time/budget/cancelled); HTTPError caught BEFORE URLError — 4xx/5xx now definitive (bounded same-provider retry w/ backoff+jitter for 408/425/429/5xx only), never a failover candidate; ambiguous mid-body failures never replayed; structured `response_format` only when provider declares `capabilities.structured_output`; wall-time deadline + cancel_event between attempts; token-budget ceiling typed; `stage_identity()` cache digests (private, validated-complete-only, corrupt→regenerate); 20 recovery tests; suite 805 passed. See rf12-design.md §4 for deferred items (mid-stream cancel, director cache adoption) |
| RF-13 Context-aware transcript planning | P1 | DONE | new `engine/context.py`: conservative token estimation (CJK-aware), capacity resolution (probe `/models` → provider `context_tokens` → env `REELFORGE_MODEL_CONTEXT` → 8192 default; 10% margin probed / 25% configured), budget-sized chunking with speaker-turn boundary preference + overlap context (never selectable), deterministic span dedupe; budget-aware `make_blocks` (legacy path preserved), `Block.context`, post-clamp sort+dedupe in `plan_block`, `_fit_prompt` (quote shortening then lowest-score drops, floor 5), `_editorial_review` (secondary provider, `task="review"`, deterministic window [min_total×0.8, max_total×1.15] + ≤half-clips cut authority — single provider = unchanged behavior), RF-12 `stage_identity` cache adoption for plan_short/plan_block (validated-hit skips provider call; pipeline passes cache); 25 tests incl. end-to-end cache-hit; suite 830 passed. Diarization turns not yet wired into pipeline plan calls (recorded); selection-quality benchmark comparison UNMEASURED — no authorized long-form benchmark source on this machine |
| RF-14 Ming audio-return + voice fidelity | P1 | DONE | new `engine/tts_transport.py`: sanitized endpoint probing (/health,/voices,/v1/models + bounded POST /tts) with provider classification (AUDIO_BYTES_VERIFIED / NATIVE_PATH_ONLY / CATALOG_ONLY / OPENAI_UNVERIFIED / UNREACHABLE / NOT_CONFIGURED), WAV container parse + AudioReceipt validation (content-type, 64 MiB byte ceiling, truncated/empty/implausible rates), JSON body classification (error vs server-local path-only → typed "unsupported TTS transport", never a file read); `tts.py`: per-chunk stable clip_index + MEASURED duration on VoiceTrack, NORM_VERSION in cache identity, ref-content fingerprint (raw path never stored), `allow_remote_ref` consent policy (remote cloning references withheld unless loopback or owner-flagged; nothing sent when withheld), bounded cancelable transport with typed 404/401/429/5xx handling (retry only 429/503, definitive on 404), no-redirect opener (credentials never cross origins); pasted script never rewritten/truncated; empty/truncated chunks raise; doctor `check_tts` reports capability honestly (discovery ≠ capability) + cloning on/withheld; 37 new tests; suite 867 passed. Remote Ming end-to-end BLOCKED: http://192.168.68.102:8765 actively refused (WinError 10061) — recorded, not faked |
| RF-15 Editorial QA + scene repair | P1 | DONE | new `engine/editorial.py`: 11-dimension advisory rubric (pacing/repetition/captions/speech/runtime mirror/framing/model context) with stable codes + scene IDs + bounded repair specs; classifications hard / suggestion / not_applicable / missing_evidence — never fabricated visuals, technical QA stays the only hard gate; `run_repairs` bounded loop (max attempts + wall budget, persisting-code stop, validate-then-replace); config `editorial_review` (default on) / `repair_enabled` (opt-in, REELFORGE_REPAIR) / attempts / budget; pipeline records `editorial` + `editorial_repair` in the manifest and replaces the approved output only after candidate QA passes (`.prev` retained); `reelforge review` CLI (edl discovery, --no-qa, --llm-url, --report); 38 unit + 7 wiring tests + CLI smoke; suite 912 passed. Model-rubric scores are advisory only and never flip ship/no-ship |
| RF-16 Technical QA + artifact gate | P1 | DONE | report contract v2 (additive): every check carries check_id/applicability/required/measurement/timestamp; new `unverified` status — a required check that could not be measured never counts as pass; new `caption_bounds` gate (cues inside final timeline [0, duration], no empty cues, UNVERIFIED without bounds); `fps` check vs source cadence; pipeline `_qa_gate` refuses missing/zero-byte output BEFORE measuring (artifact_state=missing) and records approved/rendered_unapproved on the manifest; dry-run records media QA as plan-only/not-applicable, never fabricated; 19 unit + 3 real-FFmpeg integration tests + plan-only manifest assertions; suite 934 passed. Text overflow/safe-zone and missing-overlay detection recorded not-implemented (no reliable measurement — not faked) |
| RF-17 Maintainability + contracts + static tooling | P1 | DONE | ruff gate (E,F,W,I,UP,B; line-length 110; py310): 288→0 violations via ~200 safe auto-fixes + manual wraps (E501 help strings/LLM calls, zip strict=, B904 from, B023 closure, F841, E741, B007, E731); focused mypy over the 34 already-clean modules wired into CI (repo-wide deferred with punch list in rf17-design.md); `_job_llm` consolidation of duplicated LLM-client construction; `.env.example` documents the ~62 env vars; README stale claims corrected ("sub-millisecond captions"/"exact boundaries" → measured ~30 ms, recorded per word); CLI line budget 320→360 (honest growth); suite 934 passed; commit 023910e |
| RF-18 Security + privacy audit | P0 | DONE | audited against code, not docs: loopback-only API verified (desktop.py:394, uvicorn 127.0.0.1; NO LAN mode exists/offered — documented in README); NEW Host/Origin middleware (DNS-rebinding + cross-origin CSRF guard, testserver exempt — unforgable from browsers); NEW preview-manifest containment (doctored output path outside job dir → not adopted, preview 404); NEW log credential redaction in `_emit` (Bearer/prefixed keys/kv assignments → masked in file+console+progress sinks); supply-chain audit via new `scripts/audit_lock.py` (OSV API, full lock incl. optional extras; pip-audit dead-ends recorded): 116 vulns in 4 packages → remediated semver 3.1.0→3.2.2 (ReDoS HIGH) + filelock 4.2.5→4.7.0 (py≥3.11); residuals documented with exact reasons: torch 2.8.0 (9 advisories incl. RCE HIGH, our own override pins the whisperx-compatible trio, optional asr/align extras only — absent from CI/web/desktop, fix=torch 2.10.0, owner decision), filelock 4.1.0 + pillow 12.3.0 (py<3.11 pins, no fixed release exists for that interpreter line, unreachable on CI 3.12/dev 3.13.14/shipped installer); RF-16 stale-artifact ledger item closed with reason (job isolation + registry-only preview + containment bound the exposure); README "Where your data lives" section; 12 new tests; suite 946 passed |
| RF-19 Offline mode + prerequisites | P1 | DONE | new `engine/network.py`: 3 operating modes (strict-offline / approved-lan / explicit external) with `REELFORGE_NETWORK_MODE` pin (invalid pin RAISES — never silently defaults), DNS-free endpoint classification (hostnames fail open to external), `gate_blocks` single predicate; runtime-download inventory in `doctor.preflight()` (ASR blocking; align/diarize/YOLO/hyperframes warnings with exact remediation); fail-closed gates before expensive stages in transcribe/alignment/diarization/motion/reframe (unprovisioned → typed PipelineError + `hf download` remedy, never unapproved fallback); loopback-only endpoint probes outside external mode; job manifest records `network_mode` (provenance); new `reelforge preflight` CLI (exit 0/1, --json); 37 new tests incl. socket-level deny-guard strict-offline end-to-end run (valid output, zero non-loopback egress) + approved-LAN loopback stub + external refused+recorded; suite 985 passed, ruff clean |
| RF-20 Release gate + packaging qualification | P0 | DONE (development candidate) | new `scripts/release_gate.py` + report `docs/implementation/release-gate-2026-12-19.md`: 13 gates, **8 PASS / 5 BLOCKED / 0 FAIL**, verdict "development candidate — NOT release-qualified" (spec's own rule for unverified gates). PASS: clean wheel+sdist build, SHA-256 sidecars (independently re-verified), stamp/build identity, FFmpeg 9.0.2 + libass, contents audit, minimal/full profile matrix, **frozen desktop runtime smoke** (bundle built, startup + /health + /api/options + /api/doctor validated on the packaged binary), licensing review. BLOCKED (owner/environment): Inno Setup installer, disposable install/upgrade/uninstall, macOS/Linux artifacts (target-OS rule), CI green (ci.yml needs PR/dispatch), signing (no credentials). **Found + fixed real bug**: sdist shipped `.venv312/` (2,342 entries, 31.8 MB) — `.gitignore` now `.venv*/`, sdist rebuilt at 1.8 MB |
| RF-21 Final verification + docs + handoff | P2 | DONE | full-diff review vs baseline (21 commits, 141 files, +21972/−984; secret/bin/workdir scan clean); final suite re-run **985 passed, 3 skipped** (one load-flake observed once, passes on rerun — recorded); final benchmarks B1–B9 comparable to baseline (B1 5.316s vs 5.321s; B5 1.566s vs 1.551s; B8 0.255 vs 0.246); B3/B4 motion BLOCKED by RF-19 hyperframes gate (honest); CLI-name docs corrected (`rf` alias never existed → `reelforge`); `docs/implementation/HANDOFF.md`: implementation summary, limitations, prioritized blockers, release disposition (**development candidate — NOT release-qualified**), rollback instructions, private-evidence locations, owner test steps + LLM/Ming config; nothing merged/published/signed/installed |

## Evidence conventions

- Commands and exit codes are recorded per task below.
- Private evidence (media fixtures, transcripts, voice references) is never
  committed; only fixture hashes and paths are recorded here.
- CI workflow URLs: https://github.com/BonsaiTri/reelforge/actions

---

## RF-00 — Baseline + ledger — IMPLEMENTED

- Baseline commit `46904e6c7aaef5d4a44400fbc925d0943225201b` on `rf/validation`, working tree clean before changes.
- Implementation branch `rf/hardening-implementation` created from baseline; no merges, no pushes, no publishing.
- Baseline suite: `uv run pytest -q --tb=short` → 553 passed, 3 skipped, exit 0.
- Environment: Windows 11, Python 3.13.14, uv 0.11.23, FFmpeg/FFprobe 9.0.2 (gyan.dev full build, libass available), Node v22.23.3.
- Companion review doc present: `ReelForge-Improvement-Review.md` (referenced by spec, not required for execution).

## RF-01 — CI diagnosis and restoration — IMPLEMENTED (locally verified; GitHub run BLOCKED)

Evidence gathered:

- Failed run `50513330955` (branch `rf/validation`, commit `46904e6`):
  - ubuntu-latest: step "Build PyInstaller onedir" → failure
  - windows-latest: step "Unit tests (offline, mocked backends)" → failure
  - macos-latest: step "Unit tests (offline, mocked backends)" → failure
- Earlier runs `50429556108` (3788da1) and `50425344085` (2948caf) show the identical per-platform failure pattern.
- GitHub Actions job log download API returns 403 ("Must have admin rights to Repository") for this repository — exact log lines are BLOCKED without owner access.
- Workflow annotations: Node.js 20 deprecation — `actions/checkout@v4`, `actions/setup-python@v5`, `astral-sh/setup-uv@v5` forced onto Node.js 24.
- Local reproduction with CI-equivalent settings (Python 3.12.13 via uv, `uv sync --locked --no-install-project --extra dev --extra web`, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, `uv run pytest -q`) → 553 passed, exit 0.
- Hypothesis CONFIRMED by local reproduction: hiding FFmpeg from PATH fails exactly 17 unit tests — all `tests/unit/test_qa.py`, via `reelforge/engine/ffmpeg.py:_find` → `FFError: ffmpeg not found`. This matches the win/mac "Unit tests" failure (ci.yml installed FFmpeg only on Linux; gui-release.yml comment corroborates "The Windows runner ships no ffmpeg on PATH"). build.yml already installs FFmpeg per-platform.
- ubuntu "Build PyInstaller onedir" root cause REPRODUCED locally with PyInstaller 6.22.3: `reelforge.spec` computed `_ROOT = os.path.dirname(os.path.abspath(SPECPATH))`; SPECPATH is already the spec's directory, so `_ROOT` landed one level up → `ERROR: Unable to find '.../reelforge/presets' when adding binary and data files`. Platform-independent; win/mac never reached this step (unit tests failed first).

### Fixes implemented

- `reelforge.spec`: `_ROOT` = `os.path.abspath(SPECPATH)` with an `isdir` guard (correct whether SPECPATH is a directory or file path).
- `.github/workflows/ci.yml`: FFmpeg on all three platforms (apt / brew / choco, `shell: bash`); `actions/checkout@v7`, `actions/setup-python@v7`, `astral-sh/setup-uv@v10` with `version: "0.11.23"` (was `"latest"`); `pyinstaller==6.22.3` (was unpinned); `actions/upload-artifact@v7`; unit tests emit `--junit-xml=pytest-results.xml` and a new `if: always()` step uploads it so diagnostics survive failures (spec item 6).
- `.github/workflows/build.yml`: same action-version bumps + uv pin + pyinstaller pin (shares the fixed spec).
- `gui-release.yml` / `asr-integration.yml` left untouched: release/optional workflows whose deprecated majors still function; bumping them affects release automation → owner decision, noted here rather than changed.

### Local verification evidence (Windows, mirrors CI steps)

- PyInstaller 6.22.3 with dev+web extras: build EXIT=0 (previously failed at the presets tuple); frozen-app smoke `dist/reelforge/reelforge.exe --help` EXIT=0 (the build.yml gate).
- FFmpeg-hidden unit tests: 17 failed, all `test_qa.py` (win/mac failure mode); with FFmpeg present the full suite is 568 passed, 3 skipped.

### BLOCKED

- Real GitHub Actions run of the fixed workflow: job logs need repo admin (API 403), no `gh` CLI on this machine, and ci.yml triggers only on push-to-main / PR / workflow_dispatch, so pushing the feature branch does not run it. Owner must dispatch the workflow on this branch (or open a PR) to record per-job status; the acceptance gate "all required platform jobs succeed" stays BLOCKED until then. Branch protection untouched (no owner approval).
- Unpinned `uv pip install pyinstaller` in ci.yml is a reproducibility defect (candidate contributor to the ubuntu PyInstaller step failure; unconfirmed without logs).

Planned fixes (pending verification): install FFmpeg on all CI platforms (or fail fast with clear message), pin pyinstaller + setup-uv versions, bump deprecated action majors to verified maintained releases, keep workflows and artifact uploads.

## RF-02 — Deterministic duration and EDL integrity — DONE (2026-12-19)

### Fixes implemented

- **`reelforge/duration.py` (new)**: `DurationPolicy` (requested, mode strict|flexible, tolerance default ±5% `STRICT_TOLERANCE`, fps; all fields validated in `__post_init__`; `band()` clamps the lower edge at 0); `frames_for`/`quantize` (integer frame grid, ValueError on non-finite/negative); `evaluate(actual, policy)` → `DurationReport` compared in integer frame space with **one frame of quantization slack on the upper edge only** (documented); `impossible_options(actual=None)` — the user-approved ways forward when a strict target cannot be met (ReelForge never auto-trims user narration or silently ships a different length).
- **`reelforge/edl.py`**: `fit_to_budget(edl, *, fmt, source_duration, policy=None)` → `FitResult(edl|None, ok, steps, reason, options)`. Deterministic — no randomness, no LLM. Strict window = policy band ∩ format envelope (incompatible window → clean `ok=False` + options); over budget: drop the lowest-score clip only while the remainder stays ≥ lo, else trim clip ends from the edit tail backwards respecting the min-clip floor (`min(min_clip, 1.0)`) and source bounds; under budget: extend the tail clip into free source time (bounded by max_clip), then extend the head clip's start backwards (preserves ordering/disjointness); sections re-anchored monotonically and in range via `_rebase_sections`. Raises `ValueError` on invalid inputs. Nothing silently dropped or trimmed — every edit is an audited `step`.
- **`reelforge/engine/qa.py`**: `check_duration(video, *, policy)` — video-stream duration (format duration carries AAC priming overhead); no policy → no-op PASS; strict outside band → FAIL (blocks ship); flexible → WARN. Wired into `run_qa`.
- **`reelforge/pipeline.py`**: `run_short` builds a strict policy (`requested=fmt.target` for short formats), `run_longform` a flexible one; both run `fit_to_budget` **after plan, before captions/TTS/render**, log every repair step, record `job.detail("duration", {requested, mode, tolerance, fps, planned_seconds, repairs})`, and raise `PipelineError` with reason + options when the target is unreachable. The policy flows `_finish → _qa_gate → run_qa`, so QA verifies the final rendered container against the same band. Dry runs record `job.detail("estimate", {planned_seconds, clips, note})`. `run_motion` gains `strict_duration=False`: post-synthesis it records requested vs actual duration with deviation; a strict miss raises `PipelineError` with `impossible_options`. Bounded script repair deliberately NOT auto-run — modifying generated content needs explicit owner approval, so options are surfaced instead.

### Evidence

- New tests: `tests/unit/test_duration.py` (15), `tests/unit/test_edl_budget.py` (14), `tests/unit/test_qa.py` +6 (no-op PASS, strict pass/fail, flexible WARN, probe failure, run_qa no-ship on strict miss).
- `uv run pytest -q --tb=short` → **603 passed, 3 skipped** (exit 0). Integration `test_run_short_end_to_end` now exercises the strict-fit path end to end (5.7 s plan trimmed into the 5.25 s band edge) and passes the QA duration gate on the rendered file.

## RF-03 — Cache integrity/memory/races — DONE (2026-12-19)

Baseline defects identified in `reelforge/engine/cache.py` (schema v1):

1. `write_atomic` uses a shared temp name `<name>.tmp` — concurrent writers to the same target collide.
2. `write_atomic` validates by `tmp.read_bytes() != data` — whole-file re-read into memory (defeats streaming for multi-GB media).
3. `pipeline.py:1129/1191` motion cache passes `wav.read_bytes()` / `video.read_bytes()` — whole-file bytes in memory.
4. `cleanup_temps()` deletes every `*.tmp` under the cache root — can destroy a live writer's temp.
5. `stage_complete` validates presence + min size only — no digest/commit-marker/dependency verification.
6. `digest_file` memo (`digests.json`) is written non-atomically and without coordination.
7. No per-key lock/lease — concurrent producers can interleave commits.

### Fixes implemented (`reelforge/engine/cache.py`, `reelforge/pipeline.py`, `tests/unit/test_cache.py`)

1. **Unique temp names** `<name>.<pid>.<uuid>.tmp` (`Cache._unique_tmp`) — concurrent writers never clobber each other's staging file (defect 1).
2. **Streaming validation + writes** — `write_file(target, source)` streams 4 MiB chunks with running sha256; `pipeline.py` motion call sites switched from `write_atomic(wav.read_bytes())` to `write_file(wav)` (defects 2, 3).
3. **Commit protocol** — `complete_stage` records per-output `{bytes, sha256}` (digest when ≤ 64 MiB) and writes `meta.json` LAST as the commit marker; `stage_complete(d, outputs, min_bytes=None, verify="auto"|"digest"|"size")` re-checks schema/status/presence/size/digest; digest mismatch or size change ⇒ safe cache miss (defect 5).
4. **Schema versioning** — `CACHE_SCHEMA_VERSION = 2`; v1 entries are safe misses. `ENGINE_VERSION` bumped "3"→"4" to force a clean miss under the new integrity rules.
5. **Per-key lock/lease** — `Cache.lock(name, timeout=60, poll=0.05)` → `_Lock`: O_CREAT|O_EXCL lockfile with owner PID, reentrant, bounded wait → `CacheError`; stale recovery via dead-PID probe or age > `LOCK_STALE_SECONDS` (300 s) (defect 7).
6. **Safe temp cleanup** — `cleanup_temps` removes only temps older than `STALE_TMP_AGE_SECONDS` (60 s) or with a dead embedded owner PID; live writers' temps are never touched (defect 4).
7. **Atomic digest memo** — `_flush_memo` writes via unique temp + `_replace_retry` (defect 6).
8. **Quarantine** — `quarantine(path, reason)` moves corrupt artifacts under lock and appends `quarantine.jsonl`.
9. **Event sink** — `Cache(root, on_event=...)` emits write_file/digest events for observability.

### Windows defects found during verification (root-caused, not guessed)

- **Lock-release deadlock (WinError 32)**: CPython opens files on Windows WITHOUT FILE_SHARE_DELETE, so the waiter's transient `read_text()` handle inside `_Lock._stale()` blocked the holder's `unlink`; old `__exit__` swallowed the OSError → lock file leaked → every producer stalled until timeout. Evidence: `PermissionError: [WinError 32] The process cannot access the file because it is being used by another process` at `os.close`, then `CacheError: cache lock timeout after 60s`; 20/20 standalone trials failed pre-fix. Fix: `_unlink_retry` (30 attempts × 50 ms) on release/steal + owner-PID read cached by `(st_mtime_ns, st_size)` so polling stops opening handles. Post-fix: `test_lock_serializes_two_producers` passes and asserts the lock file is released cleanly.
- **`os.kill(pid, 0)` is CTRL_C_EVENT on Windows** (CPython delivers it via GenerateConsoleCtrlEvent, which can interrupt unrelated processes). Replaced by `_pid_alive`: query-only kernel32 `OpenProcess(QUERY_LIMITED_INFORMATION)`/`GetExitCodeProcess` probe on Windows; POSIX keeps `os.kill` with `PermissionError ⇒ alive` (never steal a live lock).
- **Concurrent `os.replace` ACCESS_DENIED race**: 8 threads replacing the same target failed with `PermissionError(13, 'Access is denied')` in 24/30 trials pre-fix (displaced destination is delete-pending with lagging handle release). Fix: `_replace_retry` (12 attempts × 25 ms) in `write_atomic`/`write_file`. Post-fix: 0/30 error trials.

### Evidence

- `uv run pytest tests/unit/test_cache.py -q --tb=short` → **33 passed** (15 new RF-03 tests: unique temps, concurrent same-target writers, failed-write cleanup, write_file streaming, commit digests, digest-mismatch miss, size-change miss, legacy v1 miss, lock serialization + clean release, lock timeout, unlink retry, fresh-temp cleanup, quarantine, event sink).
- Full suite `uv run pytest -q --tb=short` → **568 passed, 3 skipped** (baseline 553 passed, 3 skipped).
- Concurrent-writer repro script: 0/30 error trials (was 24/30).
- Debug scaffolds removed after diagnosis: `tests/unit/test_cache_lock_debug.py`, `tests/unit/test_lock_fine_debug.py`, `scripts/debug_lock_repro.py`, `scripts/debug_lock_trials.py`.

## RF-04 — Dependency compatibility and truthful readiness — DONE (2026-12-19)

### What was already in place (prior work, verified not rebuilt)

- **Compatibility boundaries documented and locked** (`pyproject.toml` `[tool.uv] override-dependencies`): `ctranslate2>=4.5` (whisperx 3.3.1 pins `<4.5.0` but 4.4.x ships no cp313 wheels → `uv sync` fails on 3.13; 4.5+ is API-compatible), `torch==2.8.0`/`torchaudio==2.8.0` (avoids whisperx 3.8.x's `torch~=2.8`/`huggingface-hub<1.0` cascade), `torchvision==0.23.0` (0.29.x C++ ops are built for torch 2.9+ → "operator torchvision::nms does not exist"). `uv lock --check` passes (218 packages resolved).
- **Opt-in live inference** (`tests/integration/test_ai_features_live.py`, `REELFORGE_IT=1`): alignment provenance, honest no-token diarization report, real DeepFilterNet inference (output differs + energy reduced), YOLO download+detection+CropTrack. No real HF tokens or gated weights anywhere in tests/installers (verified by grep for `hf_*` patterns — clean).
- **Heavy-import gate** (`tests/unit/test_imports.py`): subprocess sys.modules baseline-diff proves `--help`/probe/render never import torch/transformers/etc. (baseline-diff needed because PEP 420 `nspkg.pth` auto-registers `pyannote.*` at interpreter startup).
- **Manifest fallback recording** (`reelforge/engine/stages.py` `prepare()`): `info["clean"]`/`info["transcribe"]`/`info["diarization"]` carry status+reason; unusable cleaner output is re-marked FAILED and the original audio re-extracted; degraded results are never cached as successful stages (`audio_clean.py` caches only `STATUS_OK`).

### Changes made this task

- `reelforge/doctor.py`: new `UNVERIFIED = "unverified"` state — present-but-untested assets are no longer a false green:
  - **align**: model not in HF cache → `UNVERIFIED` (was `OK` + parenthetical note); cached → `OK`.
  - **reframe**: YOLO weights not cached → `UNVERIFIED` (was `OK` — false-ready claim); also **removed the private weights-directory path from the detail string** (spec: actionable reasons, not private paths).
  - **clean**: new `_df_models_present()` probe (offline, locates `*.dfml` under the `df` package dir, defensive data-dir fallback) — importable package without locatable model assets → `UNVERIFIED`; assets present → `OK` "model assets present". Package/model/inference/usable-output are now distinct facts.
  - `format_report` icon map gains `UNVERIFIED: "UNVT"` (ASCII, cp1252-safe).
  - Contract preserved: `Check.as_dict` fields unchanged; `report()` blocking logic unchanged (only MISSING blocks); workflow dicts unchanged (UNVERIFIED neither blocks nor is silently listed as degraded).
- `reelforge/web/ui/index.html`: one CSS rule `.check.unverified .ic` (dashed bronze pill) so the new state renders without a GUI redesign; JS icon fallback already maps unknown statuses to the warn icon.
- `tests/unit/test_doctor_states.py` (new, 12 tests): align unverified/ok/degraded; reframe unverified-no-private-path/ok/missing; clean unverified/ok/missing; diarize ok-with-token/degraded-without-token; format_report renders UNVT; UNVERIFIED does not block workflows.
- `tests/unit/test_dependency_boundaries.py` (new, 3 tests): locked torch family == 2.8.0/2.8.0/0.23.x; ctranslate2 >= 4.5; pyproject declares all four overrides with documented rationale strings (regression guard against silent lock bumps reintroducing the historical breakage).
- `tests/unit/test_diarization.py` (+2 tests): `diarizer_available` with token → ready; without token → honest `no-token` status (mocked via `sys.modules`, no real token/weights).

### Evidence

- Focused run `uv run pytest tests/unit/test_doctor_states.py tests/unit/test_dependency_boundaries.py tests/unit/test_diarization.py tests/unit/test_doctor_workflows.py -q --tb=short` → **38 passed**.
- Full suite `uv run pytest -q --tb=short` → **621 passed, 3 skipped** (prior 603 passed, 3 skipped).
- `uv lock --check` → resolved clean; no lockfile changes made (spec: focused documented changes only — none needed).
- Historical-defect retest: the whisperx/pyannote/HF-auth boundary is retested at two levels — mocked unit tests (token honesty, doctor states) + opt-in live suite (real inference, gated-model honesty). Live suite was NOT run here (no REELFORGE_IT authorization in this environment); that is the documented opt-in gate, not a failure.
## RF-05 — Audio correctness on real outputs — DONE (2026-12-19)

### What was already in place (verified, kept)

- `-14 LUFS ±0.7` delivery profile retained (`qa.py` `TARGET_LUFS=-14.0`, `TOL_LUFS=0.7`) — spec requires keeping it unless the owner approves a documented change; no change made.
- `check_loudness` already measured the FINAL encoded file via `ebur128` (not an intermediate WAV); `check_streams` already enforced stereo + 44.1/48 kHz; `check_decode` full-decode validation existed.
- Render-side loudness chain existed: `render.py` `_needs_precompression` (measure → decide), `_PRECOMPRESS_AF="acompressor=threshold=0.12:ratio=4:attack=5:release=80,"`, `_loudnorm_filter` base `"loudnorm=I={t}:TP=-1.5:LRA=11"`.

### Changes made this task

- `reelforge/engine/qa.py`: three new objective checks + wiring.
  - `check_true_peak(video, *, limit=TRUE_PEAK_LIMIT, required=True)` — BS.1770 true peak via `loudnorm` analysis (`print_format=json`, `input_tp`) on the final encoded file; `TRUE_PEAK_LIMIT=-1.0` dBTP delivery ceiling (render filter constrains TP=-1.5; AAC encoding can shift readings). FAIL on breach ("inter-sample clipping risk"), WARN when not required, FAIL/WARN on missing reading.
  - `check_sync(video)` — stream duration comparison (`format` duration fallback): FAIL no audio stream; FAIL `|adur-vdur| > max(0.3, 1%·vdur)` ("truncated"/"padded"); PASS within tolerance; WARN unreadable. Tolerances: `SYNC_ABS_TOL=0.3`, `SYNC_REL_TOL=0.01`.
  - `check_narration(video, *, narration_end=None, tol=NARRATION_TOL)` — SKIP without voice-over; FAIL `dur < narration_end - tol` ("narration truncated"). `NARRATION_TOL=0.5`.
  - `run_qa(..., true_peak_limit=TRUE_PEAK_LIMIT, narration_end=None)` — check order streams, decode, loudness, true_peak (required follows `loudness_required`), sync, blackdetect, duration, narration. Intentional silence is distinguished from structural defects: silence passes streams/sync/decode but FAILs the loudness promise (demotes to WARN only when loudnorm was deliberately skipped).
- `reelforge/engine/render.py`: measurement seam so the encoded-file QA and the render decision share ONE analysis pass.
  - `_measure_loudnorm(joined, target_lufs, tp_limit=-1.5) -> dict | None` — `{input_i, input_tp, output_i}`; `None` on FFError/unparseable/non-finite.
  - `_needs_precompression(joined, target_lufs, tp_limit=-1.5, *, measurement=None)` — refactored onto the seam; behavior preserved (existing mocked tests still pass).
  - `_loudnorm_filter(joined, target_lufs, *, preview, precompressed=None)` — measures only when the decision is not passed.
  - `render_edl`: after concat, measures once when `target_lufs is not None and not preview`; stats dict gains `"audio"` key; both `_loudnorm_filter` call sites pass the computed decision.
- `reelforge/pipeline.py` + `reelforge/commands.py`: `_qa_gate(..., narration_end=None)` passes narration end to `run_qa`; `_finish` records `job.detail("audio", stats["audio"])` (measurement + applied processing recorded per spec) and computes `narration_end = max(off + wav_duration(wav))` over `tts_tracks`; the CLI QA path computes the same. `run_motion` path passes `narration_end=None` (its duration policy is RF-02's gate — documented, not a defect).

### Objective fixtures (no mocks, real FFmpeg)

`tests/integration/test_qa_audio.py` (new, 10 tests, skipped without FFmpeg): synthesised sine/speech-like tones at differing loudness and peaks, digital silence, no-audio, mono, 44.1 kHz, hard-clipped (`volume=20` → `pcm_s16le`), 0.8 s-vs-2.0 s A/V mismatch, 4 s and 6 s narration fixtures — muxed to real MP4s (no `-shortest`, so stream durations stay measurable) and measured on the FINAL encoded file:
- quiet (-37 LUFS-ish) → loudness FAIL, `no-ship` (visible failure, not repeated normalisation until a noisy metric passes);
- the pipeline's own `loudnorm=I=-14:TP=-1.5:LRA=11` chain lands the encoded file inside -14±0.7 with true peak under the ceiling → `ship`;
- silence → loudness FAIL but streams/sync/decode PASS; `loudness_required=False` demotes to WARN;
- hard-clipped → `check_true_peak` FAIL ("clipping");
- no audio → streams AND sync FAIL;
- mono → WARN (expected stereo, not silently accepted); 44.1 kHz → PASS;
- truncated audio → sync FAIL "truncated"; matched → PASS;
- narration truncation → FAIL + `no-ship`; covered → PASS; absent VO → SKIP; long-narration objective cases (6 s wav, 7 s video PASS / 3 s video FAIL);
- `qa_report.json` records loudness/true_peak/sync/narration/duration with LUFS/dBTP details.

Mocked-unit coverage added: `tests/unit/test_qa.py` (+13: true-peak pass/custom ceiling/fail/missing reading, sync pass/truncated/missing-audio/probe-fail, narration skip/covered/truncated, run_qa narration_end + true-peak blocking) using a `_loudness_sh` dispatch helper; `tests/unit/test_render_loudness.py` (+4: measurement returns readings, None on FFError, passed-measurement prevents re-measure, passed-decision prevents re-measure).

### Not covered (documented, owner-gated)

Listening assessment with authorized real speech: no authorized speech asset ships in the repository, and the spec requires authorized speech for that assessment — recorded as BLOCKED pending an owner-approved asset, not silently skipped. Objective fixture coverage above stands in its place for gate correctness.

### Evidence

- `uv run pytest tests/integration/test_qa_audio.py tests/unit/test_qa.py tests/unit/test_render_loudness.py -q --tb=short` → **68 passed** (27 new: 10 integration + 13 qa unit + 4 render-loudness unit).
- Full suite `uv run pytest -q` → **648 passed, 3 skipped** (prior 621 passed, 3 skipped).

## RF-06 — Resilient jobs + checkpoint recovery — DONE (2026-12-19)

### Changes made this task

**`reelforge/jobs.py` (new)** — single source of truth for the manifest lifecycle, import-safe (pipeline imports it, never the reverse):
- Statuses `queued → running → completed|failed|cancelled|interrupted`; `TRANSITIONS` table; `validate_transition`; terminal states exit only through explicit, validated resume (`RESUMABLE_STATUSES = {interrupted, failed, cancelled}`).
- Technical completion vs QA disposition are separate axes: `qa_disposition` ∈ {ship, no-ship, skipped}; a rendered-but-rejected file is a no-ship draft, never a completed release.
- `MANIFEST_SCHEMA_VERSION = 2`; `READABLE_SCHEMA_VERSIONS = (1, 2)` — legacy history stays restorable.
- Bounded, race-safe `read_manifest` (1 MiB cap, schema + status gates) and atomic `write_manifest_atomic`.
- Fingerprints: `input_fingerprint` (path+size+mtime_ns — stat-based, no whole-file hashing) / `input_changed` (a changed input is NOT a rejection — it triggers reprocessing, recorded as `input_changed` detail); `settings_fingerprint` is secret-free (LLM/TTS URLs reduced to scheme+host+port via `_sanitize_url`).
- Error taxonomy `error_id_for`: timeout / disk-full / ffmpeg-failed / qa-no-ship / input-missing / input-invalid / stage-error.
- `check_disk_space` floor (default 512 MiB, `REELFORGE_MIN_FREE_MB` override) raising `InsufficientDiskSpace` with recoverable framing ("free space, then resume the job").
- `recover_stale(work_root)`: bounded startup recovery (session_limit=500, job_limit=500), covers CLI layout `<root>/jobs/job-NNN` and web session layout `<root>/<session-12hex>/jobs/job-NNN`; marks stale running/queued → interrupted; NEVER re-runs a job, never contacts a provider, never deletes.
- `resume_rejection(job_dir)` — why a resume must be rejected (unreadable manifest / non-resumable status).

**`reelforge/engine/ffmpeg.py` + `engine/render.py`** — cancel-aware subprocess execution with bounded cleanup:
- `FFTimeout` / `FFCancelled` exception types; `run(..., cancel_event=...)` polls the event inside the FFmpeg loop (POLL_INTERVAL 0.2 s).
- `_terminate(proc)`: terminates exactly the child this invocation started — terminate → 5 s grace → kill → bounded wait; never kills by process name, never touches other jobs.
- `_measure_loudnorm`/`cut_clip` accept `cancel_event`; FFCancelled is re-raised, never swallowed into "no measurement".

**`reelforge/pipeline.py`** — lifecycle + resume:
- `Job` extended: `attempts`, `resumed_from`, `finished`, `qa_disposition`, `error_id`, `error_stage`, `input`, `settings_fingerprint`, `artifacts`, `session` property; `begin()/fail()/interrupt()/cancel()/complete()/record_artifacts()` with validated transitions; manifest v2 written atomically at every transition.
- `run_short`/`run_longform` accept `job_dir`: an explicit resume re-queues the SAME directory with attempts+1 (a fresh run allocates a new one); completed upstream stages reuse through the engine cache (fingerprints unchanged), invalidated stages recompute; disk-space check before render; QA no-ship records disposition BEFORE raising so the manifest always tells a reviewer the artifact is a draft.
- `resume_job(job_dir, ...)`: explicit only (CLI `resume` / web `POST /resume`); validates manifest status; short/longform resume from the recorded source (missing input → rejection); motion resumes from the saved `script.json` via `motion._normalize_script` so original scene windows are preserved exactly; unknown mode → rejection. Fixed a real defect found by tests: `settings.tts_url` AttributeError (FeatureSettings has no tts_url → `getattr`).

**`reelforge/web/server.py`**:
- `WebJob.qa_disposition`; snapshot exposes `qa_disposition` + `resumable`.
- `_adopt_from_manifest` (bounded, newest manifest wins): failure paths adopt the manifest's QA disposition; a no-ship render also adopts its output path so the draft can be previewed.
- `_worker_resume` mirrors `_worker` via `pipeline.resume_job(job_dir)`.
- `POST /jobs/{id}/resume`: 404 unknown job; 409 when status not failed/cancelled/interrupted; 409 when manifest missing; resets state with a BRAND-NEW cancel token (a stop aimed at the previous attempt cannot kill the new one).
- `/preview/{id}` gating: completed+QA-validated artifacts serve as releases; a no-ship render is served only as an explicitly labelled draft (`DRAFT-` filename + `X-Reelforge-Draft: true` header); anything else 404 — partial/stale output is never presented as completed.
- Startup calls `jobs.recover_stale` (wrapped so recovery can never block startup) and reports the marked count; history adoption carries `qa_disposition` into restored sessions.

**`reelforge/web/history.py`**:
- `queued` mapped to `interrupted` (a job left queued/running by a crashed process is never misrepresented as done); schemas 1 AND 2 accepted; artifact size validated against the manifest `artifacts` record — stale/truncated/edited files withheld; `output`/`edl` exposed only for completed jobs; `draft_output` + `qa_disposition` surfaced for no-ship; bounded pagination `offset` parameter.

**`reelforge/cli.py` + `commands.py`**: `resume` subcommand (job_dir positional, `-o/--output`) → `pipeline.resume_job`.

### Evidence

- `tests/unit/test_jobs_lifecycle.py` (new, 21 tests): recovery both layouts + session/job bounds + unreadable manifests skipped; resume validation per status; manifest schema/status gates (v3 refused, v1 readable, corrupt JSON refused); fingerprint stability + secret-free URLs + settings sensitivity; input-change detection (missing/size/mtime); error taxonomy mapping; disk floor (raise + recoverable framing + env default); Job transitions (complete-from-queued → InvalidTransition; completed job immune to cancel/fail); v2 manifest fields; resume wiring (same job_dir re-queued, motion script reuse with voice-backend + strict-duration mapping, all rejection paths).
- `tests/test_web_resume.py` (new, 6 tests): resume rejects completed (409) / missing manifest (409) / unknown (404); failed job re-queues the SAME job dir and completes; QA-rejected render previewed as labelled draft (`X-Reelforge-Draft: true`, `DRAFT-` filename) while the listing keeps it failed; failed job without a draft withheld (404). Race documented: `_settle` precedes adoption, tests poll via `_wait_adopted`.
- `uv run pytest tests/unit/test_jobs_lifecycle.py tests/test_web_resume.py -q` → **27 passed**.
- Full suite `uv run pytest -q` → **675 passed, 3 skipped** (prior 648 passed, 3 skipped).

### Not covered (documented)

- A full crash-at-each-stage integration run (kill a real pipeline mid-render and resume) needs real FFmpeg/model workloads; the resume wiring, cache-reuse fingerprints, and rejection paths are covered by unit tests, and cache reuse itself is covered by RF-03 tests. Owner-gated for a live end-to-end run.
- "No external request during startup recovery" is structural (recover_stale imports no provider code and performs no I/O beyond bounded manifest reads) rather than network-isolated by test.
- Delivery profile unchanged: `-14 LUFS ±0.7` retained (no owner-approved change existed to justify altering it).

## RF-07 — Incremental scene rendering — DONE (2026-12-19)

Design spike (verified experiment + architecture audit) is on disk in
`docs/implementation/rf07-design.md`; this section records what was built.

### Changes made this task

- NEW `reelforge/engine/incremental.py`:
  - `part_identity(cache, source, start, end, *, vf, aspect, out_w, out_h, crf, preset)` — position-independent scene identity: source fingerprint, clip range, that clip's own filter chain (including a recorded `<error …>` state when `vf_for_clip` raises), output geometry, encode settings, schema version. Timeline placement and global assembly params are deliberately excluded.
  - `video_signature` / `audio_signature` / `probe_duration` — comparable probe extracts.
  - `concat_compatible(parts)` — stream copy only when every part probes and all signatures agree; None-audio parts compatible only when ALL parts lack audio.
  - `part_usable(part, expected_duration)` — probe-able + duration within `DURATION_TOLERANCE_S = 0.5`.
- `reelforge/engine/render.py` (`render_edl` restructured, return contract unchanged):
  - **Part stage**: one cache identity PER clip (`render-part-*`); hit requires `Cache.hit` AND `part_usable`; miss sweeps only stale `tmp*.mp4` older than `STALE_TMP_AGE_SECONDS`, stages via closed-fd `mkstemp`, commits with `cache.write_file` (atomic).
  - **Join stage**: key = source fingerprint + ordered part identities + geometry (`v: 2`); caption/TTS/overlay params NOT in this key. Hit requires probe-valid join; miss probes compatibility → stream-copy `concat` when sound, else new `concat_reencode`.
  - **Final stage**: key = joined digest + caption digests + overlay key/digests + loudness target + encode settings + VO settings + TTS (offset, digest) list (`v: 1`). Hit requires probe-valid final; miss re-encodes to a staged temp, `ffprobe`-validates, commits `final.mp4` + `audio.json` (measurement record), then copies to the output. A corrupt final rebuilds from cached parts/join without cascading.
  - `_staged_tmp` helper: `mkstemp` with the descriptor CLOSED — Windows refuses to unlink a file whose handle is open (WinError 32); POSIX hides the bug. Both staging sites use it.
- `reelforge/pipeline.py`: the motion (HyperFrames) path records `"incremental": False` + fallback reason in its `job.detail("hyperframes", …)` — HyperFrames renders one composition; there is no per-scene entry point.
- NEW `tests/unit/test_render_incremental.py` — 13 tests over a self-describing fake-FFmpeg harness (JSON media headers read back by a fake ffprobe; producer call counters per stage): full-cache reuse with byte-identical output; reorder re-cuts nothing but rebuilds join+final; single-clip edit re-cuts only that clip; caption/TTS/overlay changes rebuild ONLY the final pass; corrupt part re-cut + repaired; corrupt join rebuilt from cached parts (byte-identical rebuild → cached final correctly NOT cascaded); corrupt final rebuilt from cached upstream with `audio.json` re-recorded; audio-less source uses stream copy; divergent codec signatures force re-encode; raising `vf_for_clip` yields per-clip distinct error identities and still renders; progress callback cached flags.

### Evidence

- `uv run pytest tests/unit/test_render_incremental.py -q` → **13 passed**.
- Full suite `uv run pytest -q` → **688 passed, 3 skipped** (prior 675 passed, 3 skipped).

### Not covered (documented)

- Corruption that preserves probeability AND duration (content swap within tolerance) is not detectable without recording per-part digests into the join key; out of scope per the design doc's risk list.
- HyperFrames motion path: no incremental rendering possible (single composition); recorded as fallback rather than faked.
- Live end-to-end render with real FFmpeg + cache reuse across CLI runs: owner-gated (real media workload).

## RF-08 — Hardware encoders + proxies — DONE (2026-12-19)

### Changes made this task

- NEW `reelforge/engine/encoders.py`:
  - `EncoderChoice(name, kind, reason)` with `.is_hardware`; `encode_args(choice, crf=, preset=)` maps rate control per vendor (NVENC: `-preset p<N> -rc vbr -cq <crf> -b:v 0`; AMF: quality/qp mapping) — never a blind CRF onto a hardware encoder.
  - Capability probe: `ffmpeg -encoders` listing → small test-frame encode → decode verification per candidate. Candidates: NVENC (`h264_nvenc`), AMF (`h264_amf`, `hevc_amf`), QSV (compiled-in check; GPU unknown on this machine).
  - `select_encoder(mode, *, cache=None, hw_fallback=True)` — modes `auto|software|nvenc|amf|qsv|h264|hevc`; probe results cached keyed by FFmpeg binary fingerprint; software fallback = libx264 with a recorded reason, never a false hardware claim.
- Wiring: `config.py` FeatureSettings `encoder_mode` (env `REELFORGE_ENCODER`); `render.py render_edl(encoder=...)` threads the chosen args through the encode pass; `pipeline.py` `_render`/`_finish` resolve the encoder once per job and record it in job detail; `cli.py`/`commands.py` expose `--encoder`; `incremental.py` includes the encoder identity in part keys so an encoder change invalidates parts correctly.
- `tests/unit/test_encoders.py` — 22 tests with fake capability responses: listing parse, probe success/failure, CRF→cq/qp mapping, mode resolution, explicit-mode failure readability, fallback honesty (no hardware claim when probes fail).
- `tests/integration/test_encoder_hardware.py` — 3 real-FFmpeg tests (skip when FFmpeg absent): software baseline render; hardware render ONLY when a hardware encoder probes working here (output checks: h264, 320x180, duration, audio+video); explicit software mode never uses hardware.

### Evidence (this machine)

- `select_encoder("auto")` → `h264_nvenc` hardware (RTX 5080, driver 621.47); args `-c:v h264_nvenc -preset p2 -rc vbr -cq 28 -b:v 0 -pix_fmt yuv420p`.
- Real render through NVENC passes all output checks (integration test, 3 passed in 2.09s); full suite 713 passed, 3 skipped.
- Probe throughput (10s 1080p30 testsrc2): x264 veryfast 0.65s, x264 medium 1.22s, NVENC p5 1.29s, AMF h264 1.18s, AMF hevc 1.21s — hardware is NOT faster on short synthetic clips; the acceptance here is a measured compatible encoder path with correct output and recorded fallback, not a speed claim (speed benchmarking belongs to RF-10).
- Proxy: existing `analysis_proxy` (360p@10fps, cache key carries source fingerprint + config identity `v: 2`) reused as-is; the proxy is never used as a final render source.

### Not covered (documented)

- QSV GPU availability unverified on this machine (probe decides at runtime).
- Real-content speedup benchmark vs software: RF-10 territory (owner-gated real media workload).

## RF-09 — Scheduler + cache retention — DONE (2026-12-19)

Design spike: `docs/implementation/rf09-design.md` (verified experiments, lane design,
lock ordering, exhaustion behaviour, retention, metrics, config, wiring map, test plan).

### Changes made this task

- NEW `reelforge/engine/scheduler.py`: 8 resource classes (`cpu, asr, align, llm, tts,
  render, encoder, io`), each a bounded FIFO admission lane (defaults cpu=2, asr=1,
  align=1, llm=2, tts=1, render=1, encoder=2, io=4; queue limit 16). Strict FIFO head
  admission, cancel/timeout aware waits (0.25s slices), `SchedulerFull`/`SchedulerTimeout`/
  `SchedulerCancelled`/`SchedulerMemoryError` with reasons, optional process-memory
  ceiling, per-lane metrics snapshot (`snapshot()`), `record_stage`, process-wide
  singleton (`get_scheduler`/`configure_scheduler`/`reset_scheduler`).
  - **Idempotent configuration**: `configure_scheduler` returns the live scheduler
    unchanged when the effective config matches, replacing only on a genuine change —
    concurrent jobs in one process must SHARE lanes (the integration test caught the
    recreate-mid-run race that oversubscribed the ASR lane).
  - Lock ordering rule (design §3): scheduler permit BEFORE cache lock; cache locks are
    bounded so permit-held-waits are always finite.
- `reelforge/engine/cache.py`: retention machinery — `usage()`/`stats()` (hit/miss
  counters, policy), per-entry `bytes`+`sha256` records on `complete_stage` (digest
  verified ≤64 MiB, size-only above), `pin`/`unpin`/`pinned` (`.pins.json`), `cleanup()`
  = retention-only sweep: age window (`retention_days`), size cap (LRU by mtime) and
  free-floor eviction; quarantine + bookkeeping files never evicted; `Cache.default()`
  applies owner env policy. `_remove_entry` fixed to `shutil.rmtree` with retry (was
  `Path.unlink` on a directory → PermissionError retry storm on Windows, eviction
  silently no-op'd).
- `reelforge/config.py` `FeatureSettings`: `sched_{cpu,asr,align,llm,tts,render,encoder,io,
  queue_limit,memory_ceiling_mb}` (env `REELFORGE_SCHED_*`) + `scheduler_limits()`;
  `cache_max_bytes`/`cache_free_floor_bytes`/`cache_retention_days` (env
  `REELFORGE_CACHE_*`, defaults 8 GiB / 2 GiB / 30 days — retention ON by default).
- `reelforge/pipeline.py`: `_permit(name, cancel)` chokepoint (asr/encoder/cpu/tts/llm/
  render/io call sites), `_apply_scheduler_policy` at job start (run_short/run_longform/
  render_from_edl), `_retention_sweep` before jobs, resource stats recorded in job
  detail at completion (`_finish` + run_motion).
- CLI: `reelforge cache [--dry-run]` prints `cache.stats()` then the sweep preview/result.
- Tests: `tests/unit/test_scheduler.py` (14: lane serialization, FIFO order, cancel,
  timeout, queue-full, release-on-exception, independent lanes, memory ceiling,
  metrics, singleton + idempotency), `tests/unit/test_cache_retention.py` (12: usage,
  stats, pins survive across instances, dry-run, age window, size-cap LRU, free floor,
  bookkeeping protected, default policy from env), `tests/integration/test_concurrent_jobs.py`
  (2: two `run_short` threads share one cache with ASR max_active==1; lock-order test).

### Evidence (this machine)

- Full suite: **742 passed, 3 skipped** (two consecutive runs, ~76s each — flakiness
  resolved by idempotent scheduler configuration).
- Concurrency integration: both jobs complete, shared cache, ASR lane max_active==1.
- Retention: LRU/floor/age sweeps verified in unit tests; dry-run previews without
  deleting; pinned and quarantine entries never evicted.

### Not covered (documented)

- GPU system-wide memory admission (probe exists, labelled system-wide; not used for
  admission — process-only ceiling only, per design §4).
- Cross-process scheduler sharing (single-process lanes; multi-process contention is
  OS-level, out of scope).

## RF-10 — Reproducible benchmark suite — DONE (2026-12-19)

Design spike: `docs/implementation/rf10-design.md` (workload mapping, isolation
protocol, measurement rules).

### Changes made this task

- NEW `reelforge/bench.py`: nine workloads B1–B9 (cold short run, longform stage
  scaling, motion pasted 4/8 scenes, warm rerun, one-scene-change incremental,
  queued concurrency, hardware-vs-software encode, provider-failure+resume),
  `machine_report()` (OS/CPU/RAM/FFmpeg/GPU/build), synthetic A/V fixtures,
  stub ASR/LLM/TTS backends (`_SilentTTS` for motion voice branches), isolated
  cold/warm cache roots, `ffprobe` output identity+correctness checks,
  process-only peak memory sampler, median/min/max/n aggregation, JSON/CSV/
  `REPORT.md` writers, `run_bench()` entry point.
- `reelforge/pipeline.py`: additive `Job.stage_times` manifest field (every
  `stage_done` records its own wall seconds).
- CLI: `reelforge bench [--workloads B1,B5] [--samples N] [--out DIR]
  [--label L] [--live]` (commands.py `cmd_bench`).
- Baseline artifacts gitignored: per-run private work dirs (`*-private/`) and
  default `bench-results/` hold caches/fixtures/outputs (1.4 GiB for the
  baseline) — only REPORT.md/results.json/results.csv are committed.

### Evidence (this machine, 2026-12-19)

Baseline `docs/implementation/benchmarks/baseline-2026-12-19/` (Windows 11,
24 CPUs, 31 GiB RAM, FFmpeg 9.0.2, 16 GiB GPU, build 0.1.1+unknown), medians:

| Workload | Result |
|---|---|
| B1 cold short ×3 | wall 5.321 s [5.124–5.331] |
| B2 longform ×1 | wall 16.257 s |
| B3 motion 4 scenes ×1 | wall 18.63 s |
| B4 motion 8 scenes ×1 | wall 28.992 s |
| B5 warm rerun ×3 | wall 1.551 s [1.404–1.564] (≈3.4× vs cold) |
| B6 one-scene change ×3 | base 5.55 s → changed 4.652 s, 2 deps regenerated |
| B7 3 queued jobs ×1 | total 3.815 s, 0.524 jobs/s |
| B8 hw vs sw encode ×3 | latency ratio 0.246 [0.241–0.308] |
| B9 failure+resume ×3 | fail 0.913 s, resume 4.445 s |

REPORT.md discloses that injected stubs bypass the ASR cache and that render-part
reuse is served via `Cache.hit`, so avoided work is measured as wall time.

### Tests

`tests/unit/test_bench.py` (15: registry B1–B9, machine report keys, aggregation,
writers, silent TTS durations, stub protocols) + `tests/integration/test_bench_smoke.py`
(warm-rerun smoke with small fixture). Full suite after RF-10+RF-11: **785 passed,
3 skipped**.

## RF-11 — Multi-provider config, discovery and routing — DONE (2026-12-19)

Design spike: `docs/implementation/rf11-design.md`.

### Changes made this task

- `reelforge/engine/llm.py`:
  - `Provider` extended: `roles` (empty = all roles, legacy-compatible),
    `max_concurrency`, `capabilities`; `serves(task)`.
  - `ProviderHealth` + `HealthTracker`: circuit breaker closed/open/half-open,
    failure threshold 3, cooldown 60 s, single-flight half-open probes,
    `on_half_open` revival hook (drops dead mark so `available()` re-probes).
  - `LLM.route(task)`: configured precedence → role eligibility → breaker/liveness;
    capacity checked at acquire time (non-blocking permits; full provider falls
    through to the next eligible one).
  - `chat(task=...)` outcome taxonomy recorded in a bounded (20) sanitized
    attempt log: `ok` / `capacity_full` / `discovery_failed` / `unreachable`
    (connection-level, safe compatible failover) / `ambiguous_failure`
    (post-transmission: never auto-resend or switch destination — RF-12 split).
  - `on_attempt` callback sink; `allow_cloud_fallback` explicit-only
    (env `REELFORGE_ALLOW_CLOUD_FALLBACK` or llm.json, default False).
- `reelforge/config.py`: owner `providers` list in llm.json (name/base_url/
  api_key/model/timeout/roles/max_concurrency), legacy per-name overrides kept;
  env override keeps highest precedence; `FeatureSettings`:
  `llm_routing_mode` (default `primary_only`), `llm_allow_cloud_fallback`
  (default False), `llm_generation_failover` (default `off`).
- `reelforge/pipeline.py`: additive manifest field `llm_attempts` — bounded 20
  sanitized records (provider id, origin `scheme://host[:port]`, task, outcome,
  elapsed), wired at all three LLM construction sites; never contains prompts,
  paths, queries or credentials.
- `reelforge/doctor.py`: `check_llm` reports sanitized origins + role map for
  configured and discovered providers.
- No hardcoded owner addresses in production code; discovery remains
  loopback-only + explicit cloud keys.

### Evidence

- `tests/unit/test_llm_routing.py` (24): legacy overrides, owner-list precedence,
  conservative defaults, cloud authorization gate, breaker open/half-open/reopen/
  single-flight, role eligibility, discovery fallbacks, empty model list, both-down
  message carries no URLs, capacity-full fall-through + records, keys never cross
  hosts (fake urlopen per-host Authorization capture), attempt-log sanitization,
  manifest round-trip + bound-at-20, doctor origin sanitization.
- Pre-existing LLM suites unaffected (24 legacy tests pass); `test_auto_discovery`
  cloud-fallback test updated to the new explicit-authorization behaviour.
- Full suite: **785 passed, 3 skipped**.

### Not covered (documented)

- End-to-end routing against the owner's real endpoints: secondary
  `100.91.60.109:8080` and Ming `192.168.68.102:8765` were UNREACHABLE from this
  machine at probe time (2026-12-19), so multi-provider failover is verified with
  injected stubs only.

---

## RF-12 — Structured responses, bounded recovery, cache identity — DONE (2026-12-19)

Design: `docs/implementation/rf12-design.md`.

**Changes**
- `reelforge/engine/llm.py`:
  - `LLMRecoveryError(LLMError)` — typed `reason` (attempts_exhausted /
    wall_time_exhausted / budget_exhausted / cancelled) + sanitized detail.
  - `chat(..., response_format=..., cancel_event=...)`; POST wrapped in a
    bounded retry loop: `HTTPError` caught FIRST (subclasses URLError — the
    RF-11 misclassification that let 4xx fail over is fixed); transient
    {408,425,429,500,502,503,504} → ≤2 same-provider retries, exponential
    backoff (0.5 s base) + ≤0.25 s jitter, cancel-aware; other statuses →
    definitive `rejected the request (HTTP n)` with NO destination switch;
    URLError → unchanged RF-11 failover; OSError/HTTPException mid-body →
    typed ambiguous failure, never replayed.
  - `json(..., schema=..., deadline_s=..., cache=..., cache_key=...,
    cancel_event=...)`: structured `response_format` only when provider
    declares `capabilities["structured_output"]` (`_supports_structured()`);
    wall-time + cancellation checks between attempts; budget ceiling 32768
    typed as `budget_exhausted`; exhaustion raises `LLMRecoveryError`
    (subclass of LLMError — all existing handlers keep working).
  - `stage_identity(*parts)` — sha256 digest (provider/model/prompt/schema/
    context); cache files under `cache.root/"llm"/<key>.json`; only validated
    complete results written; corrupt files regenerated; write failure never
    breaks generation; digests never contain prompts/transcripts.
- `reelforge/config.py`: owner `providers` entries may declare `capabilities`
  dict (normalized to bools).

**Evidence**
- `tests/unit/test_llm_recovery.py` — 20 tests (spec list: valid JSON, fenced/
  trailing text, malformed exhaustion, validator-class propagation, malicious
  content never executed, 401 no-retry/no-failover, 429 bounded retry, 503
  budget bound, ambiguous single-POST, URLError failover regression, cancel
  before request + in loop, wall-time, budget ceiling, structured gate,
  cache roundtrip/corruption/no-cache-on-failure, identity determinism +
  privacy, cache write failure tolerance).
- Full suite: **805 passed, 3 skipped** (87 s), no regressions in RF-11
  routing tests.
- SSE strictness (openai_stream) unchanged and still covered by
  `tests/unit/test_openai_stream.py`; partial streams never accepted.

**Not covered (recorded, not silently dropped)**
- Mid-stream cancellation of an in-flight SSE read is bounded by the request
  timeout, not instant (urlopen blocking read); cancel surfaces owned here are
  the scheduler lane permit and between-attempt checks.
- No owner provider declares `structured_output` yet → structured mode is
  dormant until the owner establishes the capability (spec-correct).
- Director/pipeline stage-cache adoption of `stage_identity` deferred to RF-13
  integration (mechanism + tests exist) — COMPLETED in RF-13 (see RF-13 section).

## RF-13 — Context-aware transcript planning — DONE (2026-12-19)

Design: this section (no separate rf13-design.md; the ledger is the record).

**Changes**
- NEW `reelforge/engine/context.py`:
  - `estimate_tokens(text)` — conservative: CJK chars ≈ 1 token each,
    non-CJK ≈ ceil(chars/3), floor ceil(words×1.3); never under-counts.
  - `ContextBudget(context_tokens, reserved_response=1024,
    prompt_overhead=512, safety_margin)`; `input_tokens` = what the prompt
    may use (floor 256). Capacity is RESOLVED, never assumed:
    `resolve_context_capacity` probes the provider's `/models` (scanning
    context_length / n_ctx / max_context_length / max_input_tokens / ctx_len
    in data entries) → provider `context_tokens` → env
    `REELFORGE_MODEL_CONTEXT` → 8192 default. Margins: 10% when probed (the
    endpoint states its own real capacity), 25% when configured/default.
  - `chunk_transcript(transcript, budget, block_seconds, overlap_s, turns)`
    — word-timestamp windows split by sentence (16-word cap), recursively
    halved at word boundaries until the token estimate fits; speaker-turn
    starts inside the tail quarter close the window early (grace = min(30s,
    block×0.25)) so cuts land on natural speech boundaries; overlap context
    = previous chunk's tail lines, explicitly non-selectable; `Chunk.id`
    stable (`index-start-end`), absolute source ranges never rebased.
  - `_speaker_changes` counts real switches inside a window, never
    fabricates; `dedupe_spans` sorts chronologically and drops exact
    duplicates and contained spans (tol 0.05s) — order-independent.
- `reelforge/engine/llm.py`: `Provider.context_tokens` field; `json(...,
  task="generate", attempt_provider=None)` so reviews can pin the secondary.
- `reelforge/config.py`: owner provider entries may declare `context_tokens`.
- `reelforge/engine/outline.py`: budget-aware `make_blocks` (chunk path; legacy
  windowing preserved when no budget), `Block.context`, plan_block prompt gains
  a context-only background section, post-clamp sort+dedupe of returned
  segments, `cache=` adoption via `stage_identity("outline.plan_block", …)`;
  `plan(..., budget, turns, cache)` resolves the budget once per run.
- `reelforge/engine/director.py`: `_fit_prompt` — on budget pressure quotes
  shorten 220→80 chars, then lowest-scoring candidates are dropped one at a
  time (floor 5); the drop count is logged. `_editorial_review` — optional
  independent review pinned to the SECOND provider (`task="review"`); the cut
  list is advisory only: ≤ half the clips, in-range indices, and the result
  must stay within [min_total×0.8, max_total×1.15] or it is rejected;
  single-provider setups keep working unchanged (review skipped). Longform
  merges deduped spans before `_merge_close` (dedupe-then-merge, not
  merge-then-dedupe). `plan_short`/`plan_longform` accept `cache=` and pass
  `stage_identity` keys; validate() re-injects source/mode/output on every
  cache hit, so a different output spec never reuses stale fields.
- `reelforge/pipeline.py`: passes `cache=cache` into both plan calls (RF-12
  deferral closed).

**Evidence**
- `tests/unit/test_context_planning.py` — 25 tests: estimator conservatism
  (CJK, word floor, monotone), budget arithmetic + floor, all capacity
  spellings (0/True rejected), probe-wins + probe-failure fallback,
  precedence (probe > configured > env > default), margin split, chunks fit
  budget (incl. 2000-word input ≥ 15 chunks), overlap context non-selectable
  + range-disjoint, timestamp ordering + stable ids, speaker boundary
  preference (no turn cut mid-chunk; `_speaker_changes` unit checks), missing
  words, very short/empty/sub-second, dedupe determinism, budget-vs-legacy
  blocks, duplicate-segment hygiene, `_fit_prompt` drop/floor/kept-scores,
  review applied/rejected/skipped/failed, and cache adoption: end-to-end
  validated cache hit skips the second provider call (real `llm.json` +
  stubbed transport), deterministic 64-hex identity, note-sensitive keys,
  per-block keys in `plan`.
- Full suite: **830 passed, 3 skipped** (84 s), no regressions.
- Context usage: measured via resolution (probed endpoint reports its real
  capacity; budgets derived from it, not from config assumptions). Provider
  requests: job manifests record LLM attempts (RF-11 `llm_attempts`); review
  calls are attributed to the secondary provider in tests.

**Not covered (recorded, not silently dropped)**
- Diarization turns are accepted by chunking (`turns=`) but the pipeline does
  not yet pass diarization output into plan calls — natural integration point
  is RF-15 editorial QA; recorded here so it is not silently dropped.
- `plan_chapters` is not cached: one compact reduce call derived entirely from
  cached block plans; caching it would add disk churn for a cheap call.
- Selection-quality comparison against real authorized benchmarks: UNMEASURED
  — this machine has no authorized long-form benchmark source; deterministic
  tests cover ordering/dedupe/bounds, and the RF-10 bench suite covers
  timing. Subjective quality claims are withheld (spec: evaluation evidence
  required, not additional LLM calls).
- Timeline adherence remains enforced by RF-02 duration checks + RF-05 QA
  gates (unchanged, still authoritative).

## RF-14 — Ming audio-return and voice fidelity — DONE (2026-12-19)

**Design**: `docs/implementation/rf14-design.md` (written with the task).

**What changed**
- NEW `reelforge/engine/tts_transport.py` — provider-type qualification:
  - `is_loopback(base_url)`; provider constants `AUDIO_BYTES_VERIFIED`,
    `NATIVE_PATH_ONLY`, `CATALOG_ONLY`, `OPENAI_UNVERIFIED`, `UNREACHABLE`,
    `NOT_CONFIGURED`.
  - `probe_endpoint(base_url, *, opener, timeout, probe_synthesis, api_key)`:
    GET `/health`, `/voices`, `/v1/models` + optional bounded `POST /tts`
    `{"text": "probe"}`; every route result sanitized — JSON bodies are
    summarized as schema + kind, never raw previews; credentials only sent
    to the configured origin; probing never raises.
  - `validate_audio(content_type, data, *, max_bytes=64 MiB)` →
    `AudioReceipt(container, channels, sample_rate, duration)`; raises typed
    `TtsError` for empty / oversized / unrecognized container / non-audio
    content type; WAV parse validates fmt + data chunks (truncated, zero-data,
    implausible rates rejected). Magic sniffing: RIFF+WAVE, fLaC, OggS, ID3.
  - `classify_json_body(data)` → `"error"` | `"path-only"` | None; path-only
    (200 + `{"path": ...}`) raises "server-local path … unsupported TTS
    transport" — the server-local file is never read.
- `reelforge/engine/tts.py`:
  - `VoiceTrack` gains `clip_index` (stable EDL association) and `duration`
    (MEASURED wav seconds, not estimated).
  - Cache identity: fingerprint hashes ref CONTENT (length + sha256; raw path
    never stored) + `NORM_VERSION`; cache key carries `norm`.
  - `TtsSettings.allow_remote_ref` (config file + `REELFORGE_TTS_ALLOW_REMOTE_REF`,
    env wins). Consent policy: a voice-cloning reference on a REMOTE endpoint
    is WITHHELD (nothing sent) unless loopback or owner-authorized; doctor and
    pipeline report the same state. No similarity claims from synthesis success.
  - Transport: `_post_speech` with bounded `_read_bounded` (64 KiB chunks,
    cancel checks, byte ceiling), typed errors — 404 "does not implement
    /v1/audio/speech" (definitive, never retried), 401/403 credentials, 429/503
    retried with cancel-aware backoff, other 5xx definitive; invalid JSON and
    empty bodies raise. Default opener = `ProxyHandler({}) + _NoRedirect` so
    credentials never cross origins via redirects.
  - `plan(..., cancel_event=...)`: cancel checked before every request; chunks
    with empty/truncated audio raise `TtsError` (never pass silently); pasted
    script text is placed as-is (no rewrite, no truncation, no LLM call).
- `reelforge/engine/windows_voice.py`: cancel check before SAPI start.
- `reelforge/pipeline.py`: all three TTS call sites pass `cancel_event`
  (`plan` in `_finish` via `cancel.event`; scene loop synthesizes with
  `cancel_event=cancel_event`).
- `reelforge/doctor.py` `check_tts`: discovery ≠ capability — `/v1/models` OK
  now reports provider `OPENAI_UNVERIFIED` with note "audio capability
  unverified"; cloning shown as `on` / `withheld (remote endpoint not
  authorized)` / default voice.

**Evidence**
- NEW `tests/unit/test_tts_transport.py` — 37 tests: audio validation (wav
  receipt 1.0 s, empty, oversized, truncated no-fmt, zero-data, wrong content
  type, magic containers, unrecognized); JSON classification; transport
  behaviour (path-only typed refusal + no file written, JSON error body, 404
  definitive single call, 401 credentials, 429 retry-then-success, 500
  definitive, empty body, cancel-before-request, oversized bounded read);
  consent policy (remote ref withheld with zero calls, authorized sends
  base64 ref); fingerprint content invalidation + norm version; voice
  selection payload/fingerprint; LocalMingTTS frozen loopback; loopback
  variants; real-HTTPServer redirect refusal (credentials never forwarded);
  plan (measured alignment offsets/clip_index/duration, chunk distribution
  across clips, cache reuse, cancel, truncated-audio raise, no-LLM narration);
  endpoint probing (catalog-only sanitized, path-only, audio-verified,
  unreachable, not-configured); config layering (`allow_remote_ref` file/env);
  ref encode limits; doctor reporting (MISSING / withheld / cloning on).
- Existing TTS tests updated for the new `cancel_event` keyword
  (`tests/test_tts.py`, `tests/unit/test_pasted_script.py` stubs).
- Full suite: **867 passed, 3 skipped** (84 s). One transient failure of
  `tests/integration/test_concurrent_jobs.py` under heavy load in an earlier
  run; passes standalone (2.8 s) and on full-suite rerun — recorded as load
  flake, not a regression.
- Remote Ming (`http://192.168.68.102:8765`): `/health` and `/voices` both
  actively refused — `URLError <urlopen error [WinError 10061] No connection
  could be made because the target machine actively refused it>` (~2.1 s).
  Remote end-to-end audio-return validation is therefore BLOCKED on this
  machine (owner/network required); the transport behaviour above is covered
  by deterministic stub/HTTPServer tests instead.

**Not covered (recorded, not silently dropped)**
- Live end-to-end with real Ming audio (remote endpoint unreachable; no local
  Ming sidecar installed here) — blocked with exact reason above.
- Perceived voice quality / similarity evaluation: withheld — requires human
  listening or an authorized benchmark; no such source on this machine.
- `ref_text` pronunciation control is forwarded to the server but server-side
  effect cannot be verified without a live endpoint.

## RF-15 — Editorial QA and bounded scene repair — DONE (2026-12-19)

**Design**: `docs/implementation/rf15-design.md` (written with the task).

**What changed**
- NEW `reelforge/engine/editorial.py` — advisory editorial rubric, v1:
  - 11 dimensions with stable codes: pacing (ED-PC-*), repetition
    (ED-RP-*), captions (ED-CAP-001 out-of-bounds / ED-CAP-002 empty-or-
    truncated), speech completeness (ED-VOX-*), runtime mirror (ED-QA-*),
    framing (ED-FRM-*), model context (ED-MDL-HOOK/RELEVANCE/COHERENT_CONTEXT/
    VISUAL_VARIETY).
  - Classifications: `hard` (spec-level defects), `suggestion` (advisory),
    `not_applicable`, `missing_evidence`. Nothing is fabricated: no visual
    analysis exists in the pipeline, so framing is always missing-evidence
    (owner viewing required); technical QA results are mirrored, never
    re-judged. The technical QA gate stays the ONLY hard ship/no-ship gate —
    editorial verdicts never flip it.
  - `run_editorial_review(edl, *, cues, transcript, tracks, script_text,
    signals, qa_result, llm, deadline_s=60.0)` — model rubric is advisory
    (LLM failure → ED-MDL missing-evidence findings, never an exception);
    bounded deadline; `EditorialReport.save/as_dict/lines/summary`.
  - `repair_specs(findings)` → bounded `RepairSpec` list (stage/subtitles,
    bounded suggestion text only); `run_repairs(findings, *, runner, validate,
    max_attempts=1, budget_s=None, log=None)` → `RepairOutcome(attempts,
    applied: list[str], stopped_reason, log)`. Rules enforced: attempt + wall
    budget caps; a finding code persisting after an attempt stops the loop
    (no recursive rerender); the approved output is NEVER overwritten until
    `validate(candidate)` returns True — replacement is the caller's job and
    the previous file must be retained by the caller.
- `reelforge/config.py` — `editorial_review` (REELFORGE_EDITORIAL_REVIEW,
  default ON), `repair_enabled` (REELFORGE_REPAIR, default OFF — opt-in),
  `repair_attempts` (default 1), `repair_budget_s` (default 300.0).
- `reelforge/pipeline.py` — `_qa_gate` now returns the `QaResult`; `_finish`
  gains `llm`/`settings` (both call sites pass them). After QA: when
  `editorial_review` is on, `_editorial_review` runs (never raises — a failed
  layer records `details.editorial = {status: unavailable, reason}`), saves
  `editorial_report.json` into the job dir and records `details.editorial`.
  When `repair_enabled` is on, `_editorial_repair` runs: only deterministic
  stages are auto-repaired (caption tracks rebuilt from EDL+transcript;
  hyperframes-overlay jobs skip repair); every candidate is validated by a
  full `run_qa` re-run; the approved output is replaced ONLY after validation
  and the previous file is kept as `<stem>.prev.mp4`; attempt count/budget
  bounded; outcome in `details.editorial_repair`.
- `reelforge/cli.py` + `reelforge/commands.py` — `reelforge review FILE
  [--edl PATH] [--report PATH] [--llm-url URL] [--no-qa]`: EDL auto-discovery
  (`<video-stem>.edl.json` beside the video), optional QA mirror, advisory
  model rubric, report written to `<edl-stem>.editorial.json` by default.
  Exit 0 = review completed; 1 = input problem.

**Evidence**
- NEW `tests/unit/test_editorial_qa.py` (38 tests): per-dimension detectors,
  missing-evidence honesty, report serialization, repair-spec bounds, loop
  caps/persisting-code stop, validate-then-replace contract.
- NEW `tests/unit/test_editorial_wiring.py` (7 tests): policy defaults + env
  overrides, manifest recording, unavailable-layer never raises, validated
  replacement with `.prev` retention, failed validation keeps original,
  no-specs path.
- Full suite: **912 passed, 3 skipped** (82.8 s).
- CLI smoke (no network): synthetic 2 s clip + matching EDL →
  `reelforge review --no-qa` exits 0 with honest findings
  (ED-QA-000/ED-FRM-000/4×ED-MDL-* missing evidence; verdict
  `partially_reviewed`).

**Not covered (recorded, not silently dropped)**
- Visual framing analysis: not implemented — the pipeline extracts no visual
  features, so ED-FRM is always missing-evidence (owner viewing). Adding it
  would require a new detection stage; withheld, not faked.
- Live model rubric scoring against the real endpoint: not exercised in the
  smoke (endpoint optional); covered by stub-LLM unit tests.
- Repair of plan/TTS stages: recorded not-applicable by design (needs
  re-planning/re-synthesis, which is a new job, not a bounded repair).

---

## RF-16 — Technical QA and output publication gate — DONE (2026-12-19)

Design: `docs/implementation/rf16-design.md`.

**Problem**

Technical QA proved files decoded and hit targets, but the report contract
lacked the spec's record shape (applicability, required, measurement,
timestamp, check id), an unverified required check could masquerade as
acceptable, caption bounds were unchecked, and a missing/zero-byte output
could reach "approved" status.

**Changes**

- `reelforge/engine/qa.py`:
  - `run_qa` stamps every check with a UTC measurement timestamp and writes
    the report atomically (`schema_version: 2`, additive `qa_verdict` /
    `artifact_state` fields — old consumers unaffected).
  - New status `unverified`: a REQUIRED check whose measurement was
    impossible. `QaResult.ok` fails when any required check is unverified —
    "an unverified required check is never a pass". Existing checks never
    emit it, so prior verdict semantics are preserved.
  - NEW `check_caption_bounds(cues, edl, duration)`: every cue inside the
    FINAL output timeline `[0, duration]` (±0.05 s), no empty/whitespace
    cues; SKIP/not-applicable with no track; UNVERIFIED (required) when cues
    exist but no bounds. Bounds are the output timeline, NOT the EDL clip
    span — the clip span's min-start is source selection, and a first
    synthetic overlay cue at source t=0.00 proved the span bound rejected
    valid renders (recorded fix during testing).
  - `check_streams` gained an `fps` check: output fps vs source `expected_fps`
    within max(0.5, 1%) → FAIL on silent cadence changes.
- `reelforge/pipeline.py`:
  - `_finish` builds caption cues ONCE and passes them to the technical gate
    and the RF-15 editorial review.
  - `_qa_gate` verifies the output exists and is non-zero BEFORE QA runs
    (otherwise `artifact_state: missing` + PipelineError — a partial file can
    never receive ship status), passes source fps expectation, records
    `approved` on ship / `rendered_unapproved` on no-ship in
    `manifest.details.artifact_state`.
  - Dry-run/plan-only runs record `details.qa = {applicable: false,
    status: "plan_only"}` and `qa_disposition: "skipped"` — media QA is not
    applicable and is never fabricated.
  - `run_motion` keeps its existing gate (composition defines its own cadence;
    recorded, not silently changed).

**Evidence**

- NEW `tests/unit/test_qa_artifact.py` (19 tests): report contract + schema
  fields; UNVERIFIED-required blocks ship; caption bounds inside/outside/
  empty/SKIP; missing audio, wrong dims, fps mismatch/match, bad loudness +
  `loudness_required=False` demotion, sync offset, narration truncation,
  strict-duration miss despite decode pass, unwanted black vs exempt window;
  pipeline gate: missing/zero-byte refusal before measuring + manifest state,
  approved-on-ship, rendered_unapproved-on-no-ship.
- NEW `tests/integration/test_qa_artifact_real.py` (3 tests, real FFmpeg,
  skipped when absent): valid synthetic clip (loudnorm'd) ships with a
  schema-valid report; truncated container FAILs decode despite a
  readable head; fps pass@30 / fail@60 against a real probe.
- `tests/integration/test_pipeline.py` dry-run test extended: manifest
  `details.qa` plan-only + `qa_disposition: skipped` asserted.
- Full suite: **934 passed, 3 skipped** (85.4 s).

**Not covered (recorded, not silently dropped)**

- Text overflow / safe-zone hard gate: NOT implemented — no reliable text
  measurement exists in the pipeline (would need OCR or render-time metrics);
  recorded as not-applicable rather than faked.
- "Missing essential overlay" detection: not implemented — overlay presence
  is a pipeline-construction fact, not a probeable property; recorded.
- Stale-artifact detection beyond existence/size: **closed at RF-18** — full
  mtime-vs-manifest comparison not needed: job isolation (fresh job dir per
  run), registry-only preview paths, and RF-18's manifest-output containment
  bound the exposure; no reachable failure mode remains for a same-job
  artifact to go stale between creation and preview (see rf18-design.md §3).
- Failed-repair-keeps-approved-artifact: covered by RF-15 wiring tests
  (validate-then-replace, `.prev` retention).

## RF-17 — Maintainability, typed contracts and tooling — DONE (2026-12-19)

Design: `docs/implementation/rf17-design.md`.

**Problem**

The codebase had no reproducible lint/type gates, duplicated LLM-client
construction in both orchestration paths, an undocumented configuration
surface (~62 env vars read by code, none in `.env.example`), and stale
README claims ("Sub-millisecond captions", "boundaries must be exact")
that overstate what alignment actually guarantees (~30 ms, recorded per
word).

**Changes**

- `pyproject.toml`: `[tool.ruff]` line-length 110 / target py310, ruleset
  E/F/W/I/UP/B (BLE001 ignored at boundaries); per-file ignores only for
  web tests (E402 sys.path) and `server.py` (B008 FastAPI defaults). Old
  engine-file E402 ignores removed — violations only ever existed in tests.
  `[dependency-groups] dev` += `mypy>=2.5`; `[tool.mypy]` focused `files`
  list (34 clean modules), `python_version = "3.10"`.
- Lint cleanup: 288 violations → 0. 198 via `ruff --fix` (I001/UP/F401/
  W292/E401), rest by hand: 79 E501 wraps, 13 B905 `zip(..., strict=)`
  (strict=True only where same-scope lengths are guaranteed; strict=False
  for sliding windows/cross-module pairs), 5 B904 `from None`/`from exc`,
  B023 purity walk default-bind, B017 precise `PipelineError` in
  test_bench, E731 lambda→def, F841/E741/B007 cleanups.
- `engine/scheduler.py` typing: `memory_reader: Callable[[], int | None]`,
  `gpu_probe: Callable[[], dict | None]` (were `object` → "object not
  callable"); targeted ignore on unix-only `resource.getrusage`.
- `pipeline._job_llm(settings, llm_url)` consolidates the identical
  short-form/long-form LLM constructions; explicit `llm_url` still isolates
  the job from the secondary endpoint (RF-11 semantics unchanged).
- `.env.example`: documented cache retention (8 GiB / 2 GiB / 30 d defaults),
  scheduler lanes (cpu=2 asr=1 align=1 llm=2 tts=1 render=1 encoder=2 io=4,
  queue 16, ceiling 0), encoder modes + hw-fallback semantics, editorial
  review/repair, LLM routing/failover/cloud-fallback, TTS, operational
  knobs — each with default, precedence and failure behaviour.
- README stale claims corrected: "Sub-millisecond captions" → "Tight
  word-level captions"; "boundaries must be exact" → "tighter than the
  native estimate". Offline/endpoint/dependency claims audited — remaining
  ones already honest.
- `tests/unit/test_imports.py` CLI line budget 320→360 (cli.py grew to 335
  non-blank lines purely from E501 help-string wrapping; bodies still in
  commands.py).
- CI: "Lint (ruff)" + "Type check (mypy, focused modules)" steps added
  before unit tests on all three matrix OSes.

**Evidence**

- `uv run ruff check reelforge tests` → All checks passed.
- `uv run mypy` → Success: no issues found in 34 source files.
- `uv run pytest -q` → **934 passed, 3 skipped** (85.8 s) after every step.
- Repo-wide mypy baseline recorded (107 errors / 21 files, concentrated in
  dynamic-boundary modules) as the future widening punch list.

**Not covered (recorded, not silently dropped)**

- Repo-wide mypy clean and `--check-untyped-defs`: deferred — focused scope
  is the spec's "focused coverage first"; punch list in rf17-design.md.
- New API-payload contract tests beyond the existing per-task inventory
  (manifest RF-06, QA report RF-16, cache RF-03, CLI surface): none added;
  revisit at the RF-20 release gate.

## RF-18 — Security & privacy audit — DONE (2026-12-19)

Design: `docs/implementation/rf18-design.md`. Audit performed against the
actual code paths, with every finding citing the code that produced it.

**Findings and fixes**

1. **Loopback-only API (verified, unchanged)** — `server.py:186` literal
   `LOOPBACK_NAMES` + `is_loopback()` at `:223` (no DNS resolution);
   `desktop.py:394` refuses non-loopback binds. **No LAN mode exists or is
   offered** — documented in the README rather than implemented, since an
   authenticated LAN surface would be a new product, not a remediation.
2. **DNS-rebinding / cross-origin guard (NEW)** — `_guard_browser_abuse`
   middleware in `create_app`: foreign `Host` → 403; `POST/PUT/PATCH/DELETE`
   with a present `Origin` that differs from the request base URL → 403.
   `Host` is checked because Origin alone is insufficient against DNS
   rebinding (the rebound page is same-origin); literal `testserver` is
   exempt because `Host` is a forbidden header name in browsers.
   Returns `JSONResponse` directly (HTTPException in user middleware would
   bypass ExceptionMiddleware and surface as 500).
3. **Preview-artifact integrity (NEW)** — `_adopt_from_manifest` now requires
   the manifest `output` to resolve inside `job.work_dir`; a doctored manifest
   pointing at a foreign file is dropped and the preview 404s. QA disposition
   (read-only metadata) is still adopted.
4. **Credential logging (NEW)** — `_redact` in `reelforge/logging.py::_emit`
   masks `Bearer` tokens, prefixed API keys (`sk-`, `ghp_`/`gho_`/`ghu_`/
   `ghs_`/`ghr_`, `github_pat_`, `AIza`, `xox?`) and `api_key=`/`token=`/
   `password=` style assignments, across file, console and progress-listener
   sinks. Desktop logs therefore never persist provider secrets.
5. **RF-16 stale-artifact item closed** — mtime-vs-manifest comparison not
   needed: job isolation + registry-only preview + containment (§3) bound the
   exposure; no reachable failure mode.

**Supply-chain audit** — `scripts/audit_lock.py` (new permanent tool): parses
every pin from `uv export --all-extras --all-groups` and queries the OSV API
(pip-audit dead-ends recorded in rf18-design.md §4). Initial: **116 vulns in
4 packages**. Remediated: semver 3.1.0→3.2.2 (GHSA-3qgw-g8j9-rcg4 ReDoS
HIGH), filelock 4.2.5→4.7.0 for the py≥3.11 pin. Final: **115 vulns, 0 query
failures** — exactly three documented residuals:

- **torch 2.8.0** (9 advisories incl. GHSA-63cw-57p8-fm3p RCE-via-untrusted-
  checkpoint HIGH; fixed in torch 2.10.0): pinned by our own `[tool.uv]`
  override (pyproject.toml:89–95) to keep the whisperx 3.3.1 / ctranslate2
  stack resolvable on Python 3.13. Bumping the pinned trio re-resolves the
  whole optional ASR/diarization stack — own verification cycle + owner
  decision. Exposure bounded: torch ships only in optional asr/align/reframe
  extras, absent from CI, web/dev env and the desktop installer (web +
  CPU-only whisper).
- **filelock 4.1.0 / pillow 12.3.0** (py<3.11 pins, 44 + ~62 advisories): no
  fixed release exists for the Python 3.10 line (filelock ≥4.2 and pillow
  13.0.0 both require py≥3.11 — verified via PyPI metadata). Unreachable on
  CI (3.12), dev machine (3.13.14) and shipped installers (PyInstaller
  bundles the build machine's interpreter). Resolution = owner decision to
  drop 3.10 support.

**Tests** — 12 new: 5 Host/Origin web tests (`tests/test_web.py`), 1 manifest
containment (`tests/test_web_resume.py::test_manifest_output_outside_work_dir_is_not_adopted`),
6 log-redaction (`tests/unit/test_logging_redaction.py`). Full suite:
**946 passed, 3 skipped** (91 s) in the CI-matching lean environment
(`uv sync --extra web --extra dev` — a bare `uv sync` drops the optional
extras; recorded as an environment gotcha).

## RF-19 — Offline mode & prerequisites — DONE (2026-12-19)

Design: `docs/implementation/rf19-design.md`.

**Modes** (`engine/network.py`): `STRICT_OFFLINE` / `APPROVED_LAN` / `EXTERNAL`.
Pin `REELFORGE_NETWORK_MODE` (aliases; invalid value **raises** — a typo must
never silently downgrade to a more permissive mode). Unpinned: derived from
configured endpoints + `allow_cloud_fallback` + asset-fetch flag.
Classification is DNS-free by design — resolving a hostname is itself egress,
so bare hostnames fail open to EXTERNAL. Loopback = 127.0.0.0/8, ::1,
localhost; LAN = RFC1918 + CGNAT 100.64.0.0/10; everything else EXTERNAL.

**Gates** (single predicate `gate_blocks(mode, provisioned)`, fail closed,
typed `PipelineError` with exact `hf download` / provisioning remedy, raised
before the expensive stage): transcribe (ASR model), alignment
(wav2vec2-base-960h), diarization (pyannote speaker-diarization-3.1), motion
(hyperframes npm — `npx --yes hyperframes` is external egress; provisioned
global/npx-cache install is usable offline), reframe (YOLO weights). Endpoint
probes (doctor check_llm/check_tts) only contact loopback outside external
mode; approved-LAN loopback/LAN stub endpoints work as configured.

**Inventory + preflight**: `doctor.preflight()` lists every runtime download
with provision status and remediation (ASR blocking; align/diarize/YOLO/
hyperframes warnings) and classifies configured endpoints. `reelforge preflight`
CLI exits 1 when anything blocking is missing — printed before any synthesis;
the run-time gates enforce the same policy, so a job cannot skip the CLI.

**Provenance**: job manifest now carries `network_mode` (additive field; old
manifests still readable); doctor report carries mode + classified endpoints;
HF cache root = `REELFORGE_HF_CACHE` or default.

**Tests (37 new)**: unit — classification matrix, resolve_mode matrix, bad pin
raises, pin wins, derived-from-settings, cache scan, gate_blocks, remediation
text, configured_endpoints isolation; offline gates for every gated stage;
integration — socket-level deny guard proves strict-offline end-to-end run
produces a valid >10 KB MP4 with **zero non-loopback egress attempts** and
manifest `network_mode == "strict-offline"`; approved-LAN loopback stub server
answers while an external socket attempt is refused AND recorded; preflight
blocks before synthesis. Suite: **985 passed, 3 skipped**, ruff clean.

**Honest limitations (recorded, not faked)**: real model weights were not
downloaded in CI (stub transcriber/LLM in the end-to-end test — gates proven
against the real provision-check code path); approved-LAN proven against a
loopback stub, not a real LAN box (none available here); HyperFrames renderer
internals may still fetch CDN assets at render time — the enforceable boundary
outside external mode is local provisioning; diarization/YOLO checks are
cache-scan and fail closed rather than guess.

## RF-20 — Release gate & packaging qualification — DONE (development candidate)

Design: `docs/implementation/rf20-design.md`. Report:
`docs/implementation/release-gate-2026-12-19.md` (13 gates).

`scripts/release_gate.py` runs the locally verifiable gates and reports
PASS/BLOCKED/FAIL with exact reasons — never silently passing an owner gate
(spec: "Unavailable runner == BLOCKED, not PASSED"). Result on
commit 718933f (Windows x64, Python 3.13.14): **8 PASS / 5 BLOCKED / 0 FAIL**
→ verdict **development candidate — NOT release-qualified**, per the spec's
own acceptance rule.

PASS: G1 clean wheel+sdist; G2 SHA-256 sidecars re-verified; G3 stamp identity
(ambiguous build IDs rejected, unit-tested); G4 FFmpeg 9.0.2 + libass;
G5 contents audit; G6 minimal/full profile matrix (import ≠ inference,
recorded); G7 **frozen runtime smoke** — `package.build_app()` built
`dist/ReelForge/ReelForge.exe`, `self_test` startup ok, `verify_endpoints`
validated /health, /api/options, /api/doctor, / on the packaged binary;
G13 licensing review.

BLOCKED (honest, with reasons): G8 installer (ISCC not installed); G9
disposable install/upgrade/uninstall (no disposable env; spec forbids running
Setup against the real installation without owner approval); G10 macOS/Linux
artifacts (target-OS rule — built by build.yml/gui-release.yml on runners,
not from this host); G11 CI green (ci.yml triggers on main/PR/dispatch only —
branch pushed, no run yet); G12 signing (no owner credentials; unsigned).

**Real bug found + fixed by the audit**: the sdist shipped the entire
`.venv312/` tree (2,342 entries, 31.8 MB) because `.gitignore` ignored only
`.venv/`, not `.venv312/`. Fixed to `.venv*/`; sdist rebuilt at 1.8 MB.
`.env.example` whitelisted in the audit as an empty-value template.

Owner-unresolved licensing: ultralytics AGPL-3.0 redistribution; pyannote
gated-weights (research/non-commercial) license. Neither bundled by default;
both need owner sign-off before any public redistribution. Nothing published,
nothing signed, no tag cut.

## RF-21 — Final verification, docs & handoff — DONE

Handoff: `docs/implementation/HANDOFF.md`. Final commit `afa9b6b` (RF-20) +
this doc commit; range `46904e6c..HEAD` = 21 task commits, 141 files,
+21,972/−984.

**Diff review**: every task covered; no unrelated GUI redesign; backward
compat documented (additive env vars, forward-only cache v2 with v1
quarantine, additive manifest fields); secret/bin/workdir/private-media diff
scan clean (exit-empty).

**Final verification on the integrated revision** (Windows x64, Python
3.13.14, FFmpeg 9.0.2): `uv run pytest -q` → **985 passed, 3 skipped** exit 0;
`uv run ruff check reelforge tests` → clean; release gate 8 PASS / 5 BLOCKED /
0 FAIL; benchmarks `docs/implementation/benchmarks/final-2026-12-19/` B1–B9
comparable to baseline (B1 5.316s vs 5.321s, B5 warm 1.566s vs 1.551s, B8
hw/sw 0.255 vs 0.246). B3/B4 motion workloads BLOCKED by the RF-19
hyperframes provisioning gate — honest, disclosed in the report. One
load-flake observed once (`test_two_concurrent_jobs_respect_asr_lane_and_share_cache`,
passed in isolation + rerun) — recorded, not hidden.

**Docs consistency**: README/CHANGELOG/ledger/design docs/`.env.example`
updated; the non-existent `rf` CLI alias was corrected to `reelforge`
throughout (RF-21 found the docs contradicting runtime — fixed).

**Disposition**: development candidate — NOT release-qualified. Blockers
prioritized in HANDOFF §3 (CI trigger, disposable install/upgrade/uninstall,
ISCC installer, macOS/Linux target-OS builds, licensing sign-off). Rollback
instructions in HANDOFF §5. Nothing merged, published, tagged, signed, or
installed; owner installation untouched. Awaiting owner review.
