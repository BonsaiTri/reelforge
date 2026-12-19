# ReelForge hardening — final handoff (RF-21)

Date: 2026-12-19 · Branch: `rf/hardening-implementation` · Final commit:
`afa9b6b86c04a0608d7653bb45635093e2e4a4ee` (RF-20) + the RF-21 doc/handoff
commit on top · Baseline: `46904e6c` · Range: **21 task commits**
(`git log --oneline 46904e6c..HEAD`), 141 files changed, +21,972 / −984.

Nothing was merged, published, tagged, signed, or installed. The owner's
installation was not touched. **Awaiting owner review.**

---

## 1. Implementation summary

All 22 spec tasks (RF-00…RF-21) are implemented on this branch, in
dependency order, each with tests, evidence, a design doc
(`docs/implementation/rfNN-design.md`) and a ledger row in
`docs/implementation/PROGRESS.md`.

| Area | What landed |
|---|---|
| CI / baseline (RF-00/01) | baseline evidence, CI fixes (SPECPATH root, FFmpeg on all platforms, pinned uv/pyinstaller, action majors, junit diagnostics) |
| Integrity (RF-02/03) | duration/EDL integrity; cache hardening — schema v2, streaming writes, O_EXCL owner-PID locks, quarantine, digest-verified `complete_stage` |
| Readiness / audio / lifecycle (RF-04/05/06) | truthful doctor readiness; audio QA checks; job manifest contract, resume, `reelforge resume` |
| Rendering (RF-07/08) | incremental scene rendering (per-clip identity, probe-gated concat); hardware encoders (NVENC/AMF/QSV candidates, CRF→cq/qp, honest libx264 fallback) |
| Scheduling / bench (RF-09/10) | 8 bounded FIFO lanes (fixed the ASR-lane oversubscription race); cache retention ON by default (8 GiB / 2 GiB / 30 d, LRU, pins); `reelforge bench` B1–B9 cold/warm with isolated cache roots + `BenchLLM` fault injection |
| Providers / LLM (RF-11/12/13) | multi-provider config/health/routing with explicit-override isolation; structured LLM responses + bounded recovery with HTTP classification; context-aware transcript planning |
| Audio / editorial (RF-14/15) | Ming audio-return + voice fidelity (`reelforge tts-voices` catalog); editorial QA + bounded scene repair (`reelforge review`) |
| QA / packaging gate (RF-16/20) | QA artifact contract (report v2, caption bounds on FINAL timeline, `artifact_state`, `_qa_gate` refuses missing/zero-byte artifacts); release gate `scripts/release_gate.py` (13 gates) |
| Maintainability / security (RF-17/18) | ruff lint + targeted mypy scope + contract tests + consolidation; security audit (log redaction, loopback containment, manifest-output path containment, upload guards) |
| Offline (RF-19) | strict-offline / approved-lan / external modes, fail-closed prerequisite gates, `reelforge preflight`, manifest `network_mode` provenance |

**Real bugs found and fixed along the way** (not pre-existing claims):
ASR-lane oversubscription race (RF-09); sdist shipping `.venv312/` — 31.8 MB
(RF-20 audit); stale "strict offline not proven" README claim (RF-19);
documentation used a non-existent `rf` CLI alias — corrected to `reelforge`
(RF-21).

## 2. Final verification (commands, results, exit codes)

Run on the final revision (commit `afa9b6b` + doc fixes), Windows x64,
Python 3.13.14, FFmpeg 9.0.2:

| Check | Command | Result |
|---|---|---|
| Full suite | `uv run pytest -q` | **985 passed, 3 skipped**, exit 0 (89 s) |
| Lint | `uv run ruff check reelforge tests` | All checks passed, exit 0 |
| Release gate | `uv run python scripts/release_gate.py --frozen` | 8 PASS / 5 BLOCKED / 0 FAIL, exit 0; verdict *development candidate — NOT release-qualified* |
| Benchmarks (final) | `uv run reelforge bench --out docs/implementation/benchmarks/final-2026-12-19 --label final-rf21` | B1–B9 measured; comparable to baseline (B1 5.316 s vs 5.321 s; B5 warm 1.566 s vs 1.551 s; B8 hw/sw ratio 0.255 vs 0.246) |
| Secret/bin/workdir diff scan | `git diff --name-only 46904e6c..HEAD \| grep -iE '\.env$\|credential\|\.pem$\|work/\|cache/\|\.mp4$\|\.wav$\|\.venv\|voice_ref'` | empty — clean |

**Flake observed once**: `tests/integration/test_concurrent_jobs.py::test_two_concurrent_jobs_respect_asr_lane_and_share_cache` failed on the first full-suite run under load, passed in isolation and on the rerun. Timing-sensitive integration test; recorded, not hidden.

**Bench BLOCKED (honest)**: B3/B4 (motion workloads) report
"hyperframes not provisioned: strict-offline/approved-lan mode does not fetch
npm packages" — the RF-19 gate working as designed. Provision once online
(`npx --yes hyperframes --version`) or run with `REELFORGE_NETWORK_MODE=external`
to measure them.

**CI**: no runs exist on `rf/hardening-implementation` — `ci.yml` triggers on
main push, pull request, or workflow_dispatch only. The branch is pushed to
origin; a PR or manual dispatch is required to turn CI green for this commit.

## 3. Outstanding limitations & prioritized blockers

1. **CI green for the artifact commit** (release-blocking): open a PR or run
   `ci.yml` via workflow_dispatch on the branch.
2. **Disposable-environment install/upgrade/uninstall** (release-blocking):
   no disposable VM/container on this host; spec forbids running a candidate
   Setup against the real installation without owner approval.
3. **Windows installer build** (release-blocking): Inno Setup (ISCC) not
   installed; `winget install JRSoftware.InnoSetup` then
   `uv run python -m reelforge.package windows`.
4. **macOS/Linux artifacts** (release-blocking for cross-platform claims):
   target-OS rule — produced by `build.yml`/`gui-release.yml` on runners, not
   from this Windows host.
5. **Licensing sign-off** (release-blocking for public redistribution):
   ultralytics AGPL-3.0 (reframe extra); pyannote gated weights
   (research/non-commercial). Neither is bundled by default.
6. **Signing/notarization** (optional): unsigned; needs owner-authorized
   credentials/workflows.
7. **Real-weight offline run** (qualification depth): strict-offline
   end-to-end test uses stub ASR/LLM; a full real-weights offline run needs
   the owner to provision the HF cache once while online.
8. **Frozen-bundle media render** (qualification depth): the frozen smoke
   validates startup + endpoints, not a full Forge/Motion render inside the
   bundle.

## 4. Release disposition

**Development candidate — NOT release-qualified**, per the RF-20 acceptance
rule (unverified gates → labeled with reason). Blockers 1–5 above must clear
before a release-qualified label. No artifact was published; nothing signed.

## 5. Rollback instructions

- **Branch-level**: the work is 21 commits on `rf/hardening-implementation`;
  `git revert --no-commit 46904e6c..HEAD` (or delete the branch — it is not
  merged) discards everything. Baseline `46904e6c` is untouched on `main`.
- **Cache schema**: v2 is forward-only; old v1 caches are quarantined, not
  deleted. Rolling back the code re-exposes v1 caches; no data loss.
- **Config**: all new settings are additive env vars (`REELFORGE_NETWORK_MODE`,
  `REELFORGE_CACHE_*`, `REELFORGE_HF_CACHE`); removing them restores prior
  behavior (retention defaults can be disabled by setting a very large cap).
- **Job manifests**: `network_mode` is an additive field; old manifests remain
  readable.

## 6. Private evidence (location only — contents not exposed)

- Bench machine details (CPU count, RAM, GPU utilization, build info) are in
  `docs/implementation/benchmarks/*/results.json` and the `*-private`
  sidecar dirs — reviewed locally, **not** for public redistribution.
- The release-gate report records host/commit identity (public-safe).
- No credentials, personal media, voice references, or user workdirs are in
  Git (diff scan above, exit-clean).

## 7. Owner: how to test locally

```powershell
git checkout rf/hardening-implementation
uv sync --extra web --extra dev          # bare `uv sync` drops the extras
uv run pytest -q                          # expect 985 passed, 3 skipped
uv run ruff check reelforge tests         # expect: All checks passed
uv run python scripts/release_gate.py     # 8 PASS / 5 BLOCKED / 0 FAIL
uv run reelforge doctor                   # readiness, honest signals
uv run reelforge preflight                # offline provisioning inventory
```

**Required configuration** (two LLM endpoints + Ming):
- Primary LLM: `reelforge config set llm_url http://127.0.0.1:8000/v1`
  (OpenAI-compatible; any local server — llama.cpp, vLLM, Ollama's
  OpenAI-compatible endpoint).
- Secondary (optional failover): `reelforge config set llm_secondary_url …`;
  selected only if the primary is unusable; explicit job overrides stay
  isolated (no silent fallback).
- Streaming (opt-in): `reelforge config set llm_stream true`.
- Ming TTS: native catalog via `reelforge tts-voices`; local sidecar on
  loopback; remote Ming catalog-only path identifies the synthesis limitation
  rather than faking compatibility. Voice-reference cloning is supported on
  Windows with an explicit reference clip (≤6 MB, ≤60 s) and is never silent.
- Operating mode: unset = derived from endpoints;
  `REELFORGE_NETWORK_MODE=strict-offline` refuses unprovisioned fetches with
  the exact remedy.

**What remains to qualify**: blockers 1–5 in §3. After they clear, re-run the
release gate and relabel.

## 8. Documentation consistency

README, CHANGELOG, `docs/implementation/PROGRESS.md` (ledger), per-task
design docs, `.env.example`, and the architecture/QA/build docs were updated
consistently; the non-existent `rf` CLI alias references were corrected to
`reelforge` (RF-21). No documentation claims a capability the runtime does
not have — every BLOCKED/unverified item above is labeled as such.