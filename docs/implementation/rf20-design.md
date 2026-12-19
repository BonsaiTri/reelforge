# RF-20 — Reproducible packaging & installer qualification (P0 release gate)

Status: DONE as a **development-candidate qualification** — the gate ran and
reported honestly; 8 gates PASS, 5 BLOCKED (owner/environment dependent),
0 FAIL. Verdict: **development candidate — NOT release-qualified**, per the
spec's own acceptance rule ("If any gate is unverified, label as development
candidate or not release-qualified with reason").

Artifact: `scripts/release_gate.py` + report
`docs/implementation/release-gate-2026-12-19.md`. Run:
`uv run python scripts/release_gate.py [--frozen] [--report PATH]`.

## Gates and results (2026-12-19, Windows x64, Python 3.13.14, commit 718933f)

| Gate | Result | Evidence / reason |
|---|---|---|
| G1 clean source build | PASS | `uv build` → `reelforge-0.1.1-py3-none-any.whl` + `reelforge-0.1.1.tar.gz` from clean tree; wheel name matches pyproject version |
| G2 SHA-256 sidecars | PASS | sidecars written + independently re-verified (re-read + recompute) |
| G3 stamp / build identity | PASS | version consistent; `build_info.get_build_info()` falls back to `unknown` outside frozen context; ambiguous build IDs rejected by the 12–64-hex check (unit-tested in `tests/unit/test_build_info.py`, `tests/unit/test_windows_build_id.py`) |
| G4 FFmpeg/FFprobe + libass | PASS | ffprobe 9.0.2 (gyan.dev full build) on PATH; ASS filter present. Installers stage a pinned static build (`package.py`: autobuild-2026-11-03, 9.0.2) — `--skip-ffmpeg` is developer-only |
| G5 artifact contents audit | PASS (after fix) | **Found + fixed a real bug**: sdist shipped the entire `.venv312/` (2,342 entries, 31.8 MB) because `.gitignore` only ignored `.venv/`, not `.venv312/`. Fixed to `.venv*/`; sdist rebuilt at 1.8 MB. Wheel + sdist now clean of workdirs/caches/credentials/personal media (`.env.example` whitelisted as an empty-value template) |
| G6 profile matrix | PASS | minimal: fresh venv + wheel install + `import reelforge` succeeds without torch/transformers; full: web/transcribe import. **Import success ≠ runtime inference qualification** (spec RF-20) — recorded |
| G7 frozen runtime smoke | PASS | `package.build_app()` → `dist/ReelForge/ReelForge.exe`; `self_test` startup ok (URL printed); `verify_endpoints` validated `/health`, `/api/options`, `/api/doctor`, `/` on the frozen binary |
| G8 Windows installer | BLOCKED | Inno Setup (ISCC) not installed on this host (`winget install JRSoftware.InnoSetup`); build needs it |
| G9 fresh install / upgrade / uninstall | BLOCKED | no disposable clean environment on this host; spec forbids running a candidate Setup against the user's real installation without direct owner approval |
| G10 macOS / Linux artifacts | BLOCKED | host is Windows; spec requires building on the target OS, not claimed cross-compilation. `build.yml` + `gui-release.yml` produce + smoke-test those bundles on runners — not verified from this host |
| G11 required CI green | BLOCKED | no CI runs on `rf/hardening-implementation`: `ci.yml` triggers on main push, PR, or workflow_dispatch only. Needs a PR or manual dispatch to qualify the artifact commit |
| G12 signing / notarization | BLOCKED | unsigned — no owner-authorized credentials; spec: report unsigned status (this report) |
| G13 licensing audit | PASS | bundled/optional deps reviewed (faster-whisper MIT, ctranslate2 MIT, transformers Apache-2.0, torch MIT, opencv Apache-2.0, scenedetect MIT, pywebview BSD-3, fastapi MIT, numpy BSD-3). **Unresolved for owner**: ultralytics AGPL-3.0 redistribution; pyannote gated-weights (research/non-commercial) license. Neither bundled by default; both need owner sign-off before public redistribution |

## What was preserved (existing platform workflows, not redesigned)

`scripts/build.ps1` (build/app/app-onefile/desktop/installer/test/clean),
`scripts/reelforge.spec` + `reelforge-gui.spec`, `packaging/entry_desktop.py`,
`packaging/windows/reelforge.iss`, `reelforge/package.py` (app/onefile/windows/
macos/linux/ffmpeg targets, each ending in the same start-and-answer
self-test), `reelforge/build_info.py` stamped identity, extras profiles
(asr/align/whisper/diarize/clean/reframe/web/desktop/all/package). RF-20
qualifies these; it does not replace them.

## Honest limitations (recorded, not faked)

- The frozen smoke validates startup + loopback endpoints on the packaged
  binary; it does **not** run a real Forge/Motion media render inside the
  frozen bundle (that needs provisioned models + the isolated temp-home PATH
  harness the spec describes — not exercised here).
- Upgrade-from-previous-version and uninstall-scope gates are unverified
  (G9 BLOCKED); recovery/rollback guidelines are not claimed.
- No artifact was published; nothing was signed; no tag was cut.

## Decision

Label the current artifact set a **development candidate** and publish the
gate report verbatim. To reach release-qualified: green CI on the artifact
commit (PR/dispatch), Inno Setup installer build, disposable-environment
install/upgrade/uninstall runs, owner licensing sign-off, and (optional)
signing via owner-authorized workflows.