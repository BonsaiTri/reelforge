# RF-20 release gate report

- Date: 2026-12-19
- Host: Windows AMD64, Python 3.14.7, FFmpeg external
- Commit: 718933ff3daa (branch rf/hardening-implementation)
- Verdict: **development candidate — NOT release-qualified**
- 8 PASS / 5 BLOCKED / 0 FAIL

## G1 clean source build (wheel + sdist) — PASS

reelforge-0.1.1-py3-none-any.whl + reelforge-0.1.1.tar.gz built from clean tree

## G2 SHA-256 sidecars + independent verification — PASS

2 sidecars written + re-verified:
f898213454b103439c6a68f5a1821ea338f24942465b1920cf83b4dac3a7f1a9  reelforge-0.1.1-py3-none-any.whl
79a7c1d6ced277814394ccff53347bede72077c2d89f3ee8c901949004cf1f6f  reelforge-0.1.1.tar.gz

## G3 stamp / build identity — PASS

version 0.1.1 consistent; build_info falls back to 'unknown' outside frozen context (ambiguous IDs rejected by the 12-64 hex check, unit-tested)

## G4 FFmpeg/FFprobe + libass — PASS

ffprobe version 9.0.2-full_build-www.gyan.dev Copyright (c) 2007-2026 the FFmpeg developers; ASS filter present

## G5 artifact contents audit — PASS

wheel (64 entries) + sdist clean — no workdirs, caches, credentials or personal media

## G6 profile matrix (minimal / full) — PASS

minimal wheel installs + imports (0.1.1); full profile imports web/transcribe. NOTE: import success is NOT runtime inference qualification (spec RF-20).

## G7 frozen runtime smoke — PASS

bundle built (C:\Users\BonsaiWindow\Desktop\pi\reelforge\dist\ReelForge\ReelForge.exe), startup ok (http://127.0.0.1:62504/), /health, /api/options, /api/doctor, / validated

## G8 Windows installer — BLOCKED

Inno Setup (ISCC) not installed — winget install JRSoftware.InnoSetup; installer build needs it

## G9 fresh install / upgrade / uninstall — BLOCKED

no disposable clean environment on this host; the spec forbids executing a candidate Setup against the user's real installation without direct owner approval. Needs a VM/container or owner approval + disposable Windows image.

## G10 macOS / Linux artifacts — BLOCKED

host is Windows; spec requires building on the target OS, not claimed cross-compilation. macOS/Linux bundles are produced by .github/workflows/build.yml + gui-release.yml on runners — not verified from this host.

## G11 required CI green — BLOCKED

no CI runs on this branch: ci.yml triggers on main push, pull request, or workflow_dispatch only. Needs a PR or a manual dispatch to qualify the artifact commit.

## G12 signing / notarization — BLOCKED

unsigned: no owner-authorized signing/notarization credentials available. Spec: add signing only through owner-authorized workflows; otherwise report unsigned status (this report).

## G13 licensing audit — PASS

bundled/optional dependency licenses reviewed:
  faster-whisper: MIT
  ctranslate2: MIT
  transformers: Apache-2.0
  torch: MIT (BSD-derived ops)
  opencv-python-headless: Apache-2.0
  scenedetect: MIT
  ultralytics: AGPL-3.0 (commercial-use question)
  pyannote (gated weights): research/non-commercial license — gated, NOT bundled; owner decision required before redistribution
  pywebview: BSD-3-Clause
  fastapi: MIT
  numpy: BSD-3-Clause
  UNRESOLVED (owner): ultralytics AGPL redistribution; pyannote gated-weights license. Neither is bundled by default; both need owner sign-off before any public redistribution.
