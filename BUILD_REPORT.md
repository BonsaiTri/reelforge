# ReelForge — Build Report (Phase 9)

Date: 2026-11-01 · Builder: 64-bit Windows 11, Python 3.13 .venv, PyInstaller 6.x + Inno Setup 6.

## Installer

| Item | Value |
| --- | --- |
| Output | `dist/ReelForge-Setup-0.1.0.exe` |
| Size (new) | 472.8 MB (was 203.9 MB — AI stack now bundled) |
| Backup of previous | `build/installer-backup/ReelForge-Setup-0.1.0.exe` (203,931,103 B) |
| Build log | `build/installer-rebuild.log` — `Successful compile (352.750 sec)` |
| Build command | `.venv/Scripts/python.exe -m reelforge.package windows` |
| Specs | `reelforge-gui.spec` (collect_all: torch, faster_whisper, whisperx, pyannote.audio, speechbrain, transformers, DeepFilterNet, ultralytics, ctranslate2, soundfile, ...), `reelforge.spec` (headless CLI) |
| Inno script | `packaging/windows/reelforge.iss` |

## What changed vs. the 203.9 MB installer

- All four previously-missing AI stacks are now in `_internal` (word alignment: torch+transformers+soundfile; diarization: whisperx+pyannote+speechbrain; noise: DeepFilterNet; reframe: ultralytics + YOLO weights downloader).
- CTranslate2/whisper backends force `device="cpu"` unless `REELFORGE_ASR_DEVICE` is set (avoids the missing `cublas64_12.dll` crash on CUDA-less installs); GPU is opt-in.
- Model files are NOT bundled (except tiny ones); first run downloads to `%LOCALAPPDATA%\ReelForge\models` (YOLO) and the Hugging Face cache (ASR/align/diarize), with progress in the log; `reelforge doctor` verifies actual initialization (model+runtime), not just importability.
- Settings layering shipped with this build: CLI flags (tri-state, `--no-…` supported) > env vars > `%LOCALAPPDATA%\ReelForge\settings.json` (editable via `reelforge config show/set/unset`) > defaults.

## Verification performed

1. **Clean install — COMPLETE**: `MSYS_NO_PATHCONV=1 dist/ReelForge-Setup-0.1.0.exe /SILENT /DIR=C:/Users/BonsaiWindow/reelforge-clean-test` → silent, < 15 s, 1.0 GB target (ReelForge.exe + `_internal` 2.0 GB + bundled `bin/ffmpeg.exe`/`ffprobe.exe`). Note: the FIRST rebuilt installer still hung — root cause was `PrivilegesRequiredOverridesAllowed=dialog` in the .iss forcing an interactive install-mode dialog despite `/SILENT`; line removed, ISCC-only re-compile (`--no-build --skip-test --skip-ffmpeg`, 310.8 s) produced the final 472.8 MB exe. All 4 stale installer processes/dialogs killed + `%TEMP%\is-*.tmp` cleaned before the passing run.
   - Installed `GET /api/doctor`: align **ok**, clean **ok**, reframe **ok**, asr ok (faster-whisper/whisperx/voxtral), ffmpeg ok (bundled), llm ok, `blocking: []`; diarize **degraded** (whisperx importable — original "not importable" bug fixed — but pyannote model HF-gated, no token on this box).
   - Installed-app E2E job (60 s slice, via `POST /run`): DeepFilterNet clean + faster-whisper 38 words + YOLO `reframe 74 keyframes, ok` + render `output.mp4 (1080, 1920)` 28.61 s — fully independent of the dev environment (work dir `%LOCALAPPDATA%\ReelForge\work`).
2. **Unpacked app** `dist/ReelForge/` also produced by the build (same `_internal`).
3. **Dev environment** full-pipeline runs on real media (25 min, 1080p60) — see `build/e2e_full/E2E_REPORT.md`:
   - Run #1 (pre-fix): DeepFilterNet OK, faster-whisper 1127 words, YOLO 3,041 keyframes, 60.08 s 9:16 output; alignment OOM-skipped (pre-fix).
   - Run #2 (fixed code): alignment **OK (206 ms, chunked)**, 517 words, 10-clip EDL, YOLO OK, render **PASS** (48-key crop cap) → 97.05 s 1080×1920 output.
   - LLM hook via local llama.cpp (:8000), incl. one meaningful plan-retry (runtime-out-of-range error).
4. **Regression suite**: `317 passed, 1 skipped` (pytest, final state incl. `test_crop_filter_caps_expression_depth_at_48_keys`).

## Known build-time notes

- PyInstaller analysis + ISCC compression are memory/CPU heavy on this 31 GB box — do not run a full E2E media job concurrently (one E2E attempt died under that contention; unrelated to the AI fixes).
- `PrivilegesRequiredOverridesAllowed=dialog` (removed this session) made `/SILENT` installs interactive — the "Select Setup Install Mode" dialog blocks forever in unattended use. If per-user *and* all-users installs must both be offered, use `PrivilegesRequiredOverridesAllowed=commandline` (opt-in via `/CURRENTUSER`/`/ALLUSERS`), never `dialog`.
- Never pass `/LOG=<path>` to a silent test from MSYS unless the parent directory exists and backslashes are quoted — Inno aborts with a blocking "Error creating log file" dialog. Forward slashes + an existing directory (or drop `/LOG`; `SetupLogging=yes` writes `SetupLog.gz` into the install dir).
- Version metadata stays 0.1.0 (no user-visible version bump needed; contents only).
