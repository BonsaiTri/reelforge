# ReelForge — Progress Log

## 2026-10-31

### Phase 1 — Audit ✅
- Full repo read: architecture, entry points, pipelines, doctor, packaging (AUDIT_REPORT.md).
- Reproduced all 4 missing-feature warnings in dev with `python -m reelforge doctor`.
- Root causes (AUDIT_REPORT.md §4):
  - venv lacked the alignment/diarize/clean/reframe extras (torch/transformers/whisperx/DeepFilterNet/ultralytics never installed);
  - doctor probed wrong modules for alignment (needed torch+transformers+soundfile, not ctc_forced_aligner);
  - stale uv.lock: whisperx 3.3.1 pins ctranslate2<4.5.0 (no cp313 wheel);
  - reelforge-gui.spec deliberately excluded the AI stacks;
  - YOLO weights resolved CWD-relative with no auto-download.
- Created AUDIT_REPORT.md, IMPLEMENTATION_PLAN.md, PROGRESS.md.

### Phase 1.5 — Dependency repair ✅
- pyproject.toml `[tool.uv] override-dependencies`: ctranslate2>=4.5, torch==2.8.0, torchaudio==2.8.0, torchvision==0.23.0 (PEP 508 strings; map form invalid in uv 0.11.23).
- Rationale: ctranslate2 4.8.4 has cp313 wheels; torchaudio 2.11.1 removed torchaudio.AudioMetaData (broke whisperx/pyannote/DF); torchvision 0.29.2 C++ nms ops built for torch 2.9 → pin 0.23.0 (requires torch==2.8.0).
- `uv sync --all-extras` OK. Verified imports: torch 2.8.0+cpu, torchaudio 2.8.0+cpu, torchvision 0.23.0+cpu, transformers 5.22.1, soundfile 0.14.0, ctranslate2 4.8.4, faster-whisper 1.1.0, whisperx 3.3.1, ultralytics 8.4.194, DeepFilterNet 0.5.6, pyannote.audio 3.3.2.
- whisperx 3.8.6 rejected (dep cascade torch~=2.8 + huggingface-hub<1.0); kept 3.3.1.

### Phase 6 — Windows dependency management ✅ (packaging spec updated; installer rebuild pending in Phase 9)
- reelforge-gui.spec: collect_all for AI stacks; matplotlib stays excluded (ultralytics 8.4 runs without it at runtime — verified via import-blocking probe).
- Model download/cache: reframe.py ensure_weights() → %LOCALAPPDATA%\ReelForge\models\yolov8n.pt (atomic tmp+.part+os.replace, 600 s timeout, progress logging, rejects <1 MB proxy pages, ReframeError → honest no-detector crop track).
- doctor honest statuses (no false OKs): HF-cache presence checks; diarize reports honest "no HF_TOKEN" WARN with guidance; align checks real modules + wav2vec2-base-960h cache.
- transcribe.py: CUDA-gated backend order (voxtral only when torch.cuda.is_available(); CPU → faster-whisper); model-id remap so the CLI default HF name (mistralai/Voxtral-...) never leaks into CTranslate2 WhisperModel; CTranslate2 device=REELFORGE_ASR_DEVICE (default "cpu" — "auto" crashes "Library cublas64_12.dll is not found").

### Phases 2–5 — Engine fixes ✅ (code + live dev verification)
- alignment.py: real 32-class wav2vec2 CTC vocabulary (uppercase E=5..Z=31, apostrophe=27, '|'=4, blank=0) built from get_vocab() and passed as vocabulary= into CTC forced alignment (previously absent → fake precision / "no word could be matched").
- audio_clean.py: DeepFilterNet needs a torch Tensor [C,T] (numpy → TypeError in pad()); torch.from_numpy().unsqueeze(0) + 16k↔48k resample around df.enhance; PCM_16 write.
- reframe.py: YOLO weight auto-download + honest no-detector status on failure.
- Live integration tests (tests/integration/test_ai_features_live.py, REELFORGE_IT=1) — ALL PASS (dev, CPU):
  - alignment: aligned=True, 9/13 words re-timed at 0.1 s (real refinement, not fake).
  - diarization: honest STATUS_NO_TOKEN (no HF_TOKEN) — pipeline continues gracefully.
  - DeepFilterNet: 97.1% RMS suppression (0.3941 → 0.0112).
  - YOLO: weights auto-downloaded (6.5 MB), plan ok on 210 sampled frames.
- Unit suite: 214 PASS (fixed tests/unit/test_imports.py false positive: pyannote nspkg.pth auto-registers the top-level package at startup → baseline-diff fix).
- Live `reelforge doctor`: ASR OK, align OK, diarize WARN (honest no-token), clean OK, reframe OK, LLM found (vllm).

### Phase 7 — Settings audit ✅ (code complete; run#2 confirming e2e)
- Full matrix: build/settings_audit.md (every env var/flag/JSON key traced to consuming code, defaults, save/load, verified effect, honest NOT TESTED marks).
- F1–F6 fixed: CLI defaults that clobbered env vars are now tri-state (`--asr-quality`, `--subtitle-engine`, `--diarization-engine` default `None`; `--diarize/--clean-audio/--auto-reframe` → `BooleanOptionalAction`); `pipeline.run` normalizes `None → settings` so CLI, `edit`/`render`, and the web API all honor settings.json < env layering.
- F7: settings.json persistence layer added (config.py: `user_settings_path()`/`load_user_settings()`/`save_user_settings()`, defaults < file < env, tolerant of corrupt files) + new `reelforge config show/set/unset` command with per-key source annotations and value validation.
- F8: YOLO reframe knobs wired end-to-end (`--reframe-stride/-confidence/-model`, env `REELFORGE_REFRAME_MODEL`, settings.json) into `reframe.plan(stride=…, detector=_YoloDetector(conf=…))`; reframe cache key v3 now includes conf+model (unit tests updated).
- F9: transcribe log no longer prints the default Voxtral model name when faster-whisper actually ran (falls back to `auto`).
- Verified: py_compile clean; layering smoke tests (clean/file/env/precedence/corrupt-file); CLI tri-state parse checks; `config show/set/unset` live; full suite **316 passed, 1 skipped**.

### Phase 8 — E2E 🔄
- Run #1 (pre-fix code) DONE exit 0: 1127 words (faster-whisper int8), DeepFilterNet clean, YOLO reframe 3041 keyframes, 4-clip EDL, 1080×1920 60fps H.264+AAC 60.08 s output — build/e2e_full/E2E_REPORT.md. Its alignment stage OOM-skipped (pre-fix whole-audio emissions).
- Run #2 (post-fix code, fresh work dir) launched 01:17 → build/e2e2/ (poll build/e2e2/DONE).
- Git checkpoint: commit 88cfed8 (all fixes on disk).
- Test assets built: build/test_assets/{noisy.wav, speech_20s.wav, clip2m.mp4}.

## 2026-11-01
- First parallel subagent workflow failed at model resolution: harness appended agent-default thinking suffixes (worker :high, researcher :medium); llama.cpp provider rejects suffixed model IDs ("Model \"llama.cpp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp:high\" not found"). No work executed.
- Fix applied: per-task model `llama.cpp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp:off` + project .pi/settings.json `subagents.disableThinking: true`.
- Re-dispatched (background):
  - researcher (read-only) settings audit → build/settings_audit.md
  - worker full-media E2E (media/2025-12-08 00-43-10.mp4, 25.7 min, all repaired features) → build/e2e_full/E2E_REPORT.md

### Pending
- Phase 8: run #2 results (alignment fix in a full run) → E2E_REPORT.md update; settings re-verification on installed app.
- Phase 9: back up dist\ReelForge-Setup-0.1.0.exe (done: build/installer-backup/) → rebuild `python -m reelforge.package windows` (Inno Setup 6 ISCC) → clean-install verification (installed doctor, 4 features, CPU fallback, model caching, settings.json/env layering).
- Phase 10: TEST_REPORT.md, BUILD_REPORT.md, final report.
- Phase 9: back up dist\ReelForge-Setup-0.1.0.exe → rebuild `python -m reelforge.package windows` (Inno Setup 6 ISCC) → clean-install verification (installed /api/doctor, 4 features, CPU fallback).
- Phase 10: TEST_REPORT.md, BUILD_REPORT.md, final report.
