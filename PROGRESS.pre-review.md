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

### Phase 8 — E2E ✅
- Run #1 (pre-fix code) DONE exit 0: 1127 words (faster-whisper int8), DeepFilterNet clean, YOLO reframe 3041 keyframes, 4-clip EDL, 1080×1920 60fps H.264+AAC 60.08 s output — build/e2e_full/E2E_REPORT.md. Its alignment stage OOM-skipped (pre-fix whole-audio emissions).
- Run #2 (post-fix code) DONE: alignment **OK — 206 ms resolution (chunked, no OOM)**, 517 words, LLM 10-clip EDL (97.0 s), YOLO 3041 keyframes, render PASS → `build/e2e2/out/final.mp4` 121,211,857 B, h264 1080×1920 + aac, 97.05 s.
- NEW BUG FOUND + FIXED in run #2: ffmpeg render failed `Missing ')' or too many args` — 35 s clip @ 0.25 s step produced 141 nested `if(lt(t,…))` keys per crop axis, past the av_expr parser limit (61 ok, 141 fail). Fix: `reframe.MAX_PIECEWISE_KEYS = 48` + `_decimate_keys()` (first+last kept, x/y stay in sync) + regression test `test_crop_filter_caps_expression_depth_at_48_keys`.
- Run #3 (INSTALLED app, clean location) via `POST /run` on 60 s slice: DeepFilterNet clean, 38 words, YOLO `reframe 74 keyframes, ok`, render → 28.61 s 1080×1920 output — fully independent of the dev venv.
- Test assets built: build/test_assets/{noisy.wav, speech_20s.wav, clip2m.mp4}.

## 2026-11-01
- First parallel subagent workflow failed at model resolution: harness appended agent-default thinking suffixes (worker :high, researcher :medium); llama.cpp provider rejects suffixed model IDs ("Model \"llama.cpp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp:high\" not found"). No work executed.
- Fix applied: per-task model `llama.cpp/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp:off` + project .pi/settings.json `subagents.disableThinking: true`.
- Re-dispatched (background):
  - researcher (read-only) settings audit → build/settings_audit.md
  - worker full-media E2E (media/2025-12-08 00-43-10.mp4, 25.7 min, all repaired features) → build/e2e_full/E2E_REPORT.md

### Phase 9 — Installer rebuild ✅
- Old 203.9 MB installer backed up (build/installer-backup/). Full rebuild `python -m reelforge.package windows` → 472.8 MB dist\ReelForge-Setup-0.1.0.exe (AI stacks + bundled ffmpeg in the installer; models still download-to-cache on first use, not bundled).
- Silent install hung on EVERY attempt (deterministic 4,427,264 B temp staging, CPU 0) → root cause: `PrivilegesRequiredOverridesAllowed=dialog` in reelforge.iss forced the interactive "Select Setup Install Mode" dialog despite `/SILENT`. Fixed (line removed; per-user `PrivilegesRequired=lowest` kept), ISCC-only re-compile (310.8 s, `--no-build --skip-test --skip-ffmpeg`). A follow-on "Error creating log file" stall was a test-side bad `/LOG` path (nonexistent dir) — dropped `/LOG`.
- Clean silent install to `C:\Users\BonsaiWindow\reelforge-clean-test`: completed < 15 s; installed doctor (headless `--no-window --port 8765`, `GET /api/doctor`): align/clean/reframe/asr/ffmpeg/llm all OK, `blocking: []`, diarize honestly `degraded` (whisperx importable — original bug fixed — but pyannote model HF-gated, no token on this box).
- Installed-app E2E job: see Phase 8 Run #3 (DeepFilterNet + faster-whisper + YOLO reframe + 9:16 render, work dir `%LOCALAPPDATA%\ReelForge\work`).

### Phase 10 — Final reports ✅
- TEST_REPORT.md, BUILD_REPORT.md, E2E_REPORT.md finalized (317 passed / 1 skipped; three real-media runs; installed-app verification; root-cause table incl. installer dialog + crop-depth bugs).
- Remaining honest gaps: live diarization NOT TESTED (no HF token for the gated pyannote model), hyperframes NOT TESTED, multi-person media NOT TESTED, GPU path not on this box.

### Phase 11 — LLM planning repair + longform clip-cap fix ✅ (2026-11-01, session 2)
Three independent bugs found and fixed in the LLM edit-planning path (field symptom: on the 25.7-min source, every longform block came back `unplanned (LLMError)` → 100% retained no-op EDL, and chapters fell back to gists with `(KeyError)`):
1. **`reelforge/engine/llm.py` — discovery race.** `_ensure_providers` set `_discovered=True` *before* `self.providers` was assigned; a racing thread saw `_discovered=True` + `providers==[]`, and `available()` then probed zero providers and **cached `_alive=[]` permanently** → every later `chat()` raised `no LLM reachable` until a manual `invalidate_discovery()`. The 3-thread block pool in `outline.plan` fired the race deterministically on a fresh `LLM()`. Fix: `threading.Lock` around discovery (flag set only after assignment) and around the `_alive` probe/cache; an empty provider list returns `[]` *without* caching; `mark_dead`/`invalidate_discovery` take the lock.
2. **`reelforge/engine/outline.py` — unescaped JSON braces in `_REDUCE_SYSTEM`**. The chapter-reduce prompt contained literal `{"chapters": ...}` (not `{{...}}`), so `_REDUCE_SYSTEM.format(n=...)` raised `KeyError` on every run → chapter titles never used the LLM. Fixed by escaping the braces.
3. **`reelforge/engine/director.py` — longform clip cap** (from the prior session, still uncommitted): `_merge_close(..., max_len=None)` re-splits merged spans via `_split_long`; all three `plan_longform` call sites pass `max_len=fmt.max_clip`. Fixes `ValueError: clip 0: 1540.5s is longer than the 300s maximum` (adjacent 0.0 s-gap split pieces were re-fused by the 0.4 s-gap merge).

Verification:
- New `tests/unit/test_llm_concurrency.py` (4 tests) — concurrent first-`available()` no longer poisons the liveness cache (deterministic red on old code: instrumented 5-worker run showed workers 2–5 at 0.000 s getting `[] (providers=0, alive=[])` and worker 1 getting `[] (providers=1, alive=[])`, i.e. the exact field failure; all 5 healthy on new code), empty provider list doesn't poison, reduce prompt formats cleanly, `plan_chapters` uses the LLM prompt.
- New `tests/unit/test_director.py` (4 tests) — `_merge_close` max_len, split-then-merge roundtrip, `plan_longform` clip caps.
- Full unit suite (integration excluded): **308 passed, 1 skipped** (was 304; +4 new).
- Real 25.7-min media, local Qwen3.8-27B on :8000: `outline.plan` over 7 blocks — all `deg=False`, real cuts, 2 LLM chapters, 14.7 s. Production CLI dry-run (job-013): 7/7 blocks planned (q=2–4), **20 clips, 1281 s of 1541 s (83% retained), 5 LLM chapter titles** (before: 6 no-op 256.75 s clips, 100%, gist fallback).
- **Settings sweep `build/sweep.sh`** (23 runs: 14 dry-run + 9 renders on the real media): **22/23 exit 0**. Dry-run group: target drives total (A1 t=60→76 s, A2 t=20→30 s), longform `--retain 0.5`→48% retained with 7 chapters, `--aspect 9:16`→EDL output 1080×1920, alignment coarse/fine, asr-quality fast, voxtral backend, no-captions, hyperframes subtitles, extra LLM note, explicit lang all plan cleanly. Render group: B1 baseline 72.8 MB h264 1920×1080 + aac, B2 no-captions, B3 9:16 auto-reframe → 1080×1920, B4 DeepFilterNet clean-audio, B5 crf=30 → 16.7 MB (vs 72.8 MB @ crf=18), B6 honest no-token diarize, B7 doc-clean preset, B8 vertical-short → 1080×1920, B9 ASR model override.
- **A9 (`--asr-backend whisperx`) FAILS — honest, pre-existing third-party bug, unrelated to this work**: pyannote VAD checkpoint load under torch 2.8 default `torch.load(weights_only=True)` → `_pickle.UnpicklingError` (needs `weights_only=False` or a whisperx/pyannote upgrade). Default backend (faster-whisper) unaffected.

## 2026-11-03 → 2026-11-04

### Phase 12 — Improvement pass (three-delegate review + fixes) ✅
Full re-review via three parallel read-only delegates (control flow / heavy engine / web+packaging+tests+CI) plus a live suite run. Baseline at start: **7 failed, 314 passed, 2 skipped** (regression vs Phase 10's all-green — env + 2 stale tests).

**Test failures fixed (3 root causes):**
1. `tests/unit/test_desktop_package.py` `test_all_is_scoped_to_this_host` — stale fake: returned a single `Path` from `make_linux_bundles` while `reelforge/package.py:630` does `artifacts.extend(...)` expecting a list. Fake now returns `[out]`.
2. 5× `tests/test_captions.py` LayoutFits — environmental: `fc-match Helvetica` → NimbusSans substitute; `captions.resolve()` rejected it (filename lacks family name) and the top-level-only font globs missed the truetype/ subdirs → measurement fell back to approximation. `resolve()` now keeps the fc-match result as a `substitute` last resort (the ASS renderer resolves through the same fontconfig, so the substitute is what the user actually sees).
3. `test_source_fallback_keeps_serving` — race: the test's fake `time.sleep` raised `Stop` on the *first* call, which lands inside `wait_until_ready()` before `webbrowser.open()`. Fake now raises only `if opened:`.

**Critical product fixes (A–J):**
- A. `transcribe.py` Voxtral `device="auto"` silently ran the 4B model on CPU on GPU machines (`.to("auto")` is a no-op). Now auto-resolves cuda/cpu and applies `.to(dev)` unconditionally.
- B. `transcribe.py` Voxtral generated the whole recording in one call (`max_new_tokens=4096` fixed) → ~5.5 min silently truncated, VRAM OOM on long audio. Now 60-s windows (`_voxtral_windows`) with per-window budget `min(32768, max(1024, window_dur*25))` and word offsets shifted by the window start.
- C. `transcribe.py` `_TS` ate bare numbers as timestamps: spoken "2025" vanished and the next word was pinned to start=2025.0. Bracketed form still parses (`_TS_BRACKET`, fullmatch); unbracketed now requires a `s|sec|secs|seconds` unit (`_TS_UNIT`). Out-of-range bracketed values ignored.
- D. `transcribe.py` whisperx/faster-whisper detected language was discarded (always `language or "en"`). Now `language or detected or "en"`.
- E. `transcribe.py` `_read_audio` returned `list[int]` (~1 GB for 26 min); now numpy int16.
- F. `reframe.py` divided detection coords by `scale` even when the frame was *not* resized (scale ≥ 1, source < 540 px) → crop pulled toward top-left. Now divides only when resized.
- G. `diarization.py` `model, meta = whisperx.load_model(...)` — installed whisperx returns one object, so diarization *always* raised TypeError. Removed (the pipeline loads its own ASR).
- H. `diarization.py` cache read crashed on a truncated/invalid JSON file; now a cache miss.
- I. `edl.py` `from_obj` rejected valid plans: planner legitimately keeps 1.0-s clips but `min_clip` (e.g. 3.0 recap) was enforced. Floor is now `min(min_clip, 1.0)`.
- J. `web/server.py` `preset` form field: `Style.load` does `Path(str(name)).expanduser()` → `preset=/abs/path` was an **arbitrary file read**. Now validated against bundled preset stems (400 otherwise); CLI was already restricted.

**Major fixes:**
- `logging.py` warn/error never reached the log file in non-quiet runs (`console_only=not _quiet` skipped the file). Now `_emit` unconditionally mirrors to file.
- `edl.py` `from_obj` enforces chronological order for `ordering == "source"` formats; `save()` is atomic (`os.replace` from `.tmp`).
- `candidates.py` cache key ignored the transcript (a re-plan with new words reused stale candidates). Key now includes a sha256 transcript digest; cache version bumped.
- `hyperframes.py` npx now gets `--yes` + `stdin=DEVNULL` (an interactive install prompt burned the 180-s per-segment timeout). Cached overlays are now ffprobe-verified (`_overlay_usable`) — a truncated `.webm` from an interrupted render is a cache miss, not a "hit".
- `signals.py` motion loop: `try/finally proc.kill()` (a hung ffmpeg held the pipe across Ctrl+C).
- `outline.py` `plan()`: sources < ~2 s produced zero blocks and failed deep with a misleading "no retained footage". Now an early `source is too short for long-form planning` error.
- `commands.py` `cmd_render` dead `args.source` fallback branch removed.
- `--llm` no longer mutates `os.environ`: `FeatureSettings.llm_url` field, `LLM(llm_url=...)` prepends an explicit provider, all call sites pass it through.
- **onefile contradiction resolved** (Makefile/build.ps1 passed `--onefile` which PyInstaller *rejects* with a .spec; spec claimed the opposite). One mechanism: `REELFORGE_ONEFILE=1` env, matching `reelforge-gui.spec` and `package.py`.
- `ci.yml`: wheel now gated for runtime data (`reelforge/web/ui/index.html` + `reelforge/presets/*.json`).
- `web/server.py`: `--port 0` no longer swallowed by `port or env`; `/run` form now validates all enum fields (profile/aspect/subtitle_engine/asr_backends/asr_quality) and boolean spellings (400 with the allowed list).
- `desktop.py` `pick_port` TOCTOU: uvicorn now binds itself (port 0) and `LocalServer._wait_bound()` reads the actually-bound socket — the OS assigns the port exactly once.
- Hygiene: ffprobe JSON parse guarded (`engine/ffmpeg.py`); render concat listing unlinked in `finally`; `reframe.position_at` O(log n) via bisect; `scenes.py` docstring corrected (returns `[]`, not whole file); `logging.off_progress/off_stage` remove listeners; `audio_clean.py` CLI fallback globs for the produced `.wav` (suffix varies by DeepFilterNet version); `package.py` `kill_stale_app` uses `pkill -x` (was `-f`, could kill unrelated processes); `package.py` FFmpeg build pinned to BtbN `autobuild-2026-11-03-12-50` (`ffmpeg-N-128352-gec887b13a8`) for reproducible installers, `REELFORGE_FFMPEG_URL` overrides per-run; `reelforge-gui.spec` plist version read from pyproject + `python_multipart` hidden imports; `gui-release.yml` Windows leg installs ffmpeg; `tests/test_web.py` +4 (invalid preset 400, traversal filename stays in work root, dry-run `has_video` false, worker-finally auto-prune).

**Verification:** full suite **326 passed, 2 skipped, 0 failed** (was 7 failed / 314 passed). py_compile clean on all touched files.

**Follow-ups (same day):** committed as `703648f`. Caption fonts needed no install — this box already ships `fonts-liberation` plus URW base35, and `fc-match Helvetica` → Nimbus Sans, a Helvetica metric clone, so caption measurement is exact.
