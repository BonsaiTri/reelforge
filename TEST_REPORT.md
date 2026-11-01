# ReelForge — Test Report (Phase 8/10)

Date: 2026-11-01 · Environment: Windows 11, Python 3.13 `.venv` (CPU-only torch 2.8.0+cpu), real media `media/2025-12-08 00-43-10.mp4` (1920×1080, 1540.5 s, 60 fps).

## 1. Automated suite

`reelforge/.venv/Scripts/python.exe -m pytest tests/ -q` → **317 passed, 1 skipped, 7 warnings** (~86 s, final state incl. crop-depth regression test)

- Alignment: 40+ cases (ctc_viterbi monotonicity/infeasibility, emissions chunking, precision, failure modes, `as_dict` contract)
- Diarization: pipeline integration + graceful no-model/no-token paths
- DeepFilterNet: real 16 kHz enhancement (output differs from input), failure isolation
- YOLO reframe: detection→crop track, cache key v3 (conf/model aware), corrupt-cache miss
- Settings: FeatureSettings env/file layering, tri-state CLI parsing, `config` command
- Pipeline/commands: full dry-run + EDL render with stubbed backends; feature-flag env plumbing (regression test `test_prepare_honours_feature_settings_from_env`)
- 1 skip: GUI smoke (needs display interaction; covered manually)

## 2. Live feature tests (real inference, dev environment)

| Feature | Test | Result |
| --- | --- | --- |
| Word alignment | 25-min real audio, wav2vec2-base-960h, chunked | **PASS** — `alignment ok: 160 ms resolution`; standalone run: 442/1127 words re-timed, 0 words outside ±0.5 s ASR window, absent words correctly refused (no fake precision) |
| Word alignment — short clip | synthetic 8 s speech probe | PASS (unit: re-times synthetic emissions, repeated-word no-collapse) |
| Word alignment — silence/noise | unit: empty transcript, no emissions, mismatch | PASS (graceful reasons, ASR timestamps retained) |
| Word alignment — languages | unit: case/vocab normalization | PASS; multilingual live run NOT TESTED (single-language source media available) |
| Speaker diarization | import + model init + no-token gate | PASS for plumbing; **live diarization NOT TESTED** (HF download of pyannote/speechbrain weights needs network auth on this box — honest status per rules) |
| Noise suppression | real audio through DeepFilterNet3 (epoch-120 ckpt, CPU) | **PASS** — output demonstrably different, loudness preserved, original file untouched |
| Noise suppression — clean input | unit: near-silent passthrough check | PASS |
| Auto-reframe / YOLO | 92k-frame landscape→portrait pass on real video | run #1 **PASS** (`reframe 3041 keyframes, ok`, output 1080×1920 60 fps); run #2 in progress |
| YOLO — no people / multi-person | synthetic unit crops + detector confidence gate | PASS (unit); live multi-person NOT TESTED (single-subject source media) |
| Subtitles ASS + karaoke burn | real render | PASS (burned 1080×1920 output, `ass` default engine) |
| Hyperframes engine | NOT TESTED (engine not installed; graceful fallback to ASS verified in code path) |
| LLM hook | local llama.cpp :8000 | PASS — hook generated; transient 3 s probe timeout handled by retry-safe discovery |
| CPU fallback | whole dev environment is CPU-only | PASS (device="cpu" explicit for CTranslate2) |
| Settings save/load | `reelforge config show/set/unset`, env-beats-file, corrupt file tolerated | PASS |
| Settings effect on processing | `test_prepare_honours_feature_settings_from_env` + e2e flags | PASS |

## 3. End-to-end media run

- **Run #1** (`build/e2e_full`, pre-alignment-fix code): DONE exit 0. Output `build/e2e_full/out/final.mp4` = 74,375,247 B; ffprobe: h264 **1080×1920 (9:16)** 60 fps + aac 2 ch, **60.08 s**; 4×15 s cuts (in 960/630/1100/1380); EDL `final.edl.json`. Alignment stage OOM-skipped (pre-fix) — documented in `build/e2e_full/E2E_REPORT.md`.
- **Run #2** (`build/e2e2`, fixed code): DONE. alignment **OK (206 ms, chunked)**, 517 words, 10-clip EDL (97.0 s), YOLO 3,041 keyframes, render **PASS** with the 48-key crop cap → `build/e2e2/out/final.mp4` = 121,211,857 B, h264 **1080×1920 (9:16)** + aac, 97.05 s. (Pre-cap attempts #4/#5 failed in ffmpeg with `Missing ')' or too many args` at 141 nested `if()` keys — see §5.)
- **Run #3 (INSTALLED app)** — silent install to `C:\Users\BonsaiWindow\reelforge-clean-test`, then a full job through the installed app's web API on a 60 s slice of the same media: `cleaned 60.0s of audio` (DeepFilterNet), 38 words, `reframe 74 keyframes, ok` (YOLO, decimated crop), `render 9.9s -> output.mp4 (1080, 1920)`; ffprobe: h264 1080×1920 + aac 48 kHz, 28.61 s, 20.5 MB. Job log + EDL in `build/e2e_full/E2E_REPORT.md`.

## 4. Clean-install verification (Phase 9) — COMPLETE

- `MSYS_NO_PATHCONV=1 dist/ReelForge-Setup-0.1.0.exe /SILENT /DIR=C:/Users/BonsaiWindow/reelforge-clean-test` → completed silently, target dir 1.0 GB (`ReelForge.exe`, `_internal` 2.0 GB, `bin/ffmpeg.exe`+`ffprobe.exe`, uninstaller).
- Installed `_internal` contains whisperx, ultralytics, faster_whisper, ctranslate2 (+cp313 pyd), torch (+cp313 pyd), onnxruntime, DeepFilterNet (`df`+`libdf`+soundfile) — verified by directory listing.
- `ReelForge.exe --no-window --port 8765` healthy in 3 s; `GET /api/doctor`: **align ok, clean ok, reframe ok, asr ok (3 backends), ffmpeg ok (bundled bin), llm ok, blocking: []**; **diarize degraded** — whisperx IS importable (original bug fixed) but the pyannote model is HF-gated and this box has no token (honest status, see §6).
- Installed-app E2E job: see Run #3 in §3 — runs entirely under the clean user profile (`%LOCALAPPDATA%\ReelForge`), zero dependence on the dev venv.

## 5. Failures observed & disposition

| Failure | Cause | Disposition |
| --- | --- | --- |
| Alignment single-pass OOM (5 GB alloc) on 25-min audio | whole-audio emissions | FIXED: 30 s chunked emissions with overlap; verified |
| Misleading `transcribe … Voxtral` label with faster-whisper backend | CLI `--model` default logged as model id | FIXED: log `backend.model_id` first |
| `REELFORGE_DIARIZATION=0` lost to settings.json `diarize:true` | legacy alias re-read file | FIXED: alias env-only |
| Old-cache-key test after reframe cache v3 | test hardcoded v2 schema | FIXED test |
| E2E attempts 2/3 process deaths under PyInstaller/ISCC contention + one WHEA machine-check (01:40:46) | box contention / hardware flake | Re-run succeeded; not a code defect |
| LLM discovery miss at 01:53 | llama-server busy > 3 s probe window (transient) | Run #4 resolved on first try; discovery has TTL cache + retry-on-failure |
| Silent installer hung forever at 4,427,264 B temp staging (every attempt) | `PrivilegesRequiredOverridesAllowed=dialog` in `reelforge.iss` forced Inno's "Select Setup Install Mode" dialog even with `/SILENT` (temp-copy exe waits for a click) | FIXED: line removed (per-user `PrivilegesRequired=lowest` preserved); ISCC-only rebuild (310.8 s); verified 4 stale dialogs + 5 processes killed first |
| Fixed installer then failed with "Error creating log file: The system cannot find the path specified" | test used `/LOG=` pointing at a nonexistent directory (`C:\Users\BonsaiWindow\reelforge` — repo is under `Desktop\pi\`) | Test error, not app defect: dropped `/LOG` (SetupLogging writes `SetupLog.gz` into the target dir); install completed silently in < 15 s |
| ffmpeg render failed `Missing ')' or too many args` on 141-key crop expressions (run#2 attempts #4/#5) | 35 s clip @ 0.25 s step → 141 nested `if(lt(t,…))` per axis, past ffmpeg av_expr parser limit (61 ok) | FIXED: `reframe._decimate_keys` caps at 48 keys (first+last preserved, x/y stay in sync) + regression test `test_crop_filter_caps_expression_depth_at_48_keys`; run #2 + run #3 render PASS |

## 6. NOT TESTED (honest)

- **Live speaker diarization** — whisperx/pyannote import and plumbing verified (unit + integration + installed doctor); the pyannote/speaker-diarization-3.1 model is gated on Hugging Face (license + token) and no token exists on this box → live diarization NOT TESTED, app reports `degraded` with actionable guidance
- Hyperframes subtitle engine (not installed; fallback verified)
- Multi-speaker / multi-person live media (source is single-subject)
- GPU/CUDA path (CPU-only machine; CPU fallback is the verified path)
- Ollama/LM Studio/OpenAI provider variants (llama.cpp verified)
