# ReelForge — Audit Report (Phase 1)

Date: 2026-10-31 · Auditor: senior engineering repair team
Scope: full repository audit, environment audit, reproduction of the four reported
missing-feature conditions, packaging audit.

## 1. Architecture

**App**: ReelForge is a Windows desktop video-remix tool (CLI + local web UI + pywebview
desktop shell) built in Python. Given a source video it:

1. Probes/extracts 16 kHz mono PCM audio via bundled FFmpeg (`reelforge/engine/media.py`, `ffmpeg.py`).
2. Denoises (optional) via **DeepFilterNet** (`engine/audio_clean.py`).
3. Transcribes via **Voxtral** (transformers, `mistralai/Voxtral-Mini-4B-Realtime-2602`) or
   **faster-whisper / whisperx** (CTranslate2) (`engine/transcribe.py`).
4. Refines word timestamps via a **Wav2Vec2-CTC forced aligner** (`engine/alignment.py`,
   `facebook/wav2vec2-base-960h`, CTC Viterbi DP, target precision < 30 ms).
5. Assigns speakers via **whisperx/pyannote** (`engine/diarization.py`).
6. Builds proxy/signal/scene/outline stages (`proxy.py`, `signals.py`, `scenes.py`,
   `outline.py`, `llm.py` — local LLM discovery: llamacpp/ollama/vllm/lmstudio).
7. Plans a cut with the LLM director (`director.py`), writes an EDL (`edl.py`),
   generates subtitles (ASS karaoke `captions.py` or HyperFrames `hyperframes.py`).
8. Optionally **auto-reframes** landscape→portrait by tracking the dominant person with
   **YOLO (ultralytics)** (`engine/reframe.py`).
9. Renders clips + final MP4 via FFmpeg (`render.py`), with loudnorm.

**Entry points**

| Entry | Path | Notes |
|---|---|---|
| CLI | `reelforge/cli.py:main` → `commands.py` | subcommands: run, probe, transcribe, caption, edit, highlight, render, candidates, doctor, serve, assets. Lazy-imports `commands` only after parsing. |
| Web server | `reelforge/web/server.py` | FastAPI on loopback (default 127.0.0.1:8787). Jobs registry, upload, `/api/doctor`, SSE-less polling. |
| Desktop shell | `reelforge/desktop.py` + `packaging/entry_desktop.py` | pywebview window over the web app; `--no-window --exit-when-ready` headless self-test mode. |
| Packaging | `reelforge/package.py` (`python -m reelforge.package`) | targets: app / onefile / windows / macos / linux / ffmpeg / all. |

**Pipelines** (`pipeline.py`): `run_short` / `run_longform` → `stages.prepare()`
(extract → clean? → transcribe (with alignment) → diarize?) → proxy → signals → scenes →
candidates → LLM plan → EDL → subtitles → auto-reframe (per-clip crop filter) → render.
Job manifests land in `<work>/jobs/job-NNN/manifest.json`.

## 2. Environment

| Item | Value |
|---|---|
| OS | Windows 11 10.0.26300 |
| Python | 3.13.14 (uv-managed venv `.venv`, **no pip** — `uv pip`/`uv sync`) |
| Package manager | uv 0.11.23; `uv.lock` is the source of truth |
| GPU | RTX 5080 16 GB (driver 617.42) — but **PyPI Windows torch wheels are CPU-only** (verified in lock: CUDA pip deps carry `sys_platform == "linux"` markers) |
| FFmpeg | 9.0.2 (gyan build) on PATH, libass OK |
| Local LLMs | vllm discovered at http://127.0.0.1:8000 (doctor: OK) |
| HF cache | faster-whisper base/tiny, openai whisper base/medium, Voxtral-Mini-4B — all cached; **no HF token** anywhere in env/files → gated pyannote weights unreachable |
| Test media | `media/2025-12-08 00-43-10.mp4` (2.07 GB) |

## 3. Dependency management — state found

- `pyproject.toml` extras: `asr`, `align`, `whisper`, `diarize` (whisperx>=3.3),
  `clean` (deepfilternet>=0.5), `reframe` (ultralytics>=8.2), `web`, `desktop`,
  `all` (everything), `package` (pyinstaller).
- The live venv only had extras `[web, whisper, desktop]` installed: **torch,
  transformers, soundfile, whisperx, deepfilternet, ultralytics, torchaudio, scipy,
  numba all absent** → the exact four reported feature gaps.
- `uv.lock` *did* contain the full AI stacks, but was **stale**: ctranslate2 4.4.0
  (no cp313 wheel), faster-whisper 1.1.0, whisperx 3.3.1 (Jan-2025).
  `uv sync --all-extras` therefore failed with:
  `Distribution ctranslate2==4.4.0 ... doesn't have a source distribution or wheel for cp313`.
- Repair (applied): `uv lock --upgrade-package faster-whisper --upgrade-package ctranslate2 --upgrade-package whisperx`
  → lock now resolves cp313-compatible versions (whisperx latest, ctranslate2 ≥ 4.5,
  faster-whisper 1.2.x). Then `uv sync --all-extras`.

## 4. Root cause of each reported symptom

| Reported symptom | Root cause |
|---|---|
| Word Alignment WARN "no forced aligner" | (a) align stack (torch+transformers+soundfile) never installed in venv; (b) **doctor bug**: `reelforge/doctor.py` checks `_module("torchaudio") or _module("ctc_forced_aligner") or _module("whisperx")` — none of which the real aligner uses. `Wav2Vec2Aligner` (engine/alignment.py:214) requires **torch + transformers** (+ soundfile inside `emissions()`). Doctor must probe those. |
| Speaker Diarization MISS "whisperx not importable" | whisperx extra never installed; lock was pinned to whisperx 3.3.1 + ctranslate2 4.4.0, and ctranslate2 4.4.0 has no Python 3.13 wheel → even a naïve `pip install` could not produce an importable stack on this interpreter. Also: full diarization additionally requires a **gated** pyannote license (`HF_TOKEN`), which is absent → runtime gate must surface a clear, honest message. |
| Noise Suppression MISS "DeepFilterNet not installed" | `clean` extra never installed. `audio_clean.py` expects the `df` module (`from df import enhance, init_df`) or a `deep-filter` binary; neither present. |
| Auto-Reframe MISS "ultralytics (YOLO) not installed" | `reframe` extra never installed; additionally `reframe.yolo_weights_present()` only looks for `yolov8n.pt` in CWD or a `yolo` CLI — **no auto-download path** for the model weights, so even with ultralytics installed a packaged app (different CWD, no weights file) would report no detector. |
| Same gaps in installer | `reelforge-gui.spec` **deliberately excludes** the heavy extras ("the app works without them and the doctor screen explains what to install") → the packaged app can never have these features no matter what the dev venv contains. |

## 5. Latent bugs found (fixed/fixing as part of this repair)

1. **doctor.py align check** probes wrong modules (see §4). Fixed to mirror
   `Wav2Vec2Aligner.available()`.
2. **`_first_usable_backend()`** (engine/transcribe.py:512) returns `voxtral` whenever
   torch is importable. Once torch is installed (CPU-only on Windows), `auto` silently
   switches the default ASR from faster-whisper to Voxtral-Mini-4B on CPU —
   impractically slow for long videos + ~4 GB first-run download. Fix: Voxtral only when
   `torch.cuda.is_available()`; otherwise faster-whisper (then whisperx), Voxtral as last
   resort. Explicit `--asr-backend` is always honored.
3. **`make_backend_for_quality()`** passes the `--model` argument (CLI default = Voxtral HF
   repo name) straight into `WhisperModel()` for the CTranslate2 backends — a Voxtral repo
   id is not a CTranslate2 Whisper model. Fix: map non-Whisper model names to a sane
   default size (`base` faster-whisper / `small` whisperx) and log the remap.
4. **reframe weights**: no stable, writable, auto-downloading location. Fix: download
   `yolov8n.pt` from the official ultralytics assets to `<user data dir>/models/`
   (respects `REELFORGE_WEIGHTS_DIR`), atomic write, progress + meaningful errors.
5. **doctor honesty**: package-installed ≠ feature-available. doctor will report model
   cache state (e.g. "wav2vec2 model not downloaded yet — ~1.1 GB fetch on first use")
   instead of a bare OK.
6. **Packaging**: `reelforge-gui.spec` must collect the AI stacks actually installed in the
   build venv (torch, transformers, whisperx, deepfilternet/`df`, ultralytics,
   soundfile, torchaudio, torchaudio libs, pyannote chain, numba/scipy) while **not**
   bundling weights (models stay first-run downloads into the user data dir).

## 6. Installer build process (as found)

- `python -m reelforge.package windows`:
  1. PyInstaller `reelforge-gui.spec` → onedir `dist/ReelForge/` (console-less exe, webview + GUI-toolkit collection, `web/ui/index.html` data, excludes matplotlib/pytest/torch_xla).
  2. Self-test: `ReelForge.exe --no-window --exit-when-ready` (URL + exit-code + "UI assets missing" checks), then windowed smoke (CREATE_NO_WINDOW|CREATE_NEW_CONSOLE flags) and endpoint checks (`/health`, `/api/options`, `/api/doctor`, `/`).
  3. FFmpeg staged into `dist/ReelForge/bin/{ffmpeg,ffprobe}.exe` (BtbN builds; cached in `build/downloads`).
  4. Inno Setup (`packaging/windows/reelforge.iss`, ISCC from PATH or `%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe`) → `dist/ReelForge-Setup-<version>.exe` + SHA256.
- CLI spec `reelforge.spec` already `collect_all`s torch/transformers/soundfile/etc. when installed.
- Version: 0.1.0 (pyproject). Installer name must stay `ReelForge-Setup-0.1.0.exe` (version unchanged unless required).

## 7. Settings surface (audited in Phase 7; full matrix in TEST_REPORT.md)

Feature flags (CLI > env > default): `--preset`, `--asr-quality` (balanced|high|fast),
`--asr-backend` (auto|voxtral|faster-whisper|whisperx), `--subtitle-engine`
(ass|hyperframes), `--alignment` (auto|fine|coarse), `--diarize`, `--diarization-engine`
(whisperx|pyannote|none), `--auto-reframe`, `--clean-audio`, `--llm`.
Env: `.env.example` lists all REELFORGE_* vars (see repo). Derived behavior:
`needs_fine_alignment()` = fine→always, coarse→never, auto→only when
`subtitle_engine==hyperframes` or `asr_quality==high`.
Web UI exposes the same flags per-job via `/api/options` + `/run`.

## 8. Reproduction of the four missing conditions (dev mode, before fixes)

`python -m reelforge doctor` (venv, pre-fix):
```
[w] word alignment    — no forced aligner; using ASR timestamps
[x] speaker diarization — whisperx not importable
[x] noise suppression — DeepFilterNet is not installed
[x] auto-reframe (YOLO) — ultralytics (YOLO) is not installed
```
Same conditions in the installed app are guaranteed by the spec exclusion (§5.6).

## 9. Test assets & method

- Real long-form media: `media/2025-12-08 00-43-10.mp4` (2.07 GB) for E2E.
- Synthetic test audio generated by script (16 kHz mono): clean speech-like tone,
  fan noise (band-limited white), white noise, silence, two "speaker" segments at
  different pitches, speech at 2x speed — for unit/regression coverage of align/clean/reframe.
- Diarization end-to-end is **license-blocked in this environment** (no HF token for gated
  pyannote-3.1): verified as far as the license allows (import, open "small" ASR model,
  pipeline construction, precise no-token error), remaining steps reported NOT TESTED.
- YOLO reframing verified on real frames from the source video (person present in content;
  synthetic fallback videos for no-person/edge cases).
