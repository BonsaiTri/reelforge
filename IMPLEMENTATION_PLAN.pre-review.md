# ReelForge — Implementation Plan

Companion to AUDIT_REPORT.md. Phases map to the mission phases.

## Phase 2 — Word alignment

- Files: `reelforge/engine/alignment.py`, `reelforge/doctor.py`, `reelforge/engine/transcribe.py`.
- Install `align`/`asr` extras (torch 2.15.0 CPU, transformers, soundfile) via uv from lock.
- Keep the existing engine (Wav2Vec2-CTC + Viterbi window DP) — it is sound; the problem was
  availability, not algorithm. Changes:
  - doctor align check → `find_spec(torch) & find_spec(transformers) & find_spec(soundfile)`
    (mirrors `Wav2Vec2Aligner.available()`), plus honest model-cache status line.
  - `refine_words`/`Wav2Vec2Aligner` error messages: actionable install hint
    (`pip install "reelforge[align]"`), missing-model message (HF fetch + size),
    device fallback (cpu).
  - Verify word timestamps are actually rewritten (median boundary precision < 30 ms target,
    `report.aligned == True`, `report.model == wav2vec2 id`) on real + synthetic audio.
- Fallback: coarse ASR timestamps remain the documented path when align stack or model
  is unavailable (`report.aligned == False`, reason surfaced in doctor/UI).

## Phase 3 — Speaker diarization

- Install `diarize` extra (whisperx latest + pyannote chain) after lock upgrade.
- Verify `import whisperx`, `whisperx.load_model("small", compute_type="int8")` (open model),
  `DiarizationPipeline` construction, and the **gated** step: no token → precise
  `DiarizationError`/status `no-token` with license URL + `HF_TOKEN` instructions.
- Keep `engine/diarization.py` contract (statuses ok/disabled/no-diarizer/no-token/failed;
  cache dir `diarize`; `normalise_turns`; `provenance == "measured@SPEAKER_xx"`).
- doctor: OK only when whisperx importable **and** token present (else WARN with exact
  requirement) — no false availability.
- E2E on real media: NOT TESTED end-to-end without a token (documented limitation);
  all code paths up to the license gate verified.

## Phase 4 — Noise suppression

- Install `clean` extra (deepfilternet 0.5.6 + deps: torch, scipy, numba, ...).
- Verify `from df import enhance, init_df`, model files shipped in the wheel
  (`df/preprocessed/...`); if wheel lacks models, download into user data dir.
- `engine/audio_clean.py`: keep 16 kHz mono contract, PCM_16 output, never-raise design;
  add/verify: progress callback, error status, output-differs check in tests
  (SNR/RMS delta between in/out), original audio preserved (input untouched).
- Settings: `--clean-audio` / `REELFORGE_AUDIO_CLEAN` → `settings.clean_audio` →
  `stages.prepare(clean=...)`. Verify the flag actually changes pipeline behavior.

## Phase 5 — Auto-reframe / YOLO

- Install `reframe` extra (ultralytics + torchvision + polars + matplotlib...).
- `engine/reframe.py`: add `ensure_weights(model, log)` — resolve local file →
  `$REELFORGE_WEIGHTS_DIR` / user-data `models/` → download
  `https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt` (atomic tmp→rename,
  size check, progress log) → return path. `plan()`/`detect()` use it.
- Verify on real frames: person bbox found, crop track status `ok`, per-clip crop filter
  string valid for ffmpeg (`crop=w:h:x:y, scale=...`), smooth window 3, quantise 0.25 s.
- Multi-person: `best()` picks highest-conf person centre (existing); verify no wild
  jumps (smooth + quantise). No-person videos: status `no-subject` (static centred crop).
- Settings: `--auto-reframe` / `REELFORGE_AUTO_REFRAME`; conf threshold `MIN_CONFIDENCE=0.25`.

## Phase 6 — Windows dependency management

- venv = `uv sync --all-extras` from repaired lock (reproducible).
- `pyproject.toml`: keep extras; ensure `align`/`asr` lists match reality
  (transformers, torch, soundfile). No unrelated downgrades.
- `reelforge-gui.spec`: collect installed AI stacks:
  `collect_all` for torch, torchaudio, torchvision (if present), transformers,
  whisperx, ultralytics, deepfilternet (module `df`), soundfile, safetensors,
  numba, pyannote.audio/core/pipeline, scipy (data); keep existing exclusions
  (matplotlib, pytest, IPython, torch_xla); **do not bundle** HF cache / weights.
- FFmpeg: already staged into `dist/ReelForge/bin` by `package.py fetch_ffmpeg`;
  doctor must locate bundled `bin/ffmpeg` first (verify `engine.ffmpeg._find` order in
  packaged exe — REELFORGE_FFMPEG override, bundled, PATH).
- Model cache in packaged app: HF cache → `%LOCALAPPDATA%\ReelForge\cache\huggingface`
  (via `default_hf_cache()` / `REELFORGE_HF_CACHE`); YOLO weights →
  `%LOCALAPPDATA%\ReelForge\models`. First-run downloads logged with progress;
  doctor reports cache state.
- CPU inference: torch is CPU on Windows PyPI — everything (aligner, voxtral fallback,
  whisperx, ultralytics) runs on CPU; verify no hard CUDA assumption (search
  `cuda` in engine/ — only `platform_info()` GPU hint + transcribe device setting).

## Phase 7 — Settings audit

- Build full matrix (setting × default × CLI × env × UI × pipeline effect × invalid input).
- For each: trace flag → `FeatureSettings` → stage call → observable output.
- Repairs expected: any flag that is parsed but never consumed (to verify: none known;
  `hyperframes_cli` consumed by hyperframes engine; `REELFORGE_ASR_DTYPE` etc.).
- UI: `/api/doctor` must show the same statuses as CLI doctor after fixes.

## Phase 8 — E2E + regression tests

- New tests under `tests/` (pytest):
  - `test_alignment_e2e`: synthetic + real short audio → `aligned=True`, precision < 30 ms,
    word boundaries shift toward measured frames; missing-model path raises meaningful error.
  - `test_diarization`: import + open model load; no-token path returns `no-token` status
    (no exception leak); assign_speakers merges turns, provenance tag.
  - `test_audio_clean`: noise synth → enhanced output differs (energy/SNR), clean input
    passes through, failure path returns `failed` not exception.
  - `test_reframe`: weight download (mocked URL + real once), person frame → ok track;
    no-person → no-subject; ffmpeg filter string syntax check.
  - settings matrix test: each flag toggles the expected stage (inspect manifest/stage calls).
- Real-media E2E: `python -m reelforge run media/... --mode short --asr-backend faster-whisper
  --alignment fine --clean-audio --auto-reframe -o out.mp4` → verify output.mp4,
  subtitles, manifest details, re-open project (work dir persistence).

## Phase 9 — Installer rebuild

1. `git` checkpoint. 2. Back up existing `dist/ReelForge-Setup-0.1.0.exe`
   → `dist/backup/ReelForge-Setup-0.1.0.exe.bak-<date>` (+ SHA256).
3. Clean `build/`, old `dist/ReelForge*` artifacts (keep backup).
4. `python -m reelforge.package windows` (full: pyinstaller → self-tests → ffmpeg → Inno).
5. Install into clean temp dir; run installed exe; doctor (all four features OK);
   short real-media job in the installed app; verify model downloads/caching + CPU.
6. Record sizes/hashes in BUILD_REPORT.md.

## Risks & mitigations

- **whisperx/transformers 5.x API drift**: if whisperx breaks under transformers 5.22,
  pin whisperx-compatible transformers within lock (do NOT downgrade torch/safetensors
  blindly); verify with import + open-model load test before declaring Phase 3 done.
- **DeepFilterNet 0.5.6 (2023) under torch 2.15**: verify `init_df`/`enhance` smoke test;
  if broken, document limitation and keep CLI `deep-filter` fallback documented.
- **Installer size**: torch CPU wheel ~200-400 MB + deps; onedir ~1-2 GB is acceptable;
  do NOT bundle HF weights (first-run download, user-facing progress).
- **GPU busy (vLLM)**: CPU torch avoids CUDA contention entirely.
- **HF gate**: diarization E2E NOT TESTED without token — report honestly, never fake.
