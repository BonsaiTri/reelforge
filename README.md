# ReelForge

Turn a long video into a short-form edit or a chaptered longform edit.
ReelForge transcribes the audio, builds word-level timing signals, finds
the strongest moments, and lets an LLM "director" write a cut list (EDL)
with hooks, titles, and captions. The EDL is a plain JSON file you can
inspect, hand-edit, and re-render without the planner. Captioned edits save
source-time words next to the EDL in `<edl filename>.captions.json`. Keep
this private transcript with the edit. If it is missing, invalid, or no longer
matches the source or recognition settings, captioned rendering runs ASR
again. Use `--no-captions` to skip it.

### Modular workspace (development branch)

Run `uv run --extra web reelforge serve` and open the printed local address.
In Motion Studio, open a project, select a scene and edit its headline or
narration. **Update proposal** stores the selected change separately. Accept
or lock it, or regenerate the direction of an unlocked scene using a configured
local planner. **Save edits** applies the board to the project. Tab drafts are
not a backup: save before closing the tab. A storyboard preview is not a render.

For completed footage jobs, open **Jobs → Open** to adjust source ranges and
review or regenerate cuts. **Download reviewed EDL** exports a separate edit;
the original render is unchanged. For caption reuse with a renamed EDL, copy
the matching sidecar to the new filename as well. See the [compatibility
audit](docs/v2-audit.md) for behavior, measurements and unverified platforms.

### Install from source

[Choose A, B or C on Windows, macOS or Linux](docs/SETUP.md). Windows and Linux
source launchers are experimental pending native qualification. B and C add
optional offline Parakeet INT8 transcription. Whisper remains the default.
Profile C also offers [offline Sortformer speaker labeling](docs/SETUP.md#speaker-diarization)
for up to four speakers, with no Hugging Face token required.

### Mac · one-click setup from a source checkout

Double-click **Setup ReelForge.command** in Finder. Choose **A** for Lightweight,
**B** for Full local AI, or **C** for Maximum. Setup verifies the installation
before remembering it. Next time use **Start ReelForge.command**. Use
**Repair ReelForge.command** to recheck the selected setup. See
[Mac setup and model requirements](docs/MAC_SETUP.md) before downloading weights.

### Windows x64 · dashboard quick start

**0.2.1 is a development candidate, not a qualified upgrade.** Use an isolated Windows test account/VM only. No signing or clean-install claim. See [offline pack scope, build and checks](docs/implementation/rf28-design.md).

1. For the bundled models, verify `ReelForge-Setup-Offline-<version>+<revision>.exe` against its `.exe.sha256` and a trusted handoff. Close any previous instance; back up `%LOCALAPPDATA%\ReelForge`, custom work/config folders and exports before an upgrade. Run Setup as your normal user. Keep the desktop shortcut if desired; choose **Launch ReelForge**. Do not bypass Windows security controls.
2. Launch **ReelForge** from the desktop or Start menu. Motion Studio opens in a native window on Windows with Microsoft Edge WebView2 Runtime. Without WebView2 it uses your browser. Closing the window **does not stop work**; the shortcut reconnects.
3. **Settings → Check local components**, then **Motion Studio → Local servers → Test connections**. The Offline edition includes a private CPU Ming speech worker and weights. **Footage editor → Enhance** offers auto-reframe and pre-transcription noise suppression. The installer does not supply planning servers, ASR or alignment weights, Node/HyperFrames, Chrome or the system WebView2 runtime. See [offline setup paths](docs/implementation/rf24-design.md).
4. In **Motion Studio**, name a new project, enter a topic and optionally a script, choose your voice and click **Produce film** once. Watch the job, reload its URL or reopen from **Jobs**. Play/download a verified result. If blocked, check the stage, use **Review project & retry**, or edit a script offline.
5. **Jobs → Delete** or select up to 100 finished rows → **Delete selected**. Confirm the count. This hides history and dashboard resume only. Films, projects, manifests, media, caches, settings and models remain on disk. Cancel active work first and wait for it to settle.
6. **Stop ReelForge** → confirm when idle. Otherwise keep running, finish all accepted work, or explicitly cancel it and stop. Disconnection alone does not prove exit. Use the same shortcut to reconnect or restart. For port, permission or browser failures check `%LOCALAPPDATA%\ReelForge\logs\desktop.log` (or `REELFORGE_HOME\logs`) and retry. Never kill unrelated processes.
Speech recognition uses **faster-whisper** locally by default. Planning uses an OpenAI-compatible endpoint.
## Local motion studio

For topic → storyboard → narrated animation, see [Motion Studio setup and operation](docs/STUDIO.md).
Motion Studio, Footage editor, Quick motion, Jobs and Settings share one dashboard. Old `/studio` bookmarks still work. The Studio project format remains separate from the footage EDL.
Use [Local audio library and the mixer](docs/STUDIO.md#local-audio-library-and-non-destructive-remixing) to index your own sounds and music, audition four stems, and remix a locked master without regenerating speech or animation. Ming is for narration only.
Run `python -m reelforge.studio --help` for CLI entry points. The local Ming sidecar returns audio bytes;
it does not need a remote TTS account or a shared filesystem. Models and renderer binaries are not bundled.

## Script to video

Motion → **Script to video** → paste plain text → choose aspect ratio and style → Generate motion. Each newline separates a scene; every word in the script is used for narration, and the runtime follows the voice-over length. Limits: 6 000 characters, 80 scenes. The output is animated text and graphics — not sourced footage.

On Windows the Auto path uses an installed local voice; no Ming or LLM is required on the Windows script path. A Ming option needs a compatible audio-return service with transport — the current native API does not work for this. Node/HyperFrames and FFmpeg are needed as described in Requirements below; this is not a strictly offline dependency setup. Plan-only mode does not produce an MP4. The script is plain-text narration — no Markdown or script-parsing extensions.


## Requirements

- Python 3.10+ (3.12/3.13 tested)
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH` for the CLI
  (a build with `libass` for caption burning; `ffmpeg-full` on macOS,
  the gyan.dev builds on Windows). The packaged desktop app bundles its own
  FFmpeg on every platform, so end users never need this.
- Optional: a supported CUDA setup for GPU transcription; CPU is the default

## Install

```bash
git clone <this repo> && cd reelforge-main
uv sync            # creates .venv and uv.lock; installs core deps
```

For local speech recognition, install the Whisper extra and provision the model while online:

```bash
uv sync --extra asr
uv run --no-sync hf download Systran/faster-whisper-base
```

Everything is optional, and each extra is only imported when its stage runs:

| Extra | Enables | Notes |
|-------|---------|-------|
| `asr` | Local Whisper transcription | Alias for `whisper` |
| `align` | 30 ms forced alignment (`--alignment fine`) | wav2vec2-base CTC, ~1 GB, CPU is fine |
| `whisper` | `--asr-backend faster-whisper` | CTranslate2; no torch needed |
| `diarize` | `--diarize` (speaker labels) | WhisperX; needs `HF_TOKEN` for pyannote weights |
| `clean` | `--clean-audio` (denoise) | DeepFilterNet over the normalized 16 kHz WAV |
| `reframe` | `--auto-reframe` (subject tracking) | ultralytics YOLO; pulls torch + CUDA wheels |
| `web` | `reelforge serve` job API | fastapi + uvicorn |
| `desktop` | desktop app (`reelforge-desktop`) | pywebview + the web extra + faster-whisper |
| `package` | building the installers | PyInstaller |
| `dev` | tests | pytest + httpx (`uv sync` also installs ruff + mypy for lint/type gates) |

```bash
uv sync --extra asr --extra align     # the common pair
uv sync --extra all                   # everything (large)
```

To develop (tests):

```bash
uv sync --extra dev
```

## Quickstart

```bash
# One command: transcript → plan → captions → rendered short
reelforge run long-take.mp4 --mode short --output highlight.mp4

# Longform with chapters and captions
reelforge run long-take.mp4 --mode longform --output full-edit.mp4

# Plan only: no preview, no final render, no GPU needed after ASR
reelforge run long-take.mp4 --mode short --output highlight.mp4 --dry-run

# Re-render an existing plan without any ASR or LLM
reelforge render highlight.edl.json -o highlight.mp4 --source long-take.mp4

# Inspect a video
reelforge probe long-take.mp4

# Transcribe with word-level timestamps
reelforge transcribe long-take.mp4 --json

# Rank clip windows locally (no LLM)
reelforge candidates long-take.mp4 --candidates 24

# Word-level styled captions on any video
reelforge caption long-take.mp4 --style gaming-hud
```

Configuration (environment variables; CLI flags always win):

| Variable | Purpose |
|----------|---------|
| `REELFORGE_LLM_URL` / `REELFORGE_LLM_KEY` / `REELFORGE_LLM_MODEL` | explicit LLM endpoint (skips discovery) |
| `REELFORGE_LLM_PROVIDER` | force one discovery candidate: `llamacpp` \| `ollama` \| `vllm` \| `lmstudio` |
| `OPENAI_API_KEY` / `OPENROUTER_API_KEY` | cloud fallback providers |
| `REELFORGE_ASR_QUALITY` | `high` \| `balanced` (default) \| `fast` |
| `REELFORGE_ASR_BACKEND` | `auto` (default: faster-whisper) \| `faster-whisper` \| `whisperx` |
| `REELFORGE_SUBTITLE_ENGINE` | `ass` (default) \| `hyperframes` |
| `REELFORGE_ALIGNMENT_PRECISION` | `auto` \| `fine` (≤30 ms) \| `coarse` |
| `REELFORGE_AUDIO_CLEAN` / `REELFORGE_DIARIZATION` / `REELFORGE_AUTO_REFRAME` | `1` to enable |
| `REELFORGE_HYPERFRAMES_CLI_PATH` | override the `npx hyperframes` command |
| `REELFORGE_ASSET_DIR` / `REELFORGE_ASSET_FETCH` | asset library root / allow remote (yt-dlp) fetches |
| `REELFORGE_ASR_DEVICE` | `cpu` (default) or `cuda` |
| `REELFORGE_ASR_COMPUTE` | CTranslate2 compute type (default `int8`) |
| `REELFORGE_WORK` | work dir for caches and job manifests (default `./work`) |
| `REELFORGE_HF_CACHE` | Hugging Face cache location |

See `.env.example` for a starter file. Keys are never printed or written
See [.env.example](.env.example) for a starter file. Do not embed credentials in service URLs.

### Saved LLM endpoints

```bash
reelforge config set llm_url http://127.0.0.1:8080/v1
reelforge config set llm_secondary_url http://127.0.0.1:11434/v1
reelforge config set llm_stream true
```

A saved secondary endpoint can be selected when the primary fails model
discovery; there is no automatic replay after a failed generation. Use
`run --llm` and `motion --llm-url` to isolate per-job overrides.
`config show` redacts the primary and secondary URL values.

Specifying `reelforge motion --dry-run` still plans over the configured LLM, then
skips TTS, render, and QA. A full Motion run requires audio bytes (the native
Ming path-only mode is not usable on Windows), Node/HyperFrames with
Chromium, and may download npm packages or CDN assets; the first ASR call can
fetch the model. RF-19 adds operating modes: run `reelforge preflight` to see the
provisioning inventory, and `REELFORGE_NETWORK_MODE=strict-offline` refuses
any unprovisioned fetch (exact remedy printed) instead of downloading.

### Native Ming voice catalog

```bash
reelforge tts-voices --tts-url http://127.0.0.1:8765
```

Replace the URL with your actual TTS host. The command issues `GET /voices` and prints a JSON object to stdout:

```json
{"voices": [{"id": "US_Emma", "name": "US_Emma", "language": "en"}]}
```

No credentials are sent by this command. The catalog lists available voices; it is not narration and does not prove WAV delivery. A native path-only service does **not** qualify as a compatible audio-byte backend.

## Features

### Transcription quality (`--asr-quality`)

Whisper defaults to the `base` model on CPU with int8 computation. Use `--model small`
for a larger provisioned model. `--asr-quality high` requests finer caption alignment;
use `REELFORGE_ASR_COMPUTE` to change inference precision.

```bash
reelforge transcribe take.mp4 --asr-quality high
```

Select `--asr-backend whisperx` for the optional WhisperX backend. A missing
backend reports the required extra rather than silently switching models.

### Tight word-level captions (`--alignment`)

ASR word timestamps are estimated from the acoustic model's own decoding, which
drifts by 50-150 ms. Whenever word boundaries must be tighter than the native
estimate — HyperFrames overlays, `--asr-quality high`, karaoke fills —
ReelForge runs a second pass:

1. the normalized 16 kHz mono WAV (`pcm_s16le`, always produced before ASR),
2. wav2vec2-base-960h CTC emissions at 20 ms per frame,
3. a dependency-free Viterbi alignment of the transcript's phonemes onto
   those frames.

The result is word timings within ~30 ms, recorded per word as
`provenance="aligned"` (versus `measured` or `estimated`). If wav2vec2 is not
installed the pass is skipped and the transcript is kept as-is — the report in
the job manifest says which happened.

```bash
reelforge transcribe take.mp4 --alignment fine
```

### Caching that actually invalidates

Every stage is keyed by a fingerprint of its *inputs*, not by the output's
mtime:

```
cache_key = sha256(stage, model_id, prompt_version, config_hash,
                   engine_version, sorted(input fingerprints))
input fingerprint = sha256(realpath, size, mtime_ns)
```

Hashing a 40 GB source to decide whether to reuse a 3-second cache entry is the
wrong trade — stat is instantaneous and changes on any rewrite that matters.
Editing a preset, a model id, or a prompt invalidates the stage; touching an
unrelated file does not. Re-running a job with identical inputs completes with
no ASR work at all.

### Where your data lives

Your source files are never moved — ReelForge writes everything else into its
own work root:

| What | Where | Override |
|---|---|---|
| Jobs, manifests, run artifacts | `<work root>/jobs/job-NNN` (CLI) or `<work root>/<session>/jobs/job-NNN` (desktop) | `REELFORGE_WORK` |
| Work root default | `CWD/work` (CLI); `<user data>/work` (frozen desktop app) | `REELFORGE_HOME` |
| Stage cache | inside the work root; retention defaults 8 GiB, 2 GiB free floor, 30 days | `REELFORGE_CACHE_MAX_BYTES`, `REELFORGE_CACHE_FREE_FLOOR_BYTES`, `REELFORGE_CACHE_RETENTION_DAYS` |
| ASR model weights | `~/.cache/huggingface/hub` | `REELFORGE_HF_CACHE` |
| Desktop app logs | `<user data>/logs/desktop.log` (credentials are masked before logging) | — |

The local job API serves **loopback only** (`127.0.0.1`) — there is no LAN
mode and no flag that exposes it to the network. Media never leaves the
machine unless you explicitly configure a remote LLM or TTS provider; all
inference otherwise runs locally. See
`docs/implementation/rf18-design.md` for the security audit behind these
claims.

### Captions: ASS or HyperFrames (`--subtitle-engine`)

`ass` (default) burns libass subtitles in a single FFmpeg pass — no
dependencies beyond FFmpeg itself.

`hyperframes` renders each subtitle segment as its own transparent WebM
overlay (one render per segment, *not* per frame) and composites them in the
same pass as the cut. It needs Node and Chrome/Chromium; if either is missing
ReelForge reports `no-node`/`no-chrome` and falls back to ASS.

```bash
reelforge run take.mp4 --subtitle-engine hyperframes --asr-quality high
```

Overlays are cached per segment key (text + words + style + resolution), so
re-rendering an edited timeline reuses every unchanged segment — identical
segments share one file.

The overlays are handed to FFmpeg as ordinary `-i` inputs and composited with
`overlay` + `enable='between(t,…)'`. They are deliberately *not* `movie=`
sources: a `movie=` path cannot be escaped reliably on Windows (the filter
parser splits on the drive colon), and its `loop` option only counts up, so
`loop=0` means "loop forever" and hangs the render. The composite maps
`[outv]` for video *and* `0:a?` for audio — mapping the graph alone silently
deleted the audio track.

### Documented failure modes

Both caption engines degrade instead of failing, and both say why in the
manifest (`details.subtitles`, `details.asr`):

| Situation | What happens |
| --- | --- |
| `ffmpeg` has no libass (`ass` filter missing) | error naming the missing filter + how to install a full build |
| Node or Chrome missing for `hyperframes` | `no-node`/`no-chrome`, falls back to ASS |
| cleaner/diarizer/detector unavailable | stage reports `no-cleaner`/`no-detector`, pipeline continues |
| ASR or LLM unreachable | `error: …` on stderr, exit code 1 (no traceback unless `REELFORGE_TRACEBACK=1`) |
| TTS endpoint unreachable / rejecting | `error: …` on stderr, exit code 1 — the run fails before the render; nothing partial is written |

### Speaker labels (`--diarize`)

```bash
uv sync --extra diarize
export HF_TOKEN=...            # pyannote weights are gated
reelforge run panel.mp4 --diarize
```

Diarization runs on the normalized WAV and assigns each transcribed word the
speaker covering it maximally. The label rides on `Word.provenance` as
`aligned@S1`, so captions can style speakers differently without changing the
transcript schema. `--diarization-engine pyannote` uses pyannote directly;
`whisperx` (default) is much faster.

### Denoising (`--clean-audio`)

```bash
uv sync --extra clean
reelforge run phone-call.mp4 --clean-audio
```

DeepFilterNet runs over the *normalized* 16 kHz mono WAV, before ASR and before
signal analysis, and **the cleaned WAV is what ASR then reads** (the transcript
cache key includes the cleaned file). Cleaning raw audio instead would leave
the analysis and the transcript looking at different signals; cleaning but then
transcribing the noisy file would make the flag decorative. If the cleaner
produces nothing usable, ReelForge falls back to the raw WAV and records
`failed` rather than feeding ASR a missing file.

### Auto-reframe (`--auto-reframe`)

```bash
uv sync --extra reframe
reelforge run gameplay.mp4 --aspect 9:16 --auto-reframe
```

YOLO detects people every 15th frame at 540p (cheap; motion is slow relative to
30 fps), positions are interpolated between detections, then smoothed and
quantised to 0.25 s so the emitted FFmpeg crop expression stays small. Each
clip gets its own time-varying `crop=...` chain — the static centre crop is the
fallback when no detector is installed, and the manifest records which one ran.

Only *successful* tracks are cached. A detector that failed transiently (GPU
busy, weights half-downloaded) used to be cached forever, silently degrading
every later render to a static crop; a corrupt cached track is now a cache
miss, not a crash.

### Voice over (`--vo-script`, Ming TTS)

```bash
reelforge run take.mp4 --vo-script script.txt --vo-ref voice.wav --vo-mode duck
```

The narration is plain text. ReelForge splits it into sentences, distributes
the lines over the planned clips proportionally to their duration (~16
characters/second), and calls a **Ming TTS** endpoint once per chunk — any
server exposing the OpenAI-compatible `POST /v1/audio/speech` (vLLM-Omni or
SGLang-Omni serving a Ming-3.0-TTS / Ming-omni-tts checkpoint). The returned
44.1 kHz WAVs are placed on the final timeline with `adelay` and mixed in the
*same* FFmpeg pass as the cut — no second render:

- `--vo-mode duck` (default): the original audio is sidechain-compressed while
  the voice is playing, then everything is mixed;
- `--vo-mode mix`: a plain `amix` at full source level;
- `--vo-mode replace`: only the voice-over in the output.

`--vo-ref voice.wav` clones that voice: the file is sent as a base64 data URL
(`ref_audio`), optionally with its transcript via `REELFORGE_TTS_REF_TEXT`.
Endpoint, model, key and voice come from `~/.config/reelforge/tts.json` or the
environment:

```json
{"base_url": "http://127.0.0.1:8000/v1", "model": "inclusionAI/Ming-omni-tts-0.5B", "voice": "default"}
```

`REELFORGE_TTS_URL`, `REELFORGE_TTS_KEY`, `REELFORGE_TTS_MODEL`,
`REELFORGE_TTS_VOICE`, `REELFORGE_TTS_REF`, `REELFORGE_TTS_REF_TEXT` override
the file. Synthesis is cached on the chunk text plus endpoint material, so
re-rendering with the same script makes no new TTS calls. Voice over is
independent of captions — it works with both `ass` and `hyperframes` overlays
(at the same time: overlays are video, the voice-over is audio) — and the web
gui uploads the script and reference file directly. A per-job TTS endpoint can
also be typed into the GUI's **Custom endpoints** field (or `--tts-url` on the
CLI), which wins over `tts.json` / `REELFORGE_TTS_URL` for that job.

### LLM discovery (no configuration)

The first LLM call probes local endpoints concurrently and picks the first one
that answers `GET /v1/models` with at least one model:

1. `~/.config` free, zero setup: llama.cpp `:8080`, Ollama `:11434`,
   vLLM `:8000`, LM Studio `:1234` (in that precedence order)
2. explicit `REELFORGE_LLM_URL` / `REELFORGE_LLM_PROVIDER` (always wins)
3. cloud: `OPENAI_API_KEY`, then `OPENROUTER_API_KEY`

The answer is cached in `work/discovery.json` for an hour and re-probed
immediately on a connection error. Nothing is probed for `--help`, `probe`,
`render`, or `--dry-run`; a machine with no LLM at all still renders existing
EDLs.

### Asset library (`reelforge assets`)

Point `REELFORGE_ASSET_DIR` at a folder of SFX, memes and B-roll; the index is
built from folder names, filename tokens and optional `.tags` sidecars:

Remote fetching is opt-in twice over (`allow_remote=True` *and*
`REELFORGE_ASSET_FETCH=1`), only plain `http(s)` URLs are accepted, `yt-dlp`
gets the URL after `--` (so a crafted "url" cannot become a flag), and the
write target must resolve inside `REELFORGE_ASSET_DIR`.

```bash
reelforge assets path
reelforge assets list --limit 10
reelforge assets search explosion --kind audio
```

Remote fetching (yt-dlp) is strictly opt-in: it requires `REELFORGE_ASSET_FETCH=1`
*and* an explicit `allow_remote=True` call in code. Every downloaded file gets a
`.source.json` provenance record next to it.

## Outputs

A pipeline run writes into the output directory:

- `output.mp4` — final render (full quality)
- `output.edl.json` — the validated edit decision list
- `output.preview.mp4` — fast captioned preview (skipped with `--dry-run`)

Caches and per-run manifests live under `work/jobs/job-NNN/`, so an
interrupted run resumes from the first incomplete stage instead of
starting over.

## Is this install working?

```bash
reelforge doctor        # what works here, and the command that fixes the rest
reelforge doctor --json # same data, for bug reports
```

`doctor` never fails a job — it reports. `MISS` means a feature is unavailable,
`WARN` means it falls back to something cheaper (e.g. ASR timestamps instead of
30 ms forced alignment).

## Repository layout

```
reelforge/            Python package
├── cli.py            thin parser/dispatch (<250 lines, no heavy imports)
├── commands.py       one function per subcommand
├── pipeline.py       short/longform orchestration + job manifests
├── config.py         configuration (CLI > env > defaults) + FeatureSettings
├── logging.py        structured logging
├── edl.py            EDL schema + validation
├── format.py         output format presets
├── engine/
│   ├── interfaces.py protocol types (Word, Transcript, backends)
│   ├── cache.py      stage cache with stat-fingerprint keys
│   ├── media.py      probe + 16 kHz mono normalize (ffmpeg)
│   ├── transcribe.py faster-whisper / WhisperX / optional MLX backends
│   ├── alignment.py  wav2vec2 CTC forced alignment (≤30 ms)
│   ├── audio_clean.py DeepFilterNet stage
│   ├── diarization.py speaker turns → word provenance
│   ├── hyperframes.py Node/Chrome overlay captions
│   ├── reframe.py    YOLO subject tracking → crop expression
│   ├── assets.py     local SFX/meme index
│   ├── llm.py        lazy provider discovery + retrying planner calls
│   ├── stages.py     normalize → clean → ASR → align → diarize
│   └── …             signals, scenes, candidates, director, render, captions
├── presets/          caption style presets
├── doctor.py         environment report (`reelforge doctor`, GUI card)
├── desktop.py        browser launch + loopback server supervisor
├── package.py        PyInstaller bundle + platform installers
└── web/              optional FastAPI job API (loopback only)
    └── ui/index.html single-page GUI (no build step, all assets inline)
examples/csgo-p1/     reference EDL fixtures (short + longform)
tests/
├── unit/             engines, offline, no media
├── integration/      full pipeline on synthetic clips (stub ASR/LLM)
└── smoke/            CLI + web API + packaging gates
packaging/            PyInstaller entry point + Inno Setup script
scripts/              build helpers (incl. gui_smoke.py for CI)
.github/workflows/    ci.yml (3 OS tests) + build.yml (CLI binaries)
                      + gui-release.yml (desktop app + installers, all 3 OSes)
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and data flow.

## Examples

`examples/csgo-p1/` contains reference EDLs produced from a CS:GO
clip — the short fixture (7 clips) and a longform fixture (12 sections).
They double as validation fixtures for the EDL schema.

## Development

```bash
uv run pytest                          # everything, offline and deterministic
uv run pytest tests/unit               # engines only, <1 s, no FFmpeg
uv run pytest tests/integration        # full pipeline on 6 s synthetic clips
uv run pytest tests/smoke              # CLI + web + packaging gates
REELFORGE_IT=1 uv run pytest -m integration   # opt-in live integrations
```

The suite is offline by design: `tests/conftest.py` blocks every non-loopback
socket, ASR and LLM are stubbed at their protocol boundaries, and media is
synthesised with FFmpeg's `testsrc`/`sine` sources. A test that needs a model
download is marked `integration` and skipped unless `REELFORGE_IT=1`.

## Build & distribution

- **wheel / sdist** — `uv build` (or `make build`); artifacts in `dist/`.
- **Standalone executable (PyInstaller)** — `make app` (onedir, primary) or
  `make app-onefile`. `scripts/build.ps1` (Windows) and `scripts/build-macos.sh`
  (macOS) validate Python + uv, build, and smoke-test the result — the macOS
  helper mirrors the Windows one (`-Target build|app|desktop|installer|...`).
  No cross-compilation: `make build-windows|build-macos|build-linux` each
  refuse to run on the wrong host.
- The bundle never includes Whisper weights, the HF cache, API keys, user
  config, or work dirs. The ASR stack (faster-whisper/CTranslate2) is collected
  into the bundle **only if it is installed in the build environment**
  (`uv sync --extra asr` before building); the CLI itself never needs it for
  probe/plan/render-existing-EDL paths.
- **FFmpeg is an external prerequisite for the CLI** — install a libass build
  and keep it on `PATH` (Windows: gyan.dev `ffmpeg-full`; macOS: `brew install
  ffmpeg-full`, keg-only — the resolver prefers
  `/opt/homebrew/opt/ffmpeg-full/bin`; Linux: `apt install ffmpeg`). The
  *packaged app* never needs this: it ships a pinned static FFmpeg next to the
  executable and looks there first (see the one-click installer notes below).
  Override anywhere with `REELFORGE_FFMPEG` / `REELFORGE_FFPROBE`.
- CI (`.github/workflows/ci.yml`) runs the same flow on Ubuntu, macOS, and
  Windows: `uv sync --extra dev --extra web`, `uv run pytest -q`, `uv build`,
  PyInstaller onedir, `--help` smoke, artifact upload. Real-ASR integration
  tests are a separate opt-in `workflow_dispatch` job — ordinary CI never
  downloads the Whisper model.
- `.github/workflows/build.yml` runs on tags and manual dispatch and gates the
  *packaged binary* on all three OSes: `--help`, `--version`, `probe` on a
  generated clip, and `run --dry-run` failing cleanly (exit 1, readable
  message) when the ASR extra is absent. FFmpeg is installed on the runner but
  deliberately not bundled.

### Linux build (verified)

End-to-end on Ubuntu x86_64, producing the `.deb`, tarball, and onedir bundle:

```bash
uv venv && uv python pin 3.12        # 3.10-3.13 (host 3.14 has no cp314 wheels)
sudo apt install ffmpeg dpkg-deb     # libass FFmpeg + dpkg-deb for the .deb
uv sync --extra all                  # every feature: asr, align, whisper,
                                     # diarize, clean, reframe, web, desktop,
                                     # package, dev
uv run python -m reelforge.package linux
```

This yields `dist/ReelForge/`, `dist/ReelForge-<ver>-linux-x86_64.tar.gz`, and
`dist/reelforge_<ver>_amd64.deb`. Install with
`sudo dpkg -i dist/reelforge_<ver>_amd64.deb` (or unpack the tarball); the
desktop launcher is `reelforge-desktop`. To run the full suite, add the dev
extra (`uv sync --extra all --extra dev`) and `uv run pytest -q`.

Gotchas from a real build:
- **PyInstaller 6.22.3 + onedir** — the GUI spec's `EXE` must set
  `exclude_binaries=not _ONEFILE, append_pkg=_ONEFILE`. Without it the onedir
  `exe` is written to `dist/ReelForge` as a *file* while `COLLECT` expects a
  directory, and packaging aborts with
  `ValueError: Resource '…/dist/ReelForge' is not a valid file!`.
- **`deepfilterlib` needs Rust** — its wheel builds through `maturin`; install
  the Rust toolchain before `uv sync` when including `clean`/`all`.
- **Build on a normal disk, not a small tmpfs** — the venv plus the ASR stack is
  ~8 GB; a 15 GB tmpfs fills up mid-build.
- **Relocating a venv** leaves stale absolute paths in the `.venv/bin/*`
  launchers (e.g. `pyinstaller`); recreate the venv at the new location or
  patch those shebangs before building.

## Desktop app (GUI)

```bash
uv sync --extra desktop
uv run reelforge-desktop           # native window on supported Windows systems
uv run reelforge-desktop --browser # force the default browser
```

The desktop app uses the same loopback job API as `reelforge serve`. It picks a free port on `127.0.0.1` unless configured, starts uvicorn, then checks health and instance identity. Provider traffic depends on your network profile.

The window is a three-view studio, themed obsidian/emerald/bronze from the
ReelForge mark, navigated from a left rail:

- **Forge** — drop a video in, pick the cut (short/longform, aspect,
  target length, director note), then tick what you want: caption presets,
  enhance flags (auto-reframe, clean audio, diarization) and an optional
  voice-over script + reference voice. Rarely-used controls — profile, CRF,
  ASR backend/quality, subtitle engine, dry-run, and custom LLM/TTS
  endpoints (e.g. `http://127.0.0.1:8000`) — fold under an **Advanced**
  panel so the main path stays short. Press **Forge it** and the source card
  becomes a live job card: a nine-stage stepper (Probe → Audio → Transcribe
  → Speakers → Analyze → Direct → Captions → Voice → Render, with skipped
  stages marked), progress bar, stage log and a cancel button. When it
  finishes you get an inline player plus the `.mp4`, `.edl.json` and
  `manifest.json` downloads; a toast confirms success or failure.
- **Jobs** — every recent job with its status; open one to follow it live,
  cancel a running one, or download its video/EDL. A badge counts the jobs
  currently in flight.
- **Environment** — `reelforge doctor` rendered as a checklist. The first
  place to look if a job fails: every `MISS` line names the exact command
  that fixes it (`pip install 'reelforge[align]'`). Captions need FFmpeg
  with libass; without it the view says so before you wait for a render.

A footer status bar mirrors the active job's stage, progress and elapsed
time, and the header pill shows the environment state at a glance.

### One-click installers

`python -m reelforge.package` builds the app and the platform installer:

| Target | Produces | Needs |
|--------|----------|-------|
| `python -m reelforge.package app` | `dist/ReelForge/` (onedir bundle) | PyInstaller |
| `python -m reelforge.package windows` | `dist/ReelForge-Setup-<ver>+<revision>.exe` | [Inno Setup 6](https://jrsoftware.org/isdl.php) (`winget install JRSoftware.InnoSetup`) |
| `python -m reelforge.package macos` | `dist/ReelForge-<ver>.dmg` (drag-to-Applications) | macOS + `hdiutil` |
| `python -m reelforge.package linux` | `dist/reelforge_<ver>_amd64.deb` + `ReelForge-<ver>-linux-x86_64.tar.gz` | Linux + `dpkg-deb` |
| `python -m reelforge.package all` | all of the above + `SHA256SUMS.txt` | the above |

`ffmpeg`/`ffprobe` are staged into the bundle by
`python -m reelforge.package ffmpeg` — `dist/ReelForge/bin/` on Windows and
Linux, and `dist/ReelForge.app/Contents/Resources/bin/` on macOS — so the
installed app does **not** depend on a system FFmpeg. The engine resolves in
order: the `REELFORGE_FFMPEG`/`REELFORGE_FFPROBE` override, then the bundled
copy, then a `ffmpeg-full` Homebrew prefix, then `PATH`. All three platforms
pin a static build with
`libass`/`fontconfig` (Gyan 9.0.2 on Windows, BtbN on Linux; Martin Riedl's build
server 9.0.2 on macOS), so caption burn-in works out of the box in the
installer. `--skip-ffmpeg` is for developer app builds only, and
`--no-build` packages an existing bundle instead of rebuilding it (a rebuild
replaces `dist/ReelForge/` and would drop the staged FFmpeg).

Every build self-tests before it is packaged: the bundle is started with
`--no-window --exit-when-ready`, must print a live URL, and `GET /`,
`/health`, `/api/options` and `/api/doctor` must all answer
(`reelforge.package.verify_endpoints`). This is what catches a bundle that
starts but opens a blank window because a data file was not collected.

Building is **never** cross-compiled: each installer runs on its own OS. The
`.github/workflows/gui-release.yml` workflow therefore builds and verifies all
three on real runners — including a full edit through the packaged binary
(`scripts/gui_smoke.py`) — and attaches the artifacts to the GitHub release on a

### Windows build with optional AI packages

Prerequisites: Git and [Inno Setup 6](https://jrsoftware.org/isdl.php). Release provenance requires a Git checkout.

From the project root, install the dashboard profile so PyInstaller collects its dependencies at build time:

```bash
uv sync --locked --extra web --extra align --extra whisper --extra package
uv run --no-sync python -m reelforge.package windows
```

This profile includes alignment and Whisper code, not the ASR or alignment model weights. Diarization, audio cleanup and auto-reframe require a separate build profile. Do not run pip against the installed app.

Notes:

- **Ming TTS** remains external and unconfigured; no TTS endpoint is bundled or started by the installer.
- **pyannote 3.1 diarization** requires the user to accept both the segmentation and diarization model agreements on Hugging Face and provide a personal `HF_TOKEN`; this profile bundles Python code only — the existing WhisperX/pyannote authentication call must be validated against the locked Hub client before claiming diarization works. Model weights are separate downloads at runtime, not shipped in the bundle.
- Renderer dependencies (Node/Chromium for HyperFrames) and any LLM service are external prerequisites, not bundled.
- Do not promote public redistribution of the Windows installer without a YOLO (ultralytics) licensing review — the `reframe` extra pulls AGPL-licensed code.

### Historical build notes (not evidence for 0.1.2)

| Artifact | Built | Verified |
|----------|-------|----------|
| `ReelForge-Setup-0.1.1.exe` (Windows) | Windows 11, Python 3.13 | bundle self-test + windowed launch + `/`, `/health`, `/api/options`, `/api/doctor` all green; FFmpeg staged in the bundle (473 MB installer, includes the redesigned three-view UI) |
| `.dmg` (macOS) | CI `macos-latest` | CI smoke test (same `scripts/gui_smoke.py`); FFmpeg staged in the .app |
| `.deb` / tarball (Linux) | CI `ubuntu-latest` | CI smoke test (same `scripts/gui_smoke.py`) |

The macOS and Linux installers cannot be produced or executed on a Windows
development machine, so their verification happens in the workflow above rather
than on a developer laptop; run the workflow before publishing a release.

## Optional: job API (web)

```bash
uv sync --extra web
reelforge serve --port 8000        # or: python -m reelforge.web.server
```

The listener is hard-locked to loopback. `--host 0.0.0.0` is rejected with an
error rather than silently ignored: the API is unauthenticated and accepts local
filesystem paths, so exposing it on a LAN interface would let anyone on the
network read and write your files. If you need remote access, put it behind an
authenticating reverse proxy on the same machine.

`POST /run` (multipart upload + Form fields; voice-over jobs also accept
`vo_script` / `vo_ref` file uploads and `vo_mode`; optional per-job endpoint
overrides `llm_url` / `tts_url`) → job id; `GET /jobs/{id}` for
status/stage/log; `GET /edl/{id}` and `GET /preview/{id}` for artifacts;
`POST /jobs/{id}/cancel` for graceful cancellation. Jobs run in a bounded
worker pool, each in its own `work/<job>/` directory; upload size is capped
(`REELFORGE_MAX_UPLOAD_MB`, default 2048). The server reuses `pipeline.run`
— no duplicated editing logic.

The GUI uses the same API plus three read-only helpers: `GET /health`
(liveness probe used before opening a window), `GET /api/options` (the exact
backend default sets, so the dropdowns can never drift from the CLI) and
`GET /api/doctor` (the environment report as JSON). `GET /jobs` lists recent
jobs, including Studio attempts. See [history](docs/implementation/rf22-design.md), [production](docs/implementation/rf23-design.md) and [shutdown](docs/implementation/rf26-design.md) for the API. For Forge/Motion, `/jobs/{id}` also reports `progress`, `elapsed` and the
resolved `args`, which is what drives the progress bar.

## License

See the upstream project's license terms; no license file is bundled in this tree.

## Pipeline contract (rev-18 checklist)

These four invariants are enforced by tests, not just documented:

1. **16 kHz mono PCM before ASR.** `engine/media.normalize_audio()` is the only
   way audio reaches a recognizer: `-vn -ac 1 -ar 16000 -c:a pcm_s16le`, with the
   result cached under `audio16k-<fingerprint>/audio.wav`. `audio_clean.wav_info()`
   refuses a file that is not 16 kHz mono, and the aligner raises
   `AlignmentError` instead of silently resampling.
2. **VRAM purged between ASR and the LLM.** `transcribe.purge_vram()` runs
   `gc.collect()` + `torch.cuda.empty_cache()` + `ipc_collect()` after the
   transcript is written and before any planner call to release unused memory.
3. **Every expensive stage is content-addressed.** Keys are stat fingerprints +
   stage + model + prompt version + config hash + engine version (§ Caching).
   An incomplete or partial stage is never a cache hit.
4. **Failure is loud, fallback is recorded.** A missing extra yields
   `error: … install reelforge[asr]` and exit 1, not a traceback. A stage that
   degrades (no Chrome, no detector, no diarizer) records `status`/`reason` in
   the job manifest *and* keeps the transcript.
