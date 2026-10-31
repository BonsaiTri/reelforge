# ReelForge

Turn a long video into a short-form edit or a chaptered longform edit.
ReelForge transcribes the audio, builds word-level timing signals, finds
the strongest moments, and lets an LLM "director" write a cut list (EDL)
with hooks, titles, and captions. The EDL is a plain JSON file you can
inspect, hand-edit, and re-render at any time — the render path never
touches ASR or the LLM.

Works on Windows, macOS (Apple Silicon and Intel), and Linux.
Speech recognition is **Voxtral** (Mistral), run locally through
Transformers; any OpenAI-compatible LLM endpoint can be used for planning.

## Requirements

- Python 3.11+ (3.12/3.13 tested)
- [FFmpeg](https://ffmpeg.org/download.html) on your `PATH`
  (a build with `libass` for caption burning; `ffmpeg-full` on macOS,
  the gyan.dev builds on Windows)
- Optional: a GPU (CUDA or Apple Metal) makes Voxtral transcription much faster

## Install

```bash
git clone <this repo> && cd reelforge-main
uv sync            # creates .venv and uv.lock; installs core deps
```

For local speech recognition (first run downloads the Voxtral model,
~4 GB, into the Hugging Face cache):

```bash
uv sync --extra asr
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
| `REELFORGE_LLM_URL` / `REELFORGE_LLM_KEY` / `REELFORGE_LLM_MODEL` | OpenAI-compatible LLM endpoint |
| `REELFORGE_ASR` | Voxtral model id (default `mistralai/Voxtral-Mini-4B-Realtime-2602`) |
| `REELFORGE_ASR_URL` | optional hosted/vLLM ASR endpoint |
| `REELFORGE_WORK` | work dir for caches and job manifests (default `./work`) |
| `REELFORGE_HF_CACHE` | Hugging Face cache location |

See `.env.example` for a starter file. Keys are never printed or written
into caches or manifests.

## Outputs

A pipeline run writes into the output directory:

- `output.mp4` — final render (full quality)
- `output.edl.json` — the validated edit decision list
- `output.preview.mp4` — fast captioned preview (skipped with `--dry-run`)

Caches and per-run manifests live under `work/jobs/job-NNN/`, so an
interrupted run resumes from the first incomplete stage instead of
starting over.

## Repository layout

```
reelforge/            Python package
├── cli.py            command-line interface
├── pipeline.py       short/longform orchestration
├── config.py         configuration (CLI > env > defaults)
├── logging.py        structured logging
├── edl.py            EDL schema + validation
├── format.py         output format presets
├── engine/           media, ASR, LLM, signals, planning, rendering
└── presets/          caption style presets
examples/csgo-p1/     reference EDL fixtures (short + longform)
tests/                unit / integration / smoke / platform tests
scripts/              build helpers
.github/workflows/    CI
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and data flow.

## Examples

`examples/csgo-p1/` contains reference EDLs produced from a CS:GO
clip — the short fixture (7 clips) and a longform fixture (12 sections).
They double as validation fixtures for the EDL schema.

## Development

```bash
uv run pytest            # offline, deterministic: fake LLM/ASR + synthetic media
uv run python -m reelforge --help
```

## Build & distribution

- **wheel / sdist** — `uv build` (or `make build`); artifacts in `dist/`.
- **Standalone executable (PyInstaller)** — `make app` (onedir, primary) or
  `make app-onefile`. On Windows, `scripts/build.ps1 -Target app` validates
  Python + uv, builds, and smoke-tests `dist\reelforge\reelforge.exe --help`.
  No cross-compilation: `make build-windows|build-macos|build-linux` each
  refuse to run on the wrong host.
- The bundle never includes Voxtral weights, the HF cache, API keys, user
  config, or work dirs. The ASR stack (torch/transformers/…) is collected
  into the bundle **only if it is installed in the build environment**
  (`uv sync --extra asr` before building); the CLI itself never needs it for
  probe/plan/render-existing-EDL paths.
- **FFmpeg is an external prerequisite** — install a libass build and keep it
  on `PATH` (Windows: gyan.dev `ffmpeg-full`; macOS: `brew install
  ffmpeg-full`, keg-only — the resolver prefers
  `/opt/homebrew/opt/ffmpeg-full/bin`; Linux: `apt install ffmpeg`). Override
  with `REELFORGE_FFMPEG` / `REELFORGE_FFPROBE`.
- CI (`.github/workflows/ci.yml`) runs the same flow on Ubuntu, macOS, and
  Windows: unit tests (offline, mocked backends), `uv build`, PyInstaller
  onedir, `--help` smoke, artifact upload. Real-ASR integration tests are a
  separate opt-in `workflow_dispatch` job — ordinary CI never downloads the
  Voxtral model.

## Optional: job API (web)

```bash
uv sync --extra web
uv run python -m reelforge.web.server    # 127.0.0.1:8787 (REELFORGE_WEB_HOST/PORT)
```

`POST /run` (multipart upload + Form fields) → job id; `GET /jobs/{id}` for
status/stage/log; `GET /edl/{id}` and `GET /preview/{id}` for artifacts;
`POST /jobs/{id}/cancel` for graceful cancellation. Jobs run in a bounded
worker pool, each in its own `work/<job>/` directory; upload size is capped
(`REELFORGE_MAX_UPLOAD_MB`, default 2048). The server reuses `pipeline.run`
— no duplicated editing logic.

## License

See the upstream project's license terms; no license file is bundled in this tree.
