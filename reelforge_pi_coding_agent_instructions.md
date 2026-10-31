# ReelForge — Pi Coding Agent Step-by-Step Implementation Guide

**Target Master Spec:** `reelforge_remake_plan 18.md` (Revision 18)

**Strategy:** Build part-by-part across **Phases A through J**. Every phase must be completed, tested offline, verified, and documented in `README.md` before moving to the next phase.

## Global Agent Execution Rules

1. **Non-Negotiable Zero Runtime Overhead:** `--help`, `probe`, and `render` commands must **never** trigger heavy module loads (`torch`, `transformers`), network probes, or model downloads.

2. **Mandatory Audio Pre-processing:** Every audio stage must receive standardized **16 kHz Mono 16-bit PCM WAV** output generated via FFmpeg (`engine/media.py`).

3. **Strict VRAM Lifecycle:** Transcribe models must be explicitly unloaded (`gc.collect()` + `torch.cuda.empty_cache()`) before local LLM execution starts.

4. **Offline CI First:** Every phase must pass its offline CI test suite using backend protocol stubs (`TranscribeBackend`, `LLMBackend`) in `tests/conftest.py`.

5. **Living README Updates:** After successfully completing each phase, update `README.md` with the newly implemented commands, modules, architecture status, and instructions.

## Phase A: Repository Housekeeping & Lockfile Setup

### Objective

Clean up root directory artifacts, establish standard `.gitignore` rules, initialize `uv.lock`, and set up project documentation.

### Step-by-Step Tasks

1. **Create `.gitignore`** at the repository root before initializing Git:

   ```
   __pycache__/
   *.py[cod]
   .pytest_cache/
   .mypy_cache/
   .ruff_cache/
   .venv/
   build/
   dist/
   *.egg-info/
   work/
   *.log
   .huggingface/
   models/
   *.preview.mp4
   *.captioned.mp4
   *.proxy.mp4
   *.tmp.mp4
   !examples/csgo-p1/*.mp4
   .env
   .env.*
   !.env.example
   .DS_Store
   Thumbs.db
   .vscode/
   .idea/
   
   ```

2. **Relocate Root Artifacts:** Move all example files (`p1.edl.json`, `p1.longform.edl.json`, `p1.preview.mp4`, `p1.longform.preview.mp4`) into `examples/csgo-p1/`. Create `examples/csgo-p1/README.md` explaining the fixtures.

3. **Configure Dependencies & Lockfile:**

   * Update `pyproject.toml` dependencies:

     ```
     [project]
     name = "reelforge"
     version = "0.1.0"
     requires-python = ">=3.10"
     dependencies = [
       "torch>=2.1.0",
       "transformers>=5.11",
       "mistral-common[audio]>=1.9",
       "soundfile>=0.12",
       "scenedetect[opencv]>=0.6",
       "pillow>=10.0",
       "requests>=2.31",
       "pydantic>=2.0",
     ]
     
     ```

   * Run `uv lock` and `uv sync` to generate `uv.lock`.

4. **Create Module Entry Point:** Create `reelforge/__main__.py`:

   ```
   from reelforge.cli import main
   
   if __name__ == "__main__":
       main()
   
   ```

5. **Remove Stale Skeleton Directories:** Delete empty `reelforge/server/` directory if present.

### README Update Instruction (Phase A)

Create `README.md` with Project Overview, Quickstart (`uv sync`), CLI usage for `--help`, and directory structure layout.

### Verification Gate (Phase A)

* Run `uv sync` → succeeds without warnings.

* Run `python -m reelforge --help` → outputs CLI options instantly with zero heavy module imports or network I/O.

## Phase B: Structural Package Migration & CLI Thinning

### Objective

Reorganize legacy modules into the unified package structure and create a thin CLI wrapper (`< 250` lines).

### Step-by-Step Tasks

1. **Directory Restructuring:** Move existing internal files:

   * `core/*` $\rightarrow$ `reelforge/edl.py`, `reelforge/format.py`, and `reelforge/engine/*`

   * `stages/*` $\rightarrow$ `reelforge/engine/*`

   * `backends/ffmpeg_render.py` $\rightarrow$ `reelforge/engine/render.py`

2. **Extract Configuration Logic:** Move configuration and argument parser definitions from `cli.py` into `reelforge/config.py`. Ensure `reelforge/cli.py` remains thin (<250 lines) and delegates to `config.py` and `pipeline.py`.

3. **Create Imports Test:** Create `tests/unit/test_imports.py` testing importability of all core packages.

### README Update Instruction (Phase B)

Update `README.md` to document updated python module paths and subcommands: `probe`, `transcribe`, `caption`, `candidates`, `highlight`, `edit`, `render`.

### Verification Gate (Phase B)

* Run `pytest tests/unit/test_imports.py` → 100% pass.

* Standard output assertions: JSON/EDL/ASS generation tests pass byte-identically; media tests pass structural duration checks.

## Phase C: Unified Pipeline, Audio Normalization, Protocols & Voxtral ASR

### Objective

Build the main pipeline orchestrator, introduce backend injection protocols, implement 16 kHz audio normalization, integrate Voxtral ASR with phoneme alignment, and add stat-fingerprint caching.

### Step-by-Step Tasks

1. **Define Backend Protocols (`reelforge/engine/interfaces.py`):**

   ```
   from typing import Protocol, Dict, Any, List
   
   class TranscribeBackend(Protocol):
       def transcribe(self, audio_path: str, quality: str = "balanced") -> Dict[str, Any]: ...
   
   class LLMBackend(Protocol):
       def generate_outline(self, prompt: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]: ...
   
   ```

2. **Implement Mandatory Audio Normalization (`reelforge/engine/media.py`):**

   ```
   import subprocess
   
   def normalize_audio(input_media: str, output_wav: str) -> str:
       cmd = [
           "ffmpeg", "-y", "-i", input_media,
           "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "pcm_s16le", output_wav
       ]
       subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
       return output_wav
   
   ```

3. **Implement Stat-Fingerprint Caching (`reelforge/engine/cache.py`):**
   Calculate input hash via stat fingerprinting: `sha256(filepath + size + mtime_ns)`. Construct stage cache keys and manage atomic JSON/artifact writes using `os.replace`.

4. **Implement Voxtral ASR & Sub-30 ms Alignment (`reelforge/engine/transcribe.py`):**

   * Integrate `mistralai/Voxtral-Mini-4B-Realtime-2602` via `transformers>=5.11`.

   * Provide quantized CPU execution for `--asr-quality balanced`.

   * Implement stage 2 phoneme alignment pass via `torchaudio` / `WhisperX` alignment tools when `--subtitle-engine hyperframes` or `--asr-quality high` is active.

   * Implement VRAM cleanup routine:

     ```
     import gc, torch
     def purge_vram():
         gc.collect()
         if torch.cuda.is_available():
             torch.cuda.empty_cache()
     
     ```

5. **Implement Pipeline Orchestrator (`reelforge/pipeline.py`):**
   Build `Pipeline` class taking optional injected `transcriber` and `llm` backends.

6. **Add `reelforge run` Command:** Wire CLI to execute `reelforge run input.mp4 --mode short --output out.mp4`.

### README Update Instruction (Phase C)

Add a comprehensive "Pipeline Execution & ASR Configuration" section to `README.md` covering `reelforge run`, `--asr-quality` (`high`, `balanced`, `fast`), and `--asr-backend` (`voxtral`, `faster-whisper`).

### Verification Gate (Phase C)

* **CI Gate:** Run `pytest tests/integration/test_pipeline.py` using injected mock stubs from `tests/conftest.py` → 100% offline pass.

* **Live Verification Gate:** Execute real Voxtral ASR on a 30s benchmark clip → completes within 2× realtime budget; purges VRAM; outputs valid `manifest.json`.

## Phase D: Web Application Shell

### Objective

Provide an optional FastAPI web interface for submitting jobs and viewing job statuses.

### Step-by-Step Tasks

1. **Create FastAPI Application (`reelforge/web/server.py`):**

   * Endpoints: `POST /run`, `GET /jobs/{id}`, `GET /edl/{job}`, `GET /preview/{job}`.

   * Restrict listener to `localhost` (`127.0.0.1`).

2. **Add CLI Subcommand:** Add `reelforge serve --port 8000` to `cli.py`.

### README Update Instruction (Phase D)

Add "Web API Interface" section to `README.md` documenting installation (`pip install reelforge[web]`) and API endpoints.

### Verification Gate (Phase D)

* Run `pytest tests/smoke/test_cli.py` using FastAPI `TestClient` → 100% offline pass.

## Phase E: Cross-Platform Packaging & Native CI

### Objective

Establish build scripts for native platform binaries (`onedir` mode) and GitHub Actions automation.

### Step-by-Step Tasks

1. **Create Root Build Automation:**

   * Add `Makefile` for Linux/macOS targets.

   * Add `scripts/build.ps1` for Windows PowerShell targets.

2. **Create PyInstaller Spec (`reelforge.spec`):**

   * Mode: `onedir`. Include `--collect-binaries cv2` and `--collect-binaries scenedetect`.

   * **Do NOT bundle model weights or FFmpeg binaries.**

3. **Create CI Workflow (`.github/workflows/build.yml`):**

   * 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`).

   * Run offline test suite $\rightarrow$ Build wheels $\rightarrow$ PyInstaller package $\rightarrow$ Upload artifacts.

### README Update Instruction (Phase E)

Add "Building from Source & Binaries" section to `README.md` with instructions for `make app` and `.\scripts\build.ps1`.

### Verification Gate (Phase E)

* Run executable built by PyInstaller with `--help` and `--dry-run` on all target OSes → succeeds without missing DLL or import errors.

## Phase F: Lazy LLM Auto-Discovery (Extension)

### Objective

Implement concurrent, lazy local LLM discovery with uniform readiness verification.

### Step-by-Step Tasks

1. **Implement Auto-Discovery (`reelforge/engine/llm.py`):**

   * Perform probing **only on first LLM call**.

   * Probe endpoints concurrently: `llama.cpp` (`:8080`), `Ollama` (`:11434`), `vLLM` (`:8000`), `LM Studio` (`:1234`).

   * Validate HTTP 200 and `len(models) > 0` on `GET /v1/models`.

   * Cache active endpoint into `work/discovery.json` (TTL: 1 hour; invalidate on connection error).

2. **Create Unit Test:** Add `tests/unit/test_auto_discovery.py`.

### README Update Instruction (Phase F)

Document auto-discovery precedence order (`llama.cpp → Ollama → vLLM → LM Studio`) and override variable `REELFORGE_LLM_PROVIDER` in `README.md`.

### Verification Gate (Phase F)

* Run `pytest tests/unit/test_auto_discovery.py` against mock local HTTP servers → 100% pass.

## Phase G: HyperFrames Subtitle Engine (Extension)

### Objective

Render kinetic word-slam WebM subtitle clips via headless Chrome/Node.js with automatic ASS fallback.

### Step-by-Step Tasks

1. **Implement Segment Renderer (`reelforge/engine/hyperframes.py`):**

   * Check pre-requisites (`shutil.which("npx")` and Chrome).

   * Render transparent WebM overlays **per subtitle segment** (not per frame).

   * Fall back gracefully to `reelforge/engine/captions.py` (ASS) if dependencies are missing.

2. **Create Unit Test:** Add `tests/unit/test_hyperframes.py`.

### README Update Instruction (Phase G)

Document `--subtitle-engine hyperframes` usage, Node.js requirement, and fallback mechanics in `README.md`.

### Verification Gate (Phase G)

* Run `pytest tests/unit/test_hyperframes.py` → 100% pass (verifies segment caching and fallback).

## Phase H: Diarization & DeepFilterNet Audio Cleaning (Extension)

### Objective

Integrate WhisperX multi-speaker diarization and DeepFilterNet voice cleaning.

### Step-by-Step Tasks

1. **Implement Diarization H1 (`reelforge/engine/diarization.py`):**

   * Utilize WhisperX to align Voxtral transcripts into speaker turns.

2. **Implement Cleaning H2 (`reelforge/engine/audio_clean.py`):**

   * Run `DeepFilterNet` over the normalized 16 kHz WAV file when `--clean-audio` is active.

3. **Create Unit Test:** Add `tests/unit/test_diarization.py`.

### README Update Instruction (Phase H)

Document `--diarize` and `--clean-audio` flags in `README.md`.

### Verification Gate (Phase H)

* Run `pytest tests/unit/test_diarization.py` → 100% pass.

## Phase I: YOLO / OpenCV Auto-Reframing (Extension)

### Objective

Implement CPU-optimized 16:9 to 9:16 vertical crop tracking.

### Step-by-Step Tasks

1. **Implement Reframer (`reelforge/engine/reframe.py`):**

   * Use `ultralytics` YOLO model with a **15-frame detection stride** at 540p resolution.

   * Interpolate crop box linearly across intermediate frames.

2. **Create Unit Test:** Add `tests/unit/test_reframe.py`.

### README Update Instruction (Phase I)

Document `--auto-reframe` and `--profile vertical-short` in `README.md`.

### Verification Gate (Phase I)

* Run `pytest tests/unit/test_reframe.py` → 100% pass.

## Phase J: Local Asset & SFX Index (Extension)

### Objective

Provide tag-based search for local meme and SFX audio overlays.

### Step-by-Step Tasks

1. **Implement Asset Manager (`reelforge/engine/assets.py`):**

   * Build tag/filename index from `REELFORGE_ASSET_DIR`.

   * Restrict remote `yt-dlp` fetches behind strict opt-in flags.

2. **Create Unit Test:** Add `tests/unit/test_assets.py`.

### README Update Instruction (Phase J)

Document local asset structure and safety policies in `README.md`.

### Verification Gate (Phase J)

* Run `pytest tests/unit/test_assets.py` → 100% pass.

## Final Verification Checklist for Pi Agent

* \[ \] All 10 test modules (`test_imports.py` through `test_assets.py`) pass offline in CI.

* \[ \] `README.md` is complete, accurate, and reflects all implemented CLI flags and features.

* \[ \] Audio pipeline strictly extracts 16 kHz Mono PCM WAV prior to ASR.

* \[ \] VRAM is completely purged between ASR and LLM execution.

* \[ \] PyInstaller builds produce valid executables on Windows, macOS, and Linux.