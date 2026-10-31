ReelForge — Unified Application Remake Plan
Revision 5 — Final Architecture, Reliability, ASR, Testing & Distribution Specification

Status: Proposed implementation specification
Supersedes: Revision 4
Strategy: Structural refactor, consolidation, and preservation of existing working logic
Primary goal: One Python package, one CLI entry point, one orchestration layer, and one stable EDL contract.

1. Executive Summary

ReelForge currently works, but its architecture is distributed across several directories:

core/ — shared functionality and infrastructure.
stages/ — individual video-processing stages.
backends/ — rendering implementations.
server/ — empty, unused skeleton.

The objective is to consolidate everything into one application without rewriting the underlying logic.

This is a structural refactor, not a rewrite.

1.1 Existing functionality that must be preserved
Existing EDL data contract and validation.
Content-digest-based stage caching.
Measured-font caption layout and rendering.
Outline degradation contract: a failed plan must not delete content.
FFmpeg discovery, including Homebrew keg support for ffmpeg-full.
Existing CLI functionality and debugging commands.
Existing rendering and editing behavior.
Existing presets.
Existing pipeline algorithms and scoring logic.
1.2 New functionality
One consolidated reelforge package.
Thin CLI (cli.py, target under 250 lines).
Centralized configuration (config.py).
Centralized pipeline orchestration (pipeline.py).
Formal backend interfaces (engine/interfaces.py).
Voxtral multilingual ASR.
Atomic intermediate cache persistence.
Reliable pipeline resumption.
Structured logging and cancellation.
Per-run output manifests.
Cross-platform native builds.
PyInstaller onedir and optional onefile distribution.
Windows, macOS, and Linux CI.
Offline mocked-backend testing.
1.3 Non-negotiable principles
Existing working logic must be moved, not casually rewritten.
The EDL JSON schema must remain backward-compatible.
Every expensive pipeline stage must be independently resumable.
No network access should be required for mocked pipeline tests.
Model weights must never be bundled into application binaries.
FFmpeg remains an external prerequisite.
The application must work without a web server.
Native binaries must be built independently on each target OS.
Existing debugging commands must remain available.
Transformers must not load during ordinary CLI startup.
Failed stages must not destroy completed earlier work.
2. Current Architecture and Problems
2.1 Existing structure
text
reelforge-main/
├── reelforge/
│   ├── cli.py
│   ├── core/
│   ├── stages/
│   ├── backends/
│   ├── server/
│   └── presets/
├── tests/
├── README.md
├── ARCHITECTURE.md
└── pyproject.toml

2.2 Problems to resolve
ID	Problem	Resolution
P1	Missing scenedetect dependency	Declare explicitly
P2	Generated artifacts in repository root	Organize fixtures and configure gitignore
P3	Stale README structure	Rewrite documentation
P4	Empty server package	Remove until Phase D
P5	Machine-specific LLM configuration	Centralize configuration
P6	Large CLI with duplicated logic	Thin CLI and centralized pipeline
P7	No complete pipeline command	Introduce reelforge run
P8	Outdated architecture roadmap	Update implemented phases
P9	Insufficient test coverage	Add comprehensive tests
P10	Apple-only ASR dependency	Replace mlx-whisper with Voxtral
P11	No Git repository	Initialize safely
P12	No standardized distribution	Add native build tooling
P13	Cache interruption guarantees unclear	Atomic persistence and recovery
P14	Backend dependencies difficult to mock	Define Protocol interfaces
P15	First-run download UX unclear	Progress reporting
P16	Cache and media responsibilities coupled	Separate infrastructure modules
P17	No reliable run-level artifact record	Add output manifest
P18	Cancellation behavior undefined	Add graceful cancellation
P19	Logging inconsistent	Centralize logging
P20	Platform compatibility assumptions unverified	Add native platform testing
3. Target Architecture
3.1 Final directory structure
text
reelforge-main/
├── pyproject.toml
├── uv.lock
├── Makefile
├── reelforge.spec
├── README.md
├── ARCHITECTURE.md
├── PLAN.md
├── .gitignore
│
├── scripts/
│   └── build.ps1
│
├── .github/
│   └── workflows/
│       ├── test.yml
│       └── build.yml
│
├── examples/
│   └── csgo-p1/
│       ├── README.md
│       ├── p1.edl.json
│       └── p1.longform.edl.json
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_imports.py
│   │   ├── test_edl.py
│   │   ├── test_captions.py
│   │   ├── test_cache.py
│   │   ├── test_transcribe.py
│   │   ├── test_backends.py
│   │   ├── test_candidates.py
│   │   └── test_outline.py
│   │
│   ├── integration/
│   │   ├── test_pipeline.py
│   │   └── test_render.py
│   │
│   ├── smoke/
│   │   └── test_cli.py
│   │
│   └── platform/
│       └── test_platform.py
│
└── reelforge/
    ├── __init__.py
    ├── __main__.py
    ├── cli.py
    ├── pipeline.py
    ├── config.py
    ├── logging.py
    ├── edl.py
    ├── format.py
    │
    ├── engine/
    │   ├── __init__.py
    │   ├── interfaces.py
    │   ├── llm.py
    │   ├── media.py
    │   ├── ffmpeg.py
    │   ├── cache.py
    │   ├── transcribe.py
    │   ├── proxy.py
    │   ├── scenes.py
    │   ├── signals.py
    │   ├── candidates.py
    │   ├── director.py
    │   ├── outline.py
    │   ├── trim.py
    │   ├── captions.py
    │   └── render.py
    │
    ├── presets/
    │   ├── shorts-punchy/
    │   ├── doc-clean/
    │   └── gaming-hud/
    │
    └── web/
        ├── __init__.py
        └── server.py


The web/ directory is introduced only in Phase D.

Do not create empty packages for hypothetical future functionality.

3.2 Architectural layers
Application layer: reelforge/

Responsible for:

Entry points.
CLI commands.
Pipeline orchestration.
Configuration.
Logging.
EDL contracts.
Output management.
Error handling.
Run manifests.
Engine layer: reelforge/engine/

Responsible for:

Media probing.
FFmpeg discovery and execution.
Cache management.
Transcription.
Scene detection.
Signal analysis.
Candidate generation.
Editing decisions.
Outline generation.
Caption generation.
Rendering.

Engine modules must not depend on argparse or CLI presentation.

Preset layer: reelforge/presets/

Contains configuration and presentation data.

Presets remain data-driven.

Web layer: reelforge/web/

An optional HTTP interface over the existing application pipeline.

It must not contain independent editing or rendering logic.

3.3 Module responsibilities
Module	Responsibility
cli.py	Argument parsing and command dispatch
pipeline.py	End-to-end orchestration
config.py	Configuration resolution
logging.py	Application logging
edl.py	EDL contract and validation
format.py	Short/longform format definitions
interfaces.py	Backend Protocols
llm.py	LLM clients, retry, JSON extraction
media.py	Media probing and metadata
ffmpeg.py	FFmpeg discovery and execution
cache.py	Cache persistence and fingerprints
transcribe.py	ASR orchestration and normalization
proxy.py	Proxy generation
scenes.py	Scene detection
signals.py	Signal extraction
candidates.py	Candidate scoring and NMS
director.py	Editing plans
outline.py	Longform outline generation
trim.py	Silence trimming
captions.py	Caption layout and font measurement
render.py	EDL rendering

Do not combine unrelated responsibilities merely to reduce file count.

4. Application Entry Points

The application must support:

bash
reelforge --help


and:

bash
python -m reelforge --help


Both execute the exact same CLI implementation.

4.1 Primary command
bash
reelforge run INPUT \
    --mode short \
    --output output.mp4


Supported modes:

short
longform

Short-form:

bash
reelforge run input.mp4 \
    --mode short \
    --output output.mp4 \
    --preset gaming-hud \
    --profile gaming


Longform:

bash
reelforge run input.mp4 \
    --mode longform \
    --output documentary.mp4 \
    --preset doc-clean

4.2 Preserved debugging commands

Keep:

text
probe
transcribe
caption
candidates
highlight
edit
render


These commands are advanced/debugging interfaces.

They must use the same underlying engine implementations as the primary pipeline.

No duplicate algorithms or orchestration logic.

4.3 Output contract

Default output layout:

text
output/
├── output.mp4
├── output.edl.json
└── output.preview.mp4


Rules:

The default EDL name is derived from the final output filename.
--edl-out overrides the EDL destination.
--preview controls preview generation.
--dry-run generates and saves the EDL but does not render video.
Existing EDL files must not be overwritten without following the application's explicit overwrite policy.
Intermediate artifacts belong in the work directory.
Final artifacts belong in the requested output location.
4.4 Dry-run behavior

--dry-run must:

Validate the source.
Execute all stages required to generate the editing plan.
Persist completed intermediate caches.
Validate the EDL.
Save the EDL.
Update the run manifest.
Exit successfully.
Skip preview rendering.
Skip final rendering.

This behavior must be consistent between short-form and longform.

5. Configuration Architecture

All application configuration belongs in:

text
reelforge/config.py

5.1 Configuration precedence

Use this order:

Explicit CLI argument.
Environment variable.
User configuration file.
Built-in default.

Configuration resolution must be deterministic.

5.2 Work directory

Default:

text
./work/


Override:

text
REELFORGE_WORK=/path/to/work

5.3 LLM configuration

Supported variables:

text
REELFORGE_LLM_URL
REELFORGE_LLM_KEY
REELFORGE_LLM_MODEL


Preserve existing provider behavior and retry logic.

Machine-specific defaults must remain isolated from engine code.

Never print API keys in logs.

5.4 ASR configuration

Supported variables:

text
REELFORGE_ASR
REELFORGE_ASR_URL
REELFORGE_ASR_DEVICE
REELFORGE_ASR_DTYPE
REELFORGE_HF_CACHE


Default model:

text
mistralai/Voxtral-Mini-4B-Realtime-2602


Distinguish:

REELFORGE_ASR: model identifier.
REELFORGE_ASR_URL: optional external inference endpoint.
5.5 Platform configuration

Detect and report:

Operating system.
Architecture.
Python version.
FFmpeg availability.
Available inference device.
Relevant memory limitations.

Do not make hardware performance guarantees based solely on OS compatibility.

6. Backend Interfaces

Create:

text
reelforge/engine/interfaces.py


Use Python Protocols for dependency injection.

Avoid unnecessary inheritance hierarchies.

6.1 TranscribeBackend
python
from typing import Protocol
from pathlib import Path

class TranscribeBackend(Protocol):

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> "Transcript":
        ...


The backend must return the normalized application transcript representation.

Transformers-specific classes must not leak into the pipeline.

6.2 LLMBackend
python
from typing import Protocol

class LLMBackend(Protocol):

    def complete(
        self,
        prompt: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        **options,
    ) -> str:
        ...


The actual interface must preserve the capabilities required by the existing LLM implementation.

Do not remove existing JSON extraction, retry, provider, or structured-output functionality merely to simplify the Protocol.

6.3 Dependency injection

Production:

python
pipeline.run_short(
    media,
    output,
    llm=production_llm,
    transcriber=production_asr,
)


Tests:

python
pipeline.run_short(
    media,
    output,
    llm=FakeLLM(),
    transcriber=FakeTranscriber(),
)


All ordinary tests must run without network access or model downloads.

7. Voxtral ASR Migration
7.1 Model

Replace mlx-whisper with:

text
mistralai/Voxtral-Mini-4B-Realtime-2602


The objective is cross-platform ASR.

Target operating systems:

Windows.
macOS.
Linux.

Verify supported languages and licensing against the exact model revision before release.

Do not assume that CPU compatibility guarantees acceptable inference speed.

7.2 Backend A: Transformers

Default backend.

Dependencies:

toml
transformers>=5.2
mistral-common[audio]>=1.9
soundfile


Use:

python
AutoProcessor
VoxtralRealtimeForConditionalGeneration


Requirements:

Lazy loading.
Reuse loaded models where practical.
Support configured device and precision.
Respect Hugging Face cache configuration.
Handle missing dependencies clearly.
Report model initialization errors.
Support offline operation when weights are already cached.

Do not load the model when the user runs --help, probes media, edits an EDL, or renders an existing EDL.

7.3 Backend B: vLLM

Optional external inference backend.

Configuration:

text
REELFORGE_ASR_URL


Use the actual supported realtime endpoint protocol.

Do not assume a WebSocket realtime API is interchangeable with a conventional HTTP transcription API.

Keep this backend optional.

7.4 Timestamp strategy

Do not treat:

python
token_index * 0.080


as an accurate word timestamp.

An audio-token interval does not automatically correspond to decoded text-word boundaries.

Use explicit timing provenance.

Supported values:

text
measured
estimated
distributed


Definitions:

measured: timestamps produced by a real alignment mechanism.
estimated: approximate timing derived from available model metadata.
distributed: fallback timing distributed across an interval.

Preserve:

Existing _normalise logic.
Monotonic timing repair.
Existing fallback routines.
Transcript compatibility where possible.

If the Transcript dataclass needs new metadata, add backward-compatible optional fields.

Do not silently reinterpret old serialized transcripts.

7.5 First-run download UX

Example:

text
[asr] Backend: Transformers
[asr] Model: mistralai/Voxtral-Mini-4B-Realtime-2602
[asr] Device: CPU
[asr] Checking local Hugging Face cache...
[asr] Model not found locally.
[asr] Downloading model files...
[asr] Loading processor...
[asr] Loading model weights...
[asr] Initializing inference...
[asr] Transcription started.


Requirements:

Real download progress where available.
No fabricated percentage indicators.
No repeated downloads if files are cached.
Clear network failure messages.
Clear disk-space and permission errors.
No credential leakage.
Offline cache support.
7.6 Resource-aware initialization

Before loading:

Detect device capabilities.
Check available memory where practical.
Check cached model files.
Validate precision configuration.
Initialize the backend.
Report useful errors if initialization fails.

Benchmark CPU performance independently on Windows, macOS, and Linux.

Record:

Initialization time.
Processing time.
Real-time factor.
Peak memory.
CPU utilization.

Do not claim near-real-time performance until verified on representative hardware.

8. Pipeline Orchestration

Create:

text
reelforge/pipeline.py


This is the central orchestration layer.

8.1 Short-form pipeline
text
Input
  |
  v
Probe
  |
  v
Transcribe
  |
  v
Proxy
  |
  v
Scene Detection
  |
  v
Signal Analysis
  |
  v
Candidate Generation
  |
  v
Director / Planning
  |
  v
EDL Validation + Save
  |
  v
Caption Generation
  |
  v
Preview Rendering
  |
  v
Final Rendering


Function:

python
run_short(
    media,
    out,
    *,
    preset="gaming-hud",
    profile="gaming",
    llm=None,
    transcriber=None,
    extra=None,
    dry_run=False,
    work_dir=None,
)

8.2 Longform pipeline
text
Input
  |
  v
Probe
  |
  v
Proxy
  |
  v
Scene Detection
  |
  v
Signal Analysis
  |
  v
Transcription
  |
  v
Outline
  |
  v
Silence Trimming
  |
  v
Director / Planning
  |
  v
Chapter Titles
  |
  v
EDL Validation + Save
  |
  v
Caption Generation
  |
  v
Rendering


Function:

python
run_longform(
    media,
    out,
    *,
    preset="doc-clean",
    fmt="longform",
    retain=1.0,
    llm=None,
    transcriber=None,
    dry_run=False,
    work_dir=None,
)


Preserve the original stage order and actual dependencies discovered during migration. The diagrams describe logical flow, not permission to change algorithms.

8.3 Rendering from EDL
python
render_from_edl(
    edl_path,
    out,
    **overrides,
)


Rendering must remain independent of ASR and LLM initialization.

8.4 Progress reporting

Example:

text
[probe] Starting...
[probe] Complete.
[transcribe] Starting...
[transcribe] Loading model...
[transcribe] Complete.
[scenes] Starting...
[scenes] Complete.
[director] Planning...
[director] Complete.
[render] Rendering...
[render] Complete.


The engine should expose structured progress information.

The CLI handles presentation.

The web application can consume the same progress events.

9. Cache Reliability and Recovery

The existing content-digest cache is a core application feature.

Preserve it and strengthen its persistence guarantees.

9.1 Atomic persistence

Use the following write sequence:

Write to a temporary file in the destination directory.
Flush the file.
Synchronize to disk where supported and required.
Validate the serialized output.
Atomically replace the destination.
Persist successful completion metadata.

Never treat partially written files as valid cache entries.

9.2 Cache metadata

Each stage should record:

json
{
  "cache_schema_version": 1,
  "stage": "transcribe",
  "input_fingerprint": "...",
  "config_fingerprint": "...",
  "model": "mistralai/Voxtral-Mini-4B-Realtime-2602",
  "output_fingerprint": "...",
  "status": "complete"
}


Include:

Stage name.
Cache schema version.
Input fingerprint.
Relevant configuration fingerprint.
Model identifier when applicable.
Output fingerprint.
Completion status.
Completion timestamp.
9.3 Cache invalidation

Use stage-specific dependencies.

Examples:

Changing source media invalidates dependent processing stages.
Changing the ASR model invalidates transcription and dependent stages.
Changing a caption preset should not invalidate source probing.
Changing render settings should not invalidate transcription.
Changing candidate scoring settings should invalidate candidate generation and downstream planning.

Do not invalidate unrelated caches.

9.4 Recovery rules

A stage is reusable only if:

Its output exists.
Its metadata exists.
Its schema is supported.
Its fingerprint matches.
Its completion status is valid.

Recovery behavior:

Condition	Action
Valid completed cache	Reuse
Missing output	Rerun
Missing metadata	Validate or rerun
Corrupted output	Discard and rerun
Changed input	Invalidate dependents
Changed relevant configuration	Invalidate dependents
Interrupted temporary write	Ignore temporary file
Unsupported cache version	Migrate or regenerate

A restart resumes from the earliest invalid stage, not necessarily the stage that most recently reported an error.

9.5 Cache tests

Test:

Successful writes and reads.
Atomic replacement.
Interrupted writes.
Corrupted cache files.
Changed media.
Changed models.
Changed configurations.
Concurrent access where supported.
Restart after simulated failure.
10. Run Manifest and Artifact Management

Every pipeline execution should produce a manifest.

Example layout:

text
work/
└── jobs/
    └── job-001/
        ├── manifest.json
        ├── source.json
        ├── transcript.json
        ├── scenes.json
        ├── signals.json
        ├── candidates.json
        ├── outline.json
        ├── output.edl.json
        ├── preview.mp4
        └── output.mp4


Example manifest:

json
{
  "schema_version": 1,
  "pipeline_version": "1.0.0",
  "mode": "short",
  "status": "completed",
  "source": "input.mp4",
  "output": "output.mp4",
  "edl": "output.edl.json",
  "preset": "gaming-hud",
  "completed_stages": [
    "probe",
    "transcribe",
    "proxy",
    "scenes",
    "signals",
    "candidates",
    "director",
    "captions",
    "render"
  ]
}


Requirements:

Write atomically.
Update after stage completion.
Record failures.
Record interruption.
Store paths relative to the job directory where possible.
Do not store secrets.
Keep manifest schema versioned.

The manifest is a run record, not a replacement for stage cache metadata.

11. Logging and Cancellation
11.1 Logging

Use Python's standard logging module.

Support:

Console output.
Debug verbosity.
Optional log files.
Stage-specific messages.
Useful exception tracebacks.
Structured stage metadata.

Preserve the familiar [stage] output format.

Engine functions should not rely on direct CLI printing.

11.2 Cancellation

Ctrl+C should request graceful cancellation.

Rules:

Do not start another stage after cancellation is requested.
Preserve completed cache entries.
Allow current subprocesses to terminate safely.
Remove incomplete temporary files where safe.
Update the manifest with interrupted status.
Preserve the EDL if it was already completed.
Exit with an appropriate nonzero status.

Cancellation must not corrupt existing output artifacts.

12. Migration Roadmap
text
Phase A: Repository Housekeeping
        |
        v
Phase B: Structural Migration
        |
        v
Phase C: Unified Pipeline + Reliability + Voxtral
        |
        +------> Phase D: Optional Web Shell
        |
        v
Phase E: Native Builds + CI


Phase D can proceed independently after Phase C.

Phase E should use the completed and tested application from Phase C.

13. Phase A — Repository Housekeeping

Goal: establish a clean repository without changing application behavior.

Tasks:

Create .gitignore before staging files.
Initialize Git.
Inspect generated artifacts.
Move intended fixtures into examples/csgo-p1/.
Add fixture documentation.
Declare missing scenedetect dependency.
Add __main__.py.
Rewrite README directory structure.
Update ARCHITECTURE roadmap.
Remove empty server skeleton.
Remove unused server dependency extra.
13.1 Gitignore
gitignore
# Python
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.venv/

# Packaging
build/
dist/
*.egg-info/

# Application
work/
*.log

# Generated media
*.preview.mp4
*.captioned.mp4
*.proxy.mp4
*.tmp.mp4

# Model caches
.huggingface/
models/

# Environment
.env
.env.*
!.env.example

# OS/editor
.DS_Store
Thumbs.db
.vscode/
.idea/


Do not globally ignore all MP4 files.

Keep only the EDL and metadata fixtures in ordinary Git.

Generate synthetic preview videos during testing.

If historical MP4 previews must be retained, use Git LFS or another intentional large-file storage strategy.

13.2 Git initialization
Inspect existing files.
Create .gitignore.
Initialize Git.
Review git status.
Stage only intended source and fixture files.
Create the initial commit.

Do not include generated outputs, secrets, model caches, or local configuration.

13.3 Acceptance criteria
Repository initialized.
No accidental large binary files in history.
uv sync succeeds.
python -m reelforge --help works.
Existing tests pass.
Existing CLI behavior remains unchanged.
14. Phase B — Structural Migration

Goal: consolidate modules without modifying algorithms.

14.1 File mapping
Original	Destination
core/edl.py	reelforge/edl.py
core/format.py	reelforge/format.py
core/llm.py	engine/llm.py
core/probe.py	engine/media.py
core/ff.py	engine/ffmpeg.py
core/cache.py	engine/cache.py
core/captions.py	engine/captions.py
core/fonts.py	engine/captions.py
stages/transcribe.py	engine/transcribe.py
stages/proxy.py	engine/proxy.py
stages/scenes.py	engine/scenes.py
stages/signals.py	engine/signals.py
stages/candidates.py	engine/candidates.py
stages/director.py	engine/director.py
stages/outline.py	engine/outline.py
stages/trim.py	engine/trim.py
backends/ffmpeg_render.py	engine/render.py
14.2 Migration rules
Preserve function signatures.
Preserve algorithms.
Adjust imports only where possible.
Keep compatibility re-exports temporarily if needed.
Update module path references.
Preserve preset paths.
Avoid broad unreviewed search-and-replace.
Do not mix algorithm improvements with file moves.
14.3 Acceptance criteria
All public modules import.
Existing tests pass.
Existing commands behave identically.
EDL schema remains unchanged.
Example EDLs validate.
Existing rendering behavior remains intact.
15. Phase C — Unified Pipeline and Voxtral Integration

Goal: make ReelForge one complete application.

Tasks
Define backend Protocols.
Centralize configuration.
Introduce structured logging.
Implement run manifests.
Strengthen atomic caching.
Implement short-form orchestration.
Implement longform orchestration.
Implement graceful cancellation.
Add dry-run support.
Add output naming conventions.
Replace mlx-whisper with Voxtral.
Add model download feedback.
Add resource-aware initialization.
Add backend dependency injection.
Expand automated tests.
15.1 Integration tests

Generate synthetic media with FFmpeg.

Use:

Fake LLM.
Fake ASR.
Temporary work directories.
Canned valid EDL.
Deterministic settings.

Verify:

Pipeline completes.
EDL validates.
EDL is persisted.
Intermediate caches exist.
Manifest is valid.
Rendering produces playable output.
Failures preserve previous completed stages.
15.2 Additional tests
Transcription
Backend contract.
Audio preprocessing.
Model selection.
Timestamp provenance.
Monotonic repair.
Offline cache.
Initialization errors.
Outline

Simulate LLM failure.

Verify every original content block remains represented.

Preserve the degradation contract.

Candidates
Deterministic scores.
NMS.
Empty arrays.
Boundary cases.
Cache
Atomic writes.
Corrupted entries.
Invalid fingerprints.
Recovery after interruption.
Pipeline
Short-form.
Longform.
Dry-run.
Resume.
Cancellation.
EDL persistence.
15.3 Acceptance criteria
reelforge run works with fake backends.
EDL validates and saves.
Rendering does not initialize ASR.
Pipeline resumes from valid cached stages.
LLM failure does not delete content.
Real Voxtral inference works on tested configurations.
No mlx-whisper dependency remains.
All ordinary tests run offline.
16. Phase D — Optional Web Application

Goal: expose the existing application pipeline through HTTP.

Create:

text
reelforge/web/server.py


Use FastAPI.

16.1 Endpoints
text
POST /run
GET  /jobs/{id}
GET  /edl/{job}
GET  /preview/{job}


Responsibilities:

Start pipeline jobs.
Return job identifiers.
Report stage progress.
Expose EDL results.
Expose preview artifacts.
Report errors and cancellation.
16.2 Requirements
Isolated job work directories.
Explicit job state.
Concurrent execution safety.
Upload size limits.
Input validation.
Graceful cancellation.
No duplicate editing logic.
No direct engine stdout dependencies.

Start with an in-process worker pool.

A separate worker service can be considered later.

Phase D must not delay CLI or binary releases.

17. Phase E — Cross-Platform Distribution

Goal: create native ReelForge distributions for Windows, macOS, and Linux.

17.1 Makefile

Targets:

makefile
build:
app:
app-onefile:
build-windows:
build-macos:
build-linux:
test:
clean:

Target	Purpose
make build	Wheel and source distribution
make app	PyInstaller onedir
make app-onefile	Optional onefile executable
make build-windows	Windows native build
make build-macos	macOS native build
make build-linux	Linux native build
make test	Run pytest
make clean	Remove build artifacts

Use uv build for Python distributions.

Use PyInstaller for executable distributions.

Do not attempt unsupported cross-compilation.

17.2 Windows PowerShell

Create:

text
scripts/build.ps1


Usage:

powershell
.\scripts\build.ps1 -Target build
.\scripts\build.ps1 -Target app
.\scripts\build.ps1 -Target test
.\scripts\build.ps1 -Target clean


Requirements:

Validate Python and uv.
Validate build dependencies.
Provide readable output.
Propagate failures.
Return appropriate exit codes.
17.3 PyInstaller

Primary distribution:

Onedir

Optional distribution:

Onefile

Configure explicit collection for:

OpenCV.
scenedetect.
PyTorch.
Transformers.
mistral-common.
soundfile.
safetensors.

Use targeted hidden imports and supported PyInstaller hooks.

Do not blindly collect entire dependency trees.

17.4 Distribution rules

Never bundle:

Voxtral weights.
Hugging Face cache.
API keys.
User configuration.
Work directories.
Temporary media.

FFmpeg remains an external prerequisite.

Document how users install and locate FFmpeg.

17.5 CI matrix

Use:

yaml
strategy:
  matrix:
    os:
      - ubuntu-latest
      - macos-latest
      - windows-latest


Each platform should:

Install Python.
Install uv.
Synchronize dependencies.
Run unit tests.
Build wheel and sdist.
Build PyInstaller onedir.
Run --help.
Run mocked-backend smoke tests.
Upload the artifact.

Do not download Voxtral weights during ordinary CI.

Use separate opt-in real-ASR integration tests.

17.6 Artifact naming
text
reelforge-windows-x64
reelforge-macos-arm64
reelforge-macos-x64
reelforge-linux-x64


Only publish architectures that have actually been built and tested.

18. Dependency and Platform Policy

Define explicitly in pyproject.toml:

Minimum supported Python version.
Tested Python versions.
Core dependencies.
Optional web dependencies.
Development dependencies.
Build dependencies.

Maintain uv.lock.

Use native CI to detect platform-specific dependency problems.

Separate dependency groups where useful:

Core application.
Development and testing.
Web application.
Packaging.

Do not make FastAPI a mandatory dependency for the CLI.

Do not make the ASR stack necessary for basic EDL inspection or rendering.

19. Security and Reliability
19.1 Untrusted transcription

Transcription output must be treated as untrusted input.

Spoken instructions must never automatically become executable application instructions.

LLM-generated editing plans must pass EDL validation before rendering.

19.2 External processes
Validate FFmpeg arguments.
Avoid unsafe shell interpolation.
Capture subprocess errors.
Handle subprocess termination.
Use safe temporary directories.
Clean up incomplete files.
19.3 Configuration
Never log API keys.
Avoid storing credentials in manifests.
Restrict permissions on user configuration where practical.
Provide a safe .env.example.
19.4 Output safety
Do not overwrite user outputs unexpectedly.
Write final outputs through temporary destinations where practical.
Validate output completion.
Preserve previous successful files if a new render fails.
20. Testing Strategy

Tests are divided into four categories.

Category	Network	Real model	Purpose
Unit	No	No	Algorithms and contracts
Integration	No	No	Full synthetic pipeline
Smoke	No	No	CLI and executable behavior
Real ASR	Optional	Yes	Actual model inference

Standard CI must be deterministic and offline.

Required acceptance tests
EDL backward compatibility.
Caption regression.
Cache atomicity.
Cache invalidation.
Pipeline recovery.
Fake LLM.
Fake ASR.
Synthetic FFmpeg source.
Playable rendering.
CLI startup.
Python module startup.
Windows build.
macOS build.
Linux build.
PyInstaller startup.
Optional real ASR benchmark.
21. Sequencing and Effort
Phase	Scope	Risk	Priority
A	Git, housekeeping, dependencies, documentation	Low	Required
B	Structural migration	Low–Medium	Required
C	Pipeline, caching, ASR, interfaces, tests	High	Required
D	FastAPI shell	Medium	Optional
E	Build tooling and native CI	High	Required for binaries

Recommended execution:

text
A → B → C → E
        |
        └── D can follow independently


Suggested release milestones:

ReelForge 1.0 — Functional release

Unified package.
Single CLI.
Short and longform pipelines.
Voxtral ASR.
Reliable cache.
Stable EDL.
Comprehensive tests.

ReelForge 1.1 — Distribution release

Native Windows build.
Native macOS build.
Native Linux build.
PyInstaller packaging.
CI artifacts.
Installation documentation.

ReelForge 1.2 — Optional web release

FastAPI job submission.
Progress monitoring.
EDL review.
Preview delivery.
22. Definition of Done
Architecture
One Python package.
One CLI implementation.
python -m reelforge works.
Thin CLI.
Centralized configuration.
Centralized orchestration.
Separate media, FFmpeg, and cache modules.
Stable EDL schema.
No unused empty packages.
Functionality
Short-form pipeline.
Longform pipeline.
Existing debugging commands.
EDL rendering independent of ASR.
Existing presets.
Existing caption behavior.
Consistent dry-run behavior.
Predictable output filenames.
ASR
Transformers Voxtral backend.
Optional vLLM backend.
Lazy model initialization.
Download progress.
Offline model cache.
Resource-aware initialization.
Tested CPU execution on all three OSes.
Explicit timestamp provenance.
No mlx-whisper dependency.
Reliability
Atomic cache persistence.
Stage fingerprints.
Correct invalidation.
Recovery after interruption.
Run manifest.
Graceful cancellation.
Structured logging.
No loss of completed stages.
Testing
Existing tests pass.
Module import tests pass.
Pipeline integration tests pass.
Cache recovery tests pass.
Backend contract tests pass.
Rendering smoke tests pass.
Platform tests pass.
Real ASR tests pass separately.
Distribution
Wheel builds.
Source distribution builds.
Windows native build.
macOS native build.
Linux native build.
PyInstaller onedir starts.
Optional onefile starts.
No model weights bundled.
No FFmpeg binaries bundled.
CI artifacts uploaded.
23. Final Architectural Direction

The final dependency flow:

text
                  USER
                    |
                    v
                   CLI
                    |
                    v
               CONFIGURATION
                    |
                    v
             PIPELINE ORCHESTRATION
                    |
          +---------+---------+
          |         |         |
          v         v         v
        MEDIA      ASR       LLM
          |         |         |
          +---------+---------+
                    |
                    v
                  ENGINE
                    |
          +---------+---------+
          |         |         |
          v         v         v
        SCENES    DIRECTOR  CAPTIONS
          |         |         |
          +---------+---------+
                    |
                    v
                   EDL
                    |
                    v
                  RENDER
                    |
                    v
                  OUTPUT


The EDL remains the central editing contract.

The cache remains the foundation of resumability.

The manifest records each execution.

The pipeline becomes the single orchestration authority.

The CLI becomes the primary user interface.

The web server remains an optional presentation layer.

Backend interfaces allow future implementation changes without coupling the application to a particular ASR or LLM provider.

24. Final Project Directive

ReelForge must become easier to understand, operate, test, distribute, and extend without sacrificing the working logic already present in the repository.

The implementation must prioritize preservation over reinvention.

Do not introduce:

Microservices.
A mandatory database.
A message broker.
A plugin framework.
A complicated dependency-injection container.
Unnecessary abstractions.
Duplicate processing pipelines.

Keep the application local-first, modular, deterministic where possible, and resumable.

The objective is one cohesive video-editing application, not a collection of loosely connected scripts.

The architecture should remain simple enough that a developer can trace a video from input to final MP4 by following one pipeline, one EDL contract, and one cache system.