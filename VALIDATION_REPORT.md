# Validation report

Baseline: `af44d56` (`0.1.1`), Windows, Python 3.13. Validation branch: `rf/validation`. Raw logs and generated fixtures are in the sibling `C:/Users/BonsaiWindow/Desktop/pi/rf-ops/evidence` directory unless stated otherwise. No jobs used private source footage. The fixture is FFmpeg `testsrc2` (640×360, 30 fps) with locally synthesized Windows speech (123.894 s).

| Check | Command or evidence | Result |
|---|---|---|
| Baseline build | `uv build --offline --out-dir ../baseline-dist` | Wheel and sdist built. |
| Baseline offline suite | `REELFORGE_IT=0 PYTHONDONTWRITEBYTECODE=1 uv run --offline --no-sync --with pytest --with httpx python -m pytest -p no:cacheprovider -q --tb=short -m 'not integration'` | 395 passed, 1 skipped, 1 deselected (51.23 s); `baseline-tests.log` in `rf-ops`. |
| Existing sample QA | `python -m reelforge qa smoke_out.mp4 --edl smoke_short.edl.json` | Six passed: 2400 frames, 48 kHz stereo, decoded cleanly, -14.3 LUFS, no real black runs, no review markers. This is baseline evidence, not a new render. |
| Targeted changes | `A5.test`, `Aready.test`, `Bready.test` in `rf-ops` | LLM 27 passed; Motion/endpoint regression 7 passed; package 51 passed, 1 skipped (no Windows symbolic-link privilege). |
| Live LLM | `GET /models` and streaming `POST /chat/completions` at both supplied bases | Both advertised `qwen4-35b-a3b-gsq-rco-iq3_xxs` and returned `READY`; this proves endpoint streaming capability, not integrated streaming implementation. |
| Native Ming | `GET /health`, `GET /voices`, `POST /tts` | Healthy MLX runtime, 36 voices, one English synthesis reported 3.3 s at 44.1 kHz. Response was JSON with a server-local path, not WAV bytes. `/v1/audio/speech` returned 404. No audio delivery or narrated mux verified. |
| Motion planning | `motion ... --target 8 --dry-run --llm-url <primary>` (no keys, fresh test work directory) | Real script and composition, 3 scenes, estimated about 12 s, exited successfully without TTS/render/QA. This does not establish adherence to target duration or real rendering. |
| Source Forge short | `run <fixture> --mode short --target 18 --model tiny.en --asr-backend faster-whisper --asr-quality balanced --alignment coarse --subtitle-engine ass --profile talking --llm <primary>` | Real inference, 296 ASR words, 690 frames / 23 s, 5 QA checks passed; loudness -15.4 LUFS outside -14 ± 0.7. Not ship. |
| Source Forge long | Same fixture, `--mode longform --retain 0.70 --llm <secondary>` | Real planning, retained footage topped up then pruned; failed `EDL needs a non-empty 'clips' array`. No render. |
| Windows bundle | `python -m PyInstaller --noconfirm --clean --workpath build/packager --distpath dist reelforge-gui.spec` in isolated checkout; `windows-stage.log` | Frozen app built, pinned FFmpeg archive staged. Tool version and ASS verified. |
| Missing tool | Removed only the candidate's FFprobe, ran `package windows --no-build`, then restored it (`windows-negative.log`) | Exit 1, `bundled ffprobe missing`, no installer artifact created. |
| Windows installer compile | `package windows --no-build` using installed Inno Setup 6.7.3 (`windows-installer.log`) | 184.9 MiB candidate built in 90.6 s. SHA-256 in `windows-sha256.txt`. The candidate incorporates the P0 explicit-provider runtime; it predates the Motion dry-run code change. |
| Unpacked frozen Windows app | Started candidate `ReelForge.exe --no-window` with system-directory-only PATH and isolated app data; requested doctor and posted fixture with explicit endpoint to `/run` | Doctor reported bundled FFmpeg, FFprobe and ASS, no blockers. Forge generated a 660-frame captioned video and decoded it. QA failed on -15.2 LUFS; success is not claimed. |

## Source Forge retests after `064d878` and `635c586`

| Check | Result | Evidence |
|---|---|---|
| Integrated offline suite | 418 passed, 2 skipped, 1 deselected in 53.75 s, same command as baseline | `integrated-tests-final.log` |
| Short, primary, same args as above | 810 frames, 27.00 s in 3 clips, 48 kHz stereo, -14.5 LUFS, ASS subtitles, all 6 QA checks passed; 6.06 s wall time with cached prep. 27 s exceeds the requested 18 s: QA does not test target adherence. | `forge-short-retest.log`, `.mp4`, `.edl.json`, `.ffprobe.json` |
| Long, secondary, same args as above | 86.73 s in 1 clip with 1 chapter, 70% retained, 2602 frames, 48 kHz stereo, -14.5 LUFS, ASS subtitles, all 6 QA checks passed; 11.21 s wall time with cached prep. | `forge-long-final.log`, `.mp4`, `.edl.json`, `.ffprobe.json` |

Both output hashes are in `forge-video-sha256.txt`. These are synthetic talking-video fixtures with real local inference and caption rendering, not editorial benchmark results. The pre-fix runs were not equivalent cold/warm benchmarks, so no speedup is claimed.

## Windows candidate rebuilt at `c54b988`

- PyInstaller completed in 27.10 s. The candidate has bundled FFmpeg and FFprobe, and packaged doctor returned `ready: true` with ASS and no blockers on a system-directory-only PATH (`pyinstaller-retest.log`, `packaged-retest-doctor.json`).
- Unpacked frozen runtime `POST /run`, job `bd3e6cf38b16`: supplied primary URL and no provider keys; completed with 720 frames (24 s), ASS, -14.5 LUFS, and all six QA checks passing (`desktop-retest.log`, `packaged-retest-final.json`). The 18 s target still landed outside its nominal duration.
- Unpacked `POST /motion`, job `81ff8dce2038`: secondary URL alone; dry run completed with a three-scene composition (15.1 s estimated for 8 s requested) and `has_video: false`, as expected (`packaged-motion-final.json`). No audio or video was requested in this check.
- Inno Setup compiled the updated candidate in 90.68 s (`windows-installer-retest.log`); `C:/Users/BonsaiWindow/Desktop/pi/rf-ops/bundle-retest/ReelForge-Setup-0.1.1.exe`, SHA-256 `7ebbd5534f389ce4f7f4955495ab5e0c05ce9f84a2baaf76df38cb1b7c849f8b`. This is a compile and unpacked-runtime check, not verification of an installed copy. Binary and output hashes are in `windows-retest-sha256.txt`.

## Identified candidate `0.1.1+728411d3a169`

- Source suite at `728411d`: **461 passed, 2 skipped, 1 deselected** in 52.70 s (`pytest-728411d.log`). Ten new Motion composition cases passed without a renderer or network. Opt-in SSE succeeded through the real client at both local LLMs (`app-streaming.log`); Motion CLI respected streaming saved in settings (`stream-cli-live.log`).
- The standalone HyperFrames render produced 419 H.264 frames at 1080×1920 (13.97 s, no audio) from that Motion plan. The midpoint was inspected (`motion-render-midpoint.png`). This validates the renderer, not narration, and not strict offline capability: the composition can request GSAP over HTTPS.
- Frozen Forge long-form job `d6dcaf863c6b` used the explicit secondary URL and cached `tiny.en` on a 123.89 s source with 70% requested retention. Output was 86.80 s at 1920×1080, 2,602 H.264 frames and AAC, 56,467,429 bytes, -14.5 LUFS, and all six QA checks passed (`forge-long-728411d-final.json`, `forge-long-728411d-probe.json`). This is one synthetic talking fixture, not editorial or performance validation for arbitrary footage.
- Clean unpacked frozen candidate reported `ready: true` and `0.1.1+728411d3a169` on system-only PATH (`doctor-728411d.json`). A real frozen dry run used the secondary URL alone: job `1dea5803652f`, 3 scenes, 17.1 s estimated for an 8 s target, no MP4 (`motion-728411d-final.json`).
- Inno Setup compiled in 88.687 s. `C:/Users/BonsaiWindow/Desktop/pi/rf-ops/bundle-728411d/ReelForge-Setup-0.1.1+728411d3a169.exe` (184.9 MB), SHA-256 `05081de4b4444fa8bb4fd8bdeb40844efa3bc901082afee1f3639314252a9022`; the emitted sidecar passed `sha256sum -c` (`windows-728411d-checksum.log`). This build predates explicit secondary preflight support. No install was attempted.

## Source provider failover after the Windows build

- Offline suite after engine and workflow wiring (`eb6a7da`): **470 passed, 2 skipped, 1 deselected** in 53.09 s (`pytest-eb6a7da.log`). Subsequently, 20 targeted provider, Motion, and settings tests passed (`A44.test`).
- Used isolated settings to save a deliberately unreachable loopback primary and the supplied real secondary. `config show` identified both settings as configured without displaying the URLs. A separate Motion CLI invocation used those persisted settings, logged the primary model probe failure, and produced three scenes (20.3 s estimated for 8 s requested) without narration (`preflight-secondary-persisted.log`).
- A deliberately unreachable job override exited 1 with a sanitized error despite configured primary and secondary endpoints (`preflight-explicit-negative.log`). This demonstrates opt-in preflight handling, not retries or failover after POST.

## Identified candidate `0.1.1+14bc5b957a60`

- Offline source suite: **481 passed, 2 skipped, 1 deselected** (`pytest-14bc5b9.log`). The 790.03 s wall-clock figure includes an interrupted host session and is not a performance result. History/web targeted tests: 32 passed, and `node --check` accepted the inline desktop JavaScript.
- Inno Setup compiled in 85.844 s; checksum verified with `sha256sum -c`. Candidate: `C:/Users/BonsaiWindow/Desktop/pi/rf-ops/bundle-14bc5b9/ReelForge-Setup-0.1.1+14bc5b957a60.exe`, 193,912,491 bytes, SHA-256 `95c9038870c65fb7deec72a8f9f639423f21156a8196a7990a88defe81827f2d` (`windows-14bc5b9.log`).
- Unpacked `ReelForge.exe --no-window --port 58087` started with isolated app data and Windows system directories only on PATH. `/api/doctor` returned the embedded clean build ID. Forge and Motion planning dependency signals were ready; Motion rendering flagged missing HyperFrames and TTS. These signals are not a proof of offline rendering.
- The frozen API reopened prior Forge job `d6dcaf863c6b` without re-rendering. Its MP4 served a 32-byte HTTP 206 range and its EDL served HTTP 200. Tests also verify that a running manifest restores as interrupted with no video/download and no automatic rerun or deletion.
- A new frozen Motion dry-run (`1a44eeee824a`) with no per-job URL logged the configured loopback primary's failure and generated three scenes using the live secondary: 15.6 s estimated for 8 s requested, no MP4 (`frozen-14bc5b9-motion.log`). The source doctor probe separately returned OK with that saved pair and MISSING when both were unavailable (`doctor-llm-pair-live.log`).

## Native Ming catalog and endpoint privacy

- With the supplied native Ming base URL, `reelforge tts-voices --tts-url <ming-url>` returned **36** entries containing `id`, `name`, and `language`; English and Chinese were present (`ming-voices-cli.json`). Three mocked transport tests checked UTF-8, oversize response and sanitized rejection (`A54.test`). This command only requests `/voices`; it did not synthesize, send credentials or retrieve any WAV.
- Web URL validation/history regression run: **40 passed** (`B63.test`), including positive custom URLs and credential/query rejection for both forms. Job snapshots omit raw LLM and TTS override URLs. This is not an OS secret store or a guarantee that existing configuration files contain no secrets.

## Candidate `0.1.1+7f0b840e1ddd` — latest mechanism and runtime checks

- `uv run --offline --no-sync --with pytest --with httpx python -m pytest -p no:cacheprovider -q -m 'not integration'`: **501 passed, 2 skipped, 1 deselected** in 56.02 s (`pytest-7f0b840.log`). Motion budget/pipeline tests: 7 passed; package invocation/provenance/tool tests: 23 passed, 1 OS symlink skip. These are not macOS, Linux or installed Windows release qualification.
- From a clean detached checkout, `python -m reelforge.package windows` used active-interpreter PyInstaller 6.22.3, passed the startup, console-less, and endpoint checks, staged pinned FFmpeg/FFprobe and verified ASS, then compiled Inno Setup in 99.547 s. PATH included Windows directories, Git and Inno—not FFmpeg. An earlier attempt with no Git on PATH produced a `+unknown` artifact; it was not used as a candidate, and Windows installer creation now rejects an unknown stamp before invoking Inno.
- Artifact: `C:/Users/BonsaiWindow/Desktop/pi/rf-ops/official-7f0b840/dist/ReelForge-Setup-0.1.1+7f0b840e1ddd.exe` (193,907,920 bytes). SHA-256 **`c2bd70910537a321d1bf4fe283c1080d4691016c411924aaf9c0ae3291ee1748`**, sidecar verified with `sha256sum -c` (`windows-7f0b840-checksum.log`). The installer was compiled, not executed or published.
- Unpacked `ReelForge.exe --no-window --port 58088`, with isolated HOME/work and Windows system directories only on PATH, reported the expected clean build; Forge and Motion planning ready, Motion render missing HyperFrames/TTS. Real Forge short `d66da11f5216` used the explicit primary LLM and cached faster-whisper `tiny.en` with network downloads disabled. In 16.9 s it transcribed 296 words and completed the subtitle stage, rendering H.264/AAC at 640×360, 705 frames, 23.548 s for 18 s requested, 3,626,065 bytes, −14.5 LUFS and all six technical QA passes (`frozen-7f0b840-short-final.json`, `frozen-7f0b840-short-probe.json`). The manifest has the same build ID. Peak process memory and subjective clip quality were not measured.
- Frozen Motion plan `f54386be6797`: the saved, unreachable primary was bypassed at preflight and the real secondary produced three scenes, an estimated 9.0 s for 8 s requested, no video or narration. Source runs with the revised prompt estimated 7.6 s and 34.3 s for 8 s and 30 s respectively. The frozen Motion API also rejected a fake credential-bearing URL with HTTP 400, did not echo it, and omitted endpoints from successful job snapshots.

## Windows bundle with optional AI packages (no Ming TTS setup)

- A detached `c1b3366` build checkout and a separate CPython 3.13.14 environment were used. `uv sync --locked --extra all --extra package` installed 158 locked packages (`windows-full-deps-sync.log`); the fresh build environment imported PyTorch 2.8.0, TorchAudio 2.8.0, TorchVision 0.23.0, Transformers 5.22.1, SoundFile 0.14.0, WhisperX 3.3.1, DeepFilterNet 0.5.6 and Ultralytics 8.4.194 (`windows-full-deps-import.log`).
- Source runtime smoke tests with those packages loaded the cache-only wav2vec2 alignment model and emitted 199 CTC frames over a four-second WAV, denoised that WAV with an isolated copy of cached DeepFilterNet3 weights, and loaded YOLOv8n weights and ran inference on the synthetic test pattern. Zero people detected on that pattern is expected and not a tracking-accuracy test. These are not frozen-runtime results (`windows-full-align-smoke.log`, `windows-full-clean-smoke.log`, `windows-full-yolo-smoke.log`).
- Diarization code imports, but a no-network run with a placeholder token confirmed `TypeError: hf_hub_download() got an unexpected keyword argument 'use_auth_token'` from the installed older WhisperX/pyannote calls to Hub 2.4.0 (`windows-full-diarize-offline-negative.log`). Updating compatibility and testing with the user’s own authorized segmentation and diarization models are separate gates. Do not bake tokens or gated weights into Setup.
- The full dependency build log is `windows-full-package.log`. Ming TTS is not provisioned. Model files and the HyperFrames runtime remain separate from the bundled Python packages, and broader distribution of the YOLO-enabled build requires a licensing review. No existing installation was used for these checks.

**Outstanding:** Full release sign-off needs narrated Motion with retrieved Ming WAV audio, and fresh/upgrade installer execution in a disposable Windows environment. The current user's normal Inno AppId is already registered to the real install; running the candidate here, even with `/DIR`, could make changes to that registration and shortcuts. No installer was executed, no current installation was replaced, and macOS/Linux artifacts were not built or tested here.
