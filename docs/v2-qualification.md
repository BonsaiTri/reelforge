# Modular development build: qualification record

Not a production release. Baseline [audit](v2-audit.md) and [interface snapshot](v2-inventory.md) refer to 5fd4b08. The development build keeps version 0.2.2; do not confuse it with the separately qualified Windows build.

## What changed and what remains compatible

| Surface | Behavior and evidence | Limits |
|---|---|---|
| Desktop and CLI | `desktop.py` and `supervisor.py` retain loopback server, ownership, reconnect and shutdown. The 20 CLI commands and `python -m reelforge.studio` remain. `test_desktop_package`, `test_lifecycle`, `tests/smoke` | No native window or Windows Job Object test here. |
| Jobs | `web/runner.py` adapts both new and resumed attempts. `JobRegistry.finish` owns terminal state and cleanup. Pre-cancel, late cancellation, malformed returns, rejected submissions and queued shutdown covered in `test_web_runner`. Studio still has a separate queue; structured events in `studio/events.py` retain the text callbacks. `test_studio_progress` covers legacy projection. | Cancellation is cooperative; it cannot undo already published media. |
| Footage | `caption_timing.py` v1 writes source words, ASR request fingerprint, duration, media digest and checksum. Both rendering adapters remap timing; bad or missing sidecars invoke recognition rather than suppress captions. `test_caption_timing` covers both adapters. | Contains transcript text. Copy alongside an EDL, not to a public folder. New source hashes can require a full read. |
| Publication | `engine/render.py` stages copies on the target volume. `delivery.py` stages replacements through pipeline QA. No-ship candidates are retained in the manifest under `artifacts.rejected`; history and preview must not label an earlier master as the new draft. `test_render_incremental`, `test_qa_artifact`, `test_web_runner`. | First deliveries keep the existing no-ship draft convention. Staging requires free space for both versions. Media, EDL, timing and QA reports are not a single disk transaction. |
| Review | GET/POST `/studio/api/p/{name}/review` and `/jobs/{key}/review`; GET `/jobs/{key}/review/edl`. The v1 `.review.json` overlay preserves the saved original. Actions carry revision, indices and optional changes. Persist only after whole-document validation and a second revision check. Planner accepts data only and gets one correction pass. `test_review` includes stale updates, policy failure and concurrent locks. | Review locks protect selected proposal items, not external file edits. Regeneration is synchronous and uses configured local providers. A reviewed footage EDL is a download, not an automatic re-render. |
| Studio | `project.json` remains separate from EDLs. Saved board, shot/timeline caches, narration and audio-only remix continue to use `studio/{voice,motion,finish,mixer}.py`. A rejected script-less manual replan leaves the board intact. Planner replacement archives the existing unrendered board by digest. | No live speech/animation comparison. Quick motion remains whole-composition. |
| Dashboard | `web/ui/{index.html,studio.html,dashboard.js}` use per-view polling, status, proposal inspector, keyboard timeline, project selector, per-tab drafts and storyboard text preview. `test_workspace_ui` runs Chromium with disposable projects, fake model responses and simulated disconnect; it exercises real review endpoints and checks widths 320, 375, 768, 1440. | Not a screen-reader or visual design certification. Browser storage is not durable backup. |
| Configuration and packaging | `config.py`: feature settings generally follow defaults → settings.json → environment, with provider file and CLI overrides separate. Existing local/remote policy still applies. `pyproject.toml` packages all three UI files. `uv build --offline --wheel` succeeded and ZIP integrity and ten new/changed modules/assets were checked against the checkout. | Native installers, signing and upgrades remain untested. `scripts/build-macos.sh`, `scripts/build.ps1`, `packaging/windows` and `scripts/release_gate.py` are separate qualification surfaces. |

## Measurements

Local macOS arm64 Python 3.12. Five runs per case, medians, not a general throughput promise. `python -m tools.bench_render_reuse` uses a four-second synthetic silent 320×180 source, eight clips and fresh caches per trial. Before/after refer specifically to the probe reuse change, with atomic publication already enabled. The fixture checks output duration; the regular suite covers stream and audio behavior.

| Case | Before → after | ffprobe | FFmpeg |
|---|---:|---:|---:|
| Cold | 0.970 → 0.991 s | 9 → 9 | 10 → 10 |
| Warm | 0.458 → 0.463 s | 10 → 10 | 0 → 0 |
| Reordered | 0.874 → 0.533 s | 17 → 9 | 2 → 2 |

Separate desktop process checks used temporary HOME and REELFORGE_HOME, `python -m reelforge.desktop --no-window --exit-when-ready --ready-file ...`, and sampled `ps` RSS for the process tree approximately every 20 ms. Baseline vs modular build: median ready marker 0.260 → 0.278 s, median sampled peak 69.36 → 69.88 MiB. This is startup, not model memory; sampling may miss short-lived spikes. No speedup claimed for cold, warm or startup.

## Recheck

Use `uv sync --frozen --extra dev --extra web --python 3.12`, then activate `.venv`. With FFmpeg, ffprobe, Node, Playwright and matching Chromium installed, run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -q -rs`, `ruff check reelforge tests tools/bench_render_reuse.py` and `mypy` (configured subset). Chromium is optional and requires `require('playwright')` to resolve. Live AI, Voxtral, offline ASR, Studio, staged CPU pack and Windows-specific checks need their own prerequisites. Run the CI matrix and packaged desktop checks before releasing. No remote publication or user-project migration is part of the verification.
