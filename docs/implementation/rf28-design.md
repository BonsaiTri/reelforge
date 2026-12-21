# RF-28 · Unified studio and Windows CPU pack

## Operator

Use the `ReelForge-Setup-Offline-0.2.1+<revision>.exe` variant, not the smaller standard installer. This is a private development build. Test installation/upgrade/uninstall in a disposable Windows x64 account or VM before rollout. Verify the adjacent SHA-256 against a trusted handoff, keep an independent backup of work, model caches and settings, and stop all active instances via Stop ReelForge before setup. Allow space for setup, the expanded runtime and render scratch. Do not override Windows security warnings. Roll back only after stopping and uninstalling the new program; do not overlay old binaries on a newer runtime. Preserve user data and restore backups separately if needed.

The shortcut opens a WebView2 window on supported Windows hosts. The browser is the fallback or explicit `--browser` alternative. Closing the window leaves jobs running. The shortcut reconnects; **Stop ReelForge** ends the instance. All five tabs use one document with the same session, job events and forms. `/studio` is a backwards-compatible entry; `/studio/api` is unchanged. Keep **Jobs** distinct from the Studio project library.

* **Motion Studio → Local servers → Test connections** can cold-start the bundled Ming CPU worker. First load requires several GB of available memory. Local speech is the default in Studio and preselected in Quick motion when packaged. No personal voice ships. Use only authorized reference recordings. A saved `REELFORGE_LOCAL_MING_PORT` environment override explicitly chooses a separately managed loopback service instead.
* **Footage editor → Enhance** offers YOLOv8n subject tracking for cropped output and DeepFilterNet3 speech cleanup before transcription. It does not rewrite source files or promise a denoised final soundtrack. The original editor's externally configured voice-over provider is distinct from Motion Studio narration.
* **Settings → Check local components** reports presence, not render qualification. See [RF-24](rf24-design.md) for separate Node/HyperFrames, browser and alignment setup. Planning still requires a configured provider; transcription requires applicable ASR weights. The native host needs Microsoft Edge WebView2 Runtime. No driver, service, account or system policy changes are made by the pack. Network mode still controls providers; choosing an external provider is not local inference.

## Build and verification (developer, trusted inputs only)

Use a dedicated Windows x64 standalone CPython 3.12.13 environment, Inno Setup 6, uv, Git and Rust/MSVC for DeepFilterLib if no wheel is available. Use a fresh build cache for Rust if old wheels contain local paths. Set `CARGO_ENCODED_RUSTFLAGS` to `--remap-path-prefix=<absolute profile>=C:\build` before sync. The Windows build helper sets this for a fresh build. Do not include the dev workspace, credentials, user media or voice library in the pack.

```powershell
uv sync --locked --extra desktop --extra clean --extra reframe --extra package --extra align
uv run --no-sync python scripts/stage_local.py --model <Ming-model-dir> --upstream <Ming-git-repo> --denoise <DeepFilterNet3-dir> --yolo <yolov8n.pt> --output build/offline-pack --offline
uv run --no-sync python -m reelforge.package windows --local-pack build/offline-pack
```

`--offline` requires the wheels already cached. Alternatively set `REELFORGE_BUILD_PACK` to the staged directory for `scripts/build.ps1 -Target installer`. The separate Ming runtime prevents Transformers dependency conflicts. Only explicitly selected files from pinned upstream Git objects and verified model hashes are staged. Use a newly generated pack; model digests are not a signature for arbitrary executable input. The worker runs isolated, loads locally, listens on ephemeral loopback with a per-start secret, and is stopped with the desktop instance. No remote services are started/stopped. Inference failures go to the normal desktop log/job status. Setup and frozen self-test do not enroll the user's own voice.

`ReelForge.exe --no-window --verify-local` runs actual model inference including synthetic noise and a short stock phrase. `RF_TEST_LOCAL_PACK` opts into the corresponding source test. `scripts/unified-smoke.cjs <loopback-url-with-trailing-slash> <empty-evidence-directory>` uses `RF_CHROME`, `RF_PUPPETEER` and optionally `RF_FULL_PACK=1`. Use only a disposable workspace. Check the resulting screenshots and audit staged files. The synthetic detector check is not a tracking-quality benchmark. Runtime checks do not replace clean Windows installation, upgrade, uninstall, signing or licensing review. Before any distribution review all licenses, including Ultralytics AGPL/commercial terms, FFmpeg, weights, DeepFilterNet, the bundled Python environments and Ming model terms.
