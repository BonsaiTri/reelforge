# Changelog

## Unreleased — `rf/validation`

- Release gate (`scripts/release_gate.py`) qualifies real artifacts: clean wheel/sdist build, independently re-verified SHA-256 sidecars, stamp/build identity, FFmpeg+libass check, artifact contents audit, minimal/full profile matrix, and a frozen desktop runtime smoke (startup + /health + /api/options + /api/doctor on the packaged binary). Owner-dependent gates (installer, disposable install/upgrade/uninstall, macOS/Linux target-OS builds, CI trigger, signing) are reported BLOCKED with reasons — the current artifact set is labelled a development candidate, not release-qualified. The contents audit found and fixed a real packaging bug: source distributions shipped the local `.venv312/` tree (31.8 MB); `.gitignore` now excludes `.venv*/` and the sdist is 1.8 MB.

- Local Ming TTS now supports voice cloning on Windows. The loopback sidecar accepts an optional reference clip (WAV, ≤6 MB, ≤60 s) with an optional exact transcript and synthesizes with the speaker encoder (`use_spk_emb`); ReelForge's Motion tab exposes a "Voice reference clip" picker and "Reference transcript" field for the Local Ming backend, sends both to `/motion`, and records the reference hash in the job manifest. Cloning is never silent: without a reference the backend default voice is used and the manifest reports `cloned: false`.
- Explicit Forge/Motion LLM URLs are resolved before automatic discovery. An unreachable explicit provider no longer falls through to unrelated or cloud discovery. Provider failure messages avoid printing the configured URL.
- Installer targets require usable staged FFmpeg and FFprobe tools inside the app bundle, including support for ASS subtitle filters. `--no-build` checks the same gate; `--skip-ffmpeg` is developer-build only. Release CI exercises rejection when FFprobe is missing.
- Motion dry runs complete after writing the script, timing estimate and composition; they no longer synthesize narration, run the renderer or QA-probe a nonexistent MP4. Motion honors the saved LLM URL if there is no job-level override.
- The frozen app's Environment and job manifests report the version and source commit. Windows installers use the bundled build identity in their filenames and get a portable SHA-256 sidecar. Windows AppId and semantic version are unchanged.
- OpenAI-compatible streaming is opt-in with `reelforge config set llm_stream true` or `REELFORGE_LLM_STREAM=1`. It works in Forge and Motion, and rejects interrupted or malformed streams rather than treating partial output as complete.
- Forge and Motion can use a saved primary and optional secondary LLM URL (`reelforge config set llm_url …` and `reelforge config set llm_secondary_url …`). Preflight checks advertised models and selects the secondary only if the primary is unusable. An explicit job URL stays isolated; failed completion requests are not automatically replayed. Configuration output redacts stored endpoint URLs.
- Doctor reports separate dependency signals for Forge, Motion planning and Motion rendering. Configured primary/secondary LLM URLs are checked for advertised models instead of reporting readiness merely because a URL exists.
- The Jobs list restores prior web/desktop sessions from local manifests. Interrupted jobs are not resumed automatically, and partial videos are not offered as downloads.
- The web API validates job-level LLM/TTS endpoint overrides without echoing them, and omits both override URLs from job snapshots.
- `reelforge tts-voices` lists a native Ming service’s voice IDs, names, and languages. It does not synthesize or retrieve audio.
- Motion’s script prompt subtracts scheduled scene holds from the narration budget, so short requests no longer ask for full-length narration sentences in every scene. Duration is still an estimate until synthesis.
- The Windows packager runs PyInstaller from the active interpreter and no longer stops other ReelForge instances by process name. It refuses to compile an installer with unknown embedded build provenance; app-only developer builds may still use that fallback.
- Offline Motion tests cover schema validation, text escaping, supported frame sizes, and scene timing.
- Long-form pruning preserves a non-empty cut list when top-up merges selected footage and can trim an over-budget span without mutating source spans.
- Non-preview Forge renders without TTS measure the joined audio; when single-pass loudness is too low and a linear gain would exceed the peak ceiling, they conditionally apply compression before normalization. The loudness QA threshold is unchanged.

- Motion accepts pasted scripts and produces timed motion graphics with full narration. The pasted-script workflow does not use an LLM.
- Windows can launch ReelForge with a native, loopback-only Ming TTS sidecar. For supported builds, **Auto** selects Ming when started through that launcher. The optional Ming runtime and weights are provisioned separately.

The candidate is not release approved; see [validation](VALIDATION_REPORT.md).
