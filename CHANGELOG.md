# Changelog

## Unreleased — `rf/validation`

- Explicit Forge/Motion LLM URLs are resolved before automatic discovery. An unreachable explicit provider no longer falls through to unrelated or cloud discovery. Provider failure messages avoid printing the configured URL.
- Installer targets require usable staged FFmpeg and FFprobe tools inside the app bundle, including support for ASS subtitle filters. `--no-build` checks the same gate; `--skip-ffmpeg` is developer-build only. Release CI exercises rejection when FFprobe is missing.
- Motion dry runs complete after writing the script, timing estimate and composition; they no longer synthesize narration, run the renderer or QA-probe a nonexistent MP4. Motion honors the saved LLM URL if there is no job-level override.

- Long-form pruning preserves a non-empty cut list when top-up merges selected footage and can trim an over-budget span without mutating source spans.
- Non-preview Forge renders without TTS measure the joined audio; when single-pass loudness is too low and a linear gain would exceed the peak ceiling, they conditionally apply compression before normalization. The loudness QA threshold is unchanged.

The candidate is not release approved; see [validation](VALIDATION_REPORT.md).
