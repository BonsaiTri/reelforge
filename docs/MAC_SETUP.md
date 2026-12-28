# ReelForge on macOS: choose a local profile

Use a trusted copy of the **whole repository**, not just the `.command` files. Keep the checkout in a writable folder. Quit any existing ReelForge dashboard with **Stop ReelForge** after its jobs settle; otherwise the desktop launcher may reconnect to the old environment.

1. Double-click **Setup ReelForge.command**. Terminal opens. Enter **A**, **B** or **C** and press Return. Enter **Q** to leave the menu. Setup can install uv and Python before the menu appears.
2. Keep Terminal open while software and models download. Setup checks the selected components, remembers the profile only after successful verification, then launches ReelForge. Check **Settings → Check local components**. A missing component outside your profile is normal.
3. Later, double-click **Start ReelForge.command**. To switch, run Setup again. **Repair ReelForge.command** reruns provisioning and checks for the saved profile. It does not delete projects, remove other profiles or reset settings. Repair needs internet and may re-download missing files. If initial installation fails, repeat Setup.

| Choice | Included | Intended use |
|---|---|---|
| **A · Lightweight** | Desktop dashboard, FFmpeg with subtitle support, Chrome, Node.js 22.19+, HyperFrames 0.10.55, Whisper base | Local transcription, captions and footage editing. Not a complete narrated Studio environment. |
| **B · Full local AI** | A plus [Parakeet ONNX](SETUP.md), Wav2Vec2 alignment, isolated CPU Ming speech, YOLOv8n subject tracking and DeepFilterNet3 cleanup | Apple Silicon. Narrated Studio and enhanced footage workflows. |
| **C · Maximum** | B plus Whisper small, WhisperX, [Sortformer speaker labels](SETUP.md#speaker-diarization) and diarization libraries | Apple Silicon. Allow several GB for downloads and extra space for caches and projects. Additional backends are options, not automatic changes to the active ASR backend. |

## Prerequisites and boundaries

- Install [Homebrew](https://brew.sh) if uv, FFmpeg, Node or Chrome are missing. For B and C, Git must work (`xcode-select --install` if macOS requests the developer tools). This is a source installer, not a signed app. Do not disable Gatekeeper. If the executable bit was lost in a ZIP, use `bash 'Setup ReelForge.command'` from the checkout.
- Setup uses the network for packages and weights. It does not change ReelForge's runtime network policy. It installs the locked Python extras into `.venv-reelforge/A`, `B` or `C`, not the developer `.venv`. Python 3.11 supports DeepFilterLib's Mac wheels; Ming uses a separate Python 3.12 environment. The renderer and local speech/enhancement assets are shared under `.venv-reelforge/runtime`. Keep the checkout in place; virtual environments are not portable. Hugging Face files use `REELFORGE_HF_CACHE` or `~/.cache/huggingface/hub`.
- **Planning:** Use your own local OpenAI-compatible model. For B/C load a chat model in LM Studio, start its loopback server on port 1234 and then start ReelForge. The launcher checks for a loaded model if no primary URL is configured. To specify another service, export `REELFORGE_LLM_URL` before launching from Terminal. Use **Local servers → Test connections** to verify it. Setup does not install an LLM, start a third-party server, or send content to an external service. A manual board needs no planner.
- **Model access:** Review upstream terms for Ming, Ultralytics, NVIDIA Sortformer, DeepFilterNet and any other model you use. Profile C installs diarization software, not private credentials or gated pyannote weights. Obtain access from the provider and provision the authorized weights separately. Pass `HF_TOKEN` through the environment if needed; do not put credentials in a launcher. Offline operation requires the corresponding local snapshots.
- **Verification:** Setup loads Whisper base and checks the renderer, dependencies and expected files. Detection is not an end-to-end production test. Before long jobs, try a short manual storyboard and **Preview** in B/C. Ming starts on demand. Exact local model files for Ming, tracking and cleanup are checked against the repository's pinned digests. A mismatch stops setup rather than accepting an unverified replacement.

## Terminal options

```bash
# Inspect the plan without provisioning a profile (bootstrap still needs uv/Python).
./Setup\ ReelForge.command --profile B --dry-run
# Install without opening the app. Change B to A or C as needed.
./Setup\ ReelForge.command --profile B --no-launch
./Repair\ ReelForge.command --no-launch
./Start\ ReelForge.command
```
