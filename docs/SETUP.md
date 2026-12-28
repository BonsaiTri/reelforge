# ReelForge source setup

Use a writable checkout, not a signed application bundle. Keep it in place after setup. These launchers share `scripts/setup.py`, a lockfile and the same A/B/C menu. They do not publish a native installer. Apple Silicon is locally exercised; other platforms need native validation before relying on them for production.

| Host | Setup | Start | Repair |
| --- | --- | --- | --- |
| macOS | `Setup ReelForge.command` | `Start ReelForge.command` | `Repair ReelForge.command` |
| Windows x64 | `Setup ReelForge.bat` | `Start ReelForge.bat` | `Repair ReelForge.bat` |
| Linux | `./setup-reelforge.sh` | `./setup-reelforge.sh start` | `./setup-reelforge.sh repair` |

On macOS see [Finder setup](MAC_SETUP.md). On Windows and Linux, install [uv](https://docs.astral.sh/uv/), Git, FFmpeg and FFprobe with the `ass` filter, Node.js 22.19+ with npm, and Chrome or Chromium first. Restart the terminal after changing PATH. Set `PUPPETEER_EXECUTABLE_PATH` if Chrome isn't found. Windows native windows require WebView2; the browser is the fallback. Linux uses the browser. No system package manager runs on Windows or Linux. Test a plan with `--profile C --dry-run`; use `--no-launch` to install without starting. Setup requires network access for missing tools, packages and weights. Start does not run setup.

- **A:** Dashboard, HyperFrames and Whisper Base. Start here on constrained systems.
- **B:** A plus optional Parakeet INT8, Wav2Vec2, Ming, YOLO and DeepFilterNet. Large Python and model downloads. The isolated Ming environment is separate from the editor.
- **C:** B plus Whisper Small, WhisperX, optional local Sortformer and diarization code. Gated pyannote models need separate authorization and potentially `HF_TOKEN`. Planning still needs your own configured local server.

The locked Torch extras are skipped on Intel Macs. Windows ARM, Linux ARM and older macOS or glibc versions may lack binary wheels. A fresh B/C setup first creates and verifies a separate lightweight A environment. If an enhanced dependency fails, Start can still launch A. On upgrades setup retains your existing profile selection until the target verifies. Setup records a profile only after verification. Repair reuses the profile and shared cache. Never move virtual environments between computers.

## Speaker diarization

Enable **Diarize speakers** and select **Speaker engine → sortformer** under advanced settings. It works independently of the transcription choice, requires no token and runs offline. Labels are anonymous and local to each input, not voice identification. Turn reports allow overlapping speech; a word gets the speaker with most overlap, or no label in a gap. This does not add speaker names to the burned-in subtitle text. Existing WhisperX/pyannote choices remain available. For larger groups choose another engine: this model has four channels.

Fresh C setup attempts the 492 MB download. Existing installations can use Settings → Managed model → Sortformer to inspect and verify it. Allow space for both hub and managed copies. Download requires external mode, or import the pinned file's parent directory offline. From the profile environment:

```sh
python -m reelforge.model_store import /path/to/snapshot --model sortformer
python -m reelforge.model_store verify --model sortformer
python -m reelforge.model_store benchmark sample.wav --model sortformer
python -m reelforge transcribe conversation.mp4 --asr-backend parakeet --diarize --diarization-engine sortformer --json > words.json
```

Default `REELFORGE_SORTFORMER_PROVIDER=cpu`. Optional provider names are the same as Parakeet below, with the same `REELFORGE_CPU_FALLBACK` retry policy. The job report records the session provider and fallback, not each individual operator. Non-CPU runtimes need compatible drivers and ONNX builds. Test locally before relying on them. The CPU path uses the existing Profile B/C `onnx-asr` feature extractor and bounded speaker memory. No NeMo install or remote inference is required.

[NVIDIA Streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) · [community ONNX export and revision](https://huggingface.co/cgus/diar_streaming_sortformer_4spk-v2.1-onnx/tree/6418561696a11506e38eb0babd64d7d1081554d5). Licensed by NVIDIA Corporation under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Weights are not distributed in the wheel. Review the agreement, including license and Notice requirements, before redistribution.

## Parakeet and model management

Use Settings → **Inspect models & hardware**. Provider presence is not proof of accelerated inference. Verify checks the five SHA-256 digests. The dashboard can explicitly download in external network mode only; it never uploads footage. Removing Parakeet leaves projects, shared Hugging Face downloads and Whisper intact. The manager handles Parakeet and Sortformer separately. Setup attempts its download on B/C; a missing snapshot does not switch the default or block Whisper.

Run commands from the checkout with the installed Python, e.g. `.venv-reelforge/C/bin/python` or `.venv-reelforge\C\Scripts\python.exe` in place of `python`:

```sh
python -m reelforge.model_store status
python -m reelforge.model_store import /path/to/int8-snapshot
python -m reelforge.model_store verify
python -m reelforge.model_store benchmark speech-16khz-mono-pcm16.wav
python -m reelforge transcribe input.mp4 --asr-backend parakeet --lang en
```

`install` reuses the Hugging Face cache and only contacts the hub when external access is allowed. Rerun after interruption to reuse cached work. `remove` forgets only the managed copy. Use `REELFORGE_MODEL_DIR` to choose its parent. For a manual import copy `config.json`, `vocab.txt`, `nemo128.onnx`, `encoder-model.int8.onnx` and `decoder_joint-model.int8.onnx` from [istupakov's pinned export](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/tree/14bad591109f9512ad41f964d38c55b3c5d4a67e) of [NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). Review upstream licensing and attribution before redistribution. Allow about 660 MB each for the hub and managed copies, plus staging space.

The default remains faster-whisper. Choose Parakeet for its supported European languages. The language setting validates coverage; it does not force the decoder. Without a language hint, the transcript is marked `und` and skips the English-only refinement. Select Whisper for other languages. Parakeet inference never downloads weights or changes to another model.

CPU is the default. To experiment with an already compatible ONNX Runtime, set `REELFORGE_ONNX_PROVIDER` to `cuda`, `directml`, `coreml`, `openvino`, `rocm`, `migraphx` or `tensorrt`. CPU packages do not install vendor drivers. Unsupported operators may run on CPU even in a mixed session. If a requested session fails, the adapter retries the complete clip on CPU and records this in the model label. `REELFORGE_CPU_FALLBACK=0` disables that retry. Test real audio and compare accuracy before changing a working configuration.
