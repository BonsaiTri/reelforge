# Ming TTS on Windows

This guide describes how to set up and run the Ming-3.0-tts model alongside ReelForge on a Windows machine with an NVIDIA GPU. The instructions below have been tested on **Windows 11** with an **RTX 5080**, using a single default voice (no voice cloning). Model weights and caches are stored separately from the application itself.

## Prerequisites

- Python 3.12 installed and available as `py -3.12`.
- Git for Windows in your PATH.
- An NVIDIA GPU with CUDA 12.8 support.
- Node.js and Chromium must be installed separately if you intend to use HyperFrames features within ReelForge.

## Setup

Create a dedicated runtime directory and clone the upstream Ming repository at the pinned commit:

```powershell
$runtime = 'C:\ReelForge-Ming'
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
Set-Location -LiteralPath $runtime
git clone https://github.com/inclusionAI/Ming-3.0-tts.git ming-upstream
git -C ming-upstream checkout --detach c88c023ea6ccc08fd1e7a1d289cb6246c21deff1
```

Create a virtual environment and install PyTorch with CUDA 12.8 wheels:

```powershell
py -3.12 -m venv ming-venv
$python = Join-Path $runtime 'ming-venv\Scripts\python.exe'
& $python -m pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining Ming dependencies and pin `huggingface_hub` to a compatible range:

```powershell
& $python -m pip install -r .\ming-upstream\requirements.txt 'huggingface_hub>=0.34,<1'
```

Download the model snapshot into a local directory:

```powershell
& $python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='inclusionAI/Ming-3.0-tts-0.5B', revision='ffd36ab5764c39c7e5565dfed66a3aeeced58ab9', local_dir='ming-model')"
```

The initial downloads (PyTorch wheels, model weights) may take significant time and bandwidth. Plan accordingly.

## Launching ReelForge with Ming

Use the provided PowerShell launcher script to start ReelForge with the Ming TTS runtime:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File 'C:\path\to\ReelForge\tools\start_reelforge_with_ming.ps1' -RuntimeRoot $runtime -ReelForgeExe 'C:\path\to\ReelForge\ReelForge.exe'
```

Replace `C:\path\to\ReelForge` with your actual ReelForge installation path. Some versions of the launcher also accept an optional `-ProfileRoot` parameter to specify a custom profile directory; consult the script's comment-based help for details if your version supports it.

## Using Ming TTS in ReelForge

Launch ReelForge with the Ming-aware startup script, then navigate to **Motion > Script to video** and set **Narration voice** to **Local Ming TTS**. The same local choice is available under **Prompt to video**. During a run the status panel shows the actual LLM origin used; if you paste a script directly it reports *No LLM used*. The local backend ignores any custom Ming URL and does not support voice cloning. A separately configured Ming instance is independent of this local option. Selecting **Auto** uses the local backend when launched via the Ming-aware script.

## Offline Behavior

Ming inference runs locally over loopback and does not require external network calls during synthesis. However, this is not a blanket guarantee that all ReelForge functions work offline—other features (e.g., cloud-based rendering, remote asset fetching) may still require connectivity. Treat Ming TTS as an offline-capable component within a potentially online application.
