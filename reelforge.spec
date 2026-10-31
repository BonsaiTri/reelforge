# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ReelForge (onedir by default, onefile optional).

Explicit collection is limited to packages that ship binary plugins or
data files PyInstaller cannot discover statically:
scenedetect, cv2 (OpenCV), torch, transformers, mistral_common,
soundfile, safetensors. Packages that are not installed in the build
environment are skipped (the ASR stack is an optional extra and is never
bundled as weights).

Never bundled: Voxtral weights, HF cache, API keys, user config, work dirs.
FFmpeg stays an external prerequisite.
"""

import importlib.util
import os

from PyInstaller.utils.hooks import collect_all

# Project root (spec runs from anywhere; entry imports the `reelforge` package).
_ROOT = os.path.dirname(os.path.abspath(SPECPATH))


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_binaries, _hidden = [], []
# Runtime-loaded data: caption style presets. Without these a packaged CLI
# build fails every run with "style preset not found".
_datas = [(_ROOT + "/reelforge/presets", "reelforge/presets")]
for _pkg in ("scenedetect", "cv2", "torch", "transformers", "mistral_common", "soundfile", "safetensors"):
    if _installed(_pkg):
        print(f"[reelforge.spec] collecting {_pkg}")
        _d, _b, _h = collect_all(_pkg)
        _datas += _d
        _binaries += _b
        _hidden += _h
    else:
        print(f"[reelforge.spec] skipping (not installed): {_pkg}")

# The optional web shell is NOT part of the CLI binary.
a = Analysis(
    ["reelforge/__main__.py"],
    pathex=[_ROOT],
    binaries=_binaries,
    datas=_datas,
    hiddenimports=_hidden + ["reelforge.cli", "reelforge.commands", "reelforge.pipeline"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["fastapi", "uvicorn", "matplotlib", "IPython", "torch_xla"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="reelforge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    onefile=False,  # `pyinstaller --onefile reelforge.spec` overrides this
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="reelforge",
)
