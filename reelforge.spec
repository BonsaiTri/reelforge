# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ReelForge (onedir by default, onefile optional).

Explicit collection is limited to packages that ship binary plugins or
data files PyInstaller cannot discover statically:
scenedetect, cv2 (OpenCV), torch, transformers, faster_whisper,
soundfile, safetensors. Packages that are not installed in the build
environment are skipped (the ASR stack is an optional extra and is never
bundled as weights).

Never bundled: model weights, HF cache, API keys, user config, work dirs.
FFmpeg stays an external prerequisite.
"""

import importlib.util
import os

from PyInstaller.utils.hooks import collect_all

# Project root (spec runs from anywhere; entry imports the `reelforge` package).
# SPECPATH is already the directory containing this spec (PyInstaller >= 5).
# An extra dirname() landed one level up and made every data tuple miss
# ("ERROR: Unable to find .../presets") — reproduced locally on the CI's
# pinned PyInstaller; the guard below keeps the root correct either way.
_spec_dir = os.path.abspath(SPECPATH)
_ROOT = _spec_dir if os.path.isdir(_spec_dir) else os.path.dirname(_spec_dir)


def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_binaries, _hidden = [], []
# Runtime-loaded data: caption style presets. Without these a packaged CLI
# build fails every run with "style preset not found".
_datas = [(_ROOT + "/reelforge/presets", "reelforge/presets")]
for _pkg in ("scenedetect", "cv2", "torch", "transformers", "faster_whisper", "ctranslate2",
             "onnx_asr", "onnxruntime",
             "av", "whisperx", "soundfile", "safetensors"):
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
    excludes=["fastapi", "uvicorn", "matplotlib", "IPython", "torch_xla",
              "transformers.models.voxtral", "transformers.models.voxtral_realtime", "mistral_common"],
    noarchive=False,
)

# collect_all also picks up source files outside the Python archive.
a.datas = [row for row in a.datas if not row[0].replace('\\', '/').startswith('transformers/models/voxtral')]
pyz = PYZ(a.pure)

# PyInstaller refuses --onefile on the command line when a spec is supplied, so
# the single-file variant is selected here instead (REELFORGE_ONEFILE=1), the
# same mechanism reelforge-gui.spec and reelforge.package.build_app use.
_ONEFILE = os.environ.get("REELFORGE_ONEFILE") == "1"

exe = EXE(
    pyz,
    a.scripts,
    # onefile folds the archive into the executable; onedir keeps them apart.
    *([a.binaries, a.datas] if _ONEFILE else []),
    [],
    name="reelforge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    onefile=_ONEFILE,
    exclude_binaries=not _ONEFILE,
    append_pkg=_ONEFILE,
)

coll = None
if not _ONEFILE:
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        name="reelforge",
    )
