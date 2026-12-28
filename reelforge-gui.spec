# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the ReelForge desktop app.

Differences from `reelforge.spec` (the CLI build):

* entry point is `reelforge/desktop.py`, not `__main__.py`
* the GUI HTML is a *data file* — PyInstaller cannot see it from the code, so it
  is added explicitly. Missing it produces a window with a blank page, which is
  the classic packaging bug this spec exists to prevent.
* web extras (fastapi, uvicorn, multipart) and pywebview are required here, so
  they are collected rather than excluded.
* onefile is deliberately NOT the default: a onefile build unpacks itself to a
  temp dir on every launch (slow first paint) and breaks the ffmpeg-next-to-exe
  layout the installer relies on. `REELFORGE_ONEFILE=1` builds it anyway.

Bundled on purpose: nothing model-shaped. ASR weights, HF caches, deepfilter
models and YOLO weights stay downloads at first use — a 40 GB installer is not a
one-click install. FFmpeg, however, *is* staged by `reelforge.package`.
"""

import importlib.util
import json
import os
import subprocess
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules

# `SPECPATH` is already the directory containing this spec file; abspath on it
# returns the spec *file* path in some PyInstaller versions, which silently
# shifted every bundled path one level up.
_ROOT = os.path.abspath(SPECPATH)
if os.path.isfile(_ROOT):
    _ROOT = os.path.dirname(_ROOT)
print(f"[reelforge-gui.spec] root={_ROOT}")


def _read_version() -> str:
    """Single source of truth for the app version: pyproject.toml, so the
    Info.plist, the wheel and `reelforge doctor` never drift apart."""
    try:
        for line in open(os.path.join(_ROOT, "pyproject.toml"), encoding="utf-8"):
            if line.startswith("version"):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return "0.0.0"


_VERSION = _read_version()


def _write_build_info() -> str:
    """Stage a small JSON build-info file into PyInstaller's workpath.

    Returns the absolute path of the staged file so it can be added to
    ``_datas`` with destination ``'reelforge'``.  Git metadata is best-effort:
    on any error (missing git, timeout, not a repo) commit falls back to
    ``'unknown'`` and dirty to ``None``.
    """
    commit = "unknown"
    dirty = None
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=_ROOT, capture_output=True, timeout=5, text=True,
        )
        if r.returncode == 0:
            commit = r.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        r = subprocess.run(
            ["git", "diff", "--no-ext-diff", "--quiet", "HEAD", "--"],
            cwd=_ROOT, capture_output=True, timeout=5, text=True,
        )
        if r.returncode == 0:
            dirty = False
        elif r.returncode == 1:
            dirty = True
    except (OSError, subprocess.TimeoutExpired):
        pass
    info = {"version": _VERSION, "commit": commit, "dirty": dirty}
    path = os.path.join(workpath, "_build_info.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(info, f)
    return path



def _installed(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# Data files PyInstaller cannot infer. The preset JSONs are loaded at runtime
# by `captions.Style.load`, so a bundle without them fails every job with
# "style preset not found: gaming-hud (available: )" — which is exactly what
# the packaged GUI did before this line was added.
_datas = [
    (os.path.join(_ROOT, "reelforge", "web", "ui", "index.html"), "reelforge/web/ui"),
    (os.path.join(_ROOT, "reelforge", "web", "ui", "studio.html"), "reelforge/web/ui"),
    (os.path.join(_ROOT, "reelforge", "web", "ui", "dashboard.js"), "reelforge/web/ui"),
    (_write_build_info(), "reelforge"),
]
_preset_dir = os.path.join(_ROOT, "reelforge", "presets")
if os.path.isdir(_preset_dir):
    _datas.append((_preset_dir, "reelforge/presets"))
else:
    raise SystemExit(f"[reelforge-gui.spec] missing presets dir: {_preset_dir}")
_binaries = []
_hidden = [
    "reelforge.desktop",
    "reelforge.web.server",
    # FastAPI parses the /run multipart upload through python-multipart; PyInstaller
    # cannot see the runtime import, so the packaged GUI 500'd on every upload
    # until this was listed.
    "python_multipart",
    "python_multipart.multipart",
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan.on",
]

# pywebview picks a backend at runtime; only collect what is installed.
for _pkg in ("webview", "clr", "pythonnet", "PyQt5", "PyQt6", "PySide2", "PySide6", "gi"):
    if _installed(_pkg):
        # Only pywebview itself needs full collection; GUI toolkits are pulled
        # in by their own hooks and collecting them twice doubles the build.
        if _pkg == "webview":
            print(f"[reelforge-gui.spec] collecting {_pkg}")
            _d, _b, _h = collect_all(_pkg)
            _datas += _d
            _binaries += _b
            _hidden += _h
        else:
            _hidden += collect_submodules(_pkg)

# The AI extras ARE bundled now. The old policy ("the app works without them
# and doctor tells you what to pip install") was dead code in a packaged
# onedir install: there is no pip, no venv, no site-packages the user can
# touch — every "pip install reelforge[align|diarize|clean|reframe]" hint was
# impossible to follow, so the four features were permanently missing from
# every installed copy. Model files are staged separately by --local-pack.
for _pkg in (
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "safetensors",
    "ctranslate2",
    "faster_whisper",
    "onnx_asr",
    "onnxruntime",
    "whisperx",
    "pyannote.audio",
    "pyannote.core",
    "pyannote.database",
    "asteroid",
    "midas",
    "ultralytics",
    "df",
    "soundfile",
    "scipy",
    "numba",
    "librosa",
):
    if _installed(_pkg):
        print(f"[reelforge-gui.spec] collecting {_pkg}")
        _d, _b, _h = collect_all(_pkg)
        _datas += _d
        _binaries += _b
        _hidden += _h

a = Analysis(
    # A launcher outside the package: see packaging/entry_desktop.py for why.
    [os.path.join(_ROOT, "packaging", "entry_desktop.py")],
    pathex=[_ROOT],
    binaries=_binaries,
    datas=_datas,
    hiddenimports=_hidden,
    hookspath=[],
    runtime_hooks=[],
    # matplotlib stays excluded: verified empirically (2026-10-31) that
    # ultralytics 8.4 imports AND runs predict() without it — it is only
    # needed if you pass save=True / plotting kwargs, which ReelForge never
    # does (it reads res.boxes only).
    excludes=[
        "matplotlib",
        "IPython",
        "torch_xla",
        "tkinter.test",
        "transformers.testing_utils",  # upstream testing-only token fixture
        "transformers.models.voxtral", "transformers.models.voxtral_realtime", "mistral_common",
        "pytest",
        "mypy",
        "PyInstaller",
    ],
    noarchive=False,
)

# Hooks can copy editable-install provenance (absolute checkout paths) and
# test data even when the corresponding module is not in the Python archive.
a.datas = [row for row in a.datas if '/tests/' not in row[0].replace('\\', '/')
           and not row[0].replace('\\', '/').startswith('transformers/models/voxtral')
           and not row[0].replace('\\', '/').endswith((
    '/direct_url.json', '/uv_cache.json', '/uv_build.json', 'transformers/testing_utils.py',
))]
pyz = PYZ(a.pure)

# PyInstaller refuses --onefile on the command line when a spec is supplied, so
# the single-file variant is selected here instead.
_ONEFILE = os.environ.get("REELFORGE_ONEFILE") == "1"

exe = EXE(
    pyz,
    a.scripts,
    # onefile folds the archive into the executable; onedir keeps them apart.
    *([a.binaries, a.datas] if _ONEFILE else []),
    [],
    name="ReelForge",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # GUI app: no console window on Windows (use --ready-file)
    onefile=_ONEFILE,
    # Onedir needs the EXE in workpath with a separate PKG; without these the
    # exe is written straight to dist/ReelForge (a file) while COLLECT wants
    # that path to be a directory -> "Resource dist/ReelForge is not a valid file".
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
        name="ReelForge",
    )

# macOS needs a real .app bundle: a double-clickable icon with an Info.plist and
# a Resources/ dir. Without BUNDLE the dmg would contain a folder of loose files
# and Finder would show the bare Unix executable.
if sys.platform == "darwin" and coll is not None:
    app = BUNDLE(
        coll,
        name="ReelForge.app",
        icon=None,
        bundle_identifier="app.reelforge.desktop",
        info_plist={
            "CFBundleName": "ReelForge",
            "CFBundleDisplayName": "ReelForge",
            "CFBundleShortVersionString": _VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
            # The app talks to localhost only; no network server entitlements
            # needed, but it does spawn ffmpeg, which sandboxing would block.
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        },
    )
