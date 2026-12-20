"""Read-only capability checks. No provisioning or provider requests at startup."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ..config import default_hf_cache, user_data_dir
from ..engine import network
from ..engine.alignment import DEFAULT_ALIGNMENT_MODEL
from ..studio.director import endpoints
from ..studio.motion import runtime


def profile(root):
    rows = []

    def add(key, present, remedy, found="Detected; not production-tested"):
        rows.append(dict(name=key, detected=bool(present), detail=found if present else remedy))

    try:
        with tempfile.TemporaryFile(dir=root) as stream:
            stream.write(b"probe")
            stream.flush()
        free = shutil.disk_usage(root).free / (1024**3)
        add(
            "Workspace",
            free >= 2,
            "Free at least 2 GiB for a short render.",
            f"Writable · {free:.1f} GiB free",
        )
    except OSError:
        add("Workspace", False, "Choose a writable per-user work folder and restart.")
    try:
        node, cli, _ = runtime()
        version = (
            subprocess.check_output([node, "--version"], timeout=5, stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
        usable = tuple(map(int, version.lstrip("v").split("."))) >= (22, 19, 0)
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
        usable = False
        version = ""
    add(
        "Studio renderer",
        usable,
        "Provide Node 22.19+ and HyperFrames 0.10.55 with its GSAP under runtime. No npm fetch here.",
        f"Node {version}, CLI and GSAP present; verify with Preview",
    )
    chrome = shutil.which("chrome") or shutil.which("chromium") or os.getenv("PUPPETEER_EXECUTABLE_PATH")
    candidates = [Path(chrome)] if chrome else []
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if os.environ.get(name):
            candidates.append(Path(os.environ[name]) / "Google/Chrome/Application/chrome.exe")
    add(
        "Chrome",
        any(p.is_file() for p in candidates),
        "Provide Chrome/Chromium or the HyperFrames browser cache. Preview to verify.",
    )
    code = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
    add("Alignment code", code, "Use a desktop build with the align extra.")
    snapshot = network.hf_model_provisioned(DEFAULT_ALIGNMENT_MODEL, default_hf_cache())
    add(
        "Alignment weights",
        snapshot,
        "Copy an authorized facebook/wav2vec2-base-960h hub snapshot with blobs. No automatic download.",
    )
    add(
        "Planning",
        bool(endpoints()),
        "Configure a local endpoint or use the manual storyboard.",
        "Configured only · use Test connections in Studio",
    )
    return {
        "mode": network.current_mode().value,
        "checks": rows,
        "runtime": str(Path(os.environ.get("REELFORGE_HOME") or user_data_dir()) / "runtime"),
    }
