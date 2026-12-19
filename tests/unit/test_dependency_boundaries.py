"""RF-04: the locked dependency set must respect the documented compatibility
boundaries (the historical WhisperX/pyannote/HF breakage). Regression guard:
if a future lock bump silently reintroduces an incompatible combination, this
test fails loudly instead of at install/runtime on a user machine.

All checks are offline — we read uv.lock/pyproject.toml, never import the
heavy stacks or contact any registry.
"""

from __future__ import annotations

from pathlib import Path

import tomllib
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def _locked_versions() -> dict[str, list[Version]]:
    data = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    out: dict[str, list[Version]] = {}
    for pkg in data.get("package", []):
        out.setdefault(pkg["name"], []).append(Version(pkg["version"]))
    return out


def test_torch_family_pinned_to_compatible_set():
    """torch 2.8.0 + torchaudio 2.8.0 + torchvision 0.23.x.

    0.29.x C++ ops are built for torch 2.9+ and fail at import with
    "operator torchvision::nms does not exist"; whisperx 3.8.x would drag a
    torch~=2.8 / huggingface-hub<1.0 cascade the overrides deliberately avoid.
    """
    lock = _locked_versions()
    assert all(v == Version("2.8.0") for v in lock["torch"])
    assert all(v == Version("2.8.0") for v in lock["torchaudio"])
    for v in lock["torchvision"]:
        assert v.major == 0 and v.minor == 23, f"torchvision {v} outside the 0.23.x boundary"


def test_ctranslate2_above_the_whisperx_pin():
    """whisperx 3.3.1 pins ctranslate2<4.5.0, but 4.4.x ships no cp313 wheels.

    The documented override resolves 4.5+ instead (API-compatible across 4.x),
    so `uv sync` works on Python 3.13+.
    """
    lock = _locked_versions()
    assert all(v >= Version("4.5") for v in lock["ctranslate2"])


def test_pyproject_declares_the_overrides_with_rationale():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    overrides = {o.split(">=")[0].split("==")[0].strip() for o in data["tool"]["uv"]["override-dependencies"]}
    assert {"ctranslate2", "torch", "torchaudio", "torchvision"} <= overrides
    # the rationale must live next to the pins, not in someone's head
    raw = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "torchvision::nms" in raw  # documents the 0.29.x failure mode
    assert "cp313" in raw  # documents why the whisperx ctranslate2 pin is bypassed
