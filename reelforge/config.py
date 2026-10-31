"""Central configuration for ReelForge.

Precedence everywhere: CLI arguments > environment variables > user
config file (~/.config/reelforge) > built-in defaults.

Machine-specific endpoints (local LLM servers, ASR device) live here,
never in engine code. Importing this module is side-effect free.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

USER_CONFIG_DIR = Path("~/.config/reelforge").expanduser()
USER_CONFIG_PATH = USER_CONFIG_DIR / "llm.json"

# Default speech-to-text model (Transformers backend). Weights are never
# bundled; they resolve from the local Hugging Face cache or are downloaded
# on first use.
DEFAULT_ASR_MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"

# Tried in order; the first that answers /v1/models wins for the session.
# `timeout` is per-provider: hermes runs a whole agent turn (it plans, calls
# tools, then answers), so it needs minutes where a raw llama.cpp endpoint
# needs seconds.
DEFAULT_LLM_PROVIDERS: tuple[dict, ...] = (
    {"name": "hermes", "base_url": "http://127.0.0.1:8642/v1", "model": "hermes-agent", "timeout": 900.0},
    {"name": "llamacpp", "base_url": "http://100.74.63.75:8000/v1", "model": None, "timeout": 240.0},
    {"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": None, "timeout": 300.0},
)


# --------------------------------------------------------------------------
# paths
# --------------------------------------------------------------------------
def default_work_dir() -> Path:
    """$REELFORGE_WORK, else CWD/work."""
    env = os.environ.get("REELFORGE_WORK")
    return Path(env).expanduser() if env else Path.cwd() / "work"


def default_hf_cache() -> Path:
    env = os.environ.get("REELFORGE_HF_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "huggingface" / "hub"


# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LlmSettings:
    """User-config-file layer for LLM providers.

    Per-provider overrides: {"hermes": {"base_url": ..., "api_key": ...,
    "model": ..., "timeout": ...}, ...}
    """

    overrides: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "LlmSettings":
        if USER_CONFIG_PATH.is_file():
            try:
                data = json.loads(USER_CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return cls(overrides={str(k): v for k, v in data.items() if isinstance(v, dict)})
            except (json.JSONDecodeError, OSError):
                pass
        return cls(overrides={})


def llm_env_override() -> dict | None:
    """$REELFORGE_LLM_URL endpoint, inserted ahead of every built-in."""
    url = os.environ.get("REELFORGE_LLM_URL")
    if not url:
        return None
    return {
        "name": "env",
        "base_url": url,
        "api_key": os.environ.get("REELFORGE_LLM_KEY"),
        "model": os.environ.get("REELFORGE_LLM_MODEL"),
        "timeout": 240.0,
    }


def llm_providers() -> list[dict]:
    """Built-in providers merged with the user config file, then the env
    override (highest precedence of the file-based layers). CLI-level
    selection happens on top of this, in the engine."""
    overrides = LlmSettings.load().overrides
    out: list[dict] = []
    for spec in DEFAULT_LLM_PROVIDERS:
        ov = overrides.get(spec["name"]) or {}
        out.append(
            {
                "name": spec["name"],
                "base_url": ov.get("base_url") or spec["base_url"],
                "api_key": ov.get("api_key"),
                "model": ov.get("model") or spec["model"],
                "timeout": ov.get("timeout") or spec.get("timeout"),
            }
        )
    if env := llm_env_override():
        out.insert(0, env)
    return out


# --------------------------------------------------------------------------
# ASR
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AsrSettings:
    model: str = DEFAULT_ASR_MODEL
    base_url: str | None = None      # vLLM / OpenAI-compatible endpoint (overrides HF)
    device: str | None = None        # cpu | cuda | mps | auto
    dtype: str | None = None         # float32 | float16 | bfloat16
    hf_cache: Path = field(default_factory=default_hf_cache)

    @classmethod
    def from_env(cls) -> "AsrSettings":
        return cls(
            model=os.environ.get("REELFORGE_ASR") or DEFAULT_ASR_MODEL,
            base_url=os.environ.get("REELFORGE_ASR_URL") or None,
            device=os.environ.get("REELFORGE_ASR_DEVICE") or None,
            dtype=os.environ.get("REELFORGE_ASR_DTYPE") or None,
            hf_cache=default_hf_cache(),
        )


def asr_quiet() -> bool:
    return bool(os.environ.get("REELFORGE_QUIET"))


# --------------------------------------------------------------------------
# platform
# --------------------------------------------------------------------------
def platform_info() -> dict:
    """OS / arch / python / FFmpeg / GPU hints for diagnostics."""
    info = {
        "os": platform.system(),
        "os_release": platform.platform(),
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
    }
    try:  # GPU is optional information, never a hard requirement
        import ctypes

        try:
            ctypes.CDLL("nvcuda.dll")
            info["gpu"] = "cuda (driver present)"
        except OSError:
            try:
                ctypes.CDLL("libcuda.dylib")
                info["gpu"] = "cuda (driver present)"
            except OSError:
                info["gpu"] = None if sys.platform == "win32" else "none detected"
    except Exception:
        info["gpu"] = "unknown"
    return info
