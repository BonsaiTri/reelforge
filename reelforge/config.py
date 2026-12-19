"""Central configuration for ReelForge.

Precedence everywhere: CLI arguments > environment variables > user
settings (settings.json in the user data dir; ~/.config/reelforge/llm.json
for the LLM endpoint) > built-in defaults.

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
def user_data_dir() -> Path:
    """Per-user writable directory for work dirs, caches and logs.

    A packaged app is installed under Program Files / /usr/lib, where the
    process usually cannot write, so `CWD/work` is wrong exactly where it
    matters most.
    """
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "ReelForge"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ReelForge"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "reelforge"


def default_work_dir() -> Path:
    """$REELFORGE_WORK, else <user data>/work for a frozen app, else CWD/work."""
    env = os.environ.get("REELFORGE_WORK")
    if env:
        return Path(env).expanduser()
    if getattr(sys, "frozen", False) or os.environ.get("REELFORGE_HOME"):
        return Path(os.environ.get("REELFORGE_HOME") or user_data_dir()) / "work"
    return Path.cwd() / "work"


def default_hf_cache() -> Path:
    env = os.environ.get("REELFORGE_HF_CACHE")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "huggingface" / "hub"


# --------------------------------------------------------------------------
# LLM
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class LlmSettings:
    """User-config-file layer for LLM providers.

    Legacy shape: {"hermes": {"base_url": ..., "api_key": ..., "model": ...,
    "timeout": ...}, ...} — per-name overrides of the built-ins.

    RF-11 shape (additive): {"providers": [{"name": "local-a",
    "base_url": ..., "model": ..., "roles": [...], "max_concurrency": N},
    ...], "routing_mode": ..., "allow_cloud_fallback": ...}. The providers list
    is the owner's explicit configuration; it takes precedence over the
    built-in auto-discovery list but never over $REELFORGE_LLM_URL.
    """

    overrides: dict = field(default_factory=dict)
    providers: list = field(default_factory=list)
    routing_mode: str = ""
    allow_cloud_fallback: bool | None = None
    generation_failover: str = ""

    @classmethod
    def load(cls) -> LlmSettings:
        if USER_CONFIG_PATH.is_file():
            try:
                data = json.loads(USER_CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    overrides = {str(k): v for k, v in data.items()
                                 if isinstance(v, dict) and k != "providers"}
                    providers = data.get("providers")
                    if not isinstance(providers, list):
                        providers = []
                    mode = data.get("routing_mode")
                    cloud = data.get("allow_cloud_fallback")
                    failover = data.get("generation_failover")
                    return cls(
                        overrides=overrides,
                        providers=[p for p in providers if isinstance(p, dict)],
                        routing_mode=str(mode) if isinstance(mode, str) else "",
                        allow_cloud_fallback=bool(cloud) if isinstance(cloud, bool) else None,
                        generation_failover=str(failover) if isinstance(failover, str) else "",
                    )
            except (json.JSONDecodeError, OSError):
                pass
        return cls(overrides={}, providers=[])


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


def _llm_allow_cloud(settings: LlmSettings) -> bool:
    """RF-11: cloud fallback is explicit-only. $REELFORGE_ALLOW_CLOUD_FALLBACK
    overrides the llm.json `allow_cloud_fallback` value; default is False."""
    env = os.environ.get("REELFORGE_ALLOW_CLOUD_FALLBACK")
    if env is not None and env.strip():
        return env.strip().lower() in {"1", "true", "yes", "on"}
    if settings.allow_cloud_fallback is not None:
        return bool(settings.allow_cloud_fallback)
    return False


def llm_providers() -> list[dict]:
    """Built-in providers merged with the user config file, then the env
    override (highest precedence of the file-based layers). CLI-level
    selection happens on top of this, in the engine.

    RF-11 precedence: env override > owner `providers` list from llm.json >
    built-ins with per-name overrides. Owner-list entries may carry `roles`
    and `max_concurrency`; legacy override dicts keep working unchanged.
    """
    settings = LlmSettings.load()
    overrides = settings.overrides
    out: list[dict] = []
    for spec in settings.providers:
        entry = {
            "name": str(spec.get("name") or spec.get("id") or "owner"),
            "base_url": spec.get("base_url"),
            "api_key": spec.get("api_key"),
            "model": spec.get("model"),
            "timeout": spec.get("timeout"),
        }
        roles = spec.get("roles")
        if isinstance(roles, (list, tuple)) and roles:
            entry["roles"] = tuple(str(r) for r in roles)
        cap = spec.get("max_concurrency")
        if isinstance(cap, int) and cap > 0:
            entry["max_concurrency"] = cap
        caps = spec.get("capabilities")
        if isinstance(caps, dict):
            # RF-12: owner-declared provider capabilities (e.g. structured_output)
            entry["capabilities"] = {str(k): bool(v) for k, v in caps.items()}
        ctx = spec.get("context_tokens")
        if isinstance(ctx, int) and ctx > 0:
            # RF-13: owner-declared context capacity; treated as an assumption
            # (larger safety margin) unless a live probe reports the real value.
            entry["context_tokens"] = ctx
        if entry["base_url"]:
            out.append(entry)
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


# Fixed probe precedence (plan rev-18 §3.1). Discovery is lazy: nothing is
# contacted until the first LLM call.
DISCOVERY_ENDPOINTS: tuple[dict, ...] = (
    {"name": "llamacpp", "base_url": "http://127.0.0.1:8080/v1", "timeout": 240.0},
    {"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "timeout": 300.0},
    {"name": "vllm", "base_url": "http://127.0.0.1:8000/v1", "timeout": 240.0},
    {"name": "lmstudio", "base_url": "http://127.0.0.1:1234/v1", "timeout": 240.0},
)
DISCOVERY_TTL_SECONDS = 3600.0

# Cloud fallbacks, only consulted when nothing local answers.
CLOUD_PROVIDERS = {
    "openai": {"base_url": "https://api.openai.com/v1", "env": "OPENAI_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "env": "OPENROUTER_API_KEY"},
}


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
    def from_env(cls) -> AsrSettings:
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
# runtime feature settings (plan rev-18 §3.2)
# --------------------------------------------------------------------------
ASR_QUALITIES = ("high", "balanced", "fast")
# "auto" lets the engine pick the first backend that can run here.
ASR_BACKENDS = ("auto", "voxtral", "faster-whisper", "whisperx")
SUBTITLE_ENGINES = ("ass", "hyperframes")
ALIGNMENT_PRECISIONS = ("auto", "fine", "coarse")
DIARIZATION_ENGINES = ("whisperx", "pyannote", "none")


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


USER_SETTINGS_FILENAME = "settings.json"


def user_settings_path() -> Path:
    """Persistent user settings written by ``reelforge config set``."""
    return user_data_dir() / USER_SETTINGS_FILENAME


def load_user_settings() -> dict:
    """Read the user settings file; tolerate a missing or corrupt file."""
    path = user_settings_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_user_settings(values: dict) -> Path:
    """Merge ``values`` into the user settings file and return its path."""
    path = user_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current = load_user_settings()
    current.update(values)
    path.write_text(json.dumps(current, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class FeatureSettings:
    """Everything the flag-gated extensions read, resolved once per run.

    Resolution layering: built-in defaults < user settings file
    (settings.json) < environment variables.
    """

    asr_backend: str = "auto"
    asr_quality: str = "balanced"
    subtitle_engine: str = "ass"
    alignment_precision: str = "auto"
    clean_audio: bool = False
    diarize: bool = False
    diarization_engine: str = "whisperx"
    auto_reframe: bool = False
    hyperframes_cli: str = "npx hyperframes"
    # auto-reframe detection knobs (defaults match engine/reframe.py)
    reframe_stride: int = 15
    reframe_confidence: float = 0.25
    reframe_model: str | None = None
    # Explicit LLM endpoint (--llm / $REELFORGE_LLM_URL), carried as a first-class
    # setting instead of mutating the process environment.
    llm_url: str | None = None
    llm_secondary_url: str | None = None
    llm_stream: bool = False
    # RF-11 routing policy. "primary_only" keeps the legacy single/secondary
    # behaviour; "primary_with_compatible_secondary" lets an explicitly
    # configured secondary serve its roles (review/repair/overflow). Cloud
    # fallback is explicit-only: without it, OPENAI_API_KEY/OPENROUTER_API_KEY
    # are never consulted. generation_failover stays opt_in: no automatic
    # destination switch mid-generation (RF-12 governs recovery).
    llm_routing_mode: str = "primary_only"
    llm_allow_cloud_fallback: bool = False
    llm_generation_failover: str = "off"
    # RF-08 render encoder: "software" (libx264, default), "auto" (first
    # probed-working hardware candidate in platform order), or an explicit
    # hardware encoder name. Hardware candidates are validated by an actual
    # probe encode, never by listing alone.
    encoder_mode: str = "software"
    encoder_hw_fallback: bool = False
    # RF-09 resource scheduler: per-class concurrency limits (0/None keeps the
    # engine default), bounded queue size, and a process-memory ceiling in MiB
    # (0 = disabled). See engine/scheduler.py DEFAULT_LIMITS.
    sched_cpu: int | None = None
    sched_asr: int | None = None
    sched_align: int | None = None
    sched_llm: int | None = None
    sched_tts: int | None = None
    sched_render: int | None = None
    sched_encoder: int | None = None
    sched_io: int | None = None
    sched_queue_limit: int = 16
    sched_memory_ceiling_mb: int = 0
    # RF-09 cache retention: eviction only runs under an owner-set policy.
    # None = retention off. free_floor_bytes guards against filling the disk;
    # retention_days ages out entries before they are evictable.
    cache_max_bytes: int | None = 8 * (1 << 30)
    cache_free_floor_bytes: int | None = 2 * (1 << 30)
    cache_retention_days: int | None = 30
    # RF-15 editorial QA: advisory review after the technical QA gate. The
    # review never flips ship/no-ship; repair is opt-in and bounded.
    editorial_review: bool = True
    repair_enabled: bool = False
    repair_attempts: int = 1
    repair_budget_s: float = 300.0

    def scheduler_limits(self) -> dict[str, int]:
        """Non-None per-class scheduler limits (engine defaults fill gaps)."""
        from .engine.scheduler import DEFAULT_LIMITS

        out = dict(DEFAULT_LIMITS)
        for name in DEFAULT_LIMITS:
            value = getattr(self, f"sched_{name}", None)
            if value is not None:
                out[name] = int(value)
        return out

    @classmethod
    def from_env(cls) -> FeatureSettings:
        """Layered resolution: built-in defaults < user settings file < env."""
        user = load_user_settings()

        def raw(field: str, env: str | None = None):
            """First non-empty source: environment variable, then user file."""
            if env is not None:
                value = os.environ.get(env)
                if value is not None and value.strip():
                    return value
            value = user.get(field)
            if value is None:
                return None
            if isinstance(value, str) and not value.strip():
                return None
            return value

        def text(field: str, env: str | None, default: str) -> str:
            value = raw(field, env)
            return default if value is None else str(value)

        def choice(field: str, env: str | None, default: str, valid: tuple) -> str:
            value = text(field, env, default).lower()
            return value if value in valid else default

        def boolean(field: str, env: str | None) -> bool:
            value = raw(field, env)
            if value is None:
                return False
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {"1", "true", "yes", "on"}

        def bool_default(field: str, env: str | None, default: bool) -> bool:
            value = raw(field, env)
            if value is None:
                return default
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {"1", "true", "yes", "on"}

        def number(field: str, default, caster, env: str | None = None):
            try:
                return caster(raw(field, env))
            except (TypeError, ValueError):
                return default

        def optional_int(field: str, env: str | None, default):
            value = raw(field, env)
            if value is None:
                return default
            try:
                return int(value)
            except (TypeError, ValueError):
                return default

        # Legacy alias env only; the file value is handled by boolean() above.
        diar = (os.environ.get("REELFORGE_DIARIZATION_ENABLED") or "").strip().lower()
        # Lazy import: keeps `reelforge --help` (cli.py -> config) free of any
        # engine-module import cost, and avoids import-order coupling.
        from .engine.encoders import ENCODER_MODES
        return cls(
            asr_backend=choice("asr_backend", "REELFORGE_ASR_BACKEND", "auto", ASR_BACKENDS),
            asr_quality=choice("asr_quality", "REELFORGE_ASR_QUALITY", "balanced", ASR_QUALITIES),
            subtitle_engine=choice("subtitle_engine", "REELFORGE_SUBTITLE_ENGINE", "ass", SUBTITLE_ENGINES),
            alignment_precision=choice(
                "alignment_precision", "REELFORGE_ALIGNMENT_PRECISION", "auto", ALIGNMENT_PRECISIONS
            ),
            clean_audio=boolean("clean_audio", "REELFORGE_AUDIO_CLEAN"),
            diarize=boolean("diarize", "REELFORGE_DIARIZATION") or diar in {"1", "true", "yes", "on"},
            diarization_engine=text("diarization_engine", "REELFORGE_DIARIZATION_ENGINE", "whisperx").lower(),
            auto_reframe=boolean("auto_reframe", "REELFORGE_AUTO_REFRAME"),
            hyperframes_cli=text("hyperframes_cli", "HYPERFRAMES_CLI_PATH", "npx hyperframes"),
            reframe_stride=number("reframe_stride", 15, int),
            reframe_confidence=number("reframe_confidence", 0.25, float),
            reframe_model=text("reframe_model", "REELFORGE_REFRAME_MODEL", "") or None,
            llm_url=text("llm_url", "REELFORGE_LLM_URL", "") or None,
            llm_secondary_url=text("llm_secondary_url", "REELFORGE_LLM_SECONDARY_URL", "") or None,
            llm_stream=boolean("llm_stream", "REELFORGE_LLM_STREAM"),
            llm_routing_mode=choice("llm_routing_mode", "REELFORGE_LLM_ROUTING_MODE",
                                    "primary_only", ("primary_only", "primary_with_compatible_secondary")),
            llm_allow_cloud_fallback=_llm_allow_cloud(LlmSettings.load()),
            llm_generation_failover=choice("llm_generation_failover", "REELFORGE_LLM_GENERATION_FAILOVER",
                                           "off", ("off", "opt_in")),
            encoder_mode=choice("encoder_mode", "REELFORGE_ENCODER_MODE", "software", ENCODER_MODES),
            encoder_hw_fallback=boolean("encoder_hw_fallback", "REELFORGE_ENCODER_HW_FALLBACK"),
            sched_cpu=optional_int("sched_cpu", "REELFORGE_SCHED_CPU", None),
            sched_asr=optional_int("sched_asr", "REELFORGE_SCHED_ASR", None),
            sched_align=optional_int("sched_align", "REELFORGE_SCHED_ALIGN", None),
            sched_llm=optional_int("sched_llm", "REELFORGE_SCHED_LLM", None),
            sched_tts=optional_int("sched_tts", "REELFORGE_SCHED_TTS", None),
            sched_render=optional_int("sched_render", "REELFORGE_SCHED_RENDER", None),
            sched_encoder=optional_int("sched_encoder", "REELFORGE_SCHED_ENCODER", None),
            sched_io=optional_int("sched_io", "REELFORGE_SCHED_IO", None),
            sched_queue_limit=number("sched_queue_limit", 16, int, "REELFORGE_SCHED_QUEUE_LIMIT"),
            sched_memory_ceiling_mb=number(
                "sched_memory_ceiling_mb", 0, int, "REELFORGE_SCHED_MEMORY_CEILING_MB"
            ),
            cache_max_bytes=optional_int("cache_max_bytes", "REELFORGE_CACHE_MAX_BYTES", 8 * (1 << 30)),
            cache_free_floor_bytes=optional_int(
                "cache_free_floor_bytes", "REELFORGE_CACHE_FREE_FLOOR_BYTES", 2 * (1 << 30)
            ),
            cache_retention_days=optional_int("cache_retention_days", "REELFORGE_CACHE_RETENTION_DAYS", 30),
            editorial_review=bool_default("editorial_review", "REELFORGE_EDITORIAL_REVIEW", True),
            repair_enabled=boolean("repair_enabled", "REELFORGE_REPAIR"),
            repair_attempts=number("repair_attempts", 1, int, "REELFORGE_REPAIR_ATTEMPTS"),
            repair_budget_s=number("repair_budget_s", 300.0, float, "REELFORGE_REPAIR_BUDGET_S"),
        )

    def needs_fine_alignment(self) -> bool:
        """Should the wav2vec2 CTC pass run?

        `fine` asks for it unconditionally, `coarse` forbids it, and `auto`
        (the default) runs it only where the 50-150 ms ASR drift is visible:
        HyperFrames kinetic overlays or archival-quality transcription.
        """
        if self.alignment_precision == "fine":
            return True
        if self.alignment_precision == "coarse":
            return False
        return self.subtitle_engine == "hyperframes" or self.asr_quality == "high"


def asset_dir() -> Path | None:
    """$REELFORGE_ASSET_DIR — the local meme/SFX library root."""
    raw = os.environ.get("REELFORGE_ASSET_DIR")
    return Path(raw).expanduser() if raw else None


def asset_fetch_enabled() -> bool:
    """Remote yt-dlp asset fetching is strictly opt-in."""
    return _env_bool("REELFORGE_ASSET_FETCH")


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
