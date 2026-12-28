"""Environment report: what this installation can actually do.

The GUI opens with this report and the CLI exposes it as `reelforge doctor`.
Every line answers one question: "will this feature work here, and if not, what
exactly is missing?" Without it, a missing FFmpeg or a missing ASR stack shows
up as a stack trace in the middle of a 20-minute job.

Nothing here imports an optional heavy dependency (torch, ctranslate2, pywebview)
at module import time: probing an environment must never be the reason the app
fails to start. Failures are collected as plain strings, not exceptions.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .build_info import get_build_info

OK = "ok"
MISSING = "missing"
DEGRADED = "degraded"
# Assets are absent but the feature can bootstrap them on first use (model
# auto-download). Present != tested: this is NOT a false "ok".
UNVERIFIED = "unverified"

# stage name -> (label, what the user must install when it is missing)
REQUIREMENTS = {
    "ffmpeg": ("FFmpeg (encode, probe, cut)", "install FFmpeg 6+ and put it on PATH"),
    "ffprobe": ("ffprobe (media inspection)", "ships with FFmpeg"),
    "libass": ("libass (burned-in subtitles)", "install an FFmpeg build with --enable-libass"),
    "asr": ("speech recognition", "pip install 'reelforge[asr]' (or [whisper])"),
    "align": ("word alignment", "pip install 'reelforge[align]'"),
    "diarize": ("speaker diarization", "pip install 'reelforge[diarize]'"),
    "clean": ("noise suppression", "pip install 'reelforge[clean]'"),
    "reframe": ("auto-reframe (YOLO)", "pip install 'reelforge[reframe]'"),
    "llm": ("LLM planning (optional)", "run Ollama/llama.cpp locally, or set OPENAI_API_KEY"),
    "tts": ("voice over (Ming TTS)",
            "set REELFORGE_TTS_URL or edit ~/.config/reelforge/tts.json "
            "(base_url of a served Ming model)"),
    "hyperframes": ("motion graphics render (HyperFrames)",
                   "install Node.js 20+ (HyperFrames resolves on demand via npx; "
                   "it also needs a Chrome/Chromium for frame rendering)"),
    "web": ("web UI server", "pip install 'reelforge[web]'"),
    "desktop": ("desktop window", "pip install 'reelforge[desktop]'"),
    "disk": ("disk space for renders", "free up space in the work directory"),
}


@dataclass
class Check:
    key: str
    status: str
    detail: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        return REQUIREMENTS.get(self.key, (self.key, ""))[0]

    @property
    def hint(self) -> str:
        return REQUIREMENTS.get(self.key, ("", ""))[1]

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "label": self.label,
            "status": self.status,
            "detail": self.detail,
            "hint": self.hint if self.status != OK else "",
            "extra": self.extra,
        }


def _module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _binary(name: str) -> str | None:
    """Resolve a binary with the *engine's* resolver, or None.

    This used to reimplement the search (bundled -> override -> PATH) and got
    it subtly wrong: `engine.ffmpeg._find` checks the override first and also
    looks in Homebrew's keg-only `ffmpeg-full` prefix, so on macOS the doctor
    card could report the PATH ffmpeg ("libass OK") while the renderer used a
    different build and every caption burn-in failed. One resolver, one answer.
    """
    from .engine.ffmpeg import FFError, _find  # local import: avoids a cycle

    try:
        return _find(name)
    except FFError:
        return None


def _run(cmd: list[str], *, timeout: float = 10.0) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, str(exc)


def check_ffmpeg() -> list[Check]:
    out: list[Check] = []
    exe = _binary("ffmpeg")
    if not exe:
        out.append(Check("ffmpeg", MISSING, "not found on PATH or next to the app"))
        out.append(Check("libass", MISSING, "FFmpeg is missing"))
        # ffprobe is reported regardless: `probe`/`render` need it directly and
        # a user who installs only ffmpeg should still see it listed.
        probe = _binary("ffprobe")
        out.append(Check("ffprobe", OK if probe else MISSING,
                         probe or "not found next to ffmpeg"))
        return out
    rc, text = _run([exe, "-hide_banner", "-filters"])
    filters = text if rc == 0 else ""
    version = ""
    rc2, vtext = _run([exe, "-hide_banner", "-version"])
    if rc2 == 0 and vtext:
        version = vtext.splitlines()[0].strip()
    out.append(
        Check(
            "ffmpeg",
            OK if rc == 0 else DEGRADED,
            version or "version unknown",
            {"path": exe, "filters_ok": rc == 0},
        )
    )
    has_ass = any(line.split()[1:2] == ["ass"] for line in filters.splitlines())
    out.append(
        Check(
            "libass",
            OK if has_ass else MISSING,
            "ass filter present" if has_ass else "this FFmpeg build has no 'ass' filter",
        )
    )
    probe = _binary("ffprobe")
    out.append(
        Check("ffprobe", OK if probe else MISSING, probe or "not found next to ffmpeg")
    )
    return out


def check_asr() -> list[Check]:
    out: list[Check] = []
    backends: list[str] = []
    if _module("faster_whisper"):
        backends.append("faster-whisper")
    if _module("whisperx"):
        backends.append("whisperx")
    if _module('onnx_asr') and _module('onnxruntime'):
        from .model_store import status

        if status()['installed']:
            backends.append('parakeet')
    if backends:
        out.append(Check("asr", OK, ", ".join(backends) + " available", {"backends": backends}))
    else:
        out.append(
            Check(
                "asr",
                MISSING,
                "no ASR backend importable; install reelforge[whisper]",
            )
        )
    # align: the forced aligner is Wav2Vec2Aligner (engine/alignment.py) —
    # it needs torch + transformers (CTC Viterbi over wav2vec2 emissions),
    # not torchaudio or any `ctc_forced_aligner` package (which never existed).
    align_parts = []
    for name, pip_name in (("torch", "torch"), ("transformers", "transformers"), ("soundfile", "soundfile")):
        if not _module(name):
            align_parts.append(pip_name)
    if align_parts:
        out.append(
            Check(
                "align",
                DEGRADED,
                f"no forced aligner ({' + '.join(align_parts)} missing); using ASR timestamps. "
                "Fix: pip install 'reelforge[align]'",
            )
        )
    else:
        model_cached = _hf_model_present("facebook/wav2vec2-base-960h")
        if model_cached:
            out.append(Check("align", OK, "Wav2Vec2 forced alignment (CTC Viterbi), model cached"))
        else:
            out.append(
                Check(
                    "align",
                    UNVERIFIED,
                    "Wav2Vec2 forced alignment (CTC Viterbi); model not cached — "
                    "auto-downloads on first use (~1.1 GB), unverified until then",
                )
            )
    # diarize: whisperx is importable, but the pyannote speaker model is
    # GATED on the Hugging Face hub — without a token it can never run.
    from .model_store import status as model_status

    if _module('onnx_asr') and _module('onnxruntime') and model_status('sortformer')['installed']:
        out.append(Check('diarize', OK, 'Local Sortformer v2.1 files present; up to four speakers, no token'))
    elif _module("whisperx"):
        if os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"):
            out.append(Check("diarize", OK, "whisperx + HF token (pyannote speaker-diarization-3.1)"))
        else:
            out.append(
                Check(
                    "diarize",
                    DEGRADED,
                    "whisperx installed, but no HF_TOKEN: the pyannote speaker model is "
                    "gated on the Hugging Face hub. Set HF_TOKEN (or HUGGINGFACE_TOKEN) "
                    "after accepting the pyannote/speaker-diarization-3.1 license.",
                )
            )
    else:
        out.append(
            Check("diarize", MISSING, "whisperx not importable. Fix: pip install 'reelforge[diarize]'")
        )
    # clean: DeepFilterNet via the `df` python API (not an external binary).
    # Package availability, model availability and usable inference are
    # DISTINCT facts (RF-04): an importable package with no locatable model
    # assets is UNVERIFIED, never a false "ok".
    from .local_pack import denoiser
    if (_module('df') and denoiser()) or _module("df.enhance"):
        if _df_models_present():
            out.append(Check("clean", OK, "DeepFilterNet (df.enhance), model assets present"))
        else:
            out.append(
                Check(
                    "clean",
                    UNVERIFIED,
                    "DeepFilterNet package importable, but no model assets locatable — "
                    "first use must fetch/cache them; unverified until then",
                )
            )
    else:
        out.append(
            Check("clean", MISSING, "DeepFilterNet not installed. Fix: pip install 'reelforge[clean]'")
        )
    # reframe: ultralytics import + weight presence (auto-download on first use).
    if _module("ultralytics"):
        from .engine import reframe  # local import: keeps startup cheap

        if reframe.yolo_weights_present():
            out.append(Check("reframe", OK, f"ultralytics (YOLO) + {reframe.DEFAULT_WEIGHTS_FILENAME}"))
        else:
            # Weights absent: the feature bootstraps on first use, but that is
            # NOT a tested operation — report UNVERIFIED, never a false "ok",
            # and never leak the private weights directory path (RF-04).
            out.append(
                Check(
                    "reframe",
                    UNVERIFIED,
                    f"ultralytics (YOLO); {reframe.DEFAULT_WEIGHTS_FILENAME} not cached — "
                    "auto-downloads on first use (~6 MB), unverified until then",
                )
            )
    else:
        out.append(
            Check("reframe", MISSING,
                  "ultralytics (YOLO) not installed. Fix: pip install 'reelforge[reframe]'")
        )
    return out


def _df_models_present() -> bool:
    """True when DeepFilterNet model assets are locatable (fast, offline).

    Mirrors the spec's split of readiness facts: the `df` package importing is
    NOT the same as its model weights being present. Searches the package
    directory for *.dfml (DeepFilterNet model files); defensive against both
    bundled-model and data-dir layouts.
    """
    from .local_pack import denoiser
    if denoiser():
        return True
    try:
        import df  # local import: optional heavy dep, never at module import
    except ImportError:
        return False
    pkg = Path(df.__file__).resolve().parent
    try:
        if any(pkg.rglob("*.dfml")):
            return True
        data = pkg.parent / "deepfilternet"
        return data.is_dir() and any(data.rglob("*.dfml"))
    except OSError:
        return False


def _hf_model_present(repo_id: str) -> bool:
    """True when a HF repo's weights are already in the local cache (fast,
    offline check — used to announce first-use cost up front; never a
    network call). Mirrors the Hugging Face snapshot layout."""
    from . import config  # local import: keeps startup cheap

    hub = config.default_hf_cache() / f"models--{repo_id.replace('/', '--')}"
    snaps = hub / "snapshots"
    return snaps.is_dir() and any(snaps.iterdir())


def check_llm() -> Check:
    """Report the configured/discovered local LLM without blocking on network."""
    from .config import FeatureSettings
    from .engine.llm import (
        LLM,
        LLMError,
        discover_providers,  # local import: keeps startup cheap
    )

    settings = FeatureSettings.from_env()
    if settings.llm_url:
        from .engine.llm import _endpoint_origin

        llm = LLM(
            llm_url=settings.llm_url,
            llm_secondary_url=settings.llm_secondary_url,
            timeout=0.4,
        )
        try:
            available = llm.available()
        except (LLMError, OSError, ValueError):
            available = False
        # providers are populated by the availability probe (_ensure_providers).
        detail = {"origins": [_endpoint_origin(p.base_url) for p in llm.providers],
                  "roles": {p.name: list(p.roles) for p in llm.providers}}
        if available:
            return Check("llm", OK, "configured LLM endpoint is available", detail)
        return Check("llm", MISSING, "configured LLM endpoint not reachable", detail)
    try:
        providers = discover_providers(timeout=0.4)
    except Exception as exc:  # noqa: BLE001 - a probe must never raise
        # No endpoint and no API key is the normal offline case, not an error.
        if os.environ.get("OPENAI_API_KEY"):
            return Check("llm", OK, "OPENAI_API_KEY is set")
        if os.environ.get("REELFORGE_LLM_URL"):
            return Check("llm", OK, "REELFORGE_LLM_URL is set", {"detail": str(exc)})
        return Check("llm", MISSING, "no local LLM answered (llama.cpp :8080, Ollama :11434)")
    if providers:
        names = ", ".join(sorted(p.name for p in providers))
        from .engine.llm import _endpoint_origin

        detail = {"providers": sorted(p.name for p in providers),
                  "origins": [_endpoint_origin(p.base_url) for p in providers],
                  "roles": {p.name: list(p.roles) for p in providers}}
        return Check("llm", OK, f"found {names}", detail)
    if os.environ.get("OPENAI_API_KEY"):
        return Check("llm", OK, "OPENAI_API_KEY is set")
    return Check("llm", MISSING, "no local endpoint answered (llama.cpp :8080, Ollama :11434)")


def check_tts() -> Check:
    """Report the voice-over (Ming TTS) endpoint without blocking on network.

    RF-14: discovery is not capability — an endpoint that answers
    ``/v1/models`` is reported as OpenAI-compatible with synthesis
    capability UNVERIFIED (no silent claim that audio can be produced),
    and a configured voice-cloning reference on a remote endpoint is
    reported as WITHHELD unless the owner authorized remote references.
    """
    import urllib.request

    from .engine.tts import load_tts_config
    from .engine.tts_transport import OPENAI_UNVERIFIED, is_loopback

    settings = load_tts_config()
    base = (settings.base_url or "").strip().rstrip("/")
    if not base:
        from .local_pack import bundled_ming, ming_installed, speech

        root = bundled_ming()
        if root is not None:
            if not ming_installed(root):
                return Check('tts', MISSING, 'Incomplete local Ming installation. Run Repair ReelForge.')
            child = speech.child
            running = child is not None and child.poll() is None and speech.connection is not None
            detail = 'running locally' if running else 'installed locally · starts on demand'
            return Check('tts', OK, f'Ming 3.0 · {detail}',
                         {'provider': 'ming-local', 'running': running})
        return Check("tts", MISSING, "no TTS endpoint configured")
    req = urllib.request.Request(
        base + "/v1/models",
        headers={"Authorization": f"Bearer {settings.api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            payload = json.loads(resp.read().decode("utf-8", "replace"))
        models = [m.get("id", "?") for m in payload.get("data", [])]
        if settings.ref_audio or settings.ref_text:
            if is_loopback(base) or settings.allow_remote_ref:
                clone = "cloning on"
            else:
                clone = "cloning withheld (remote endpoint not authorized)"
        else:
            clone = "default voice"
        shown = ", ".join(models[:3]) or "no models listed"
        return Check(
            "tts", OK, f"{base} ({shown}, {clone})",
            {"base_url": base, "models": models[:5], "provider": OPENAI_UNVERIFIED,
             "note": "audio capability unverified: /v1/models answers; "
                     "a bounded synthesis is required to verify"},
        )
    except Exception:  # noqa: BLE001 - a probe must never raise
        return Check("tts", MISSING, f"endpoint not reachable: {base}")


def check_hyperframes() -> Check:
    """Report the motion-graphics renderer without blocking on npm.

    HyperFrames resolves via `npx` (no local install), so the check is just
    "does npx exist" — the real render is what exercises Chrome, and that
    costs too much for a doctor run. ``motion.prerequisites`` probes
    ``npx hyperframes --version`` with a short budget and degrades softly.
    """
    from .engine import motion  # local import: keeps startup cheap

    try:
        ok, detail = motion.prerequisites(timeout=20.0)
    except Exception as exc:  # noqa: BLE001 - a probe must never raise
        return Check("hyperframes", MISSING, f"probe failed: {exc}")
    if ok:
        return Check("hyperframes", OK, detail)
    return Check("hyperframes", MISSING, detail)


def check_ui() -> list[Check]:
    out: list[Check] = []
    has_web = _module("fastapi") and _module("uvicorn")
    out.append(
        Check(
            "web",
            OK if has_web else MISSING,
            "fastapi + uvicorn" if has_web else "fastapi/uvicorn missing",
        )
    )
    has_view = _module("webview")
    out.append(
        Check(
            "desktop",
            OK if has_view else DEGRADED,
            "native window (pywebview)"
            if has_view
            else "no pywebview - opens in the browser instead",
        )
    )
    return out


def check_disk(work_dir: Path | None = None) -> Check:
    # Probe the directory the app will actually write to: for a packaged app
    # that is the per-user data dir, not the install directory.
    from . import config as _cfg

    target = Path(work_dir or _cfg.default_work_dir())
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        free = shutil.disk_usage(target).free / (1024**3)
    except OSError as exc:
        return Check("disk", MISSING, f"{target} is not writable: {exc}")
    status = OK if free >= 2.0 else DEGRADED
    return Check(
        "disk",
        status,
        f"{free:.1f} GiB free in {target}",
        {"path": str(target), "free_gb": round(free, 1)},
    )


def report(work_dir: Path | None = None) -> dict:
    """The full environment report, as JSON-friendly data."""
    from . import config as _cfg

    work_dir = work_dir or _cfg.default_work_dir()
    checks: list[Check] = []
    checks.extend(check_ffmpeg())
    checks.extend(check_asr())
    checks.append(check_llm())
    checks.append(check_tts())
    checks.append(check_hyperframes())
    checks.extend(check_ui())
    checks.append(check_disk(work_dir))

    blocking = [c for c in checks if c.status == MISSING and c.key in {"ffmpeg", "ffprobe", "asr"}]
    _status_map = {c.key: c.status for c in checks}
    _wf_deps: dict[str, list[str]] = {
        "forge": ["ffmpeg", "ffprobe", "libass", "asr", "disk", "llm"],
        "motion_plan": ["llm", "disk"],
        "motion_render": ["llm", "disk", "ffmpeg", "ffprobe", "hyperframes", "tts"],
    }
    workflows: dict[str, dict] = {}
    for _wf_name, _wf_keys in _wf_deps.items():
        _blocking = [k for k in _wf_keys if _status_map.get(k, MISSING) == MISSING]
        workflows[_wf_name] = {
            "ready": not _blocking,
            "missing": _blocking,
            "degraded": [k for k in _wf_keys if _status_map.get(k) == DEGRADED],
        }
    from .engine import network as _net

    return {
        "ready": not blocking,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "checks": [c.as_dict() for c in checks],
        "blocking": [c.key for c in blocking],
        "build": get_build_info(),
        "workflows": workflows,
        "network_mode": _net.current_mode().value,
    }



def preflight(work_dir: Path | None = None) -> dict:
    """RF-19: mode-aware readiness gate — what a run needs BEFORE synthesis.

    Combines the doctor report with the runtime-download inventory. In
    strict-offline / approved-lan mode every unprovisioned first-use download
    that the pipeline would hit is a BLOCKING gap (the run would otherwise
    fail at synthesis/render time); in external mode the inventory is
    informational. ffmpeg/ffprobe/asr stay blocking per the doctor report.
    """
    from . import config as _cfg
    from .engine import network as _net

    data = report(work_dir)
    mode = _net.current_mode()
    hf_cache = str(_cfg.default_hf_cache())

    items: list[dict] = []

    def _item(key: str, what: str, provisioned: bool, remedy: str, *, blocking: bool) -> None:
        blocked = blocking and _net.gate_blocks(mode, provisioned)
        items.append({
            "key": key, "what": what, "provisioned": bool(provisioned),
            "blocked": blocked, "remedy": remedy if not provisioned else "",
        })

    # ASR weights — core to every forge run (transcription), so blocking.
    asr_repo = f'Systran/faster-whisper-{_cfg.DEFAULT_ASR_MODEL}'
    _item("asr-model",
          f"ASR model {asr_repo}",
          _hf_model_present(asr_repo),
          f"provision while online: `hf download {asr_repo} --cache-dir {hf_cache}` "
          f"(or set REELFORGE_HF_CACHE to a provisioned cache)",
          blocking=True)
    # Alignment weights — degrade to ASR timestamps when absent, so warning.
    _item("align-model",
          "forced-alignment model facebook/wav2vec2-base-960h",
          _hf_model_present("facebook/wav2vec2-base-960h"),
          "provision while online: `hf download facebook/wav2vec2-base-960h --cache-dir "
          f"{hf_cache}` (absent = timestamps come from ASR, not fatal)",
          blocking=False)
    # Diarization — opt-in, gated model, warning.
    _item("diarize-model",
          "pyannote speaker-diarization-3.1 (gated)",
          _hf_model_present("pyannote/speaker-diarization-3.1"),
          "accept the license on huggingface.co, set HF_TOKEN, provision while online "
          "(opt-in feature — absent = no speaker turns)",
          blocking=False)
    # YOLO reframe weights — degrade to static centre crop, warning.
    from .engine import reframe as _reframe

    weights = _reframe.default_weights_path()
    _item("yolo-weights",
          f"YOLO reframe weights ({_reframe.DEFAULT_WEIGHTS_FILENAME}, ~6 MB)",
          Path(weights).is_file(),
          f"download {_reframe.YOLO_WEIGHTS_URL} to {weights} while online, or run once "
          "with REELFORGE_NETWORK_MODE=external (absent = static centre crop)",
          blocking=False)
    # HyperFrames npm package — needed only for motion renders, warning.
    from .engine import motion as _motion

    _item("hyperframes",
          "HyperFrames npm package (motion render)",
          _motion._hyperframes_provisioned(),
          "provision once while online: `npx --yes hyperframes --version` (absent = motion "
          "render unavailable; ASS captions still work)",
          blocking=False)

    endpoints = {k: _net.classify_endpoint(v) for k, v in _net.configured_endpoints().items()}

    extra_blocking = list(data["blocking"]) + [i["key"] for i in items if i["blocked"]]
    return {
        "mode": mode.value,
        "mode_pinned": bool(os.environ.get(_net.MODE_ENV, "").strip()),
        "downloads": items,
        "endpoints": endpoints,
        "doctor": data,
        "blocking": sorted(set(extra_blocking)),
        "ready": not extra_blocking,
    }


def format_preflight(data: dict) -> str:
    """Human-readable `reelforge preflight` output (ASCII only)."""
    lines = [
        f"ReelForge preflight - network mode: {data['mode']}"
        + ("  [pinned]" if data["mode_pinned"] else "  [derived from current settings]"),
        "",
        "Runtime downloads (only external mode may fetch; everything else must be provisioned):",
    ]
    icon = {True: "OK  ", False: "MISS"}
    for i in data["downloads"]:
        mark = icon[i["provisioned"]]
        flag = "  [BLOCKS RUN IN THIS MODE]" if i["blocked"] else ""
        lines.append(f" [{mark}] {i['what']}{flag}")
        if not i["provisioned"]:
            lines.append(f"     -> {i['remedy']}")
    lines.append("")
    lines.append("Configured endpoints (classified without DNS):")
    for name, kind in data["endpoints"].items():
        lines.append(f" - {name}: {kind}")
    lines.append("")
    doc = data["doctor"]
    if doc["blocking"]:
        lines.append(f"Doctor blocking checks: {', '.join(doc['blocking'])}")
    if data["ready"]:
        lines.append("READY - no blocking gaps for this network mode.")
    else:
        lines.append(f"NOT READY - blocking: {', '.join(data['blocking'])}")
    return "\n".join(lines)


def format_report(data: dict) -> str:
    """Human-readable `reelforge doctor` output."""
    lines = [
        f"ReelForge environment ({data['python']} on {data['platform']})"
        + ("  [packaged build]" if data.get("frozen") else ""),
        "",
    ]
    _bld = data.get("build")
    if isinstance(_bld, dict) and _bld.get("build_id"):
        lines.insert(1, f"Build: {_bld['build_id']}")
        lines.insert(2, "")
    # ASCII only: the Windows console defaults to cp1252 and dies on ticks.
    icon = {OK: "OK  ", MISSING: "MISS", DEGRADED: "WARN", UNVERIFIED: "UNVT"}
    for c in data["checks"]:
        lines.append(f" [{icon.get(c['status'], '??')}] {c['label']:<32} {c['detail']}")
        if c.get("hint"):
            lines.append(f"     -> {c['hint']}")
    lines.append("")
    if data["ready"]:
        lines.append("Ready to edit. Missing optional rows only disable those features.")
    else:
        lines.append(f"Not ready - blocking: {', '.join(data['blocking'])}")
    return "\n".join(lines)


if __name__ == "__main__":  # pragma: no cover - manual use
    print(format_report(report()))
    print(json.dumps(report(), indent=2))
