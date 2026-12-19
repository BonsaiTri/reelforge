"""RF-08 — hardware encoder selection with verified capability probing.

Rules this module enforces (spec RF-08):

* An encoder LISTING is not a capability test. Every hardware candidate is
  validated by an actual short encode before it may be selected.
* Selection modes: ``software`` (libx264, the historical default), ``auto``
  (first probed-working hardware candidate in a deterministic platform order,
  bounded software fallback when none works), or an explicit hardware encoder
  name (clear readable failure when it does not work, unless the user
  configured ``encoder_hw_fallback``).
* Software CRF is never blindly passed to a hardware encoder: every encoder
  has an explicit rate-control mapping, and hardware mappings are flagged
  ``approximate`` — quality equivalence is a documented approximation, and
  the QA gates validate the actual encoded output regardless of encoder.
* Probe results are cached keyed by the ffmpeg binary's stat fingerprint, so
  a driver/ffmpeg change invalidates them and an unchanged machine does not
  re-probe on every render.
"""

from __future__ import annotations

import json
import platform
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ffmpeg as ff
from .cache import Cache

#: Probe result schema version — bump when probe semantics change.
PROBE_SCHEMA_VERSION = 1

#: Hard cap on a single capability probe encode (seconds). Hardware init can
#: hang on a broken driver; the bound keeps `auto` mode from stalling a render.
PROBE_TIMEOUT_S = 30.0

SOFTWARE_ENCODER = "libx264"

#: Explicitly selectable hardware encoders (h264 output, mp4 container — the
#: compatibility surface the rest of the pipeline already produces).
HARDWARE_ENCODERS = (
    "h264_nvenc",
    "h264_amf",
    "h264_qsv",
    "h264_videotoolbox",
    "h264_vaapi",
)

#: Candidate order per platform. Deterministic: first probed-working wins, so
#: the same machine always selects the same encoder.
_WIN_CANDIDATES = ("h264_nvenc", "h264_amf", "h264_qsv")
_LINUX_CANDIDATES = ("h264_vaapi", "h264_nvenc", "h264_qsv", "h264_amf")
_MAC_CANDIDATES = ("h264_videotoolbox",)

#: Every valid `encoder_mode` value — config validation and the CLI choices
#: both derive from this single source of truth.
ENCODER_MODES = (SOFTWARE_ENCODER, "auto") + HARDWARE_ENCODERS


def candidates_for_platform(os_name: str | None = None) -> tuple[str, ...]:
    name = (os_name or platform.system()).lower()
    if "windows" in name:
        return _WIN_CANDIDATES
    if "darwin" in name:
        return _MAC_CANDIDATES
    return _LINUX_CANDIDATES


class EncoderUnavailableError(RuntimeError):
    """An explicitly requested hardware encoder cannot be used on this machine.

    The message is user-facing: it must say WHICH encoder failed and WHY, not
    surface a raw ffmpeg stderr fragment.
    """


@dataclass(frozen=True)
class EncoderChoice:
    """The resolved encoder for one render, with the reason it was chosen."""

    name: str
    kind: str  # "software" | "hardware"
    reason: str
    approximate_quality: bool = False
    probe: dict | None = field(default=None, compare=False)

    @property
    def is_hardware(self) -> bool:
        return self.kind == "hardware"


# --------------------------------------------------------------- capability

def available_encoders(*, cancel_event=None) -> frozenset[str]:
    """Encoder NAMES this ffmpeg build lists. Listing alone proves nothing —
    `probe_encoder` is the capability test."""
    proc = ff.run(
        [ff.ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-encoders"],
        timeout=PROBE_TIMEOUT_S,
        cancel_event=cancel_event,
    )
    names: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        # Lines look like:  V..... h264_nvenc  NVIDIA NVENC H.264 encoder ...
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(("V", "A", "S")):
            names.add(parts[1])
    return frozenset(names)


def probe_encoder(name: str, *, cancel_event=None) -> dict:
    """ACTUAL short encode through `name` using its REAL rate-control mapping
    (neutral crf=23, preset=veryfast) at 256x144 — small enough to be fast,
    large enough for every encoder (128x72 is below NVENC's minimum frame
    dimension and would falsely fail a working encoder).

    Returns {ok, seconds, rc, detail}. Never raises for a failing encoder —
    a broken driver is data, not an exception. FFCancelled propagates.
    """
    choice = EncoderChoice(name, "hardware", "capability probe")
    rc_args = encode_args(choice, crf=23, preset="veryfast")
    with tempfile.TemporaryDirectory(prefix="rf-encprobe-") as td:
        out = Path(td) / "probe.mp4"
        args = [
            ff.ffmpeg_bin(),
            "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=256x144:rate=15:duration=1",
            "-an", *rc_args, "-y", str(out),
        ]
        t0 = time.monotonic()
        try:
            proc = ff.run(args, timeout=PROBE_TIMEOUT_S, cancel_event=cancel_event)
        except ff.FFCancelled:
            raise
        except Exception as exc:  # timeout, spawn failure — encoder is unusable
            return {"ok": False, "seconds": round(time.monotonic() - t0, 3),
                    "rc": None, "detail": f"{type(exc).__name__}: {exc}"[:300]}
        seconds = round(time.monotonic() - t0, 3)
        ok = proc.returncode == 0 and out.is_file() and out.stat().st_size > 0
        detail = "" if ok else (proc.stderr or "").strip()[-300:]
        return {"ok": ok, "seconds": seconds, "rc": proc.returncode,
                "detail": detail}


def probe_cached(cache: Cache, name: str, *, cancel_event=None) -> dict:
    """`probe_encoder` with a cache entry keyed by the ffmpeg binary's stat
    fingerprint — driver/build changes invalidate, stable machines reuse."""
    bin_fp = cache.fingerprint(ff.ffmpeg_bin())
    d = cache.dir_for(
        "encoder-probe",
        {"bin": bin_fp, "name": name, "v": PROBE_SCHEMA_VERSION},
    )
    entry = d / "result.json"
    if Cache.hit(entry, min_bytes=2):
        try:
            return json.loads(entry.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass  # corrupt probe record → re-probe
    result = probe_encoder(name, cancel_event=cancel_event)
    cache.write_atomic_text(entry, json.dumps(result, sort_keys=True))
    return result


# ------------------------------------------------------------- rate control

def _nvenc_preset(preset: str) -> str:
    """x264 preset → NVENC preset (p1..p7). Unknown x264 presets → p4."""
    return {
        "ultrafast": "p1", "superfast": "p2", "veryfast": "p2",
        "faster": "p3", "fast": "p3", "medium": "p4",
        "slow": "p6", "slower": "p7", "veryslow": "p7",
    }.get(preset, "p4")


def encode_args(choice: EncoderChoice, *, crf: int, preset: str,
                pix_fmt: str = "yuv420p") -> list[str]:
    """Rate-control args per encoder. Software CRF is NEVER passed verbatim to
    hardware: each mapping below is explicit, and hardware mappings are
    documented approximations (see `EncoderChoice.approximate_quality`)."""
    if choice.name == SOFTWARE_ENCODER:
        return ["-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", pix_fmt]
    if choice.name == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", _nvenc_preset(preset),
                "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
                "-pix_fmt", pix_fmt]
    if choice.name == "h264_amf":
        # -qp with a 0-51 scale mirrors CRF's direction (lower = higher
        # quality). Mapping verified working on RX 7900 XT / FFmpeg 9.0.2
        # (probe encode succeeded); quality equivalence is approximate.
        return ["-c:v", "h264_amf", "-qp", str(max(0, min(51, crf))),
                "-pix_fmt", pix_fmt]
    if choice.name == "h264_qsv":
        # ICQ quality, 1-51. UNVERIFIED on this machine (no Intel GPU) —
        # mapping is documented approximation only.
        return ["-c:v", "h264_qsv", "-global_quality_icq",
                str(max(1, min(51, crf))), "-pix_fmt", pix_fmt]
    if choice.name == "h264_videotoolbox":
        # Compressibility-style quality index. UNVERIFIED (no macOS here).
        return ["-c:v", "h264_videotoolbox", "-q:v",
                str(round((51 - crf) / 51, 3)), "-pix_fmt", pix_fmt]
    if choice.name == "h264_vaapi":
        # UNVERIFIED (no Linux GPU run here).
        return ["-c:v", "h264_vaapi", "-rc_mode", "auto",
                "-qp", str(max(0, min(51, crf))), "-pix_fmt", pix_fmt]
    raise EncoderUnavailableError(f"unknown encoder {choice.name!r}")


# ---------------------------------------------------------------- selection

def select_encoder(mode: str, *, cache: Cache | None = None,
                   hw_fallback: bool = False,
                   cancel_event=None) -> EncoderChoice:
    """Resolve `mode` (software | auto | explicit hardware name) to a choice.

    * ``software`` → libx264, no probing.
    * ``auto`` → first probed-working candidate in platform order; bounded
      software fallback with a recorded reason when none works.
    * explicit name → must probe working; otherwise `EncoderUnavailableError`
      with a readable message, unless `hw_fallback` is set (then software with
      a recorded reason). Software output is never presented as hardware.
    """
    mode = (mode or "software").strip().lower()

    if mode == "software":
        return EncoderChoice(SOFTWARE_ENCODER, "software",
                             "software mode requested")
    if mode == "auto":
        if cache is None:
            cache = Cache(_scratch_cache_root())
        available = available_encoders(cancel_event=cancel_event)
        for name in candidates_for_platform():
            if name not in available:
                continue
            result = probe_cached(cache, name, cancel_event=cancel_event)
            if result.get("ok"):
                return EncoderChoice(
                    name, "hardware",
                    f"auto: first working hardware candidate ({name})",
                    approximate_quality=True, probe=result)
        return EncoderChoice(
            SOFTWARE_ENCODER, "software",
            "auto: no hardware encoder probed working on this build/machine; "
            "software fallback", approximate_quality=False)

    if mode not in HARDWARE_ENCODERS:
        raise EncoderUnavailableError(
            f"unknown encoder mode {mode!r}; expected 'software', 'auto', or "
            f"one of {', '.join(HARDWARE_ENCODERS)}")

    if cache is None:
        cache = Cache(_scratch_cache_root())
    available = available_encoders(cancel_event=cancel_event)
    if mode not in available:
        return _explicit_failure(mode, "not present in this ffmpeg build",
                                 hw_fallback)
    result = probe_cached(cache, mode, cancel_event=cancel_event)
    if result.get("ok"):
        return EncoderChoice(mode, "hardware",
                             f"explicit hardware selection ({mode})",
                             approximate_quality=True, probe=result)
    return _explicit_failure(mode, result.get("detail") or "probe encode failed",
                             hw_fallback)


def _explicit_failure(mode: str, why: str, hw_fallback: bool) -> EncoderChoice:
    """Explicit hardware encoder unusable: either a readable failure or a
    recorded software fallback. Software output is never presented as hardware.
    """
    if hw_fallback:
        return EncoderChoice(
            SOFTWARE_ENCODER, "software",
            f"{mode} unavailable ({why}); encoder_hw_fallback set — using "
            f"software instead")
    raise EncoderUnavailableError(
        f"requested hardware encoder {mode} is unavailable on this machine "
        f"({why}). No software output is being presented as hardware. "
        f"Set encoder_mode=auto for a bounded software fallback, or "
        f"encoder_hw_fallback=true to fall back automatically.")


def _scratch_cache_root() -> Path:
    root = Path(tempfile.gettempdir()) / "reelforge-encoder-probes"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_for_settings(settings, cache: Cache | None = None) -> EncoderChoice:
    """Resolve the render encoder from a `FeatureSettings`-like object.

    Single entry point for pipeline/CLI/web call sites so every entry path
    applies the same mode + fallback rules and records the same provenance.
    An explicit hardware encoder that fails its probe raises
    `EncoderUnavailableError` with a readable, actionable message.
    """
    return select_encoder(
        settings.encoder_mode, cache=cache,
        hw_fallback=settings.encoder_hw_fallback)
