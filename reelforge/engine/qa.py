"""Automated QA gate: the ship/no-ship verdict for a rendered MP4.

Ported from hyper-video's ``production/stage5_qa.py`` (plus the One-Amber
pixel check from ``core/pil_engine.py`` and the marker scan from
``core/purity.py``), adapted to ReelForge's outputs:

  a) streams   — nb_frames ~= duration*fps (+-max(3, 0.1%)); audio stereo at
                 44.1k or 48 kHz (ReelForge renders 48k; hyper-video mandates
                 44.1k — both accepted, anything else is a WARN);
  b) decode    — full decode rc == 0 (catches truncated streams);
  c) loudness  — ebur128 integrated loudness within +-0.7 LU of target
                 (default -14 LUFS). When the render deliberately skipped
                 loudnorm (``loudness_required=False``) the check demotes to
                 WARN — the gate only FAILS what the pipeline promised;
  c2) true peak — BS.1770 true peak (loudnorm analysis ``input_tp``, 4x
                 oversampled) of the FINAL encoded file must stay at or below
                 the delivery ceiling (-1.0 dBTP). Same ``required`` demotion
                 semantics as loudness (a render that skipped loudnorm made
                 no peak promise);
  c3) sync     — audio vs video stream duration agreement (catches dropped,
                 truncated or mux-drifted audio); FAIL when no audio stream;
  c4) narration— when the pipeline synthesized voice-over, the final duration
                 must reach the end of the last narration track (no silently
                 truncated narration); SKIP when no voice-over was produced;
  d) black     — blackdetect hits; dips whose midpoint frame measures mean
                 luma >= 8.0 are near-black brand background, not true black
                 (demote to WARN); true dips FAIL;
  e) purity    — the EDL's on-screen text fields are scanned for review-room
                 markers (engine.purity); offenders FAIL;
  f) accent    — OPT-IN (--accent HEX / accent=): frame grabs are pixel-checked
                 for exactly ONE region of the accent colour (One-Amber rule,
                 dilated connected-components, bottom sweep band exempt).

Verdict: ``ship`` when no check FAILs; WARN never blocks. ``run_qa()`` returns
a QaResult (checks + verdict + as_dict()) and optionally writes a JSON report.
All subprocess calls go through the module-level ``_sh`` / ``_sh_bytes`` /
``_ffprobe`` helpers so the offline test-suite can monkeypatch them.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from .. import duration as dur_mod
from .ffmpeg import FFError, ffmpeg_bin, ffprobe

TARGET_LUFS = -14.0
TOL_LUFS = 0.7
TRUE_PEAK_LIMIT = -1.0  # dBTP delivery ceiling; the render filter constrains TP=-1.5
NEAR_BLACK_FLOOR = 8.0  # mean luma (0-255) below which a frame counts as black
AMBER = (242, 165, 65)  # hyper-video #F2A541 — default accent when hex omitted
AUDIO_RATES = (44100, 48000)
SYNC_ABS_TOL = 0.3      # seconds; A/V stream duration agreement floor
SYNC_REL_TOL = 0.01     # 1% of video duration — the stricter of the two applies
NARRATION_TOL = 0.5     # seconds of slack between narration end and video end

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
# RF-16: a REQUIRED check whose measurement was impossible. Unverified
# required checks are never treated as passes (spec: RF-16 report contract).
UNVERIFIED = "unverified"


@dataclass(frozen=True)
class QaCheck:
    name: str
    status: str  # pass | warn | fail | skip | unverified
    detail: str
    # RF-16 (additive report contract — old constructors keep working):
    check_id: str = ""            # stable id; defaults to "qa.<name>" at report time
    applicability: str = "applicable"  # applicable | not_applicable
    required: bool = False        # required checks that fail/unverified block ship
    measurement: dict = field(default_factory=dict)
    timestamp: str = ""
    reason: str = ""

    def line(self) -> str:
        return f"  {self.status.upper():4} {self.name}: {self.detail}"


@dataclass
class QaResult:
    video: str
    checks: list[QaCheck] = field(default_factory=list)
    artifact_state: str | None = None  # RF-16: approved | rendered_unapproved | missing

    @property
    def fails(self) -> list[QaCheck]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def warns(self) -> list[QaCheck]:
        return [c for c in self.checks if c.status == WARN]

    @property
    def ok(self) -> bool:
        if self.fails:
            return False
        # RF-16: an unverified REQUIRED check is not a pass.
        return not any(c.status == UNVERIFIED and c.required for c in self.checks)

    @property
    def verdict(self) -> str:
        return "ship" if self.ok else "no-ship"

    def summary(self) -> str:
        counts = {s: sum(1 for c in self.checks if c.status == s)
                  for s in (PASS, WARN, FAIL, SKIP)}
        base = (f"QA {self.verdict} ({counts[PASS]} pass, {counts[WARN]} warn, "
                f"{counts[FAIL]} fail, {counts[SKIP]} skip)")
        if self.fails:
            base += ": " + "; ".join(f"{c.name} — {c.detail}" for c in self.fails)
        return base

    def lines(self) -> list[str]:
        return [c.line() for c in self.checks]

    def as_dict(self) -> dict:
        data = {
            "schema_version": 2,
            "video": self.video,
            "verdict": self.verdict,
            "qa_verdict": self.verdict,
            "ok": self.ok,
            "checks": [{**asdict(c), "check_id": c.check_id or f"qa.{c.name}"}
                       for c in self.checks],
        }
        if self.artifact_state:
            data["artifact_state"] = self.artifact_state
        return data


# ------------------------------------------------------------- subprocess seams
def _sh(cmd: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def _sh_bytes(cmd: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def _ffprobe(path: str) -> dict:
    return ffprobe(path)


def _tail(text: str, limit: int = 300) -> str:
    text = (text or "").strip()
    return text[-limit:] if len(text) > limit else text


# ------------------------------------------------------------------ checks
def check_streams(video: str, *, expect_dims: tuple[int, int] | None = None,
                  fps: float | None = None,
                  expected_fps: float | None = None) -> list[QaCheck]:
    """Stream sanity: frame count vs duration, dimensions, audio layout."""
    checks: list[QaCheck] = []
    try:
        probed = _ffprobe(video)
    except FFError as exc:
        return [QaCheck("streams", FAIL, f"probe failed: {_tail(str(exc))}")]
    streams = probed.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v or not a:
        missing = "video " if not v else ""
        missing += "audio" if not a else ""
        return [QaCheck("streams", FAIL, f"missing {missing.strip()} stream")]

    # Prefer the VIDEO stream duration: the format duration carries AAC
    # priming/padding overhead (observed +0.068s on a 40.0s render) which at
    # high fps inflates the expected frame count past tolerance -> false FAIL.
    def _dur(s):
        try:
            return float(s.get("duration") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    dur = _dur(v) or float((probed.get("format") or {}).get("duration") or 0.0)
    if fps is None:
        rate = v.get("r_frame_rate") or v.get("avg_frame_rate") or "0/0"
        try:
            num, den = rate.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except ValueError:
            fps = 0.0
    nb = int(v.get("nb_frames") or 0)
    if fps > 0 and nb > 0 and dur > 0:
        expect = dur * fps
        # 0.2% slack: still catches any truncation of real size (seconds-scale
        # misses are percent-scale at any fps), absorbs container jitter.
        if abs(nb - expect) > max(3, expect * 0.002):
            checks.append(QaCheck("frames", FAIL,
                                  f"nb_frames={nb} expected~={expect:.0f} (dur {dur:.2f}s)"))
        else:
            checks.append(QaCheck("frames", PASS, f"{nb} ~= {expect:.0f}"))
    else:
        checks.append(QaCheck("frames", WARN,
                              f"nb_frames={nb or 'unavailable'} / fps={fps or 'unknown'} — not verified"))

    if expect_dims is not None:
        dims = (int(v.get("width") or 0), int(v.get("height") or 0))
        if dims != tuple(expect_dims):
            checks.append(QaCheck("dims", FAIL,
                                  f"{dims[0]}x{dims[1]} expected {expect_dims[0]}x{expect_dims[1]}"))
        else:
            checks.append(QaCheck("dims", PASS, f"{dims[0]}x{dims[1]}"))

    sr = str(a.get("sample_rate") or "")
    ch = int(a.get("channels") or 0)
    if sr.isdigit() and int(sr) in AUDIO_RATES and ch == 2:
        checks.append(QaCheck("audio", PASS, f"{sr} Hz stereo"))
    else:
        checks.append(QaCheck("audio", WARN,
                              f"sr={sr} ch={ch} (expected stereo @ {'/'.join(str(r) for r in AUDIO_RATES)})"))

    # RF-16: frame-rate mismatch vs the SOURCE cadence. ReelForge preserves
    # the source fps (render.py never forces -r), so a mismatch means the
    # render silently changed cadence — a defect, not a style choice.
    if expected_fps is not None and expected_fps > 0 and fps > 0:
        if abs(fps - expected_fps) > max(0.5, expected_fps * 0.01):
            checks.append(QaCheck("fps", FAIL,
                                  f"output {fps:.3f} fps vs source {expected_fps:.3f} fps"))
        else:
            checks.append(QaCheck("fps", PASS,
                                  f"{fps:.3f} fps ~= source {expected_fps:.3f} fps"))
    return checks


def check_decode(video: str, *, timeout: float | None = None) -> QaCheck:
    """Full decode — catches truncated/corrupt streams a probe would miss."""
    r = _sh([ffmpeg_bin(), "-hide_banner", "-nostdin", "-v", "error",
             "-i", video, "-f", "null", "-"], timeout=timeout)
    if r.returncode == 0:
        return QaCheck("decode", PASS, "rc=0")
    return QaCheck("decode", FAIL, f"rc={r.returncode}: {_tail(r.stderr)}")


def check_duration(video: str, *, policy=None) -> QaCheck:
    """Strict duration gate (spec RF-02): the rendered file must land inside the
    requested duration's tolerance, or QA FAILS even if decoding succeeds.

    Uses the video-stream duration (the format duration carries AAC priming
    overhead). With no policy the check is a no-op PASS — the gate only fails
    what the pipeline promised. Frame-quantization slack is applied inside
    ``duration.evaluate``.
    """
    if policy is None:
        return QaCheck("duration", PASS, "no duration policy — not checked")
    try:
        probed = _ffprobe(video)
    except FFError as exc:
        return QaCheck("duration", FAIL, f"probe failed: {_tail(str(exc))}")
    streams = probed.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if not v:
        return QaCheck("duration", FAIL, "no video stream")

    def _dur(s):
        try:
            return float(s.get("duration") or 0.0)
        except (TypeError, ValueError):
            return 0.0

    actual = _dur(v) or float((probed.get("format") or {}).get("duration") or 0.0)
    if actual <= 0:
        return QaCheck("duration", FAIL, "no duration readable from probe")
    try:
        report = dur_mod.evaluate(actual, policy)
    except ValueError as exc:
        return QaCheck("duration", FAIL, f"invalid duration policy: {exc}")
    lo, hi = policy.band()
    detail = (
        f"actual {report.actual:.2f}s vs requested {policy.requested:.1f}s "
        f"(±{policy.tolerance:.0%} → [{lo:.2f}-{hi:.2f}]s), "
        f"deviation {report.deviation:+.2%}"
    )
    if policy.mode == "strict" and not report.within_tolerance:
        return QaCheck("duration", FAIL, detail)
    if not report.within_tolerance:
        return QaCheck("duration", WARN, detail + " (flexible mode — warn only)")
    return QaCheck("duration", PASS, detail)


def check_loudness(video: str, *, target_lufs: float = TARGET_LUFS,
                   tol_lufs: float = TOL_LUFS, required: bool = True) -> QaCheck:
    """ebur128 integrated loudness vs target (ReelForge renders loudnorm -14)."""
    r = _sh([ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "info",
             "-i", video, "-af", "ebur128=framelog=quiet", "-f", "null", "-"])
    m = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", r.stderr or "")
    if not m:
        status = WARN if not required else FAIL
        return QaCheck("loudness", status,
                       "no Integrated reading" + ("" if required else " (loudnorm skipped — warn only)"))
    lufs = float(m.group(1))
    if abs(lufs - target_lufs) <= tol_lufs:
        return QaCheck("loudness", PASS, f"{lufs} LUFS (target {target_lufs}+-{tol_lufs})")
    status = WARN if not required else FAIL
    return QaCheck("loudness", status,
                   f"{lufs} LUFS (target {target_lufs}+-{tol_lufs})"
                   + ("" if required else " — loudnorm skipped, warn only"))


def check_true_peak(video: str, *, limit: float = TRUE_PEAK_LIMIT,
                    required: bool = True) -> QaCheck:
    """BS.1770 true peak of the FINAL encoded audio via loudnorm analysis.

    ``loudnorm=...:print_format=json`` measures the input true peak
    (``input_tp``) with 4x oversampling — an objective ITU-R BS.1770 reading
    of the encoded file, not of an intermediate WAV. The render constrains the
    loudnorm filter at TP=-1.5; AAC encoding can shift the peak slightly, so
    the delivery ceiling is -1.0 dBTP. Exceeding it risks inter-sample
    clipping downstream — a visible FAIL, not a widened tolerance.
    """
    r = _sh([ffmpeg_bin(), "-hide_banner", "-nostdin", "-loglevel", "info",
             "-i", video, "-vn",
             "-af", f"loudnorm=I={TARGET_LUFS}:TP={limit}:LRA=11:print_format=json",
             "-f", "null", "-"])
    text = r.stderr or ""
    start, end = text.rfind("{"), text.rfind("}")
    tp = None
    if 0 <= start < end:
        try:
            tp = float(json.loads(text[start:end + 1]).get("input_tp"))
        except (ValueError, TypeError, json.JSONDecodeError):
            tp = None
    if tp is None:
        status = WARN if not required else FAIL
        return QaCheck("true_peak", status,
                       "no true-peak reading" + ("" if required else " (loudnorm skipped — warn only)"))
    if tp <= limit:
        return QaCheck("true_peak", PASS, f"{tp} dBTP (ceiling {limit})")
    status = WARN if not required else FAIL
    return QaCheck("true_peak", status,
                   f"{tp} dBTP exceeds ceiling {limit} — inter-sample clipping risk"
                   + ("" if required else " (loudnorm skipped, warn only)"))


def check_sync(video: str) -> QaCheck:
    """Audio/video stream duration agreement on the FINAL encoded file.

    Catches a dropped audio stream, a truncated audio track (narration or mix
    cut short) and mux drift. Stream durations are authoritative; the format
    duration is a fallback only when a stream omits one. Tolerance is
    max(0.3s, 1% of video duration) — absorbs AAC priming (~0.07s observed)
    without accepting seconds-scale truncation.
    """
    try:
        probed = _ffprobe(video)
    except FFError as exc:
        return QaCheck("sync", FAIL, f"probe failed: {_tail(str(exc))}")
    streams = probed.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not a:
        return QaCheck("sync", FAIL, "no audio stream — mux dropped the audio")
    fmt_dur = float((probed.get("format") or {}).get("duration") or 0.0)

    def _dur(s):
        try:
            d = float(s.get("duration") or 0.0)
        except (TypeError, ValueError):
            d = 0.0
        return d or fmt_dur

    vdur, adur = _dur(v or {}), _dur(a)
    if vdur <= 0 or adur <= 0:
        return QaCheck("sync", WARN,
                       f"durations unreadable (video={vdur or 'n/a'}, audio={adur or 'n/a'})")
    diff = adur - vdur
    tol = max(SYNC_ABS_TOL, vdur * SYNC_REL_TOL)
    if abs(diff) > tol:
        return QaCheck("sync", FAIL,
                       f"audio {adur:.2f}s vs video {vdur:.2f}s (drift {diff:+.2f}s > tol {tol:.2f}s)"
                       + (" — audio truncated" if diff < 0 else " — audio padded"))
    return QaCheck("sync", PASS, f"audio {adur:.2f}s ~= video {vdur:.2f}s (tol {tol:.2f}s)")


def check_narration(video: str, *, narration_end: float | None = None,
                    tol: float = NARRATION_TOL) -> QaCheck:
    """Voice-over completeness: the final duration must reach the end of the
    last narration track. FAIL means narration was silently truncated — a
    defect, not intentional silence. SKIP when no voice-over was produced.
    """
    if narration_end is None:
        return QaCheck("narration", SKIP, "no voice-over — not checked")
    try:
        probed = _ffprobe(video)
    except FFError as exc:
        return QaCheck("narration", FAIL, f"probe failed: {_tail(str(exc))}")
    streams = probed.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    dur = 0.0
    if v:
        try:
            dur = float(v.get("duration") or 0.0)
        except (TypeError, ValueError):
            dur = 0.0
    if dur <= 0:
        dur = float((probed.get("format") or {}).get("duration") or 0.0)
    if dur <= 0:
        return QaCheck("narration", FAIL, "no duration readable from probe")
    if dur < narration_end - tol:
        return QaCheck("narration", FAIL,
                       f"narration truncated: video {dur:.2f}s ends before "
                       f"narration end {narration_end:.2f}s")
    return QaCheck("narration", PASS, f"video {dur:.2f}s covers narration end {narration_end:.2f}s")


CAPTION_BOUNDS_EPS = 0.05  # seconds of slack at the timeline edges


def check_caption_bounds(cues, *, edl=None, duration: float | None = None) -> QaCheck:
    """RF-16: technical caption timeline-bounds gate (required when cues exist).

    Every cue must sit inside the FINAL output timeline — [0, duration] — and
    no cue may be empty/whitespace-only. The output file always starts at zero;
    burned-in text outside the timeline is invisible or frozen over the end, a
    defect rather than a style choice. The EDL clip span is SOURCE selection
    (RF-02's concern), so its min-start is not an output boundary — bounds are
    [0, duration] when a duration is known, else the clip span's max end. With
    no bounds available the check reports UNVERIFIED and (being required)
    blocks ship — an unverified required check is never a pass.
    """
    if cues is None:
        return QaCheck("caption_bounds", SKIP,
                       "no caption track supplied — not checked",
                       applicability="not_applicable")
    lo, hi = 0.0, None
    if duration is not None:
        hi = float(duration)
    elif edl is not None and getattr(edl, "clips", None):
        hi = max(c.end for c in edl.clips)
    if lo is None or hi is None:
        return QaCheck("caption_bounds", UNVERIFIED,
                       "caption track supplied but no timeline bounds available to verify against",
                       required=True)
    eps = CAPTION_BOUNDS_EPS
    out = [c for c in cues if c.start < lo - eps or c.end > hi + eps]
    empty = [c for c in cues if not c.text.strip()]
    measurement = {"cues": len(cues), "out_of_bounds": len(out), "empty": len(empty)}
    if out:
        c = out[0]
        return QaCheck("caption_bounds", FAIL,
                       f"{len(out)} cue(s) outside the timeline [{lo:.2f}-{hi:.2f}]s "
                       f"(first: {c.text[:24]!r} at {c.start:.2f}-{c.end:.2f}s)",
                       required=True, measurement=measurement)
    if empty:
        return QaCheck("caption_bounds", FAIL,
                       f"{len(empty)} empty/whitespace-only cue(s) burned into the render",
                       required=True, measurement=measurement)
    return QaCheck("caption_bounds", PASS,
                   f"{len(cues)} cue(s) inside [{lo:.2f}-{hi:.2f}]s",
                   required=True, measurement=measurement)


def mean_luma(video: str, t: float) -> float:
    """Mean luma of the frame at t via ffmpeg gray rawvideo (0-255).

    Bytes capture on purpose: _sh() is text-mode and would corrupt rawvideo.
    """
    r = _sh_bytes([ffmpeg_bin(), "-v", "error", "-ss", f"{t:.3f}", "-i", video,
                   "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    buf = r.stdout
    return sum(buf) / len(buf) if buf else 0.0


def check_blackdetect(video: str, *, windows: list[tuple[float, float]] | None = None,
                      floor: float = NEAR_BLACK_FLOOR) -> QaCheck:
    """blackdetect hits; near-black (luma floor) and in-window dips demote."""
    r = _sh([ffmpeg_bin(), "-hide_banner", "-nostdin", "-v", "info", "-i", video,
             "-vf", "blackdetect=d=0.05:pix_th=0.10", "-an", "-f", "null", "-"])
    hits = [(float(a), float(b)) for a, b in
            re.findall(r"black_start:([\d.]+) .*black_end:([\d.]+)", r.stderr or "")]
    windows = windows or []
    real: list[tuple[float, float]] = []
    demoted: list[str] = []
    for a, b in hits:
        mid = (a + b) / 2
        if any(s <= mid <= e for s, e in windows):
            demoted.append(f"{a:.2f}-{b:.2f}s in exempt window")
        elif mean_luma(video, mid) >= floor:
            demoted.append(f"{a:.2f}-{b:.2f}s near-black (luma floor {floor})")
        else:
            real.append((a, b))
    if real:
        return QaCheck("black", FAIL, f"true black dips: {real}")
    if demoted:
        return QaCheck("black", WARN,
                       f"{len(hits)} hits, {len(demoted)} demoted false positives ({'; '.join(demoted)})")
    return QaCheck("black", PASS, f"{len(hits)} hits, none real")


def check_purity(edl) -> QaCheck:
    """Review-marker scan over the EDL's on-screen text fields."""
    from . import purity

    if edl is None:
        return QaCheck("purity", SKIP, "no EDL provided")
    offenders = purity.scan_edl(edl)
    if offenders:
        return QaCheck("purity", FAIL,
                       f"{len(offenders)} offender(s): " + "; ".join(offenders[:3]))
    return QaCheck("purity", PASS, "no review-room markers in EDL text")


def parse_accent(accent: str | tuple[int, int, int] | None) -> tuple[int, int, int]:
    """'#F2A541' / 'f2a541' / (242,165,65) -> RGB tuple."""
    if accent is None:
        return AMBER
    if isinstance(accent, (tuple, list)):
        r, g, b = accent
        return (int(r), int(g), int(b))
    text = accent.strip().lstrip("#")
    if len(text) != 6 or not all(c in "0123456789abcdefABCDEF" for c in text):
        raise ValueError(f"accent must be a 6-digit hex colour, got {accent!r}")
    return (int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16))


def verify_one_accent(img, accent: tuple[int, int, int], *, tol: int = 70,
                      min_px: int = 30, cluster_px: int = 48,
                      crop_bottom_frac: float = 0.02) -> str | None:
    """One-Accent pixel check (port of hyper-video verify_one_amber).

    Accent pixels are dilated by `cluster_px` first so fragments of ONE logical
    element count as a single region. `crop_bottom_frac` drops the bottom band
    first — exempts approved bottom-edge motion sweeps. Returns None when
    exactly one accent region remains, else a human-readable failure string.
    """
    import numpy as np
    from PIL import Image, ImageFilter

    if crop_bottom_frac > 0:
        img = img.crop((0, 0, img.width, int(img.height * (1 - crop_bottom_frac))))
    a = np.asarray(img.convert("RGB"), dtype=np.int16)
    diff = np.abs(a - np.array(accent, dtype=np.int16))
    mask = diff.max(axis=2) <= tol
    if int(mask.sum()) == 0:
        return "no accent region found — frame declares an accent target but none rendered"
    # connected components (8-neighbourhood) over a dilated, downsampled mask
    step = 2
    dil = max(1, cluster_px // step)
    mimg = Image.fromarray((mask * 255).astype(np.uint8))
    mimg = mimg.filter(ImageFilter.MaxFilter(2 * dil + 1))
    m = np.asarray(mimg) > 0
    m = m[::step, ::step]
    seen = np.zeros_like(m, dtype=bool)
    comps: list[int] = []
    h, w = m.shape
    for y0 in range(h):
        row = m[y0] & ~seen[y0]
        for x0 in np.nonzero(row)[0]:
            if seen[y0, x0]:
                continue
            stack = [(y0, x0)]
            seen[y0, x0] = True
            size = 0
            while stack:
                y, x = stack.pop()
                size += 1
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1),
                               (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if size * step * step >= min_px:
                comps.append(size)
    if len(comps) > 1:
        return (f"{len(comps)} distinct accent regions (sizes {sorted(comps, reverse=True)}) "
                f"— One-Accent Rule violated")
    return None


def check_accent(video: str, *, accent: str | tuple[int, int, int] = AMBER,
                 samples: int = 3, tol: int = 70, min_px: int = 30,
                 cluster_px: int = 48, crop_bottom_frac: float = 0.02,
                 frames_dir: str | Path | None = None,
                 log=None) -> list[QaCheck]:
    """Frame-grab accent check at evenly spaced timestamps (opt-in)."""
    import numpy as np
    from PIL import Image

    rgb = parse_accent(accent)
    try:
        probed = _ffprobe(video)
    except FFError as exc:
        return [QaCheck("accent", FAIL, f"probe failed: {_tail(str(exc))}")]
    dur = float((probed.get("format") or {}).get("duration") or 0.0)
    if dur <= 0:
        return [QaCheck("accent", FAIL, "no duration reading")]
    if frames_dir is None:
        frames_dir = Path(video).parent / (Path(video).stem + "_qa")
    frames_dir = Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)

    checks: list[QaCheck] = []
    times = [dur * (i + 1) / (samples + 1) for i in range(samples)]
    for t in times:
        out = frames_dir / f"qa_{t:.1f}s.png"
        r = _sh([ffmpeg_bin(), "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-i", video,
                 "-vf", f"select='between(t,{t:.3f},{t + 0.04:.3f})',"
                        f"scale='if(gt(iw,1280),1280,iw)':-2",
                 "-frames:v", "1", "-fps_mode", "passthrough", "-c:v", "png", str(out)])
        if r.returncode != 0 or not out.exists():
            checks.append(QaCheck(f"accent {t:.1f}s", FAIL, f"frame grab failed: {_tail(r.stderr)}"))
            continue
        img = Image.open(out).convert("RGB")
        err = verify_one_accent(img, rgb, tol=tol, min_px=min_px,
                                cluster_px=cluster_px, crop_bottom_frac=crop_bottom_frac)
        if err:
            # sweep-bar exemption: accent confined to the bottom 6% band is a
            # timeline element, not a focal violation
            arr = np.asarray(img, dtype=np.int16)
            mask = (np.abs(arr - np.array(rgb, dtype=np.int16)).max(axis=2) <= tol)
            non_edge = mask[:int(mask.shape[0] * 0.94), :]
            if non_edge.sum() == 0 and "2 distinct" in err:
                checks.append(QaCheck(f"accent {t:.1f}s", PASS, "sweep bar only"))
                continue
            checks.append(QaCheck(f"accent {t:.1f}s", FAIL, err))
        else:
            checks.append(QaCheck(f"accent {t:.1f}s", PASS, "single region"))
        if log:
            log(f"accent frame {out}")
    return checks


# ------------------------------------------------------------------ orchestrator
def run_qa(video: str | Path, *, edl=None, target_lufs: float = TARGET_LUFS,
           tol_lufs: float = TOL_LUFS, loudness_required: bool = True,
           true_peak_limit: float = TRUE_PEAK_LIMIT,
           narration_end: float | None = None,
           samples: int = 0, accent: str | tuple[int, int, int] | None = None,
           expect_dims: tuple[int, int] | None = None, run_purity: bool = True,
           black_windows: list[tuple[float, float]] | None = None,
           policy=None, report_path: str | Path | None = None, log=None,
           cues=None, expected_fps: float | None = None,
           artifact_state: str | None = None) -> QaResult:
    """Run every QA check and return the verdict.

    `samples` > 0 enables the accent pixel check (with `accent` colour, default
    hyper-video amber). `loudness_required=False` demotes loudness AND true
    peak misses to WARN (use when the render deliberately skipped loudnorm —
    neither threshold was promised). `narration_end` is the final-timeline end
    of the last voice-over track (seconds); when given, the gate FAILs a
    render that truncates narration. All audio checks run against the FINAL
    encoded file, never an intermediate WAV.
    """
    video = str(video)
    result = QaResult(video=video, artifact_state=artifact_state)
    result.checks.extend(check_streams(video, expect_dims=expect_dims,
                                       expected_fps=expected_fps))
    result.checks.append(check_decode(video))
    result.checks.append(check_loudness(video, target_lufs=target_lufs,
                                        tol_lufs=tol_lufs, required=loudness_required))
    result.checks.append(check_true_peak(video, limit=true_peak_limit,
                                         required=loudness_required))
    result.checks.append(check_sync(video))
    result.checks.append(check_blackdetect(video, windows=black_windows))
    result.checks.append(check_duration(video, policy=policy))
    result.checks.append(check_narration(video, narration_end=narration_end))
    result.checks.append(check_caption_bounds(
        cues, edl=edl,
        duration=(getattr(edl, "duration", None) if edl is not None else None)))
    if run_purity:
        result.checks.append(check_purity(edl))
    if samples > 0:
        result.checks.extend(check_accent(video, accent=accent or AMBER, samples=samples, log=log))

    # RF-16 report contract: every check carries a measurement timestamp.
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    result.checks = [replace(c, timestamp=c.timestamp or stamp) for c in result.checks]

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = report_path.with_suffix(report_path.suffix + ".tmp")
        tmp.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")
        tmp.replace(report_path)

    if log:
        for c in result.checks:
            log(c.line())
        log(f"QA {result.verdict}")
    return result
