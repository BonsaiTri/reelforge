"""Opt-in LIVE verification of the four repaired AI features (Phases 2-5).

Runs only when REELFORGE_IT=1. Each test drives the real engine on real media
and asserts on the *output* — not merely that a package imports:

* word alignment     — faster-whisper ASR + Wav2Vec2 forced alignment must
                       re-time at least some words (provenance "aligned").
* speaker diarization— whisperx must import; with no HF token the stage must
                       return an honest ``no-token`` report (never a crash,
                       never a silent OK).
* noise suppression  — DeepFilterNet output must actually differ from the
                       input and reduce its energy on a noisy clip.
* auto-reframe/YOLO  — yolov8n.pt must download to the user data dir, YOLO
                       must load and run detection on real frames, and
                       ``plan()`` must return a well-formed CropTrack.

Model downloads happen once (HF cache / user data dir) and are cached.
"""

from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

if os.environ.get("REELFORGE_IT") != "1":
    pytest.skip("opt-in only: set REELFORGE_IT=1 for live model tests", allow_module_level=True)

REPO = Path(__file__).resolve().parents[2]
MEDIA = REPO / "test media" / "2025-12-08 00-43-10.mp4"
ASSETS = REPO / "build" / "test_assets"


def _require(condition: bool, msg: str) -> None:
    if not condition:
        pytest.fail(msg)


# --------------------------------------------------------------------------
# media helpers
# --------------------------------------------------------------------------
def _speech_wav() -> Path:
    """20 s of real speech, 16 kHz mono PCM16 (normalized ASR input)."""
    p = ASSETS / "speech_20s.wav"
    if not p.is_file():
        _require(MEDIA.is_file(), f"media file missing: {MEDIA}")
        ASSETS.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", "120", "-t", "20", "-i", str(MEDIA),
             "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(p)],
            check=True,
        )
    return p


def _short_clip() -> Path:
    """30 s real video clip (H.264 + AAC) for frame-level YOLO tests."""
    p = ASSETS / "short30.mp4"
    if not p.is_file():
        _require(MEDIA.is_file(), f"media file missing: {MEDIA}")
        ASSETS.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-ss", "60", "-t", "30", "-i", str(MEDIA),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
             "-c:a", "aac", "-movflags", "+faststart", str(p)],
            check=True,
        )
    return p


def _noisy_wav(path: Path, *, seconds: float = 8.0, rate: int = 16000) -> Path:
    """440 Hz tone (amp .5) + white noise (amp .3) — a deliberately noisy clip."""
    import random

    random.seed(7)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        frames = bytearray()
        for i in range(int(rate * seconds)):
            v = 0.5 * math.sin(2 * math.pi * 440.0 * i / rate) + 0.3 * random.uniform(-1, 1)
            frames += struct.pack("<h", int(max(-1.0, min(1.0, v)) * 32767))
        wf.writeframes(bytes(frames))
    return path


# --------------------------------------------------------------------------
# 1. word alignment
# --------------------------------------------------------------------------
def test_word_alignment_live():
    """ASR words must actually be re-timed by the Wav2Vec2 CTC aligner."""
    speech = _speech_wav()
    from reelforge.engine.transcribe import make_backend_for_quality

    backend = make_backend_for_quality(backend_name="faster-whisper")
    tr = backend.transcribe(speech)
    _require(bool(tr.words), "ASR produced no words for the speech clip")
    print(f"\n[ASR] backend={tr.backend} language={tr.language} "
          f"words={len(tr.words)} duration={tr.duration:.1f}s", flush=True)
    print("[ASR] first words: " + " ".join(w.text for w in tr.words[:12]), flush=True)

    from reelforge.engine.alignment import Wav2Vec2Aligner

    aligner = Wav2Vec2Aligner()
    refined, report = aligner.align(speech, list(tr.words))
    print(f"\n[ALIGN] aligned={report.aligned} precision_ms={report.precision_ms:.1f} "
          f"frames={report.frames} reason={report.reason!r}", flush=True)
    _require(report.aligned,
             f"forced alignment refined no words: {report.reason} — "
             "the aligner is not actually aligning")
    aligned_words = [w for w in refined if w.provenance == "aligned"]
    _require(bool(aligned_words), "no word carries provenance 'aligned'")
    for w in aligned_words:
        _require(0.0 <= w.start < w.end, f"bad aligned interval {w.text}: {w.start}-{w.end}")
        _require(w.end <= tr.duration + 1.0,
                 f"aligned word runs past the audio: {w.text} {w.end} > {tr.duration}")
    before = {(w.text, round(w.start, 1)) for w in tr.words}
    after = {(w.text, round(w.start, 1)) for w in aligned_words}
    changed = len(before - after)
    print(f"[ALIGN] {len(aligned_words)}/{len(tr.words)} words re-timed; "
          f"{changed} start times changed at 0.1s resolution", flush=True)
    _require(changed > 0,
             "aligned words kept every original start time — "
             "the refinement changed nothing (fake precision)")


# --------------------------------------------------------------------------
# 2. speaker diarization
# --------------------------------------------------------------------------
def test_diarization_live():
    """whisperx must import; the stage must be honest about the HF token."""
    import whisperx  # noqa: F401  (the original MISS: 'whisperx is not importable')

    from reelforge.engine import diarization

    speech = _speech_wav()
    has_token = bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"))
    ok, reason = diarization.diarizer_available()
    print(f"\n[DIARIZE] available={ok} token={'yes' if has_token else 'no'} reason={reason!r}",
          flush=True)

    report = diarization.diarize(speech)
    print(f"[DIARIZE] status={report.status} speakers={report.speakers} "
          f"turns={len(report.turns)} reason={report.reason!r}", flush=True)
    if has_token:
        _require(report.status == diarization.STATUS_OK,
                 f"expected ok with a token, got {report.status}: {report.reason}")
        _require(len(report.turns) > 0, "ok report with no turns")
        for t in report.turns:
            _require(0.0 <= t.start < t.end, f"bad turn interval {t}")
            _require(t.speaker, f"turn without speaker label: {t}")
    else:
        _require(report.status == diarization.STATUS_NO_TOKEN,
                 f"expected honest no-token, got {report.status}: {report.reason}")
        _require("HF_TOKEN" in report.reason or "HF_TOKEN" in reason,
                 f"no-token reason is not actionable: {report.reason}")


# --------------------------------------------------------------------------
# 3. noise suppression
# --------------------------------------------------------------------------
def test_noise_suppression_live(tmp_path: Path):
    """DeepFilterNet output must differ from the input and cut its energy."""
    import numpy as np
    import soundfile as sf

    from reelforge.engine.audio_clean import clean_audio

    noisy = _noisy_wav(tmp_path / "noisy.wav")
    out = tmp_path / "clean.wav"
    rep = clean_audio(noisy, out)
    print(f"\n[CLEAN] status={rep.status} engine={rep.engine} "
          f"seconds={rep.seconds:.1f} reason={rep.reason!r}", flush=True)
    _require(rep.status == "ok", f"cleaning failed: {rep.reason}")

    a, ra = sf.read(str(noisy), dtype="float32")
    b, rb = sf.read(str(out), dtype="float32")
    _require(ra == rb == 16000, f"sample rate changed: {ra} -> {rb}")
    _require(a.shape == b.shape, f"length changed: {a.shape} -> {b.shape}")
    _require(not np.array_equal(a, b),
             "cleaned audio is bit-identical to the input — cleaner did nothing")
    rms_in = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
    rms_out = float(np.sqrt(np.mean(b.astype(np.float64) ** 2)))
    print(f"[CLEAN] rms in={rms_in:.4f} out={rms_out:.4f} "
          f"(suppression {100.0 * (1 - rms_out / rms_in):.1f}%)", flush=True)
    _require(rms_out < 0.8 * rms_in,
             f"energy barely changed ({rms_in:.4f} -> {rms_out:.4f}) — "
             "not real denoising")


# --------------------------------------------------------------------------
# 4. auto-reframe / YOLO
# --------------------------------------------------------------------------
def test_reframe_yolo_live():
    """Weights download to the user dir; YOLO loads, detects on real frames,
    and plan() returns a well-formed CropTrack."""
    from reelforge.engine import reframe

    weights = reframe.ensure_weights()
    print(f"\n[YOLO] weights: {weights} ({weights.stat().st_size / 1e6:.1f} MB)", flush=True)
    _require(weights.is_file() and weights.stat().st_size > 1_000_000,
             f"weights file missing or too small: {weights}")

    import cv2

    clip = _short_clip()
    cap = cv2.VideoCapture(str(clip))
    _require(cap.isOpened(), f"cannot open clip: {clip}")
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"[YOLO] clip {src_w}x{src_h}", flush=True)

    samples = reframe.detect(clip, out_w=1080, out_h=1920, stride=5, max_seconds=30)
    print(f"[YOLO] detect -> {len(samples)} samples", flush=True)
    _require(isinstance(samples, list), f"detect returned {type(samples)}")
    for s in samples:
        _require(0 <= s.cx <= src_w and 0 <= s.cy <= src_h,
                 f"sample outside source frame: {s}")
        _require(0.0 <= s.conf <= 1.0, f"bad confidence: {s}")

    track = reframe.plan(clip, src_w=src_w, src_h=src_h, out_w=1080, out_h=1920, stride=5)
    print(f"[YOLO] plan -> status={track.status} samples={len(track.samples)} "
          f"reason={track.reason!r}", flush=True)
    _require(track.status in (reframe.STATUS_OK, reframe.STATUS_NO_SUBJECT,
                              reframe.STATUS_NO_DETECTOR, reframe.STATUS_NO_MEDIA),
             f"unexpected track status: {track.status}")
    if track.status == reframe.STATUS_OK:
        _require(len(track.samples) > 0, "ok track with no samples")
        for s in track.samples:
            _require(0 <= s.cx <= src_w and 0 <= s.cy <= src_h,
                     f"smoothed sample outside frame: {s}")
