"""QA audio correctness against objective, FFmpeg-generated fixtures (spec RF-05).

Every fixture is synthesised locally (sine/speech-like tones at differing
loudness and peaks, silence, no-audio, mono/stereo, hard clipping, A/V
mismatch, long narration), muxed to a real MP4, and measured by the QA gate
against the FINAL encoded file — never an intermediate WAV. The suite proves:

  * the -14 LUFS ±0.7 profile rejects quiet/loud/silent sources (visible FAIL,
    not a widened tolerance);
  * the pipeline's own loudnorm chain (loudnorm=I=-14:TP=-1.5:LRA=11) lands an
    applicable output inside the profile with true peak under the ceiling;
  * clipped sources FAIL the BS.1770 true-peak ceiling;
  * dropped audio FAILs streams AND sync; truncated audio FAILs sync;
  * channel/sample-rate policy is preserved (mono demotes to WARN, 44.1k
    accepted, stereo 48k PASS);
  * narration_end gates silently truncated voice-over.

Listening assessment with authorized real speech is NOT covered here: no
authorized speech asset ships in the repo, and the spec requires authorized
speech for that assessment (owner-gated — recorded in the implementation
ledger). Skipped when FFmpeg is absent (offline CI runs the unit suite).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from reelforge.engine import qa as qa_mod

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
needs_ffmpeg = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="needs ffmpeg + ffprobe")


def _run(argv, *, timeout=120):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, f"ffmpeg failed ({argv[-1]}): {r.stderr[-400:]}"
    return r


def _wav(tmp_path: Path, name: str, lavfi: str, *, duration: float = 2.0,
         rate: int = 48000, channels: int = 2, extra: list[str] | None = None) -> Path:
    out = tmp_path / name
    args = [FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", lavfi,
            "-t", f"{duration}", "-ar", str(rate), "-ac", str(channels)]
    if extra:
        args += extra
    args += ["-c:a", "pcm_s16le", str(out)]
    _run(args)
    return out


def _mux(tmp_path: Path, name: str, audio: Path | None, *,
         video_s: float = 2.0, audio_s: float | None = None,
         rate: int = 48000) -> Path:
    """Mux one fixture audio (or none) over a 320x240@30 colour video.

    No -shortest: stream durations keep their own lengths so A/V mismatch and
    narration-truncation fixtures stay objectively measurable.
    """
    out = tmp_path / name
    args = [FFMPEG, "-y", "-loglevel", "error",
            "-f", "lavfi", "-i",
            f"color=c=0x101418:size=320x240:rate=30:duration={video_s}"]
    if audio is not None:
        args += ["-i", str(audio)]
    args += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio is not None:
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", str(rate)]
    args += [str(out)]
    _run(args)
    return out


def _probed_audio_duration(path: Path) -> float:
    r = _run([FFPROBE, "-v", "error", "-show_entries", "stream=duration",
              "-of", "default=nw=1:nk=1", "-select_streams", "a", str(path)])
    return float(r.stdout.strip().splitlines()[0])


# ------------------------------------------------------------------ fixtures
@needs_ffmpeg
def test_quiet_fixture_fails_loudness_gate(tmp_path):
    """A -37 LUFS-ish tone must FAIL the -14±0.7 gate — visible failure, not
    repeated normalisation until a noisy metric passes."""
    quiet = _wav(tmp_path, "quiet.wav", "sine=frequency=440:sample_rate=48000",
                 extra=["-af", "volume=0.02"])
    video = _mux(tmp_path, "quiet.mp4", quiet)
    result = qa_mod.run_qa(video)
    assert not result.ok and result.verdict == "no-ship"
    assert any(c.name == "loudness" and c.status == qa_mod.FAIL for c in result.checks)


@needs_ffmpeg
def test_loudnorm_chain_lands_in_profile(tmp_path):
    """The pipeline's own loudnorm chain applied to a quiet source must ship:
    encoded loudness inside -14±0.7 and true peak under the ceiling."""
    quiet = _wav(tmp_path, "quiet2.wav", "sine=frequency=440:sample_rate=48000",
                 extra=["-af", "volume=0.02"])
    normed = tmp_path / "normed.wav"
    _run([FFMPEG, "-y", "-loglevel", "error", "-i", str(quiet),
          "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", "-ac", "2",
          "-c:a", "pcm_s16le", str(normed)])
    video = _mux(tmp_path, "normed.mp4", normed)
    result = qa_mod.run_qa(video)
    assert result.ok and result.verdict == "ship", result.summary()
    loud = next(c for c in result.checks if c.name == "loudness")
    peak = next(c for c in result.checks if c.name == "true_peak")
    assert loud.status == qa_mod.PASS, loud.detail
    assert peak.status == qa_mod.PASS, peak.detail


@needs_ffmpeg
def test_silence_fixture_fails_loudness_but_not_structure(tmp_path):
    """Digital silence: structurally fine (streams/sync/decode pass) but the
    loudness promise FAILs — intentional silence is not mistaken for a
    structural defect, and a silent 'render' is not falsely shippable."""
    silent = _wav(tmp_path, "silence.wav",
                  "anullsrc=channel_layout=stereo:sample_rate=48000")
    video = _mux(tmp_path, "silence.mp4", silent)
    result = qa_mod.run_qa(video)
    assert not result.ok
    assert any(c.name == "loudness" and c.status == qa_mod.FAIL for c in result.checks)
    streams = next(c for c in result.checks if c.name == "audio")
    sync = next(c for c in result.checks if c.name == "sync")
    decode = next(c for c in result.checks if c.name == "decode")
    assert streams.status == qa_mod.PASS
    assert sync.status == qa_mod.PASS
    assert decode.status == qa_mod.PASS
    # When the render deliberately skipped loudnorm, silence demotes to WARN.
    demoted = qa_mod.run_qa(video, loudness_required=False)
    assert demoted.ok
    assert any(c.name == "loudness" and c.status == qa_mod.WARN for c in demoted.checks)


@needs_ffmpeg
def test_clipped_fixture_fails_true_peak(tmp_path):
    """Hard-clipped audio (sine ×20 through pcm_s16le) sits at ~0 dBTP: the
    BS.1770 true-peak ceiling FAILs it — inter-sample clipping is visible."""
    clipped = _wav(tmp_path, "clipped.wav",
                   "sine=frequency=440:sample_rate=48000", extra=["-af", "volume=20"])
    video = _mux(tmp_path, "clipped.mp4", clipped)
    check = qa_mod.check_true_peak(video)
    assert check.status == qa_mod.FAIL, check.detail
    assert "clipping" in check.detail


@needs_ffmpeg
def test_no_audio_fixture_fails_streams_and_sync(tmp_path):
    """A video-only render: streams FAIL (missing audio) and sync FAILs too —
    the gate never ships a dropped audio track."""
    video = _mux(tmp_path, "noaudio.mp4", None)
    result = qa_mod.run_qa(video)
    assert not result.ok
    fails = {c.name for c in result.fails}
    assert "streams" in fails and "sync" in fails


@needs_ffmpeg
def test_channel_and_rate_policy_preserved(tmp_path):
    """Mono demotes to WARN (expected stereo, not silently accepted); 44.1k is
    an accepted rate; stereo 48k PASSes."""
    mono = _wav(tmp_path, "mono.wav", "sine=frequency=440:sample_rate=48000",
                channels=1)
    video = _mux(tmp_path, "mono.mp4", mono)
    audio = next(c for c in qa_mod.check_streams(video) if c.name == "audio")
    assert audio.status == qa_mod.WARN, audio.detail

    r44 = _wav(tmp_path, "r44.wav", "sine=frequency=440:sample_rate=44100", rate=44100)
    video44 = _mux(tmp_path, "r44.mp4", r44, rate=44100)
    checks = qa_mod.check_streams(video44)
    audio44 = next(c for c in checks if c.name == "audio")
    assert audio44.status == qa_mod.PASS, audio44.detail


@needs_ffmpeg
def test_av_mismatch_sync_fails(tmp_path):
    """Audio truncated to 0.8s over a 2.0s video: sync FAILs (drift beyond
    max(0.3s, 1%)); matched streams PASS."""
    short = _wav(tmp_path, "short.wav", "sine=frequency=440:sample_rate=48000",
                 duration=0.8)
    bad = _mux(tmp_path, "mismatch.mp4", short, video_s=2.0)
    check = qa_mod.check_sync(bad)
    assert check.status == qa_mod.FAIL, check.detail
    assert "truncated" in check.detail

    full = _wav(tmp_path, "full.wav", "sine=frequency=440:sample_rate=48000",
                duration=2.0)
    good = _mux(tmp_path, "matched.mp4", full, video_s=2.0)
    assert qa_mod.check_sync(good).status == qa_mod.PASS


@needs_ffmpeg
def test_narration_truncation_is_a_visible_failure(tmp_path):
    """A 2.0s render with narration ending at 4.0s FAILs; narration ending
    inside the render PASSes; no voice-over SKIPs."""
    narr = _wav(tmp_path, "narration.wav", "sine=frequency=300:sample_rate=48000",
                duration=4.0, extra=["-af", "volume=0.3"])
    narr_end = _probed_audio_duration(narr)
    video = _mux(tmp_path, "shortvideo.mp4", narr, video_s=2.0)
    check = qa_mod.check_narration(video, narration_end=narr_end)
    assert check.status == qa_mod.FAIL, check.detail
    assert "truncated" in check.detail
    result = qa_mod.run_qa(video, narration_end=narr_end)
    assert not result.ok
    assert any(c.name == "narration" for c in result.fails)

    covered = qa_mod.check_narration(video, narration_end=1.5)
    assert covered.status == qa_mod.PASS
    assert qa_mod.check_narration(video).status == qa_mod.SKIP


@needs_ffmpeg
def test_long_narration_objective(tmp_path):
    """Long-narration case: narration measured from the actual wav must be
    covered by the final render, and a render shorter than the narration is
    rejected — objective, no mocks."""
    narr = _wav(tmp_path, "long_narration.wav",
                "sine=frequency=220:sample_rate=48000", duration=6.0,
                extra=["-af", "volume=0.3"])
    narr_end = _probed_audio_duration(narr)
    assert narr_end >= 5.5  # the fixture really is long
    video = _mux(tmp_path, "long_covered.mp4", narr, video_s=7.0)
    assert qa_mod.check_narration(video, narration_end=narr_end).status == qa_mod.PASS
    short = _mux(tmp_path, "long_short.mp4", narr, video_s=3.0)
    assert qa_mod.check_narration(short, narration_end=narr_end).status == qa_mod.FAIL


@needs_ffmpeg
def test_run_qa_report_records_final_measurements(tmp_path):
    """The QA report (written next to the job) records the encoded-file
    measurements — spec RF-05 'record measurement and applied processing'."""
    quiet = _wav(tmp_path, "rep_quiet.wav", "sine=frequency=440:sample_rate=48000",
                 extra=["-af", "volume=0.02"])
    video = _mux(tmp_path, "report.mp4", quiet)
    report = tmp_path / "qa_report.json"
    qa_mod.run_qa(video, report_path=report)
    import json
    data = json.loads(report.read_text(encoding="utf-8"))
    names = {c["name"] for c in data["checks"]}
    assert {"loudness", "true_peak", "sync", "narration", "duration"} <= names
    loud = next(c for c in data["checks"] if c["name"] == "loudness")
    assert "LUFS" in loud["detail"]
    peak = next(c for c in data["checks"] if c["name"] == "true_peak")
    assert "dBTP" in peak["detail"]
