"""Per-frame 'interestingness' signals: audio energy, spectral novelty, motion.

These are the cheap, deterministic half of the ranking. The LLM judges what the
words *mean*; this judges what the file actually does. Neither is sufficient alone.
"""

from __future__ import annotations

import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ffmpeg as ff
from .cache import Cache

ANALYSIS_HZ = 10.0
_MOTION_W, _MOTION_H = 160, 90


@dataclass(frozen=True)
class Signals:
    hz: float
    rms_db: np.ndarray      # per-frame short-term loudness
    flux: np.ndarray        # spectral novelty (impacts, screams, cuts in audio)
    hf: np.ndarray          # high-frequency ratio (gunfire, clatter, hiss)
    motion: np.ndarray      # frame-to-frame change
    brightness: np.ndarray

    @property
    def n(self) -> int:
        return len(self.rms_db)

    @property
    def duration(self) -> float:
        return self.n / self.hz

    def _slice(self, arr: np.ndarray, start: float, end: float) -> np.ndarray:
        a = max(0, int(start * self.hz))
        b = min(self.n, int(np.ceil(end * self.hz)))
        if b <= a:
            return np.zeros(1)
        return arr[a:b]

    def window(self, start: float, end: float) -> dict[str, float]:
        rms = self._slice(self.rms_db, start, end)
        return {
            "rms_mean": float(np.mean(rms)),
            "rms_max": float(np.max(rms)),
            "flux_mean": float(np.mean(self._slice(self.flux, start, end))),
            "flux_max": float(np.max(self._slice(self.flux, start, end))),
            "hf_mean": float(np.mean(self._slice(self.hf, start, end))),
            "motion_mean": float(np.mean(self._slice(self.motion, start, end))),
            "motion_max": float(np.max(self._slice(self.motion, start, end))),
            "brightness": float(np.mean(self._slice(self.brightness, start, end))),
        }

    def total_flux(self, start: float, end: float) -> float:
        """Sum of novelty in a window: 'how much happens here'."""
        return float(np.sum(self._slice(self.flux, start, end)))


# --------------------------------------------------------------------------
# audio
# --------------------------------------------------------------------------
def _read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        n = w.getnframes()
        raw = w.readframes(n)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def _audio_signals(wav: Path, hz: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = _read_wav(wav)
    sr = 16000
    hop = int(sr / hz)
    win = 1024
    n = max(1, len(x) // hop)
    rms = np.zeros(n, dtype=np.float32)
    flux = np.zeros(n, dtype=np.float32)
    hf = np.zeros(n, dtype=np.float32)

    window = np.hanning(win).astype(np.float32)
    freqs = np.fft.rfftfreq(win, 1 / sr)
    hf_mask = freqs > 4000.0
    prev = None

    for i in range(n):
        chunk = x[i * hop : i * hop + win]
        if chunk.size < win:
            chunk = np.pad(chunk, (0, win - chunk.size))
        rms[i] = 20 * np.log10(max(1e-6, float(np.sqrt(np.mean(chunk**2)))))

        spec = np.abs(np.fft.rfft(chunk * window))
        total = float(np.sum(spec)) + 1e-9
        hf[i] = float(np.sum(spec[hf_mask])) / total
        if prev is not None:
            flux[i] = float(np.sum(np.maximum(0.0, spec - prev))) / total
        prev = spec

    # Normalise flux to a stable 0..1-ish scale (raw sums vary with audio level).
    if flux.max() > 0:
        flux = flux / (np.percentile(flux, 99) + 1e-9)
    return rms, np.clip(flux, 0, 1), hf


# --------------------------------------------------------------------------
# motion
# --------------------------------------------------------------------------
def _motion_signals(proxy: Path, hz: float) -> tuple[np.ndarray, np.ndarray]:
    cmd = [
        ff.ffmpeg_bin(),
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(proxy),
        "-vf",
        f"scale={_MOTION_W}:{_MOTION_H},format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    frame_size = _MOTION_W * _MOTION_H
    motion: list[float] = []
    bright: list[float] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    prev = None
    try:
        while True:
            buf = proc.stdout.read(frame_size)
            if len(buf) < frame_size:
                break
            cur = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
            bright.append(float(cur.mean()))
            motion.append(0.0 if prev is None else float(np.abs(cur - prev).mean()))
            prev = cur
    finally:
        # A hung ffmpeg would otherwise keep holding the pipe after a Ctrl+C
        # (the first one only sets the cancel flag; the second raises here).
        # proc.kill() is a no-op if it already exited cleanly.
        proc.kill()
        proc.stdout.close()
        proc.wait()

    if not motion:
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
    return np.asarray(motion, dtype=np.float32), np.asarray(bright, dtype=np.float32)


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------
def build(media, audio_wav: Path, proxy: Path, cache: Cache) -> Signals:
    key = {
        "audio": cache.digest_file(audio_wav),
        "proxy": cache.digest_file(proxy),
        "hz": ANALYSIS_HZ,
        "v": 2,
    }
    d = cache.dir_for("signals", key)
    out = d / "signals.npz"

    if not Cache.hit(out, min_bytes=100):
        rms, flux, hf = _audio_signals(audio_wav, ANALYSIS_HZ)
        motion, bright = _motion_signals(proxy, ANALYSIS_HZ)

        # Align lengths (audio and video may differ by a frame or two).
        n = min(len(rms), len(motion))
        payload = {
            "rms_db": rms[:n],
            "flux": flux[:n],
            "hf": hf[:n],
            "motion": motion[:n],
            "brightness": bright[:n],
        }
        np.savez_compressed(out, **payload)
        (d / "summary.json").write_text(
            json.dumps({k: {"mean": float(v.mean()), "max": float(v.max())}
                        for k, v in payload.items()}, indent=2)
        )

    data = np.load(out)
    return Signals(
        hz=ANALYSIS_HZ,
        rms_db=data["rms_db"],
        flux=data["flux"],
        hf=data["hf"],
        motion=data["motion"],
        brightness=data["brightness"],
    )
