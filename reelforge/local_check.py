"""Offline functional qualification of the three installed inference paths."""

import tempfile
from pathlib import Path


def verify_local():
    import numpy as np
    import soundfile as sf

    from .engine import audio_clean, reframe
    from .engine.tts import LocalMingTTS
    from .local_pack import asset, bundled_ming, denoiser, speech

    if not (asset("yolov8n.pt") and denoiser() and bundled_ming()):
        raise RuntimeError("Full offline pack required; remove explicit local Ming port for this test")
    detector = reframe._YoloDetector()
    detector.best(np.zeros((360, 640, 3), np.uint8))
    with tempfile.TemporaryDirectory(prefix="rf-test-") as tmp:
        root = Path(tmp)
        noise = np.random.default_rng(4).normal(0, 0.05, (32000,))
        sf.write(root / "noise.wav", noise, 16000)
        cleaned = audio_clean.clean_audio(root / "noise.wav", root / "speech.wav")
        if not cleaned.ok:
            raise RuntimeError(cleaned.reason)
        samples, rate = sf.read(cleaned.path)
        if rate != 16000 or samples.shape != noise.shape or not np.std(samples) < np.std(noise):
            raise RuntimeError("Denoiser did not reduce noise at the original sample rate and duration")
        try:
            voice = LocalMingTTS()
            if not voice.available():
                raise RuntimeError("Local Ming failed its service identity check")
            voice.synthesize("Welcome to the studio.", root / "voice.wav")
            wav, hz = sf.read(root / "voice.wav")
            if hz != 44100 or len(wav) < hz // 5 or np.std(wav) < 0.0001:
                raise RuntimeError("Local speech did not produce a valid waveform")
            return dict(
                yolo="inference",
                noise_ratio=float(np.std(samples) / np.std(noise)),
                ming_seconds=len(wav) / hz,
            )
        finally:
            speech.stop()
