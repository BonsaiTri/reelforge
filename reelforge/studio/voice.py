"""A local voice profile is never included in AI prompts or in the production document."""

from __future__ import annotations

import io
import json
import math
import re
import wave
from difflib import SequenceMatcher
from pathlib import Path
from typing import Protocol
from urllib.request import Request

import numpy as np

from ..engine.alignment import Wav2Vec2Aligner
from ..engine.ffmpeg import ffmpeg
from ..engine.network import open_restricted_service
from ..engine.scheduler import get_scheduler
from ..engine.tts import LocalMingTTS
from . import Project, digest, load, save

RATE = 48000


class Speaker(Protocol):
    identity: str

    def speak(self, text: str, out: Path) -> None: ...


def register(library: Path, audio: bytes, transcript: str, *, authorized: bool):
    if not authorized or not 1 <= len(transcript.strip()) <= 2000 or not 0 < len(audio) <= 6 * 1024**2:
        raise ValueError("Confirm authorization, provide transcript and WAV up to 6 MiB")
    with wave.open(io.BytesIO(audio)) as f:
        if not 1 <= f.getnframes() / f.getframerate() <= 60 or f.getnchannels() not in (1, 2):
            raise ValueError("Expected 1–60s mono or stereo PCM WAV")
        if len(f.readframes(f.getnframes())) != f.getnframes() * f.getnchannels() * f.getsampwidth():
            raise ValueError("Truncated reference")
    name = "voice-" + digest([digest(audio), transcript])[:20]
    library.mkdir(parents=True, exist_ok=True)
    (library / (name + ".wav")).write_bytes(audio)
    save(library / (name + ".json"), {"transcript": transcript, "authorized": True, "hash": digest(audio)})
    return name


class Ming:
    def __init__(self, library, name):
        self.tts = LocalMingTTS()
        self.reference = self.transcript = None
        with open_restricted_service(Request(self.tts.settings.base_url + "/health"), timeout=5) as r:
            health = json.loads(r.read(4096))
        if health.get("model") != self.tts.settings.model or health.get("status") != "ok":
            raise RuntimeError("Wrong local Ming service")
        if name != "builtin":
            meta = load(library / (name + ".json"))
            self.reference = (library / (name + ".wav")).read_bytes()
            if not meta["authorized"] or meta["hash"] != digest(self.reference):
                raise ValueError("Reference changed or not authorized")
            self.transcript = meta["transcript"]
        self.identity = digest([health, name, digest(self.reference), self.transcript])

    def speak(self, text, out):
        with get_scheduler().acquire("tts"):
            self.tts.synthesize(text, out, reference=self.reference, ref_text=self.transcript)


def pcm(path):
    with wave.open(str(path)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, RATE, 2):
            raise ValueError("Expected normalized mono PCM")
        return np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("float32") / 32768


def check_speech(samples):
    n = RATE // 50
    blocks = samples[: len(samples) // n * n].reshape(-1, n)
    active = np.where(np.max(np.abs(blocks), axis=1) > 0.008)[0]
    if len(active) < 5 or max(np.diff(np.r_[-1, active, len(blocks)])) > 100:
        raise ValueError("Empty speech or over two seconds of silence; regenerate this take")
    return active[0].item() / 50, (active[-1].item() + 1) / 50


def tokens(text):
    return [w for w in text.split() if any(c.isalnum() for c in w)]


def align(text, ids, step, vocabulary, window):
    # Match the collapsed acoustic character stream globally, not one independent search per word.
    chars, times = [], []
    for i, token in enumerate(ids):
        c = vocabulary.get(token, "").lower()
        if c.isalpha() and (not i or ids[i - 1] != token):
            chars.append(c)
            times.append(i * step)
    words = tokens(text)
    if not words:
        raise ValueError("No speakable words")
    keys = [re.sub("[^a-z]", "", w.lower()) for w in words]
    matches = SequenceMatcher(None, "".join(keys), "".join(chars), autojunk=False)
    found = {a + i: times[b + i] for a, b, n in matches.get_matching_blocks() for i in range(n)}
    points = {}
    offset = 0
    for i, key in enumerate(keys):
        hits = [found[k] for k in range(offset, offset + len(key)) if k in found]
        if hits and len(hits) >= len(key) / 2:
            points[i] = hits[0]
        offset += len(key)
    if len(points) < len(words) / 2:
        raise ValueError("Speech does not match English script; verify pronunciation or regenerate")
    grid = {0: window[0], **points, len(words): window[1]}
    indices = sorted(grid)
    starts = np.interp(range(len(words) + 1), indices, [grid[i] for i in indices])
    starts = np.clip(starts, 0, window[1])
    if np.any(np.diff(starts) <= 0):
        raise ValueError("Non-monotone word timing")
    return [
        dict(
            text=w,
            start=round(float(starts[i]), 4),
            end=round(float(starts[i + 1]), 4),
            method="ctc" if i in points else "interpolated",
        )
        for i, w in enumerate(words)
    ]


def timeline(root: Path, project: Project, speaker: Speaker | None = None, log=print):
    speaker = speaker or Ming(root.parent / "voices", project.voice)
    aligner = Wav2Vec2Aligner(device="cpu", local_only=True)
    fps = project.fps
    frames = 0
    cuts = []
    for i, scene in enumerate(project.scenes):
        text = scene.pronunciation or scene.narration
        key = digest([speaker.identity, text, scene.take])
        folder = root / "voice" / key
        folder.mkdir(parents=True, exist_ok=True)
        raw = folder / "source.wav"
        stamp = folder / "source.json"
        if not raw.exists() or not stamp.exists() or digest(raw) != load(stamp)["sha"]:
            log(f"Ming: take {scene.take}, scene {i + 1}")
            speaker.speak(text, raw)
            save(stamp, {"sha": digest(raw)})
        clip = folder / digest([digest(raw), scene.rate, scene.narration, "align-1"])
        wav, meta = clip.with_suffix(".wav"), clip.with_suffix(".json")
        if not meta.exists() or not wav.exists() or load(meta)["sha"] != digest(wav):
            ffmpeg(["-i", str(raw), "-af", f"atempo={scene.rate}", "-ar", str(RATE), "-ac", "1", str(wav)])
            samples = pcm(wav)
            window = check_speech(samples)
            small = folder / "alignment.wav"
            ffmpeg(["-i", str(wav), "-ar", "16000", str(small)])
            with get_scheduler().acquire("align"):
                ids, step = aligner.emissions(small)
            words = align(scene.narration, ids, step, {v: k for k, v in aligner._vocab.items()}, window)
            save(meta, dict(sha=digest(wav), samples=len(samples), words=words))
        data = load(meta)
        duration = data["samples"] / RATE
        length = math.ceil((duration + scene.pause) * fps)
        anchor = scene.anchor.casefold().split()[0].strip(".,!?:;")
        beat = next(
            (w["start"] for w in data["words"] if w["text"].casefold().strip(".,!?:;") == anchor),
            duration * 0.4,
        )
        cuts.append(
            dict(
                start=frames,
                frames=length,
                beat=round(beat * fps),
                audio=wav.relative_to(root).as_posix(),
                **data,
            )
        )
        frames += length
        log(f"Scene {i + 1}: {length} frames, {duration:.2f}s speech")
    save(
        root / "timeline.json", dict(fps=fps, frames=frames, cuts=cuts, project=digest(project.model_dump()))
    )
    return cuts
