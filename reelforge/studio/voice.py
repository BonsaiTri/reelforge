"""A local voice profile is never included in AI prompts or in the production document."""

from __future__ import annotations

import io
import json
import math
import re
import tempfile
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
from ..engine.tts import LocalMingTTS, TtsError
from . import Project, digest, load, save
from .events import Progress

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


def prompt_excerpt(audio: bytes, transcript: str) -> tuple[bytes, str]:
    """Keep room in Ming's 512-position window for actual speech, without guessing transcript cuts."""
    with wave.open(io.BytesIO(audio)) as src:
        rate = src.getframerate()
        duration = src.getnframes() / rate
    if duration <= 10 and len(transcript) <= 180:
        return audio, transcript
    hint = "Use a clean 5–10 second voice reference with its exact English transcript."
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "reference.wav").write_bytes(audio)
        ffmpeg(["-i", "reference.wav", "-ar", "16000", "-ac", "1", "speech.wav"], cwd=folder)
        aligner = Wav2Vec2Aligner(device="cpu", local_only=True)
        with get_scheduler().acquire("align"):
            ids, step = aligner.emissions(folder / "speech.wav")
        try:
            words = align(transcript, ids, step, {v: k for k, v in aligner._vocab.items()}, (0, duration))
        except ValueError as exc:
            raise ValueError("Could not align the long reference. " + hint) from exc
    # Prefer a complete phrase before a confidently aligned next word. Remove leading silence.
    start = max(0, words[0]["start"] - 0.15)
    options = []
    for i, w in enumerate(words[1:], 1):
        length = w["start"] - start
        text = " ".join(x["text"] for x in words[:i])
        if length > 9.8 or len(text) > 180:
            break
        if length >= 2.5 and w["method"] == "ctc":
            score = (length >= 4, text.endswith((".", "?", "!")), text.endswith((",", ";")), -abs(length - 7))
            options.append((score, w["start"] - 0.045, text))
    if not options:
        raise ValueError("Could not find a safe reference boundary. " + hint)
    _, stop, excerpt = max(options)
    buf = io.BytesIO()
    with wave.open(io.BytesIO(audio)) as src, wave.open(buf, "wb") as dest:
        src.setpos(round(start * rate))
        dest.setparams(src.getparams())
        dest.writeframes(src.readframes(round((stop - start) * rate)))
    return buf.getvalue(), excerpt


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
            self.reference, self.transcript = prompt_excerpt(self.reference, meta["transcript"])
        self.identity = digest([health, name, digest(self.reference), self.transcript])

    def speak(self, text, out):
        with get_scheduler().acquire("tts"):
            try:
                self.tts.synthesize(text, out, reference=self.reference, ref_text=self.transcript)
            except TtsError as exc:
                if self.reference and "Synthesis failed" in str(exc):
                    raise TtsError(
                        "Ming could not synthesize the cloned voice. Try a clean 5–10 second WAV "
                        "with an exact transcript, or shorten the narration line."
                    ) from exc
                raise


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
    # Fail before contacting Ming, rather than silently changing a user's spoken copy.
    for i, scene in enumerate(project.scenes, 1):
        for line in (scene.narration, scene.pronunciation):
            if re.search(r"(?i)(?:^|\[|\()\s*(?:sfx|music|sound effects?|ambience|bgm|fx)\s*[:\]\-)]", line):
                raise ValueError(f"Scene {i}: move audio cues out of narration and into the audio timeline")
    if not speaker and project.voice != "builtin":
        log(Progress("Narration", "Ming: preparing authorized voice reference locally"))
    speaker = speaker or Ming(root.parent / "voices", project.voice)
    aligner = Wav2Vec2Aligner(device="cpu", local_only=True)
    fps = project.fps
    frames = 0
    cuts = []
    for i, scene in enumerate(project.scenes):
        step = (i + 1, len(project.scenes))
        text = scene.pronunciation or scene.narration
        key = digest([speaker.identity, text, scene.take])
        folder = root / "voice" / key
        folder.mkdir(parents=True, exist_ok=True)
        raw = folder / "source.wav"
        stamp = folder / "source.json"
        if not raw.exists() or not stamp.exists() or digest(raw) != load(stamp)["sha"]:
            log(Progress("Narration", f"Ming: take {scene.take}, scene {i + 1}", step=step))
            speaker.speak(text, raw)
            save(stamp, {"sha": digest(raw)})
        else:
            log(Progress("Narration", f"Ming: narration cache hit, scene {i + 1}", step=step))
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
        log(Progress("Narration", f"Scene {i + 1}: {length} frames, {duration:.2f}s speech", step=step))
    save(
        root / "timeline.json", dict(fps=fps, frames=frames, cuts=cuts, project=digest(project.model_dump()))
    )
    return cuts
