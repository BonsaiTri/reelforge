"""Sample-clock edit, original score, subtitles and atomic QA-gated export."""

from __future__ import annotations

import json
import math
import re
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..engine.cache import _replace_retry
from ..engine.ffmpeg import ffmpeg, ffprobe
from ..engine.qa import run_qa
from ..engine.scheduler import get_scheduler
from . import Project, digest, load, save
from .motion import phrases, render_shots
from .voice import RATE, pcm, timeline


def clock(seconds):
    m, ms = divmod(round(1000 * seconds), 60000)
    return f"{m // 60:02}:{m % 60:02}:{ms // 1000:02},{ms % 1000:03}"


def effect(kind):
    t = np.arange(int(0.6 * RATE)) / RATE
    if kind == "pulse":
        return np.sin(2 * np.pi * (64 * t + 2 * (1 - np.exp(-40 * t)))) * np.exp(-9 * t)
    if kind == "tick":
        return (np.sin(5529 * t) + 0.5 * np.sin(8294 * t)) * np.exp(-32 * t)
    if kind == "rush":
        noise = np.random.default_rng(31).normal(size=len(t))
        return np.convolve(noise, np.ones(16) / 12, "same") * np.sin(np.pi * t / 0.6) ** 2
    return np.zeros_like(t)


def score(start, length, music):
    # Overlapping suspended chords, short glass plucks, no sampled assets.
    output = np.zeros(length)
    if music == "off":
        return output
    beat = 0.72 if music == "drift" else 0.5
    end = start + length / RATE
    for i in range(max(0, int(start / beat) - 6), math.ceil(end / beat)):
        chord = ((38, 45, 53, 64), (34, 41, 50, 60), (41, 48, 57, 67), (36, 43, 52, 62))[i // 4 % 4]
        base = round((i * beat - start) * RATE)
        a, b = max(0, base), min(length, base + round(6 * beat * RATE))
        if b <= a:
            continue
        t = (np.arange(a, b) - base) / RATE
        if not i % 4:
            env = np.sin(np.pi * t / (6 * beat)) ** 2
            for note in chord[:3]:
                output[a:b] += 0.24 * env * np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * t)
        if i % 2 == 0 or music == "clock":
            f = 440 * 2 ** ((chord[(i // 2) % 3 + 1] + 12 - 69) / 12)
            output[a:b] += 0.17 * np.sin(2 * np.pi * f * t) * (1 - np.exp(-90 * t)) * np.exp(-2.9 * t)
    return output


def mix(root, project, cuts):
    subtitles = []
    total = sum(c["frames"] for c in cuts) / project.fps
    with wave.open(str(root / "mix.wav"), "wb") as dest:
        dest.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        for scene, cut in zip(project.scenes, cuts, strict=True):
            start = cut["start"] / project.fps
            size = cut["frames"] * RATE // project.fps
            for group in phrases(cut["words"]):
                a, b = clock(start + group[0]["start"]), clock(start + group[-1]["end"])
                subtitles.append(
                    f"{len(subtitles) + 1}\n{a} --> {b}\n" + " ".join(w["text"] for w in group) + "\n"
                )
            speech = pcm(root / cut["audio"])
            x = np.zeros(size)
            x[: len(speech)] = speech
            fade = np.linspace(0, 1, 480)
            x[:480] *= fade
            x[len(speech) - 480 : len(speech)] *= fade[::-1]
            x *= 0.68 / max(0.08, np.abs(x).max())
            # Smooth a 10 ms voice activity envelope, with lookahead and release.
            blocks = np.pad(x, (0, (-size) % 480)).reshape(-1, 480)
            loud = np.sqrt(np.mean(blocks**2, axis=1)) > 0.008
            duck = np.convolve(np.pad(loud.astype(float), (12, 12)), np.ones(25), "valid").clip(0, 1)
            duck = np.convolve(np.pad(duck, (7, 7)), np.ones(15) / 15, "valid")
            gain = 1 - 0.72 * np.interp(np.arange(size) / 480, np.arange(len(duck)), duck)
            bed = score(start, size, project.music) * project.music_gain * gain
            fx = effect(scene.sound) * project.fx_gain
            cue = max(0, round(RATE * (cut["beat"] / project.fps - (0.3 if scene.sound == "rush" else 0))))
            count = min(len(fx), size - cue)
            if count > 0:
                x[cue : cue + count] += fx[:count] * np.minimum(1, np.arange(count)[::-1] / 480)
            t = start + np.arange(size) / RATE
            bed *= np.clip(np.minimum(t / 0.45, (total - t) / 1.1), 0, 1)
            stereo = np.column_stack((x + bed, x + bed * 0.94))
            dest.writeframes((stereo.clip(-1, 1) * 32767).astype("<i2").tobytes())
    save(root / "subtitles.srt", "\n".join(subtitles))


def loudnorm(root):
    target = "loudnorm=I=-14:TP=-2:LRA=9"
    stats = ffmpeg(
        ["-i", "mix.wav", "-af", target + ":print_format=json", "-f", "null", "-"], cwd=root, loglevel="info"
    )
    values = json.loads(re.findall(r'\{[^{}]*"input_i"[^{}]*\}', stats.stderr)[-1])
    save(root / "levels.json", values)
    return (
        target + ":linear=true:measured_I={input_i}:measured_TP={input_tp}:"
        "measured_LRA={input_lra}:measured_thresh={input_thresh}:offset={target_offset}"
    ).format(**values)


def export(root: Path, project: Project, *, log=print, speaker=None, preview=False):
    root = root.resolve()
    if preview:
        project = project.model_copy(update={"resolution": 540, "format": "mp4"})
    name = "preview" if preview else "film"
    qa_path = root / ("preview-qa.json" if preview else "qa.json")
    cuts = timeline(root, project, speaker, log)
    clips = render_shots(root, project, cuts, log)
    log("Mixing and mastering")
    mix(root, project, cuts)
    # Never put free text or absolute user paths in the concat demuxer.
    save(root / "edit.txt", "".join(f"file 'shots/{p.parent.name}/clip.mp4'\n" for p in clips))
    path = root / ("candidate." + project.format)
    with get_scheduler().acquire("encoder"):
        ffmpeg(
            [
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                "edit.txt",
                "-i",
                "mix.wav",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-af",
                loudnorm(root),
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                path.name,
            ],
            cwd=root,
        )
    frames = sum(c["frames"] for c in cuts)
    stream = next(s for s in ffprobe(path)["streams"] if s["codec_type"] == "video")
    if (
        int(stream["nb_frames"]) != frames
        or abs(float(stream["duration"]) - frames / project.fps) > 1 / project.fps
    ):
        raise RuntimeError("Assembly changed the timeline")
    log("Checking final decode, stream spec, sync and loudness")
    cues = [
        SimpleNamespace(
            text=w["text"],
            start=c["start"] / project.fps + w["start"],
            end=c["start"] / project.fps + w["end"],
        )
        for c in cuts
        for w in c["words"]
    ]
    qa = run_qa(
        path,
        edl=SimpleNamespace(duration=float(stream["duration"])),
        cues=cues,
        expect_dims=project.size,
        expected_fps=project.fps,
        run_purity=False,
        narration_end=cuts[-1]["start"] / project.fps + cuts[-1]["samples"] / RATE,
    )
    report = qa.as_dict()
    report["timing"] = dict(
        target=project.brief.seconds,
        actual=frames / project.fps,
        words=len(cues),
        interpolated=sum(w["method"] != "ctc" for c in cuts for w in c["words"]),
    )
    report["visual"] = [
        dict(
            scene=i + 1,
            check=str(p.parent.relative_to(root) / "check.json"),
            warnings={
                key: group["warningCount"]
                for key, group in load(p.parent / "check.json").items()
                if isinstance(group, dict) and group.get("warningCount")
            },
        )
        for i, p in enumerate(clips)
    ]
    save(qa_path, report)
    if not qa.ok:
        raise RuntimeError(qa.summary())
    out = root / (name + "." + project.format)
    _replace_retry(path, out)
    report.update(video=out.name, sha=digest(out), project=digest(project.model_dump()), frames=frames)
    save(qa_path, report)
    save(root / ("preview-release.json" if preview else "release.json"), report)
    log(qa.summary())
    return out
