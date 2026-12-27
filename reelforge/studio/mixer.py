"""48 kHz non-destructive bus mixer. No synthesis; only verified local PCM and catalog IDs."""

from __future__ import annotations

import math
import tempfile
import wave
from pathlib import Path

import numpy as np

from ..engine.cache import _replace_retry
from ..engine.ffmpeg import ffmpeg
from . import digest, save
from .events import Progress
from .library import decode, resolve, scan
from .motion import phrases
from .sound import direct, event_time, review
from .voice import RATE, pcm

TRACKS = ("voice", "sfx", "music", "ambience")


def clock(seconds):
    m, ms = divmod(round(1000 * seconds), 60000)
    return f"{m // 60:02}:{m % 60:02}:{ms // 1000:02},{ms % 1000:03}"


def frames(sec):
    return round(sec * RATE)


def fade(x, start, end):
    for edge, t in ((x, start), (x[::-1], end)):
        n = min(len(x), frames(t))
        if n:
            edge[:n] *= np.linspace(0, 1, n, dtype="f4")[:, None]


def loop_to(x, count, bpm):
    if len(x) >= count:
        return x[:count].copy()
    overlap = min(len(x) // 4, frames(0.18))
    if bpm:
        beat = RATE * 60 / bpm
        span = round(int((len(x) - overlap) / beat) * beat)
        if span > len(x) // 2:
            x = x[: span + overlap]
    out = np.empty((count, 2), np.float32)
    out[: len(x)] = x
    cursor = len(x)
    ramp = np.linspace(0, 1, overlap, dtype="f4")[:, None]
    while cursor < count:
        if overlap:
            out[cursor - overlap : cursor] *= 1 - ramp
            out[cursor - overlap : cursor] += x[:overlap] * ramp
        n = min(count - cursor, len(x) - overlap)
        out[cursor : cursor + n] = x[overlap : overlap + n]
        cursor += n
    return out


def duck_curve(x):
    # Ten millisecond RMS gate, 120 ms lookahead, 240 ms hold, smoothed ramp.
    x = x[:, 0]
    blocks = np.pad(x, (0, -len(x) % 480)).reshape(-1, 480)
    active = np.sqrt(np.mean(blocks**2, axis=1)) > 0.008
    hold = np.convolve(np.pad(active.astype(float), (24, 12)), np.ones(37), "valid").clip(0, 1)
    return np.convolve(np.pad(hold, (8, 8)), np.ones(17) / 17, "valid")


def place(bus, x, start):
    lo = max(0, -start)
    hi = min(len(x), len(bus) - start)
    if hi <= lo:
        raise ValueError("Audio event lies outside video")
    bus[start + lo : start + hi] += x[lo:hi]


def speech(root, p, cuts, bus):
    subtitles = []
    for c in cuts:
        start = c["start"] / p.fps
        file = (root / c["audio"]).resolve(strict=True)
        if root not in file.parents or ("sha" in c and digest(file) != c["sha"]):
            raise ValueError("Missing or changed voice take; render the project first")
        x = pcm(file)[:, None]
        rms = np.sqrt(np.mean(x * x))
        x *= min(0.72 / max(0.01, float(np.abs(x).max())), 0.14 / max(0.01, float(rms)))
        fade(x, 0.008, 0.01)
        place(bus, x, frames(start))
        for group in phrases(c["words"]):
            a, b = clock(start + group[0]["start"]), clock(start + group[-1]["end"])
            subtitles.append(
                f"{len(subtitles) + 1}\n{a} --> {b}\n" + " ".join(w["text"] for w in group) + "\n"
            )
    return "\n".join(subtitles)


def arrange(bus, kind, clips, p, cuts, assets, sources, report):
    events = []
    for c in clips:
        if c.track != kind:
            continue
        scene = p.scenes[c.scene - 1]
        at = event_time(scene, cuts[c.scene - 1], p.fps, c.event) + c.offset
        events.append((frames(at), c))
    events.sort(key=lambda pair: pair[0])
    for i, (start, c) in enumerate(events):
        item = assets[c.asset]
        path = resolve(item, sources)
        if c.trim >= item["duration"] or start >= len(bus):
            raise ValueError(f"Clip outside audio or video: {item['name']}")
        length = min(len(bus) - start, frames(c.duration) if c.duration else len(bus) - start)
        fi, fo = c.fade_in, c.fade_out
        if kind == "music":
            # Snap the incoming beat to the cut by slipping the source, not the picture.
            if item["bpm"] and not c.trim and i and item["phase"] < item["duration"] - 0.04:
                c = c.model_copy(update={"trim": item["phase"]})
            if i and not events[i - 1][1].duration:
                fi = max(fi, 0.6)
            if i + 1 < len(events) and not c.duration:
                fo = max(0.6, events[i + 1][1].fade_in)
                length = min(length, events[i + 1][0] - start + frames(fo))
        x = decode(path, length / RATE, start=c.trim)
        if c.loop:
            if len(x) < frames(0.04):
                raise ValueError("Clip too short to loop")
            x = loop_to(x, length, item["bpm"])
        else:
            x = x[:length].copy()
        # Match perceived energy while reserving peak headroom for short transients.
        x *= c.gain * min(0.86 / max(0.001, float(np.max(np.abs(x)))), 0.25 / max(0.005, item["rms"]))
        fade(x, fi, fo)
        place(bus, x, start)
        report["clips"].append(
            dict(
                **c.model_dump(),
                name=item["name"],
                sample=start,
                samples=len(x),
                actual_fades=[fi, fo],
                source_version=digest(item["stamp"]),
            )
        )


def process(bus, track, gain, temp):
    begin = frames(track.trim)
    end = len(bus) - frames(track.end_trim)
    if end <= begin:
        raise ValueError("Track trim removes the entire timeline")
    x = bus[begin:end]
    fade(x, track.fade_in, track.fade_out)
    if track.offset or begin or end < len(bus):
        x = x.copy()
        bus.fill(0)
        place(bus, x, frames(track.offset))
    bus *= gain * track.gain
    if track.bass or track.treble or track.compress:
        filters = [f"bass=g={track.bass}", f"treble=g={track.treble}"]
        if track.compress:
            filters.append("acompressor=threshold=0.12:ratio=2.5:attack=8:release=140")
        bus.tofile(temp / "in.f32")
        ffmpeg(
            [
                "-f",
                "f32le",
                "-ar",
                str(RATE),
                "-ac",
                "2",
                "-i",
                "in.f32",
                "-af",
                ",".join(filters),
                "-f",
                "f32le",
                "out.f32",
            ],
            cwd=temp,
        )
        bus[:] = np.fromfile(temp / "out.f32", dtype="<f4").reshape(-1, 2)
    peak = float(np.max(np.abs(bus)))
    if peak > 0.94:
        bus *= 0.94 / peak


def write_wave(path, x):
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        for start in range(0, len(x), RATE):
            f.writeframes((x[start : start + RATE] * 32767).round().astype("<i2").tobytes())


def mix(root, p, cuts, log=print):
    root = root.resolve()
    sources, assets, errors = scan(root.parent, log=log)
    if errors:
        log(Progress("Audio", f"Library: {len(errors)} unavailable or unreadable entries"))
    clips, decisions, team = direct(root, p, cuts, assets, log)
    size = sum(c["frames"] for c in cuts) * RATE // p.fps
    edit = p.audio
    solo = any(getattr(edit, k).solo for k in TRACKS)
    gains = dict(voice=1.0, music=p.music_gain, sfx=p.fx_gain, ambience=1.0)
    report = dict(
        rate=RATE,
        samples=size,
        clips=[],
        decisions=decisions,
        stems={},
        settings=edit.model_dump(),
        gains=gains,
    )
    message = f"Mix: {len(assets)} indexed, {len(clips)} local clips; no generated beds or effects"
    log(Progress("Audio", message))
    master = np.zeros((size, 2), np.float32)
    bus = np.empty_like(master)
    with tempfile.TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        duck = None
        for kind in TRACKS:
            track = getattr(edit, kind)
            bus.fill(0)
            audible = not track.mute and (not solo or track.solo)
            if kind == "voice":
                save(temp / "subtitles.srt", speech(root, p, cuts, bus))
            else:
                arrange(bus, kind, clips, p, cuts, assets, sources, report)
            process(bus, track, gains[kind], temp)
            if kind == "voice" and audible:
                duck = duck_curve(bus)
            elif duck is not None and np.any(bus):
                depth = track.duck
                for pos in range(0, size, RATE):
                    chunk = bus[pos : pos + RATE]
                    d = np.interp((pos + np.arange(len(chunk))) / 480, np.arange(len(duck)), duck)
                    chunk *= 1 - depth * d[:, None]
            if audible and not np.any(bus) and kind == "voice":
                raise ValueError("Narration is silent. Use explicit voice mute for a backing-only export.")
            if audible:
                master += bus
            write_wave(temp / f"{kind}.wav", bus)
            rms = float(np.sqrt(np.mean(bus**2)))
            report["stems"][kind] = dict(
                audible=audible,
                peak=round(float(abs(bus).max()), 5),
                rms_db=round(20 * math.log10(max(rms, 1e-6)), 2),
            )
        peak = float(np.max(np.abs(master)))
        if peak < 0.0001:
            raise ValueError("Silent master; check mute, solo and available audio clips")
        report["master_gain"] = min(1.0, 0.93 / peak)
        master *= report["master_gain"]
        write_wave(temp / "mix.wav", master)
        if edit.ai and edit.review and assets:
            report["review"] = review(report, team)
        save(temp / "audio-edit.json", report)
        for name in [*(f"{k}.wav" for k in TRACKS), "mix.wav", "subtitles.srt", "audio-edit.json"]:
            _replace_retry(temp / name, root / name)
    return report
