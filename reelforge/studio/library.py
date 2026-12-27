"""Read-only local media catalog. The only path authority is the operator's source list."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from pathlib import Path

import numpy as np
from pydantic import Field

from ..engine.ffmpeg import ffmpeg_bin, ffprobe_bin
from . import Record, digest, load, save
from .events import Progress

EXTENSIONS = set(".wav .wave .mp3 .flac .ogg .oga .opus .m4a .aac .aif .aiff .wma .caf .mka .webm".split())
# No nested playlists, network protocols or external media references.
INPUT = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "wav,mp3,flac,ogg,mov,mp4,m4a,3gp,3g2,mj2,aac,aiff,asf,caf,matroska,webm",
]
LOCK = threading.RLock()


class Sources(Record):
    sfx: list[str] = Field(default_factory=list, max_length=128)
    music: list[str] = Field(default_factory=list, max_length=128)
    ambience: list[str] = Field(default_factory=list, max_length=128)
    describe: bool = False


class Tag(Record):
    asset: str
    description: str = Field(min_length=1, max_length=140)
    tags: list[str] = Field(max_length=8)


class Descriptions(Record):
    items: list[Tag] = Field(max_length=4)


def tokens(text):
    return {t for t in re.findall(r"[^\W_]+", text.casefold()) if len(t) > 1 and not t.isdigit()}


def local(path):
    if not path.is_absolute() or str(path).startswith(("\\\\", "//")):
        raise ValueError("Use absolute local paths, not URLs or network shares")
    if any(linked(p) for p in (path, *path.parents)):
        raise ValueError("Linked audio sources are not allowed")
    return path.resolve(strict=True)


def linked(path):
    # Windows junctions can escape a root or form a cycle; is_junction needs Python 3.12.
    return path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 0x400)


def candidates(root, base, errors):
    if root.is_file():
        yield root
        return

    def skipped(exc):
        errors.append(f"Unavailable folder: {exc.filename}")

    for current, folders, files in os.walk(root, onerror=skipped):
        parent = Path(current)
        keep = []
        for name in folders:
            child = parent / name
            try:
                if child != base and not linked(child):
                    keep.append(name)
            except OSError as exc:
                skipped(exc)
        folders[:] = keep
        for name in files:
            yield parent / name


def signature(path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def resolve(item, sources):
    path = local(Path(item["path"]))
    if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
        raise ValueError("Missing audio file")
    if not any(path == Path(root) or Path(root) in path.parents for root in getattr(sources, item["kind"])):
        raise ValueError("Audio file outside configured sources")
    if signature(path) != item["stamp"]:
        raise ValueError("Audio changed; rescan library")
    return path


def decode(path, seconds, *, start=0.0, rate=48000, channels=2):
    cmd = [
        ffmpeg_bin(),
        "-nostdin",
        "-v",
        "error",
        *INPUT,
        "-ss",
        str(start),
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-t",
        str(seconds),
        "-ar",
        str(rate),
        "-ac",
        str(channels),
        "-f",
        "f32le",
        "pipe:1",
    ]
    buf = subprocess.run(cmd, capture_output=True, check=True, timeout=120).stdout
    x = np.frombuffer(buf, dtype="<f4").reshape(-1, channels)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("No finite audio")
    return x


def rhythm(env):
    # Onset autocorrelation at 100 Hz. Abstain on weak or very short material.
    if len(env) < 400:
        return 0, 0.0
    onset = np.maximum(np.diff(env), 0)
    y = onset - onset.mean()
    lag = max(range(32, 101), key=lambda k: float(y[:-k] @ y[k:]))
    if y[:-lag] @ y[lag:] < 0.16 * (y @ y) or not np.any(onset):
        return 0, 0.0
    phase = max(range(lag), key=lambda k: float(onset[k::lag].sum()))
    return round(6000 / lag, 1), (phase + 1) / 100


def analyze(path, kind):
    cmd = [
        ffprobe_bin(),
        "-v",
        "error",
        *INPUT,
        "-select_streams",
        "a:0",
        "-of",
        "json",
        "-show_entries",
        "stream=duration:format=duration:format_tags=title,artist,genre,comment,mood,bpm,description",
        str(path),
    ]
    info = json.loads(subprocess.run(cmd, capture_output=True, check=True, timeout=15).stdout)
    meta = info["format"]
    duration = float(meta.get("duration") or info["streams"][0]["duration"])
    if not 0.01 <= duration <= 86400:
        raise ValueError("Invalid duration")
    tags = {k.lower(): str(v)[:100] for k, v in meta.get("tags", {}).items()}
    x = decode(path, min(60, duration), rate=12000, channels=1).ravel()
    env = np.sqrt(np.mean(np.pad(x, (0, -len(x) % 120)).reshape(-1, 120) ** 2, axis=1))
    peak = float(np.max(np.abs(x)))
    if peak < 0.0001:
        raise ValueError("Silent source")
    rms = float(np.sqrt(np.mean(x * x)))
    attack = int(np.argmax(env)) / 100
    bpm, phase = rhythm(env)
    if tags.get("bpm", "").isdigit() and 30 <= int(tags["bpm"]) <= 300:
        bpm = int(tags["bpm"])
    energy = round(min(1.0, rms / peak * 2.4), 3)
    bright = float(np.mean(np.signbit(x[1:]) != np.signbit(x[:-1]))) > 0.12
    words = tokens(" ".join([path.parent.name, path.stem, *tags.values()]))
    mood = tags.get("mood") or next(
        (w for w in ("dark", "calm", "tense", "happy", "dramatic", "ambient", "uplifting") if w in words),
        None,
    )
    mood = mood or ("driving" if bpm >= 115 or energy > 0.65 else "gentle" if energy < 0.35 else "steady")
    words.update([kind, mood, "bright" if bright else "warm", "short" if duration < 2 else "sustained"])
    return dict(
        name=path.name,
        metadata=tags,
        tags=sorted(words),
        duration=round(duration, 4),
        attack=attack,
        rms=round(rms, 6),
        peak=round(peak, 6),
        energy=energy,
        mood=mood,
        bpm=bpm,
        phase=phase,
        description=f"{path.stem}: {mood}, {duration:.2f}s, {'bright' if bright else 'warm'}",
    )


def describe(items, log):
    from .director import Directors

    if not items:
        return
    ai = Directors(timeout=35, retries=0)
    for i in range(0, len(items), 4):
        batch = {a["id"]: a for a in items[i : i + 4]}
        try:
            data = [
                {k: a[k] for k in ("id", "kind", "description", "tags", "bpm", "energy")}
                for a in batch.values()
            ]
            answer = ai.ask(
                "sound librarian",
                Descriptions,
                "Suggest search tags and concise descriptions from metadata only. Copy exact id into asset. "
                + json.dumps(data),
            )
            for row in answer.items:
                if row.asset in batch:
                    a = batch[row.asset]
                    a.update(
                        description=row.description,
                        tags=sorted(set(a["tags"]) | tokens(" ".join(row.tags)[:300])),
                        enriched=True,
                    )
        except RuntimeError:
            log(Progress("Audio", "Local description model unavailable. Kept measured tags."))
            break


def read_library(base):
    path = base / ".sound-library.json"
    if not path.exists():
        return Sources(), {}, []
    data = load(path)
    return Sources.model_validate(data["sources"]), data["assets"], data["errors"]


def scan(base, sources=None, log=print):
    base = base.resolve()
    with LOCK:
        previous, old, read_errors = read_library(base)
        configured = sources is not None
        sources = (sources or previous).model_copy(deep=True)
        assets, errors = {}, []
        for kind in ("sfx", "music", "ambience"):
            roots = []
            for raw in getattr(sources, kind):
                try:
                    root = local(Path(raw).expanduser())
                    if root == base or base in root.parents:
                        raise ValueError(
                            "Keep sources separate from Studio outputs and private voice profiles"
                        )
                    if not root.is_dir() and (not root.is_file() or root.suffix.lower() not in EXTENSIONS):
                        raise ValueError("Expected an audio file or folder")
                except (ValueError, OSError) as e:
                    if configured:
                        raise ValueError(f"Invalid local source: {raw}. {e}") from e
                    errors.append("Unavailable source: " + raw)
                    roots.append(raw)
                    continue
                roots.append(str(root))
                for file in candidates(root, base, errors):
                    if file.suffix.lower() not in EXTENSIONS:
                        continue
                    try:
                        if not file.is_file():
                            continue
                        path = local(file)
                        if path != root and root not in path.parents:
                            raise ValueError("Outside source")
                        key = digest([kind, os.path.normcase(str(path))])[:16]
                        if key in assets:
                            continue
                        stamp = signature(path)
                        if old.get(key, {}).get("stamp") == stamp:
                            assets[key] = old[key].copy()
                        else:
                            assets[key] = dict(
                                id=key, path=str(path), kind=kind, stamp=stamp, **analyze(path, kind)
                            )
                    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as e:
                        errors.append(f"{file.name}: {type(e).__name__}")
            setattr(sources, kind, list(dict.fromkeys(roots)))
        if sources.describe:
            describe([a for a in assets.values() if not a.get("enriched")], log)
        if configured or assets != old or errors != read_errors:
            save(
                base / ".sound-library.json", dict(sources=sources.model_dump(), assets=assets, errors=errors)
            )
        return sources, assets, errors


def search(assets, query="", kind="", limit=60):
    terms = tokens(query)
    hits = []
    for item in assets.values():
        if kind and item["kind"] != kind:
            continue
        text = " ".join([item["name"], item["description"], *item["tags"]]).casefold()
        score = sum(1 + (t in item["tags"]) for t in terms if t in text)
        if not terms or score or query == item["id"]:
            hits.append((-score, item["id"]))
    return [assets[key] for _, key in sorted(hits)[:limit]]
