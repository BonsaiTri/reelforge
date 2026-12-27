"""QA-gated delivery and audio-only rebuilds from a locked picture and speech timeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

from ..engine.cache import _replace_retry
from ..engine.ffmpeg import ffmpeg, ffprobe
from ..engine.qa import FAIL, run_qa
from ..engine.scheduler import get_scheduler
from . import Project, digest, load, save
from .events import Progress
from .mixer import clock as clock
from .mixer import mix
from .motion import render_shots
from .voice import RATE, timeline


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


def picture(project):
    return digest(
        project.model_dump(
            exclude={
                "audio": True,
                "music": True,
                "music_gain": True,
                "fx_gain": True,
                "format": True,
                "scenes": {"__all__": {"sound"}},
            }
        )
    )


def lock_legacy(root, original):
    """Capture an old release only if its on-disk board *and* cut list are still current."""
    path = root / "release.json"
    if not path.is_file() or not (root / "timeline.json").is_file():
        return
    report = load(path)
    if "picture" in report or report.get("project") != digest(original):
        return
    timeline_data = load(root / "timeline.json")
    if timeline_data["project"] == report["project"]:
        save(
            root / "picture.json",
            dict(
                picture=picture(Project.model_validate(original)),
                release=report["sha"],
                cuts=timeline_data["cuts"],
            ),
        )


def locked(root, p):
    if (root / "project.json").exists():
        lock_legacy(root, load(root / "project.json"))
    if not (root / "picture.json").exists() or not (root / "release.json").exists():
        raise ValueError("Render a master before remixing")
    lock = load(root / "picture.json")
    report = load(root / "release.json")
    if lock["release"] != report["sha"] or lock["picture"] != picture(p):
        raise ValueError("Picture or narration changed. Render a master instead of remixing.")
    clips = []
    for visual in report["visual"]:
        folder = (root / visual["check"]).resolve().parent
        if folder.parent != root / "shots" or not re.fullmatch("[0-9a-f]{64}", folder.name):
            raise ValueError("Invalid shot cache")
        path = folder / "clip.mp4"
        if path.is_symlink() or not path.is_file() or digest(path) != load(folder / "verified.json")["sha"]:
            raise ValueError("Missing or modified shot. Render a master instead.")
        clips.append(path)
    if len(lock["cuts"]) != len(p.scenes) or len(clips) != len(p.scenes):
        raise ValueError("Incomplete picture lock")
    return lock["cuts"], clips


def assemble(root, project, clips, frames, *, protect_peaks=False):
    save(root / "edit.txt", "".join(f"file 'shots/{p.parent.name}/clip.mp4'\n" for p in clips))
    path = root / ("candidate." + project.format)
    with get_scheduler().acquire("encoder"):
        filters = loudnorm(root)
        if protect_peaks:
            # Reserve additional headroom for AAC transients. Compensate limiter lookahead,
            # keep automatic makeup gain off, and limit at 4x the delivery rate.
            filters += (
                ",aresample=192000,alimiter=limit=0.69:level=0:latency=1:attack=5:release=70,aresample=48000"
            )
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
                filters,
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
    stream = next(s for s in ffprobe(path)["streams"] if s["codec_type"] == "video")
    if (
        int(stream["nb_frames"]) != frames
        or abs(float(stream["duration"]) - frames / project.fps) > 1 / project.fps
    ):
        raise RuntimeError("Assembly changed the timeline")
    return path


def export(root: Path, project: Project, *, log=print, speaker=None, preview=False, remix=False):
    root = root.resolve()
    if preview and remix:
        raise ValueError("Remix targets the master, not the preview")
    if preview:
        project = project.model_copy(update={"resolution": 540, "format": "mp4"})
    name = "preview" if preview else "film"
    qa_path = root / ("preview-qa.json" if preview else "qa.json")
    if remix:
        log(Progress("Audio", "Audio-only: verifying cached narration and locked shots"))
        cuts, clips = locked(root, project)
    else:
        cuts = timeline(root, project, speaker, log)
        clips = render_shots(root, project, cuts, log)
    log(Progress("Audio", "Mixing and mastering"))
    audio = mix(root, project, cuts, log)
    frames = sum(c["frames"] for c in cuts)
    path = assemble(root, project, clips, frames)
    log(Progress("Validation", "Checking final decode, stream spec, sync and loudness"))
    cues = [
        SimpleNamespace(
            text=w["text"],
            start=c["start"] / project.fps + w["start"],
            end=c["start"] / project.fps + w["end"],
        )
        for c in cuts
        for w in c["words"]
    ]
    voice = project.audio.voice
    shift = voice.offset - voice.trim
    end = cuts[-1]["start"] / project.fps + cuts[-1]["samples"] / RATE + shift
    options = dict(
        edl=SimpleNamespace(duration=frames / project.fps),
        cues=cues,
        expect_dims=project.size,
        expected_fps=project.fps,
        run_purity=False,
        narration_end=end if audio["stems"]["voice"]["audible"] else None,
    )
    qa = run_qa(path, **options)
    failures = [check for check in qa.checks if check.status == FAIL]
    retry = None
    if len(failures) == 1 and failures[0].name == "true_peak":
        log(Progress("Validation", "AAC peak exceeded target; retrying from PCM with extra limiter headroom"))
        retry = failures[0].detail
        path = assemble(root, project, clips, frames, protect_peaks=True)
        qa = run_qa(path, **options)
    report = qa.as_dict()
    if retry:
        report["initial_peak_failure"] = retry
    report["audio_edit"] = {k: audio[k] for k in ("stems", "decisions", "master_gain")}
    report["audio_edit"]["review"] = audio.get("review")
    if shift or voice.end_trim:
        message = "Voice timing edited: captions and animation remain locked to the original speech"
        log(Progress("Validation", message))
        report["audio_edit"]["voice_shift"] = shift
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
    report.update(
        video=out.name,
        sha=digest(out),
        project=digest(project.model_dump()),
        frames=frames,
        picture=picture(project),
    )
    save(qa_path, report)
    save(root / ("preview-release.json" if preview else "release.json"), report)
    if not preview:
        save(root / "picture.json", dict(picture=report["picture"], release=report["sha"], cuts=cuts))
    log(Progress("Validation", qa.summary()))
    return out
