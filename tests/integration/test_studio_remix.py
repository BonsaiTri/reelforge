"""A real, offline audio edit and re-mux against deterministic FFmpeg test signals."""

import shutil
import subprocess

import pytest

from reelforge.engine.ffmpeg import ffmpeg, ffmpeg_bin
from reelforge.studio import Brief, Placement, digest, load, save
from reelforge.studio.director import manual_board
from reelforge.studio.finish import export, picture
from reelforge.studio.library import Sources, scan


def video_hash(file):
    return subprocess.check_output(
        [ffmpeg_bin(), "-v", "error", "-i", str(file), "-map", "0:v", "-c", "copy", "-f", "hash", "-"],
        timeout=30,
    )


@pytest.mark.integration
@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs FFmpeg")
def test_remix_preserves_voice_and_video_and_keeps_last_good_export(tmp_path, monkeypatch):
    monkeypatch.setenv("REELFORGE_NETWORK_MODE", "strict-offline")
    root = (tmp_path / "studio" / "fixture").resolve()
    project = manual_board(Brief(topic="Audio QC", script=["Check the levels."]))
    project.resolution = 540
    project.audio.ai = False
    project.audio.auto_sfx = False
    shot = root / "shots" / ("a" * 64)
    shot.mkdir(parents=True)
    video = shot / "clip.mp4"
    ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=960x540:r=30:d=6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(video),
        ]
    )
    save(shot / "check.json", {})
    save(shot / "verified.json", {"sha": digest(video)})
    source = root / "speech.wav"
    bed = tmp_path / "bed.wav"
    for output, hz, length in [(source, 240, 5), (bed, 680, 2)]:
        ffmpeg(["-f", "lavfi", "-i", f"sine=f={hz}:r=48000:d={length}", str(output)])
    cut = dict(start=0, frames=180, beat=30, samples=240000, words=[], audio=source.name, sha=digest(source))
    save(root / "picture.json", dict(release="before", picture=picture(project), cuts=[cut]))
    save(
        root / "release.json",
        dict(sha="before", visual=[dict(check=str((shot / "check.json").relative_to(root)))]),
    )
    _, assets, _ = scan(root.parent, Sources(music=[str(bed)]))
    project.audio.clips = [Placement(asset=next(iter(assets)), track="music", scene=1, loop=True)]
    first = export(root, project, remix=True)
    original = digest(first)
    video_before = video_hash(first)
    files = (source, bed, video, root / "voice.wav")
    checksums = [digest(path) for path in files]
    project.audio.music.mute = True
    second = export(root, project, remix=True)
    assert digest(second) != original
    assert video_before == video_hash(second)
    assert [digest(path) for path in files] == checksums
    assert digest(root / "voice.wav") == digest(root / "mix.wav")
    report = load(root / "release.json")
    assert report["ok"] and not report["audio_edit"]["stems"]["music"]["audible"]
    project.audio.voice.mute = True
    with pytest.raises(ValueError, match="Silent master"):
        export(root, project, remix=True)
    assert digest(second) == report["sha"]
    assert load(root / "release.json") == report
