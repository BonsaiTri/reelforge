"""Tests for verify_bundled_tools — the bundle gate that ships installers."""

import os
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from reelforge.package import PackageError, verify_bundled_tools


def _cp(out="", rc=0):
    return subprocess.CompletedProcess([], rc, stdout=out, stderr="")


_SUFFIX = ".exe" if os.name == "nt" else ""
_FFMPEG_NAME = "ffmpeg" + _SUFFIX
_FFPROBE_NAME = "ffprobe" + _SUFFIX

ASS_V9 = " .. ass               V->V       Render ASS subtitles onto input video using the libass library.\n"
ASS_OLD = " ... ass      V->V       Render ASS subtitles\n"


def _setup(tmp_path, ffmpeg_out, ffprobe_out, filters_out, *, rc_ffmpeg=0, rc_ffprobe=0, rc_filters=0):
    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "bin").mkdir()
    for n in (_FFMPEG_NAME, _FFPROBE_NAME):
        (bd / "bin" / n).write_text("x")

    def side_effect(cmd, **kw):
        s = str(cmd[0])
        if "-version" in cmd:
            if _FFPROBE_NAME in s:
                return _cp(ffprobe_out, rc_ffprobe)
            return _cp(ffmpeg_out, rc_ffmpeg)
        if "-filters" in cmd:
            return _cp(filters_out, rc_filters)
        return _cp()

    return bd, side_effect


@pytest.mark.parametrize("ass_line", [ASS_V9, ASS_OLD])
def test_positive_ass_filter_formats(tmp_path, ass_line):
    bd, se = _setup(
        tmp_path,
        "ffmpeg version 6.0\n",
        "ffprobe version 6.0\n",
        ass_line,
    )
    with patch("subprocess.run", side_effect=se):
        verify_bundled_tools(bd)


def test_wrong_banner_with_substring(tmp_path):
    bd, se = _setup(
        tmp_path,
        "not ffmpeg version 6.0\n",
        "ffprobe version 6.0\n",
        ASS_V9,
    )
    with patch("subprocess.run", side_effect=se):
        with pytest.raises(PackageError):
            verify_bundled_tools(bd)



def test_false_positive_description_no_ass(tmp_path):
    bd, se = _setup(
        tmp_path,
        "ffmpeg version 6.0\n",
        "ffprobe version 6.0\n",
        " ... scale      A -> N     Scale to width x height (ass)\n",
    )
    with patch("subprocess.run", side_effect=se):
        with pytest.raises(PackageError, match="ass"):
            verify_bundled_tools(bd)


def test_invalid_flags_column(tmp_path):
    bd, se = _setup(
        tmp_path,
        "ffmpeg version 6.0\n",
        "ffprobe version 6.0\n",
        "X! ass V->V Render ASS subtitles\n",
    )
    with patch("subprocess.run", side_effect=se):
        with pytest.raises(PackageError, match="ass"):
            verify_bundled_tools(bd)


def test_launch_failure(tmp_path):
    bd, se = _setup(
        tmp_path,
        "ffmpeg version 6.0\n",
        "ffprobe version 6.0\n",
        ASS_V9,
        rc_ffmpeg=1,
    )
    with patch("subprocess.run", side_effect=se):
        with pytest.raises(PackageError):
            verify_bundled_tools(bd)


def test_timeout(tmp_path):
    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "bin").mkdir()
    for n in (_FFMPEG_NAME, _FFPROBE_NAME):
        (bd / "bin" / n).write_text("x")

    def side_effect(cmd, **kw):
        s = str(cmd[0])
        if "-version" in cmd:
            if _FFPROBE_NAME in s:
                return _cp("ffprobe version 6.0\n")
            raise subprocess.TimeoutExpired("ffmpeg", 30)
        return _cp(ASS_V9)

    with patch("subprocess.run", side_effect=side_effect):
        with pytest.raises(PackageError, match="not functional"):
            verify_bundled_tools(bd)


def test_missing_ffmpeg(tmp_path):
    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "bin").mkdir()
    (bd / "bin" / _FFPROBE_NAME).write_text("x")
    with pytest.raises(PackageError, match="missing"):
        verify_bundled_tools(bd)


def test_missing_ffprobe(tmp_path):
    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "bin").mkdir()
    (bd / "bin" / _FFMPEG_NAME).write_text("x")
    with pytest.raises(PackageError, match="missing"):
        verify_bundled_tools(bd)


def test_symlink_escape(tmp_path):
    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "bin").mkdir()
    other = tmp_path / "bundle-other"
    other.mkdir()
    for n in (_FFMPEG_NAME, _FFPROBE_NAME):
        (other / n).write_text("x")
    try:
        os.symlink(other / _FFMPEG_NAME, bd / "bin" / _FFMPEG_NAME)
    except OSError as exc:
        if getattr(exc, 'winerror', None) == 1314:
            pytest.skip("symlinks require privileges on Windows")
        raise
    (bd / "bin" / _FFPROBE_NAME).write_text("x")
    with pytest.raises(PackageError, match="outside bundle"):
        verify_bundled_tools(bd)


def test_skip_ffmpeg_blocks_installers():
    from reelforge.package import main
    rc = main(["windows", "--skip-ffmpeg"])
    assert rc == 1


def test_no_build_installer_never_called_on_missing_ffprobe(monkeypatch, tmp_path):
    """--no-build must not call the installer when ffprobe is missing."""
    from reelforge import package

    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package, "BUILD", tmp_path / "build")
    exe = tmp_path / "ReelForge" / ("ReelForge.exe" if os.name == "nt" else "ReelForge")
    exe.parent.mkdir(parents=True)
    exe.write_text("x", encoding="utf-8")

    def boom(**kw):
        raise AssertionError("build_app must not run with --no-build")

    monkeypatch.setattr(package, "build_app", boom)

    installer_called = []

    def fake_installer(*a, **k):
        installer_called.append(True)
        return tmp_path / "art"

    monkeypatch.setattr(package, "make_windows_installer", fake_installer)

    def fail_subprocess(cmd, **kw):
        raise AssertionError("subprocess.run must not be called when ffprobe is missing")

    monkeypatch.setattr(subprocess, "run", fail_subprocess)

    rc = package.main(["windows", "--no-build", "--skip-test"])
    assert rc == 1
    assert not installer_called
