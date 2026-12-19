"""Tests for package build invocation (B64/B65)."""
import importlib.util
import sys
from unittest.mock import patch

import pytest

from reelforge.package import PackageError, _pyinstaller, build_app


def test_pyinstaller_uses_active_interpreter():
    """_pyinstaller returns [sys.executable, '-m', 'PyInstaller']."""
    with patch.object(importlib.util, "find_spec", return_value=object()):
        assert _pyinstaller() == [sys.executable, "-m", "PyInstaller"]


def test_pyinstaller_raises_when_missing():
    """_pyinstaller raises PackageError when PyInstaller not found."""
    with patch.object(importlib.util, "find_spec", return_value=None):
        with pytest.raises(PackageError, match="not installed"):
            _pyinstaller()


def test_build_app_cmd(tmp_path, monkeypatch):
    """build_app cmd starts [sys.executable,'-m','PyInstaller',spec], no shell."""
    spec = tmp_path / "reelforge-gui.spec"
    spec.write_text("# stub")
    dist = tmp_path / "dist"
    build = tmp_path / "build"
    monkeypatch.setattr("reelforge.package.ROOT", tmp_path)
    monkeypatch.setattr("reelforge.package.DIST", dist)
    monkeypatch.setattr("reelforge.package.BUILD", build)
    monkeypatch.setattr("reelforge.package.subprocess.run",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no subprocess")))
    captured = {}
    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        captured["kw"] = kw
    monkeypatch.setattr("reelforge.package.run", fake_run)
    with patch.object(importlib.util, "find_spec", return_value=object()):
        dist.mkdir(parents=True)
        (dist / "ReelForge").mkdir()
        (dist / "ReelForge" / ("ReelForge.exe" if sys.platform == "win32" else "ReelForge")).write_text("x")
        build_app()
    cmd = captured["cmd"]
    assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
    assert str(spec) in cmd
    assert "--distpath" in cmd and str(dist) in cmd
    assert "--workpath" in cmd and str(build) in cmd
    assert "shell" not in captured["kw"]


def test_build_app_missing_spec(tmp_path, monkeypatch):
    """build_app raises PackageError when spec file is missing."""
    monkeypatch.setattr("reelforge.package.ROOT", tmp_path)
    with pytest.raises(PackageError, match="missing spec"):
        build_app()
