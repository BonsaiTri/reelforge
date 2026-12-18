import json
import sys
from pathlib import Path
from unittest.mock import patch
from reelforge.build_info import get_build_info
from reelforge import __version__


def _write(tmp_path, data):
    (tmp_path / "_build_info.json").write_text(json.dumps(data), encoding="utf-8")


def test_fallback_when_not_frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    r = get_build_info()
    assert r["version"] == __version__ and r["commit"] == "unknown"


def test_valid_clean(tmp_path, monkeypatch):
    _write(tmp_path, {"version": __version__, "commit": "0123456789ab", "dirty": False})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        r = get_build_info()
    assert r["commit"] == "0123456789ab" and not r["dirty"]
    assert ".dirty" not in r["build_id"]


def test_valid_dirty(tmp_path, monkeypatch):
    _write(tmp_path, {"version": __version__, "commit": "0123456789ab", "dirty": True})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        r = get_build_info()
    assert r["dirty"] and ".dirty" in r["build_id"]


def test_invalid_version_falls_back(tmp_path, monkeypatch):
    _write(tmp_path, {"version": "bad", "commit": "0123456789ab", "dirty": False})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert get_build_info()["commit"] == "unknown"


def test_invalid_sha_falls_back(tmp_path, monkeypatch):
    _write(tmp_path, {"version": __version__, "commit": "ZZZ", "dirty": False})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert get_build_info()["commit"] == "unknown"


def test_invalid_dirty_type_falls_back(tmp_path, monkeypatch):
    _write(tmp_path, {"version": __version__, "commit": "0123456789ab", "dirty": "yes"})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert get_build_info()["commit"] == "unknown"


def test_source_ignores_json(tmp_path, monkeypatch):
    _write(tmp_path, {"version": __version__, "commit": "0123456789ab", "dirty": False})
    with patch("reelforge.build_info.__file__", str(tmp_path / "build_info.py")):
        monkeypatch.setattr(sys, "frozen", False, raising=False)
        assert get_build_info()["commit"] == "unknown"
