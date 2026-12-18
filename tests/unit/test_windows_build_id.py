"""Tests for _windows_build_id in reelforge.package."""
import json
from pathlib import Path

import pytest

from reelforge.package import VERSION, _windows_build_id


def _stage(tmp_path: Path, data: dict | None = None, raw: bytes | None = None) -> Path:
    parent = tmp_path / "_internal" / "reelforge"
    parent.mkdir(parents=True, exist_ok=True)
    p = parent / "_build_info.json"
    if raw is not None:
        p.write_bytes(raw)
    else:
        p.write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_clean_build(tmp_path):
    d = _stage(tmp_path, {"version": VERSION, "commit": "a" * 40, "dirty": False})
    assert _windows_build_id(d) == f"{VERSION}+{'a' * 40}"


def test_dirty_build(tmp_path):
    d = _stage(tmp_path, {"version": VERSION, "commit": "b" * 12, "dirty": True})
    assert _windows_build_id(d) == f"{VERSION}+{'b' * 12}.dirty"


def test_absent_metadata(tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    assert _windows_build_id(tmp_path) == f"{VERSION}+unknown"


@pytest.mark.parametrize("data", [
    {"version": "0.0.0", "commit": "a" * 40, "dirty": False},
    {"version": VERSION, "commit": "ZZZZ", "dirty": False},
    {"version": VERSION, "commit": "a" * 40, "dirty": "yes"},
])
def test_invalid_staged_content(tmp_path, data):
    d = _stage(tmp_path, data)
    assert _windows_build_id(d) == f"{VERSION}+unknown"


def test_oversized_metadata(tmp_path):
    d = _stage(tmp_path, raw=b"x" * 8193)
    assert _windows_build_id(d) == f"{VERSION}+unknown"
