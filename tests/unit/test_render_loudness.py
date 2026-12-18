import json
from types import SimpleNamespace
from pathlib import Path
import pytest
from reelforge.engine import render, ffmpeg as ff


def _proc(i, tp, oi):
    return SimpleNamespace(stderr=json.dumps({"input_i": i, "input_tp": tp, "output_i": oi}))


def test_peak_limited(monkeypatch):
    monkeypatch.setattr(ff, "ffmpeg", lambda *a, **k: _proc(-20.0, -1.0, -21.0))
    assert render._needs_precompression(Path("x"), -14.0) is True


def test_in_tolerance(monkeypatch):
    monkeypatch.setattr(ff, "ffmpeg", lambda *a, **k: _proc(-14.5, -3.0, -14.2))
    assert render._needs_precompression(Path("x"), -14.0) is False


def test_nonfinite(monkeypatch):
    monkeypatch.setattr(ff, "ffmpeg", lambda *a, **k: _proc(float("inf"), -1.0, -20.0))
    assert render._needs_precompression(Path("x"), -14.0) is False


def test_malformed(monkeypatch):
    monkeypatch.setattr(ff, "ffmpeg", lambda *a, **k: SimpleNamespace(stderr="no json"))
    assert render._needs_precompression(Path("x"), -14.0) is False
