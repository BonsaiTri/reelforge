import json
from pathlib import Path
from types import SimpleNamespace

from reelforge.engine import ffmpeg as ff
from reelforge.engine import render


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


# ------------------------------------------------- measurement seam (RF-05)
def test_measure_loudnorm_returns_readings(monkeypatch):
    """The single analysis pass yields the recorded measurement (RF-05)."""
    monkeypatch.setattr(ff, "ffmpeg",
                        lambda *a, **k: _proc(-20.0, -1.0, -21.0))
    m = render._measure_loudnorm(Path("x"), -14.0)
    assert m == {"input_i": -20.0, "input_tp": -1.0, "output_i": -21.0}


def test_measure_loudnorm_none_on_fferror(monkeypatch):
    def boom(*a, **k):
        raise ff.FFError("no audio stream")
    monkeypatch.setattr(ff, "ffmpeg", boom)
    assert render._measure_loudnorm(Path("x"), -14.0) is None


def test_needs_precompression_uses_passed_measurement(monkeypatch):
    """A caller-supplied measurement must not trigger another analysis pass."""
    def boom(*a, **k):
        raise AssertionError("must not re-measure when a measurement is passed")
    monkeypatch.setattr(ff, "ffmpeg", boom)
    measurement = {"input_i": -25.0, "input_tp": -2.0, "output_i": -22.0}
    assert render._needs_precompression(Path("x"), -14.0, measurement=measurement) is True
    calm = {"input_i": -14.0, "input_tp": -3.0, "output_i": -14.0}
    assert render._needs_precompression(Path("x"), -14.0, measurement=calm) is False


def test_loudnorm_filter_uses_passed_decision(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not measure when the decision is passed")
    monkeypatch.setattr(ff, "ffmpeg", boom)
    af = render._loudnorm_filter(Path("x"), -14.0, preview=False, precompressed=True)
    assert af.startswith(render._PRECOMPRESS_AF)
    af = render._loudnorm_filter(Path("x"), -14.0, preview=False, precompressed=False)
    assert af == "loudnorm=I=-14.0:TP=-1.5:LRA=11"
