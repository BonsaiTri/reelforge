"""Doctor / desktop / packaging tests.

Everything here runs without FFmpeg, without a window, and without network:
the checks assert the *contract* each module promises (an honest status, a
loopback-only server, a self-test that fails loudly), not the host's luck.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from reelforge import doctor, package


# --------------------------------------------------------------------------
# doctor
# --------------------------------------------------------------------------
def test_report_shape_is_stable():
    data = doctor.report()
    assert set(data) >= {"ready", "python", "platform", "frozen", "checks", "blocking"}
    assert isinstance(data["checks"], list) and data["checks"]
    for check in data["checks"]:
        assert set(check) == {"key", "label", "status", "detail", "hint", "extra"}
        assert check["status"] in {doctor.OK, doctor.MISSING, doctor.DEGRADED}
        assert check["key"] in doctor.REQUIREMENTS


def test_blocking_lists_only_missing_required_checks():
    data = doctor.report()
    for key in data["blocking"]:
        check = next(c for c in data["checks"] if c["key"] == key)
        assert check["status"] == doctor.MISSING


def test_ffmpeg_check_reports_a_path_or_a_reason():
    checks = {c.key: c for c in doctor.check_ffmpeg()}
    assert set(checks) == {"ffmpeg", "libass", "ffprobe"}
    if checks["ffmpeg"].status == doctor.OK:
        assert "ffmpeg" in checks["ffmpeg"].detail.lower()
        assert checks["ffmpeg"].extra["path"]
    else:
        # Missing FFmpeg must never be reported as ready, and libass/probe
        # are then missing too — not silently OK.
        assert checks["ffmpeg"].status == doctor.MISSING
        assert checks["libass"].status == doctor.MISSING


def test_missing_binary_is_not_ok(monkeypatch):
    monkeypatch.setattr(doctor, "_binary", lambda name: None)
    checks = {c.key: c for c in doctor.check_ffmpeg()}
    assert checks["ffmpeg"].status == doctor.MISSING
    assert checks["libass"].status == doctor.MISSING
    assert checks["ffprobe"].status == doctor.MISSING


def test_format_report_is_ascii_only():
    # A cp1252 console raises UnicodeEncodeError on ✓/✗ — that was a real crash.
    text = doctor.format_report(doctor.report())
    text.encode("cp1252")  # must not raise


def test_doctor_cli_returns_zero(capsys):
    from reelforge import commands

    assert commands.cmd_doctor(type("A", (), {"json": False})()) == 0
    out = capsys.readouterr().out
    assert "ffmpeg" in out.lower()


def test_doctor_cli_json(capsys):
    import json

    from reelforge import commands

    assert commands.cmd_doctor(type("A", (), {"json": True})()) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["checks"]


# --------------------------------------------------------------------------
# desktop: loopback-only, and no window when there is no display
# --------------------------------------------------------------------------
def test_ui_assets_exist():
    from reelforge import desktop

    assert desktop.INDEX_HTML.is_file()
    html = desktop.INDEX_HTML.read_text(encoding="utf-8")
    assert "api/doctor" in html and "Forge it" in html


def test_pick_port_is_free_and_local():
    from reelforge import desktop

    port = desktop.pick_port("127.0.0.1")
    assert 1024 < port < 65536


def test_desktop_refuses_non_loopback_host(capsys):
    from reelforge import desktop

    assert desktop.main(["--host", "0.0.0.0", "--no-window"]) == 2
    assert "loopback" in capsys.readouterr().out.lower()


def test_desktop_errors_when_ui_missing(monkeypatch, capsys):
    from reelforge import desktop

    monkeypatch.setattr(desktop, "ui_available", lambda: False)
    assert desktop.main(["--no-window"]) == 1
    assert "ui assets missing" in capsys.readouterr().out.lower()


def test_local_server_serves_and_stops(tmp_path):
    pytest.importorskip("fastapi")
    from reelforge import desktop
    from reelforge.web import server as web_server

    app = web_server.create_app(work_root=tmp_path / "web")
    srv = desktop.LocalServer(app, "127.0.0.1")
    try:
        srv.start(timeout=20)  # raises DesktopError if it never listens
        desktop.wait_until_ready(srv.url, timeout=20)
        import urllib.request

        body = urllib.request.urlopen(srv.url + "health", timeout=10).read()
        assert b"ok" in body
    finally:
        srv.stop()


def test_open_window_returns_false_without_a_display(monkeypatch):
    from reelforge import desktop

    monkeypatch.setitem(sys.modules, "webview", None)  # import raises ImportError
    assert desktop.open_window("http://127.0.0.1:1/") is False


def test_say_survives_a_windowed_build(monkeypatch, capsys):
    """console=False builds have sys.stdout is None; printing there crashes."""
    from reelforge import desktop

    monkeypatch.setattr(sys, "stdout", None)
    desktop._say("nothing to see")  # must not raise


# --------------------------------------------------------------------------
# packaging helpers
# --------------------------------------------------------------------------
def test_spec_files_bundle_runtime_data():
    """The two bugs that shipped a broken bundle were missing data files."""
    root = Path(package.ROOT)
    assert root.is_dir() and (root / "pyproject.toml").is_file()
    gui_spec = (root / "reelforge-gui.spec").read_text(encoding="utf-8")
    cli_spec = (root / "reelforge.spec").read_text(encoding="utf-8")
    assert "reelforge/presets" in gui_spec
    assert '"index.html"' in gui_spec and '"web", "ui"' in gui_spec
    assert "reelforge/presets" in cli_spec


def test_entry_launcher_exists():
    """PyInstaller must run a plain launcher, not a package module."""
    root = Path(package.ROOT)
    entry = root / "packaging" / "entry_desktop.py"
    assert entry.is_file()
    assert "from reelforge.desktop import main" in entry.read_text(encoding="utf-8")


def test_installer_scripts_exist():
    root = Path(package.ROOT)
    assert (root / "packaging" / "windows" / "reelforge.iss").is_file()
    assert (root / "scripts" / "gui_smoke.py").is_file()


def test_app_exe_error_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "DIST", tmp_path)
    with pytest.raises(package.PackageError) as exc:
        package.app_exe()
    assert "package app" in str(exc.value)


def test_kill_tree_is_safe_on_a_dead_pid():
    package.kill_tree(999_999_999)  # must not raise


def test_verify_endpoints_fails_fast_on_a_broken_binary(monkeypatch, tmp_path):
    monkeypatch.setattr(package, "BUILD", tmp_path)
    with pytest.raises((package.PackageError, OSError, FileNotFoundError)):
        package.verify_endpoints(tmp_path / "does-not-exist.exe", timeout=5)
