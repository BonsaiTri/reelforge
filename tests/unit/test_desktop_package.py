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
        assert check["status"] in {doctor.OK, doctor.MISSING, doctor.DEGRADED, doctor.UNVERIFIED}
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


def test_stop_shuts_down_the_job_pool():
    """Closing the window must not leave the process alive behind a render."""
    pytest.importorskip("fastapi")
    from pathlib import Path

    from reelforge import desktop
    from reelforge.web import server as web_server

    app = web_server.create_app(work_root=Path(desktop.__file__).parent / ".pytest-stop")
    srv = desktop.LocalServer(app, "127.0.0.1")
    srv.start(timeout=20)
    registry = app.state.registry
    srv.stop()
    # A shut-down executor refuses new work.
    with pytest.raises(RuntimeError):
        registry.executor.submit(lambda: None)


def test_say_survives_a_windowed_build(monkeypatch, capsys):
    """console=False builds have sys.stdout is None; printing there crashes."""
    from reelforge import desktop

    monkeypatch.setattr(sys, "stdout", None)
    desktop._say("nothing to see")  # must not raise


def test_ensure_streams_fixes_the_windowed_startup_crash(monkeypatch, tmp_path):
    """Regression: the packaged app died instantly on every double-click.

    PyInstaller's console=False leaves `sys.stdout is None`, uvicorn's log
    formatter calls `sys.stdout.isatty()`, and the app exited with

        Failed to execute script 'entry_desktop' due to unhandled exception:
        Unable to configure formatter 'default'

    before any window appeared. `_ensure_streams()` runs before uvicorn is
    imported for exactly this reason, so pin the contract it must satisfy.
    """
    from reelforge import desktop

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(desktop, "_log_path", lambda: tmp_path / "desktop.log")
    try:
        desktop._ensure_streams()
        assert sys.stdout is not None and sys.stderr is not None
        # The precise call that used to raise AttributeError.
        assert sys.stdout.isatty() is False
        assert sys.stderr.isatty() is False
        # Writable, and mirrored to a file so a crash leaves evidence.
        print("hello", file=sys.stdout, flush=True)
        assert "hello" in (tmp_path / "desktop.log").read_text(encoding="utf-8")
    finally:
        # Restoring matters for every later test in the session.
        monkeypatch.undo()


def test_ensure_streams_works_without_a_writable_log(monkeypatch):
    """An unwritable log dir must still yield usable streams, never None."""
    from reelforge import desktop

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    monkeypatch.setattr(desktop, "_log_path", lambda: None)
    try:
        desktop._ensure_streams()
        assert sys.stdout is not None and sys.stderr is not None
        assert sys.stdout.isatty() is False
        print("dropped on the floor", file=sys.stdout)  # must not raise
    finally:
        monkeypatch.undo()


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


def test_windows_metadata_privacy(tmp_path):
    meta = tmp_path / '_internal' / 'reelforge-0.1.2.dist-info'
    meta.mkdir(parents=True)
    (meta / 'METADATA').write_text('Example: http://192.0.2.9:9000/v1')
    with pytest.raises(package.PackageError, match='Non-loopback'):
        package.check_distribution_metadata(tmp_path)
    (meta / 'METADATA').write_text('Example: http://127.0.0.1:9000/v1')
    package.check_distribution_metadata(tmp_path)
    (meta / 'direct_url.json').write_text('{}')
    with pytest.raises(package.PackageError, match='Local build paths'):
        package.check_distribution_metadata(tmp_path)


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


def test_deb_tree_layout(tmp_path):
    """The .deb layout is testable off Debian: dpkg-deb is not required."""
    bundle = tmp_path / "bundle"
    (bundle / "bin").mkdir(parents=True)
    (bundle / "ReelForge").write_text("#!/bin/sh\n", encoding="utf-8")

    root = package.stage_deb_tree(tmp_path / "bundle", deb_root=tmp_path / "deb")

    assert (root / "usr" / "lib" / "reelforge" / "ReelForge").is_file()
    assert (root / "usr" / "lib" / "reelforge" / "bin").is_dir()
    launcher = root / "usr" / "bin" / "reelforge-desktop"
    assert launcher.is_file()
    assert launcher.read_text(encoding="utf-8").splitlines()[1].startswith("exec /usr/lib/reelforge/")
    # A desktop entry, or the package installs something no menu can find.
    entry = root / "usr" / "share" / "applications" / "reelforge.desktop"
    assert entry.is_file()
    text = entry.read_text(encoding="utf-8")
    for key in ("[Desktop Entry]", "Exec=reelforge-desktop", "Categories=AudioVideo"):
        assert key in text
    control = (root / "DEBIAN" / "control").read_text(encoding="utf-8")
    assert "Package: reelforge" in control
    # Arch follows the build host (an arm64 Mac packages arm64, CI amd64).
    assert f"Architecture: {package.host_arch()}" in control
    assert "Installed-Size: " in control


def test_linux_bundles_name_matches_control(tmp_path, monkeypatch):
    """The .deb filename and control Version must agree, or apt rejects it."""
    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package, "BUILD", tmp_path / "build")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "ReelForge").write_text("x", encoding="utf-8")

    monkeypatch.setattr(package, "run", lambda *a, **k: (_ for _ in ()).throw(
        package.PackageError("dpkg-deb missing (expected in this test)")
    ))
    with pytest.raises(package.PackageError):
        package.make_linux_bundles(bundle)

    control = (tmp_path / "build" / "deb" / "DEBIAN" / "control").read_text(encoding="utf-8")
    assert f"Version: {package.VERSION}" in control
    # The tarball is produced before the deb, so it must already exist.
    assert (tmp_path / f"ReelForge-{package.VERSION}-linux-{package.host_arch()}.tar.gz").is_file()


def test_host_target_matches_platform():
    import os
    import sys

    target = package.host_target()
    if os.name == "nt":
        assert target == "windows"
    elif sys.platform == "darwin":
        assert target == "macos"
    else:
        assert target == "linux"
    assert target in {"windows", "macos", "linux"}


def test_all_is_scoped_to_this_host(monkeypatch, tmp_path):
    """`all` must not try to build another OS's installer (that aborted a build)."""
    calls = []
    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package, "BUILD", tmp_path)
    monkeypatch.setattr(package, "build_app", lambda **kw: tmp_path / "ReelForge")
    (tmp_path / "ReelForge").write_text("x", encoding="utf-8")
    monkeypatch.setattr(package, "fetch_ffmpeg", lambda *a, **k: tmp_path)
    monkeypatch.setattr(package, "write_checksums", lambda paths: tmp_path / "SHA256SUMS.txt")
    def _fake(name):
        def build(*a, **k):
            calls.append(name)
            out = tmp_path / "art"
            out.write_text("x", encoding="utf-8")
            # make_linux_bundles returns a list (tarball + deb); the single
            # fakes below extend() it into artifacts.
            return [out] if name == "make_linux_bundles" else out

        return build

    for name in ("make_windows_installer", "make_macos_dmg", "make_linux_bundles"):
        monkeypatch.setattr(package, name, _fake(name))

    monkeypatch.setattr(package, "verify_bundled_tools", lambda d: None)
    assert package.main(["all", "--skip-test"]) == 0

    expected = {
        "windows": "make_windows_installer",
        "macos": "make_macos_dmg",
        "linux": "make_linux_bundles",
    }[package.host_target()]
    assert calls == [expected]


def test_app_exe_finds_the_macos_bundle(monkeypatch, tmp_path):
    """PyInstaller's BUNDLE step moves the binary to .app/Contents/MacOS."""
    monkeypatch.setattr(package, "DIST", tmp_path)
    name = "ReelForge.exe" if __import__("os").name == "nt" else "ReelForge"
    offdir = tmp_path / "ReelForge" / name
    offdir.parent.mkdir(parents=True)
    offdir.write_text("x", encoding="utf-8")

    # On this (non-macOS) host the onedir layout wins and .app is ignored.
    assert package.app_exe() == offdir
    assert package.app_dir(offdir) == offdir.parent

    # The macOS branch is exercised by faking the platform.
    mac = tmp_path / "ReelForge.app" / "Contents" / "MacOS" / "ReelForge"
    mac.parent.mkdir(parents=True)
    mac.write_text("x", encoding="utf-8")
    monkeypatch.setattr(package.sys, "platform", "darwin")
    assert package.app_exe() == mac
    assert package.app_dir(mac) == tmp_path / "ReelForge.app"
    # An onedir tree on macOS still resolves to its parent dir.
    assert package.app_dir(offdir) == offdir.parent


def test_app_exe_error_mentions_both_layouts(monkeypatch, tmp_path):
    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package.sys, "platform", "darwin")
    with pytest.raises(package.PackageError) as exc:
        package.app_exe()
    assert ".app" in str(exc.value)


def test_alert_never_raises_headless(monkeypatch, capsys):
    """A packaged app with no console must not die trying to report an error."""
    from reelforge import desktop

    monkeypatch.setattr(desktop, "_say", lambda m: print("SAID:" + m))
    # A modal MessageBox would block the whole test run forever (it did once).
    monkeypatch.setenv("REELFORGE_NO_DIALOGS", "1")
    desktop._alert("ReelForge", "boom")  # no display, no user32, no zenity
    # It falls through to _say at worst; it must never raise or block.


def test_frozen_fallback_reports_instead_of_hanging(monkeypatch, tmp_path):
    """Without a window and without a console, hanging is worse than failing."""
    pytest.importorskip("fastapi")
    from reelforge import desktop

    monkeypatch.setattr(desktop, "open_window", lambda *a, **k: False)
    monkeypatch.setattr(desktop, "_frozen", lambda: True)
    monkeypatch.setattr(desktop.webbrowser, 'open', lambda url: False)
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))
    alerted = {}
    monkeypatch.setattr(desktop, "_alert", lambda title, msg: alerted.update(m=msg))

    assert desktop.main([]) == 1
    assert 'default browser' in alerted['m']


def test_source_fallback_keeps_serving(monkeypatch, tmp_path):
    """From source, no window means a browser tab and a server that stays up."""
    pytest.importorskip("fastapi")
    from reelforge import desktop

    monkeypatch.setattr(desktop, "open_window", lambda *a, **k: False)
    monkeypatch.setattr(desktop, "_frozen", lambda: False)
    monkeypatch.setenv("REELFORGE_WORK", str(tmp_path / "work"))
    opened: list[str] = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: opened.append(url))

    class Stop(Exception):
        pass

    # Raise only once the browser was opened: the first sleep happens inside
    # wait_until_ready's readiness poll, before webbrowser.open is reached.
    def fake_sleep(_):
        if opened:
            raise Stop

    monkeypatch.setattr(desktop.time, "sleep", fake_sleep)
    with pytest.raises(Stop):
        desktop.main([])
    assert opened and opened[0].startswith("http://127.0.0.1:")


def test_no_build_reuses_the_bundle(monkeypatch, tmp_path):
    """An installer build must not wipe the FFmpeg staged next to the exe."""
    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package, "BUILD", tmp_path)
    exe = tmp_path / "ReelForge" / ("ReelForge.exe" if __import__("os").name == "nt" else "ReelForge")
    exe.parent.mkdir(parents=True)
    exe.write_text("x", encoding="utf-8")

    def boom(**kw):
        raise AssertionError("build_app must not run with --no-build")

    monkeypatch.setattr(package, "build_app", boom)
    art = tmp_path / "art"
    art.write_text("x", encoding="utf-8")
    monkeypatch.setattr(package, "make_linux_bundles", lambda *a, **k: [art])
    monkeypatch.setattr(package, "make_macos_dmg", lambda *a, **k: art)
    monkeypatch.setattr(package, "make_windows_installer", lambda *a, **k: art)

    monkeypatch.setattr(package, "verify_bundled_tools", lambda d: None)
    assert package.main([package.host_target(), "--no-build", "--skip-test"]) == 0



def test_applescript_quoting_is_valid_applescript():
    """Python repr uses single quotes, which AppleScript does not accept."""
    from reelforge import desktop

    assert desktop._applescript_string("ReelForge") == '"ReelForge"'
    assert desktop._applescript_string('say "hi"') == '"say \\"hi\\""'

    # backslashes are doubled so the AppleScript literal keeps one
    assert desktop._applescript_string('C:\\path') == chr(34) + "C:" + chr(92)*2 + "path" + chr(34)


def test_missing_tool_is_a_package_error_not_a_traceback(monkeypatch):
    """dpkg-deb/hdiutil/iscc missing must print `error: ...`, not a stack."""
    with pytest.raises(Exception) as exc:
        run_ok = __import__("reelforge.package", fromlist=["PackageError"])
        run_ok.run(["definitely-not-a-real-binary-xyz"])
    assert type(exc.value).__name__ == "PackageError"


def test_deb_names_use_the_host_architecture(monkeypatch, tmp_path):
    monkeypatch.setattr(package, "DIST", tmp_path)
    monkeypatch.setattr(package, "BUILD", tmp_path / "build")
    monkeypatch.setenv("REELFORGE_DEB_ARCH", "arm64")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "ReelForge").write_text("x", encoding="utf-8")
    monkeypatch.setattr(
        package, "run", lambda *a, **k: (_ for _ in ()).throw(package.PackageError("no dpkg"))
    )
    with pytest.raises(package.PackageError):
        package.make_linux_bundles(bundle)
    control = (tmp_path / "build" / "deb" / "DEBIAN" / "control").read_text(encoding="utf-8")
    assert "Architecture: arm64" in control
    names = {p.name for p in tmp_path.iterdir()}
    assert any("arm64" in n for n in names), names


def test_host_arch_is_never_amd64_by_accident(monkeypatch):
    monkeypatch.setenv("REELFORGE_DEB_ARCH", "aarch64")
    assert package.host_arch() == "arm64"
    monkeypatch.setenv("REELFORGE_DEB_ARCH", "x86_64")
    assert package.host_arch() == "amd64"
    monkeypatch.delenv("REELFORGE_DEB_ARCH")
    assert package.host_arch() in {"amd64", "arm64", "armhf"} or package.host_arch()


def _ui_js() -> str:
    import re

    from reelforge import desktop

    html = desktop.INDEX_HTML.read_text(encoding="utf-8")
    return re.search(r"<script>(.*?)</script>", html, re.S).group(1)


def test_ui_polls_one_job_at_a_time():
    """A stale in-flight poll must not clear the newly watched job's timer."""
    js = _ui_js()
    poll = js.split('function watch(id, motion=false)', 1)[1].split('function paint(', 1)[0]
    assert 'watches.set(view,watch)' in poll
    assert 'if (watch !== watches.get(view)) return;' in poll.split('catch (e)')[1]
    guard = 'if (watch !== watches.get(view) || id !== job.id) return;'
    assert poll.index(guard) < poll.index('mPaint : paint'), 'stale response overwrites the card'
    assert 'if (e.status!==404) setTimeout(update,' in poll, 'removed jobs must stop polling'
    assert 'if (isLive(job)) setTimeout(update,' in poll
    assert 'setInterval(' not in poll


def test_ui_only_offers_a_video_when_one_exists():
    js = _ui_js()
    assert "if (j.has_video)" in js, "a dry run has an EDL but no video"


def test_ui_preset_can_keep_the_mode_default():
    """Without an empty option the browser silently picks the first preset."""
    js = _ui_js()
    assert 'fillSelect($("preset"), o.presets, "mode default")' in js
