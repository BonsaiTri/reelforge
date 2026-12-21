"""One-click packaging for the ReelForge desktop app.

`python -m reelforge.package <target>` where target is one of:

    app        PyInstaller onedir bundle (dist/ReelForge/)          all OS
    onefile    single executable (dist/ReelForge.exe)               all OS
    windows    app + Inno Setup installer -> dist/ReelForge-Setup-x.y.z.exe
    macos      app + .app bundle + .dmg (via hdiutil)                macOS
    linux      app + AppImage-style tarball and .deb                 Linux
    ffmpeg     download a static FFmpeg so the installer is self-contained

Why a module instead of three shell scripts: the same steps (stage the bundle,
copy the GUI asset, verify the binary starts and answers /health, write the
checksum) must run identically on all three platforms, and only the *wrapper*
(Inno Setup, hdiutil, dpkg-deb, linuxdeploy) is platform specific.

Every target ends with the same self-test: launch the packaged binary with
`--exit-when-ready` and require it to print a URL and exit 0. A build that
cannot start is not a build.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"
APP_NAME = "ReelForge"


def _read_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("version"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return "0.0.0"


VERSION = _read_version()

# Static FFmpeg builds, pinned per platform so an installer rebuild pulls the
# same FFmpeg.
#
# * Windows: Gyan 9.0.2, SHA256 cross-checked against WinGet and release metadata.
# * Linux: one BtbN auto-build archive with both tools. Pinned to
#   the specific auto-build the moving `latest` tag pointed at when this was
#   written (N-128352 = commit ec887b13a8); bump both URLs together to a newer
#   auto-build tag.
# * macOS: there is no official static build, so the .dmg ships builds from
#   Martin Riedl's static build server (ffmpeg.martin-riedl.de) — one zip per
#   tool, built with libass + fontconfig, which is what the `ass` filter
#   (subtitle burn-in, a core feature) requires. The URLs embed an epoch
#   timestamp, so each version is immutable and re-downloadable.
# Override per-run with REELFORGE_FFMPEG_URL (a single archive containing both
# tools replaces the whole table).
_FFMPEG_BUILD = "autobuild-2026-11-03-12-50"
_FFMPEG_TAG = "ffmpeg-N-128352-gec887b13a8"
_FFMPEG_MACOS_ARM64 = "https://ffmpeg.martin-riedl.de/download/macos/arm64/1789931890_9.0.2"
_FFMPEG_MACOS_X86_64 = "https://ffmpeg.martin-riedl.de/download/macos/amd64/1789931006_9.0.2"
FFMPEG_URLS: dict[str, list[str]] = {
    "win32": [
        "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-full_build.zip",
    ],
    "linux": [
        f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{_FFMPEG_BUILD}/{_FFMPEG_TAG}-linux64-gpl.tar.xz",
    ],
    "darwin-arm64": [
        f"{_FFMPEG_MACOS_ARM64}/ffmpeg.zip",
        f"{_FFMPEG_MACOS_ARM64}/ffprobe.zip",
    ],
    "darwin-x86_64": [
        f"{_FFMPEG_MACOS_X86_64}/ffmpeg.zip",
        f"{_FFMPEG_MACOS_X86_64}/ffprobe.zip",
    ],
}


def _ffmpeg_key() -> str:
    """FFMPEG_URLS key for this host (darwin is split per architecture)."""
    if os.name == "nt":
        return "win32"
    if sys.platform == "darwin":
        machine = platform.machine().lower()
        return "darwin-x86_64" if machine in {"x86_64", "amd64", "x64"} else "darwin-arm64"
    return sys.platform


class PackageError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[package] {msg}", flush=True)


def kill_tree(pid: int) -> None:
    """Kill a process and its children.

    A PyInstaller onedir app is a bootloader parent plus a child that owns the
    real work; `terminate()` on the parent leaves the child holding
    `ReelForge.exe` open, and the next build then fails on Windows with
    `PermissionError: Access is denied` while replacing the bundle.
    """
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
        )
    else:
        try:
            os.killpg(os.getpgid(pid), 15)
        except OSError:
            pass


def run(cmd: list[str], **kw) -> None:
    log("$ " + " ".join(cmd))
    try:
        proc = subprocess.run(cmd, **kw)
    except OSError as exc:
        # A missing dpkg-deb/iscc/hdiutil used to escape as a raw traceback
        # instead of the one-line `error: ...` the CLI promises.
        raise PackageError(f"cannot run {cmd[0]!r}: {exc}") from exc
    if proc.returncode != 0:
        raise PackageError(f"command failed ({proc.returncode}): {' '.join(cmd)}")


def _pyinstaller() -> list[str]:
    """PyInstaller argv from the *active* interpreter, never a global one.

    `shutil.which("pyinstaller")` finds whatever is first on PATH, which on
    Windows was a system-wide Python with none of the app's dependencies — the
    build then produced a bundle with no fastapi and failed self-test.
    """
    import importlib.util
    if importlib.util.find_spec("PyInstaller") is None:
        raise PackageError(
            "pyinstaller is not installed for THIS interpreter (uv pip install pyinstaller)"
        )
    return [sys.executable, "-m", "PyInstaller"]


# --------------------------------------------------------------------------
# PyInstaller
# --------------------------------------------------------------------------
def build_app(*, onefile: bool = False) -> Path:
    """Build the bundle. Returns the executable path.

    A locked staging directory must be freed by closing its staged instance;
    never kill processes or delete other directories automatically.
    """
    spec = ROOT / "reelforge-gui.spec"
    if not spec.is_file():
        raise PackageError(f"missing spec: {spec}")
    # Never stop installed or user-run instances to build a package.
    DIST.mkdir(exist_ok=True)
    # PyInstaller rejects --onefile when a .spec is given ("makespec options not
    # valid when a .spec file is given"), so the onefile variant is expressed in
    # the spec through the REELFORGE_ONEFILE env var it reads at build time.
    env = dict(os.environ)
    if onefile:
        env["REELFORGE_ONEFILE"] = "1"
    args = [*_pyinstaller(), str(spec), "--noconfirm", "--distpath", str(DIST), "--workpath", str(BUILD)]
    run(args, cwd=str(ROOT), env=env)
    exe_name = APP_NAME + (".exe" if os.name == "nt" else "")
    exe = DIST / exe_name if onefile else DIST / APP_NAME / exe_name
    if not exe.is_file():
        raise PackageError(f"expected build output missing: {exe}")
    if not onefile:
        # PyInstaller's onedir build writes its EXE to the dist *root* first and
        # only then copies it into dist/ReelForge/. That leftover top-level
        # copy is a booby trap: it is a real, double-clickable executable with
        # no `_internal/` beside it, so launching it dies with
        #   Failed to load Python DLL '...\dist\_internal\python313.dll'
        # The app people should run is dist/ReelForge/ReelForge.exe (and the
        # installed copy in %LOCALAPPDATA%\Programs\ReelForge), so drop it.
        stray = DIST / exe_name
        if stray.is_file():
            stray.unlink()
            log(f"removed onedir leftover {stray}")
    return exe


def self_test(exe: Path, *, timeout: float = 120.0) -> str:
    """Start the packaged app, require it to report a live URL, then exit.

    This is the check that catches the two failure modes a build can have:
    the binary does not start at all, or it starts but the GUI assets were not
    bundled (a blank window nobody notices until a user opens it).

    The URL comes from `--ready-file` rather than stdout because the shipped
    Windows build has `console=False`, so it has no stdout at all.

    Note this runs the binary with a console attached. The failure mode that
    only appears with *no* console (`sys.stdout is None` breaking uvicorn's log
    formatter) is covered by `verify_windowed()`, which is why both run.
    """
    ready = BUILD / "self-test.url"
    ready.unlink(missing_ok=True)
    cmd = [str(exe), "--no-window", "--exit-when-ready", "--ready-file", str(ready)]
    log("self-test: " + " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise PackageError(f"packaged app exited {proc.returncode}:\n{out[-2000:]}")
    url = ready.read_text(encoding="utf-8").strip() if ready.is_file() else ""
    if "http://127.0.0.1:" not in url:
        raise PackageError(
            "packaged app did not report a URL"
            + (f" (no ready file; it exited {proc.returncode})" if not out else f":\n{out[-2000:]}")
        )
    if "UI assets missing" in out:
        raise PackageError("packaged app lost the GUI asset (index.html not bundled)")
    log("self-test ok: " + url)
    return url


def verify_windowed(exe: Path, *, timeout: float = 180.0) -> None:
    """Launch the app with NO console at all, as a user double-click does.

    `self_test()` cannot catch this class of failure: it runs the binary with a
    console attached, so `sys.stdout` is a real stream. The shipped Windows
    build has `console=False`, where `sys.stdout` is `None`, and uvicorn's log
    formatter calls `sys.stdout.isatty()` — which raised
    `AttributeError: 'NoneType' object has no attribute 'isatty'` and surfaced
    as `Failed to execute script 'entry_desktop' due to unhandled exception:
    Unable to configure formatter 'default'`. The app died instantly on every
    double-click while `self_test` kept passing, because it never ran without a
    console.

    On Windows the process is started with DETACHED_PROCESS|CREATE_NO_WINDOW,
    which reproduces the GUI boot exactly. Elsewhere stdout/stderr are
    redirected to devnull, which is the closest portable equivalent.
    """
    import urllib.request

    ready = BUILD / "windowed.url"
    ready.unlink(missing_ok=True)
    kwargs: dict = {}
    if os.name == "nt":
        # DETACHED_PROCESS (0x8) + CREATE_NO_WINDOW (0x8000000): no console is
        # ever attached, so the child sees sys.stdout is None.
        kwargs["creationflags"] = 0x8 | 0x8000000
    else:
        kwargs["start_new_session"] = True
    log("windowed self-test: " + str(exe))
    proc = subprocess.Popen(
        [str(exe), "--no-window", "--ready-file", str(ready)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        **kwargs,
    )
    try:
        url = ""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if ready.is_file():
                candidate = ready.read_text(encoding="utf-8").strip()
                if candidate.startswith("http"):
                    url = candidate
                    break
            # Exit before writing a URL means it crashed on startup — exactly
            # the bug this check exists for.
            if proc.poll() is not None:
                raise PackageError(
                    f"windowed launch exited {proc.returncode} before reporting a URL "
                    "(a console-less launch must still start)"
                )
            time.sleep(0.2)
        if not url:
            raise PackageError("windowed launch never reported its URL")
        with urllib.request.urlopen(url, timeout=60) as resp:
            if resp.status != 200:
                raise PackageError(f"windowed launch served HTTP {resp.status}")
        log("windowed self-test ok: " + url)
    finally:
        kill_tree(proc.pid)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()


def verify_endpoints(exe: Path, *, timeout: float = 180.0) -> None:
    """Start the app, hit /health, /, /api/options, /api/doctor, then stop it.

    `--exit-when-ready` proves startup; this proves the pipeline behind the
    window answers. Runs against the identical server the GUI uses.
    """
    import urllib.error
    import urllib.request

    ready = BUILD / "verify.url"
    ready.unlink(missing_ok=True)
    proc = subprocess.Popen(
        [str(exe), "--no-window", "--ready-file", str(ready)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=(os.name != "nt"),
    )
    try:
        url = None
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if ready.is_file():
                candidate = ready.read_text(encoding="utf-8").strip()
                if candidate.startswith("http"):
                    url = candidate
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        if not url:
            raise PackageError("server never reported its URL")
        url = url.rstrip("/")  # joined below; a trailing slash yields "//health"
        for path, want in (
            ("/health", b"ok"),
            ("/api/options", b"modes"),
            ("/api/doctor", b"checks"),
            ("/", b"Drop a video here"),
        ):
            # urlopen raises HTTPError on a 404, which says nothing about which
            # route was missing; name the path in the message instead.
            try:
                with urllib.request.urlopen(url + path, timeout=60) as resp:
                    body = resp.read()
            except urllib.error.HTTPError as exc:
                raise PackageError(f"{path} returned HTTP {exc.code}") from exc
            if want not in body:
                raise PackageError(f"{path} did not return expected content: {body[:200]!r}")
        log("endpoint check ok: /health, /api/options, /api/doctor, /")
    finally:
        kill_tree(proc.pid)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()


# --------------------------------------------------------------------------
# FFmpeg bundling
# --------------------------------------------------------------------------
def _ffmpeg_target_bin() -> Path:
    """Where the packaged FFmpeg/FFprobe live.

    Windows and Linux: <bundle>/bin. macOS: the runnable bundle is the .app
    itself (PyInstaller's BUNDLE consumes dist/ReelForge into it), and staged
    tools go to Contents/Resources — the data area — where
    engine.ffmpeg.bundled_dir() looks and hdiutil ships into the .dmg. A
    dist/ReelForge/bin staging would never make it into the .app.
    """
    if sys.platform == "darwin":
        app = DIST / f"{APP_NAME}.app"
        if app.is_dir():
            return app / "Contents" / "Resources" / "bin"
    return DIST / APP_NAME / "bin"


def fetch_ffmpeg(dest: Path | None = None) -> Path:
    """Download the pinned static FFmpeg/FFprobe into the bundle so the
    installer needs no separate FFmpeg install.

    Each platform pins one or more archives (macOS ships one zip per tool).
    The staged binaries must be executable AND built with the `ass` filter —
    subtitle burn-in is a core feature and a libass-less build would make
    every caption render fail (see reelforge.engine.ffmpeg for the user-facing
    error).
    """
    key = _ffmpeg_key()
    # REELFORGE_FFMPEG_URL pins an exact build for reproducible installers
    # (a single archive containing both tools replaces the whole table).
    override = os.environ.get("REELFORGE_FFMPEG_URL")
    urls = [override] if override else FFMPEG_URLS.get(key)
    if not urls:
        log(f"no portable FFmpeg for {key}; the app will use the system build")
        return Path()
    target_bin = dest or _ffmpeg_target_bin()
    target_bin.mkdir(parents=True, exist_ok=True)
    names = ["ffmpeg.exe", "ffprobe.exe"] if os.name == "nt" else ["ffmpeg", "ffprobe"]
    if key != 'win32' and all((target_bin / n).is_file() for n in names):
        log(f"FFmpeg already staged in {target_bin}")
        return target_bin

    cache = BUILD / "downloads"
    cache.mkdir(parents=True, exist_ok=True)
    for url in urls:
        # The URL basename alone would collide across darwin archs (both ship
        # "ffmpeg.zip"), so key the cache file by a hash of the full URL.
        archive = cache / (hashlib.sha1(url.encode()).hexdigest()[:12] + "-" + url.rsplit("/", 1)[1])
        if not archive.is_file():
            log(f"downloading {url}")
            # A User-Agent header is required: ffmpeg.martin-riedl.de returns
            # 403 for the default `Python-urllib` agent.
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ReelForge packaging)"})
            with urllib.request.urlopen(req) as resp, open(archive, "wb") as dst:  # noqa: S310 - fixed https URL
                shutil.copyfileobj(resp, dst)
        if key == 'win32':
            expected = '759d0a9831c436a0eb331ad36f236c06cb04aaa0005da46571f0e9d3d9206f6b'
            if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
                raise PackageError(f'Wrong Windows FFmpeg SHA256; replace {archive.name} in build/downloads')
        log(f"extracting {archive.name}")
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                for member in zf.namelist():
                    base = member.rsplit("/", 1)[-1]
                    if key == 'win32' and base.lower() == 'license':
                        (target_bin / 'FFmpeg-LICENSE.txt').write_bytes(zf.read(member))
                    if base in names:
                        with zf.open(member) as src, open(target_bin / base, "wb") as dst:
                            shutil.copyfileobj(src, dst)
        else:
            with tarfile.open(archive) as tf:
                for member in tf.getmembers():
                    base = member.name.rsplit("/", 1)[-1]
                    if member.isfile() and base in names:
                        with tf.extractfile(member) as src, open(target_bin / base, "wb") as dst:
                            shutil.copyfileobj(src, dst)
    for n in names:
        f = target_bin / n
        if not f.is_file():
            raise PackageError(f"FFmpeg archives did not contain {n}")
        f.chmod(0o755)
    log(f"staged FFmpeg in {target_bin}")
    return target_bin


def verify_bundled_tools(bundle_dir: Path) -> None:
    """Fail closed if bundled ffmpeg/ffprobe are missing, broken, or lack ASS.

    Checks both ``bin`` (Windows/Linux) and ``Contents/Resources/bin`` (macOS
    .app).  Rejects symlinks that escape the bundle directory.  Runs each tool
    with a bounded subprocess timeout, verifies the version banner starts with
    ``ffmpeg`` / ``ffprobe``, and confirms ffmpeg has the ``ass`` filter by
    splitting the ``--filters`` output on whitespace (not substring match).
    """
    if bundle_dir.suffix == ".app":
        bin_dir = bundle_dir / "Contents" / "Resources" / "bin"
    else:
        bin_dir = bundle_dir / "bin"

    suffix = ".exe" if os.name == "nt" else ""
    resolved_bundle = bundle_dir.resolve()

    resolved: dict[str, Path] = {}
    for name in ("ffmpeg", "ffprobe"):
        tool = bin_dir / (name + suffix)
        if not tool.is_file():
            raise PackageError(f"bundled {name} missing: {tool}")
        try:
            real = tool.resolve()
        except OSError as exc:
            raise PackageError(f"cannot resolve {tool}: {exc}") from exc
        if not real.is_relative_to(resolved_bundle):
            raise PackageError(
                f"{name} resolves outside bundle ({real}): symlink escape rejected"
            )
        resolved[name] = real

    for name, path in resolved.items():
        try:
            proc = subprocess.run(
                [str(path), "-version"],
                capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PackageError(f"bundled {name} not functional: {exc}") from exc
        if proc.returncode != 0:
            raise PackageError(
                f"bundled {name} exited {proc.returncode}: {(proc.stderr or '')[:500]}"
            )
        first_line = (proc.stdout or "").split("\n", 1)[0].strip()
        if not first_line.startswith(name + " version "):
            raise PackageError(
                f"bundled {name} wrong executable: '{first_line}' "
                f"(expected version line starting with '{name}')"
            )

    # ASS filter check — exact column match via split, not substring bypass.
    try:
        proc = subprocess.run(
            [str(resolved["ffmpeg"]), "-filters"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PackageError(f"cannot query ffmpeg filters: {exc}") from exc
    if proc.returncode != 0:
        raise PackageError(
            f"ffmpeg -filters exited {proc.returncode}: {(proc.stderr or '')[:500]}"
        )
    found_ass = False
    for line in (proc.stdout or "").splitlines():
        cols = line.split()
        if (len(cols) >= 3 and cols[1] == "ass" and cols[2] == "V->V"
                and len(cols[0]) in (2, 3)
                and all(c in ".TSC" for c in cols[0])):
            found_ass = True
            break
    if not found_ass:
        raise PackageError(
            "bundled ffmpeg lacks the 'ass' filter (subtitle burn-in will fail)"
        )
    log(f"bundled tools verified in {bin_dir}")

# --------------------------------------------------------------------------
# platform wrappers
# --------------------------------------------------------------------------
def _windows_build_id(exe_dir: Path) -> str:
    """Read the build stamp from a PyInstaller onedir bundle.

    Returns ``VERSION+<commit>`` or ``VERSION+<commit>.dirty``, falling back to
    ``VERSION+unknown`` when the metadata file is absent, corrupt, oversized,
    or fails validation.
    """
    import json
    import re

    fallback = f"{VERSION}+unknown"
    try:
        root = exe_dir.resolve()
        p = (root / "_internal" / "reelforge" / "_build_info.json").resolve()
        if not p.is_relative_to(root):
            return fallback
        with p.open("rb") as fh:
            raw = fh.read(8193)
        if len(raw) > 8192:
            return fallback
        data = json.loads(raw)
    except (OSError, ValueError, RuntimeError):
        return fallback
    if not isinstance(data, dict):
        return fallback
    if data.get("version") != VERSION:
        return fallback
    commit = data.get("commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{12,64}", commit):
        return fallback
    dirty = data.get("dirty")
    if not isinstance(dirty, bool):
        return fallback
    return VERSION + "+" + commit + (".dirty" if dirty else "")


def check_distribution_metadata(exe_dir: Path) -> None:
    """Refuse stale editable installs and literal non-loopback service examples."""
    import ipaddress
    import re

    internal = exe_dir / '_internal'
    for lib in internal.glob('libdf/*.pyd'):
        if re.search(rb'(?i)[a-z]:/users/[^/]+/[.]cargo', lib.read_bytes().replace(b'\\', b'/')):
            raise PackageError('Rust build path in DeepFilterLib. Rebuild with --remap-path-prefix.')
    for entry in internal.glob('*.dist-info'):
        if any((entry / name).exists() for name in ('direct_url.json', 'uv_cache.json')):
            raise PackageError('Local build paths in distribution metadata; rebuild the bundle')
    for path in internal.glob('reelforge-*.dist-info/METADATA'):
        text = path.read_text('utf-8')
        for host in re.findall(r'https?://((?:\d{1,3}\.){3}\d{1,3})\b', text):
            if not ipaddress.ip_address(host).is_loopback:
                raise PackageError('Non-loopback address in application metadata; rebuild the bundle')


def verify_local_pack(root: Path) -> None:
    """Guard the private staging directory, not an arbitrary third-party download."""
    import json

    expected = json.loads((ROOT / 'packaging/windows/local-models.json').read_text())
    for path in (root, *root.rglob('*')):
        if path.is_symlink() or getattr(path, 'is_junction', lambda: False)():
            raise PackageError('Offline pack contains a link')
        if path.name in {'direct_url.json', 'uv_cache.json', '.env', 'tts.json'} or (
            path.suffix.lower() in {'.mp4', '.wav', '.mp3', '.flac', '.mov', '.m4a', '.webm'}
        ):
            raise PackageError('Unexpected media or metadata in offline pack')
    for name, digest in expected.items():
        path = root / name
        if not path.is_file() or sha256(path) != digest:
            raise PackageError(f'Missing or unexpected model: {name}')
    if not (root / 'models.json').is_file() or not (root / 'ming/python/python.exe').is_file():
        raise PackageError('Incomplete local pack')
    if sha256(root / 'ming/server.py') != sha256(ROOT / 'tools/ming_local_server.py'):
        raise PackageError('Stale speech worker; rebuild the offline pack')


def make_windows_installer(exe_dir: Path) -> Path:
    check_distribution_metadata(exe_dir)
    iss = ROOT / "packaging" / "windows" / "reelforge.iss"
    if not iss.is_file():
        raise PackageError(f"missing Inno Setup script: {iss}")
    build_id = _windows_build_id(exe_dir)
    if build_id == f"{VERSION}+unknown":
        raise PackageError(
            "cannot determine build provenance (build_id is 'unknown'); "
            "build from a Git checkout with Git on PATH"
        )
    # Copy the two fixed Ming helper scripts into bundle_dir/tools/ so the
    # Inno Setup installer ships them without manual copying.
    _ming_tools = ("ming_local_server.py", "start_reelforge_with_ming.ps1")
    _tools_src = ROOT / "tools"
    _tools_dst = exe_dir / "tools"
    _tools_dst.mkdir(parents=True, exist_ok=True)
    for _name in _ming_tools:
        shutil.copy2(_tools_src / _name, _tools_dst / _name)
    iscc = shutil.which("iscc") or shutil.which("ISCC")
    if not iscc:
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Inno Setup 6" / "ISCC.exe"
        iscc = str(cand) if cand.is_file() else None
    if not iscc:
        raise PackageError("Inno Setup not found (winget install JRSoftware.InnoSetup)")
    label = 'Offline-' if (exe_dir / 'local/models.json').is_file() else ''
    base_name = f'ReelForge-Setup-{label}{build_id}'
    run([iscc, f"/DAppVersion={VERSION}", f"/DSourceDir={exe_dir}",
         f"/DOutputDir={DIST}", f"/DOutputBaseFilename={base_name}", str(iss)])
    out = DIST / f'{base_name}.exe'
    if not out.is_file():
        raise PackageError(f"Inno Setup did not produce {out}")
    out.with_suffix('.exe.sha256').write_text(f'{sha256(out)}  {out.name}\n', encoding='ascii', newline='\n')
    return out


def make_macos_dmg(app_dir: Path) -> Path:
    if sys.platform != "darwin":
        raise PackageError("macOS packaging must run on macOS (needs hdiutil)")
    # PyInstaller's BUNDLE step (in reelforge-gui.spec) emits a real
    # `ReelForge.app`; shipping the raw onedir tree in a dmg gives users a
    # folder of loose files with no Info.plist instead of a double-clickable app.
    app = DIST / f"{APP_NAME}.app"
    src = app if app.is_dir() else app_dir
    if src is not app:
        log(f"warning: {app.name} missing, packaging the raw bundle directory")
    dmg = DIST / f"ReelForge-{VERSION}.dmg"
    dmg.unlink(missing_ok=True)
    staging = BUILD / "dmg"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    target = staging / src.name
    if src.is_dir() and src.suffix == ".app":
        shutil.copytree(src, target, symlinks=True)
    else:
        shutil.copytree(src, target, symlinks=True)
    # Drag-to-install affordance.
    (staging / "Applications").symlink_to("/Applications", target_is_directory=True)
    run(["hdiutil", "create", "-volname", f"{APP_NAME} {VERSION}", "-srcfolder", str(staging),
         "-ov", "-format", "UDZO", str(dmg)])
    return dmg


def stage_deb_tree(app_dir: Path, *, deb_root: Path | None = None) -> Path:
    """Lay out a .deb filesystem tree and return its root.

    Split out of `make_linux_bundles` so the layout can be tested on any OS:
    `dpkg-deb` only exists on Debian-family hosts, but a wrong path or a
    missing menu entry is a defect regardless of where it was built.
    """
    deb_root = root = (deb_root or (BUILD / "deb"))
    if deb_root.exists():
        shutil.rmtree(deb_root)
    (deb_root / "usr" / "lib").mkdir(parents=True)
    shutil.copytree(app_dir, deb_root / "usr" / "lib" / "reelforge")
    (deb_root / "usr" / "bin").mkdir(parents=True, exist_ok=True)
    launcher = deb_root / "usr" / "bin" / "reelforge-desktop"
    launcher.write_text(
        "#!/bin/sh\nexec /usr/lib/reelforge/ReelForge \"$@\"\n", encoding="utf-8"
    )
    launcher.chmod(0o755)
    # A menu entry: without one the package installs an executable nobody can
    # find, which is not "one click". Exec= the wrapper on PATH, so the .desktop
    # file stays valid if the payload ever moves.
    applications = deb_root / "usr" / "share" / "applications"
    applications.mkdir(parents=True, exist_ok=True)
    (applications / "reelforge.desktop").write_text(
        "\n".join(
            [
                "[Desktop Entry]",
                "Type=Application",
                "Name=ReelForge",
                "Comment=Turn long videos into short-form or longform edits",
                "Exec=reelforge-desktop",
                "Terminal=false",
                "Categories=AudioVideo;Video;",
                "Keywords=video;edit;caption;shorts;",
                "StartupWMClass=ReelForge",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (deb_root / "DEBIAN").mkdir(parents=True, exist_ok=True)
    size_kb = sum(f.stat().st_size for f in (deb_root / "usr").rglob("*") if f.is_file()) // 1024
    (deb_root / "DEBIAN" / "control").write_text(
        "\n".join(
            [
                "Package: reelforge",
                f"Version: {VERSION}",
                "Section: video",
                "Priority: optional",
                f"Architecture: {host_arch()}",
                f"Installed-Size: {size_kb}",
                "Maintainer: ReelForge <noreply@example.com>",
                "Description: Turn long videos into short-form or longform edits.",
                " ReelForge is a local-first video editor: transcript-driven cutting,",
                " caption burn-in, and a desktop GUI backed by a loopback-only API.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return root


def make_linux_bundles(app_dir: Path) -> list[Path]:
    """A portable tarball plus a .deb, both built from the same onedir bundle."""
    out: list[Path] = []
    tarball = DIST / f"ReelForge-{VERSION}-linux-{host_arch()}.tar.gz"
    with tarfile.open(tarball, "w:gz") as tf:
        tf.add(app_dir, arcname=APP_NAME)
    out.append(tarball)

    deb_root = stage_deb_tree(app_dir)
    deb = DIST / f"reelforge_{VERSION}_{host_arch()}.deb"
    run(["dpkg-deb", "--root-owner-group", "-Zxz", "--build", str(deb_root), str(deb)])
    out.append(deb)
    return out


def host_arch() -> str:
    """dpkg architecture for this machine (an arm64 runner is not amd64)."""
    machine = (os.environ.get("REELFORGE_DEB_ARCH") or platform.machine()).lower()
    if machine in {"x86_64", "amd64", "x64"}:
        return "amd64"
    if machine in {"aarch64", "arm64", "armv8", "armv8l"}:
        return "arm64"
    if machine.startswith("armv7") or machine in {"armhf", "armv7l"}:
        return "armhf"
    return machine or "amd64"


def host_target() -> str:
    """The installer target this machine can build (never cross-compiled)."""
    if os.name == "nt":
        return "windows"
    return "macos" if sys.platform == "darwin" else "linux"


def app_exe() -> Path:
    """Path to the built executable for the current platform.

    macOS is the odd one: the spec's BUNDLE step turns the onedir tree into
    `dist/ReelForge.app`, so the runnable binary lives at
    `Contents/MacOS/ReelForge` and there is no `dist/ReelForge/ReelForge`.
    """
    name = APP_NAME + (".exe" if os.name == "nt" else "")
    candidates = [DIST / APP_NAME / name]
    if sys.platform == "darwin":
        # Inside a .app the binary never carries the extension, regardless of
        # what the build host calls it.
        candidates.insert(0, DIST / f"{APP_NAME}.app" / "Contents" / "MacOS" / APP_NAME)
    for exe in candidates:
        if exe.is_file():
            return exe
    shown = " or ".join(str(c) for c in candidates)
    raise PackageError(f"no built app at {shown} (run `python -m reelforge.package app`)")


def app_dir(exe: Path) -> Path:
    """The directory an installer should package for this executable."""
    if sys.platform == "darwin" and exe.parents[2].name == f"{APP_NAME}.app":
        return exe.parents[2]
    return exe.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_checksums(paths: list[Path]) -> Path:
    out = DIST / "SHA256SUMS.txt"
    lines = [f"{sha256(p)}  {p.name}" for p in paths if p.is_file()]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="reelforge.package", description=__doc__)
    parser.add_argument(
        "target",
        choices=["app", "onefile", "windows", "macos", "linux", "ffmpeg", "all"],
    )
    parser.add_argument("--skip-ffmpeg", action="store_true",
                        help="do not stage a static FFmpeg into the bundle (use the system one)")
    parser.add_argument('--local-pack', type=Path, help='Offline assets from scripts/stage_local.py')
    parser.add_argument("--skip-test", action="store_true", help="do not start the built app")
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="package the bundle from `package app` as-is instead of rebuilding "
        "(a rebuild wipes the staged bin/ffmpeg)",
    )
    args = parser.parse_args(argv)

    try:
        target = args.target
        artifacts: list[Path] = []

        _INSTALLER_TARGETS = {"windows", "macos", "linux", "all"}
        if args.skip_ffmpeg and target in _INSTALLER_TARGETS:
            raise PackageError(
                "--skip-ffmpeg is not allowed for installer targets "
                f"({', '.join(sorted(_INSTALLER_TARGETS))}); "
                "use 'app' or 'onefile' for a developer build without bundled FFmpeg"
            )

        if target == "ffmpeg":
            fetch_ffmpeg()
            return 0

        # "all" builds the app too — it used to skip straight to the installer
        # step and die with UnboundLocalError on `exe`.
        if target in ("app", "windows", "macos", "linux", "all"):
            if args.no_build:
                # Rebuilding here replaces dist/ReelForge wholesale, silently
                # discarding the bin/ffmpeg staged by a previous `package
                # ffmpeg` — the installer then ships without FFmpeg and every
                # render falls back to whatever is on PATH (or fails).
                exe = app_exe()
                log(f"reusing {exe}")
            else:
                exe = build_app()
                if not args.skip_test:
                    self_test(exe)
                    verify_windowed(exe)
                    verify_endpoints(exe)
                artifacts.append(exe)
                if not args.skip_ffmpeg:
                    fetch_ffmpeg()


        # `all` means "everything this host can build" — running the macOS
        # branch on Windows just raised "must run on macOS" after a 10-minute
        # build, losing the Windows installer it had already produced.
        wanted = {host_target()} if target == "all" else {target}
        if wanted & {"windows", "macos", "linux"}:
            verify_bundled_tools(app_dir(exe))

        if 'windows' in wanted:
            local = app_dir(exe) / 'local'
            if args.local_pack:
                verify_local_pack(args.local_pack)
                shutil.copytree(args.local_pack, local)
            if local.exists():
                verify_local_pack(local)
                run([str(exe), '--verify-local', '--no-window'], timeout=300)
            win = make_windows_installer(app_dir(exe))
            write_checksums([win])
            artifacts.append(win)
            log(f"installer built: {win} ({win.stat().st_size / 1048576:.1f} MB)")
        if "macos" in wanted:
            artifacts.append(make_macos_dmg(app_dir(exe)))
        if "linux" in wanted:
            artifacts.extend(make_linux_bundles(app_dir(exe)))

        if target == "onefile":
            exe = build_app(onefile=True)
            if not args.skip_test:
                self_test(exe)
                verify_windowed(exe)
                verify_endpoints(exe)
            artifacts.append(exe)
            log("note: a onefile build carries no bin/ffmpeg; it uses the system FFmpeg")

        if target == "all":
            write_checksums([p for p in artifacts if p.is_file()])
        log("done: " + ", ".join(p.name for p in artifacts if p.is_file()))
        return 0
    except (PackageError, OSError, subprocess.SubprocessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
