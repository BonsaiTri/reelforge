"""The one-click GUI: a local dashboard opened in the default browser.

The desktop app supervises the existing FastAPI job API (`reelforge.web.server`).

Design constraints that shaped this module:

* No front-end framework or build step. Static UI files are packaged as data.
* Loopback only. The API is unauthenticated and can read/write local files, so
  binding it anywhere else is refused (same rule as `reelforge serve`).
* Free port, real readiness check. Opening a window before `uvicorn` is
  listening produces a blank page, and hard-coding 8787 fails whenever that
  port is taken.
* Closing a tab never stops work. Dashboard shutdown settles the queue before
  releasing the listener and desktop instance lock.
"""

from __future__ import annotations

import argparse
import io
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

UI_DIR = Path(__file__).parent / "web" / "ui"
INDEX_HTML = UI_DIR / "index.html"


class _NullStream(io.TextIOBase):
    """A writable, non-tty stream for a windowed build with no console.

    `io.StringIO` is not a substitute: uvicorn's log formatter calls
    `sys.stdout.isatty()` and several stages `print(..., file=sys.stderr)`.
    With `sys.stdout is None` (PyInstaller `console=False`) the formatter
    raises `AttributeError: 'NoneType' object has no attribute 'isatty'`, which
    uvicorn reports as the useless `ValueError: Unable to configure formatter
    'default'` — the packaged app then died before the window ever opened.
    """

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name

    def write(self, s: str) -> int:  # noqa: D102 - io protocol
        return len(s)

    def flush(self) -> None:  # noqa: D102 - io protocol
        return None

    def isatty(self) -> bool:  # noqa: D102 - io protocol
        return False

    @property
    def encoding(self) -> str:  # noqa: D102 - io protocol
        return "utf-8"

    @property
    def errors(self) -> str:  # noqa: D102 - io protocol
        return "replace"


def _log_path() -> Path | None:
    """Where a windowed build mirrors stdout/stderr, or None if unwritable."""
    try:
        from reelforge.config import user_data_dir

        return Path(os.getenv('REELFORGE_HOME') or user_data_dir()) / 'logs' / 'desktop.log'
    except Exception:  # noqa: BLE001 - config must never block startup
        return None


class _DesktopLog(io.TextIOBase):
    def __init__(self, path):
        import logging.handlers

        self.sink = logging.handlers.RotatingFileHandler(
            path, maxBytes=2_000_000, backupCount=3, encoding='utf8'
        )
        # Never recurse to redirected stderr if the disk fills.
        self.sink.handleError = lambda record: None

    def write(self, text):
        import logging

        from reelforge.logging import _redact

        if text.strip():
            import re

            safe = re.sub(r'https?://\S+', '[service]', _redact(text.rstrip()[:8192]))
            self.sink.handle(logging.LogRecord('desktop', 20, '', 0, safe, (), None))
        return len(text)

    def flush(self):
        self.sink.flush()

    @property
    def encoding(self):
        return 'utf-8'


def _stream_for(name: str, log_file: io.TextIOBase | None):
    """Prefer the log file (so a crash leaves evidence), else a null stream."""
    if log_file is not None:
        return log_file
    return _NullStream(name)


def _ensure_streams() -> Path | None:
    """Give a windowed build real `sys.stdout`/`sys.stderr` objects.

    Called once at the top of `main()`: from here on, every library and every
    `print(...)` in the engine sees a normal, writable, non-tty stream instead
    of `None`. Output is mirrored into `<user data>/logs/desktop.log` so a
    user-reported failure is diagnosable, which a null-only stream is not.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return None

    opened = None
    path = _log_path()
    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Line-buffered: a hard crash still leaves the last stage on disk.
            opened = _DesktopLog(path)
            opened.write(
                f"\n=== ReelForge desktop {time.strftime('%Y-%m-%d %H:%M:%S')} "
                f"frozen={getattr(sys, 'frozen', False)} ===\n"
            )
            opened.flush()
        except OSError:
            opened = None
    if sys.stdout is None:
        sys.stdout = _stream_for("<stdout>", opened)
    if sys.stderr is None:
        sys.stderr = _stream_for("<stderr>", opened)
    return path if opened is not None else None


def _say(msg: str) -> None:
    """Print when there is a console; stay silent when there is not.

    A windowed build (`console=False`) has `sys.stdout is None`, and a bare
    `print()` there raises `AttributeError` inside a GUI app that has nowhere to
    show the traceback — it would look like an instant crash.
    """
    stream = sys.stdout
    if stream is not None:
        try:
            print(msg, file=stream, flush=True)
        except (OSError, ValueError):  # closed pipe (nohup, IDE, packaged)
            pass


class DesktopError(RuntimeError):
    """The desktop shell could not start (no UI asset, port, or window)."""


# --------------------------------------------------------------------------
# server lifecycle
# --------------------------------------------------------------------------
def pick_port(host: str = "127.0.0.1") -> int:
    """An ephemeral loopback port that is free *right now*.

    A fixed port (8787) breaks the second instance and every machine where
    something else already listens; the UI does not care which port it is on
    because the page is served from the same origin.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def wait_until_ready(url: str, *, timeout: float = 20.0, interval: float = 0.05) -> None:
    """Block until `GET url` answers, or raise `DesktopError`.

    `uvicorn.run()` has no "I am listening" callback; polling a cheap endpoint
    is the honest way to avoid opening a window onto a dead port.
    """
    deadline = time.monotonic() + timeout
    last: str = "no attempt"
    while time.monotonic() < deadline:
        try:
            client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with client.open(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
                last = f"HTTP {resp.status}"
        except (urllib.error.URLError, OSError) as exc:
            last = str(exc)
        time.sleep(interval)
    raise DesktopError(f"the local server never became ready at {url} ({last})")


class LocalServer:
    """`uvicorn` in a daemon thread, with an explicit stop."""

    def __init__(self, app, host: str = "127.0.0.1", port: int | None = None) -> None:
        import uvicorn

        self.host = host
        # An explicit port is honoured; None lets the OS pick (uvicorn binds 0).
        # We do NOT resolve the port ourselves: a check-then-bind race would let
        # another process grab the port between our probe and uvicorn's bind.
        self.port = port
        config = uvicorn.Config(
            app,
            host=host,
            port=port or 0,
            log_level=os.environ.get("REELFORGE_LOG_LEVEL", "warning"),
            access_log=False,
            timeout_graceful_shutdown=10,
        )
        self._server = uvicorn.Server(config)
        app.state.stop_listener = self.request_stop
        self._thread = threading.Thread(
            target=self._server.run, name="reelforge-desktop", daemon=True
        )

    def request_stop(self):
        self._server.should_exit = True

    @property
    def url(self) -> str:
        """The bound URL; `port` is resolved by `start()` once uvicorn binds."""
        if self.port is None:
            raise DesktopError("server not started yet (no bound port)")
        host = f'[{self.host}]' if ':' in self.host else self.host
        return f'http://{host}:{self.port}/'

    def _wait_bound(self, *, timeout: float = 30.0) -> None:
        """Resolve `self.port` from uvicorn's actually-bound socket.

        The OS assigns the ephemeral port exactly once, inside uvicorn's own
        bind, so there is no window in which another process can take it.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._thread.is_alive():
                raise DesktopError('Cannot bind dashboard. Check port use and permissions.')
            try:
                sockets = self._server.servers[0].sockets
                if sockets:
                    self.port = int(sockets[0].getsockname()[1])
                    return
            except (AttributeError, IndexError):
                pass
            time.sleep(0.01)
        raise DesktopError("uvicorn never bound a socket")

    def start(self, *, timeout: float = 30.0) -> LocalServer:
        self._thread.start()
        self._wait_bound(timeout=timeout)
        wait_until_ready(self.url, timeout=timeout)
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        # Retire the job pool first. ThreadPoolExecutor's workers are
        # non-daemon and an atexit hook joins them, so closing the window while
        # a render is running left ReelForge.exe alive in Task Manager until the
        # pipeline finished (or forever, if a stage hung).
        try:
            registry = getattr(self._server.config.app.state, "registry", None)
            if registry is not None:
                registry.shutdown()
        except (AttributeError, RuntimeError):
            pass
        self._thread.join(timeout=10.0)

    def __enter__(self) -> LocalServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------
def open_window(url: str, *, title: str = "ReelForge", alive=None) -> bool:
    """Show `url` in a native window; return False when no webview exists.

    pywebview is an optional dependency (`pip install reelforge[desktop]`).
    Falling back to a browser tab is deliberate: the app is fully usable there,
    and a missing GUI toolkit must never be the difference between "works" and
    "crashes on launch".
    """
    try:
        import webview  # type: ignore

        from reelforge.local_pack import edge_available
        if sys.platform == 'win32' and not edge_available():
            _say('WebView2 runtime unavailable; using browser')
            return False
        webview.settings['ALLOW_DOWNLOADS'] = True
        window = webview.create_window(title, url, width=1420, height=900, min_size=(850, 640),
                                       background_color='#101215')
        closed = threading.Event()
        window.events.closed += closed.set

        def monitor():
            while not closed.wait(.5):
                if alive and not alive():
                    window.destroy()
                    return

        webview.start(monitor, gui='edgechromium' if sys.platform == 'win32' else None, private_mode=True)
    except Exception as exc:  # noqa: BLE001 - no display, no GTK, etc.
        _say(f"[reelforge] native window unavailable: {exc}")
        return False
    return True


def ui_available() -> bool:
    return all((INDEX_HTML.parent / name).is_file() for name in ('index.html', 'studio.html', 'dashboard.js'))


def _applescript_string(text: str) -> str:
    """Quote `text` as an AppleScript string literal.

    Python's repr is not usable here: it emits single quotes, which are not
    string delimiters in AppleScript, so `display dialog 'ReelForge'` is a
    syntax error — and because osascript was called with check=False the
    failure was invisible and the packaged app died with no message at all.
    """
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _alert(title: str, message: str) -> None:
    """Best-effort message box for a windowed build, which has no console.

    A packaged app with `console=False` cannot print anything the user will
    ever see, and a crash there is indistinguishable from "nothing happened".
    """
    if os.environ.get("REELFORGE_NO_DIALOGS"):
        # Tests and CI must never block on a modal dialog.
        _say(f"{title}: {message}")
        return
    if os.name == "nt":
        try:
            import ctypes

            # MB_SETFOREGROUND|MB_TOPMOST so the box is not hidden behind other
            # windows; the call itself blocks until the user dismisses it.
            result = ctypes.windll.user32.MessageBoxW(
                None, message + '\n\nOpen the logs folder?', title, 0x10 | 0x10000 | 0x4000 | 4
            )
            if result == 6 and (path := _log_path()) and path.parent.is_dir():
                os.startfile(str(path.parent))
            return
        except Exception:  # noqa: BLE001 - no user32 (Wine), headless CI
            pass
    elif sys.platform == "darwin":
        try:
            import subprocess

            # The quoting lives in _applescript_string(); see its docstring.
            script = (
                "display dialog " + _applescript_string(message)
                + " with title " + _applescript_string(title)
                + ' buttons {"OK"} default button "OK" with icon caution'
            )
            proc = subprocess.run(
                ["osascript", "-e", script], timeout=60, check=False,
                capture_output=True, text=True,
            )
            if proc.returncode == 0:
                return
            _say(f"[reelforge] osascript failed: {(proc.stderr or '').strip()}")
        except Exception:  # noqa: BLE001 - no osascript, no display
            pass
    for tool, argv in (
        ("zenity", ["zenity", "--error", f"--title={title}", f"--text={message}"]),
        ("kdialog", ["kdialog", "--title", title, "--error", message]),
        ("xmessage", ["xmessage", "-center", f"{title}: {message}"]),
    ):
        import shutil

        if shutil.which(tool):
            try:
                import subprocess

                subprocess.run(argv, timeout=300, check=False)
                return
            except Exception:  # noqa: BLE001
                continue
    _say(f"{title}: {message}")


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    # First statement in the process, before argparse, uvicorn or any engine
    # logger: a windowed build has `sys.stdout is None` and uvicorn's log
    # formatter calls `sys.stdout.isatty()`. See _ensure_streams().
    _ensure_streams()

    parser = argparse.ArgumentParser(
        prog="reelforge-desktop",
        description="ReelForge desktop app (local web UI in your default browser).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="loopback host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port (default: any free one)")
    parser.add_argument("--browser", action="store_true", help="always use the default browser")
    parser.add_argument('--verify-local', action='store_true', help='Run offline inference checks and exit')
    parser.add_argument("--no-window", action="store_true", help="serve only; print the URL")
    parser.add_argument(
        "--exit-when-ready",
        action="store_true",
        help="start, print the URL, then stop (used by the installer's self-test)",
    )
    parser.add_argument(
        "--ready-file",
        default=None,
        help="also write the URL to this file (windowed builds have no stdout)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="do not print the log-file banner at startup",
    )
    args = parser.parse_args(argv)
    log_file = _log_path() if getattr(sys, "frozen", False) else None
    if log_file is not None and log_file.is_file() and not args.quiet:
        _say(f"logging to {log_file}")

    # Absolute, not relative: PyInstaller runs this file as `__main__`, where
    # a relative import raises `ImportError: attempted relative import with no
    # known parent package`.
    from reelforge.web import server as web

    if not web.is_loopback(args.host):
        _say(
            "error: the desktop app is unauthenticated and must stay on loopback "
            f"({args.host!r} refused)"
        )
        return 2
    if not ui_available():
        _say(f"error: UI assets missing ({INDEX_HTML})")
        if not args.no_window and not args.exit_when_ready:
            _alert('ReelForge', 'Dashboard files are missing. Repair installation and retry.')
        return 1

    from reelforge.supervisor import owned_tools, ownership, workspace

    try:
        if args.verify_local:
            from reelforge.local_check import verify_local
            with owned_tools():
                _say(f'Offline inference: {verify_local()}')
            return 0
        if args.port is None and os.getenv('REELFORGE_WEB_PORT'):
            args.port = int(os.environ['REELFORGE_WEB_PORT'])
        if args.port is not None and not 0 <= args.port <= 65535:
            raise DesktopError('Choose a port between 0 and 65535')
        if _frozen():
            # HyperFrames spawns its own tools. Inherit the pinned binaries without
            # editing the user or system PATH, even on a clean machine.
            tools = Path(sys.executable).parent / 'bin'
            if tools.is_dir():
                os.environ['PATH'] = str(tools) + os.pathsep + os.environ.get('PATH', '')
        with ownership(workspace()) as (existing, publish):
            if existing:
                _ready(args, existing)
                if not (args.no_window or args.exit_when_ready):
                    _open_dashboard(args, existing, (workspace() / '.desktop.json').exists)
                return 0
            with owned_tools() as terminate:
                app = web.create_app(work_root=workspace())
                app.state.terminate = terminate
                server = LocalServer(app, args.host, args.port)
                try:
                    server.start()
                    publish(app, server.url)
                    _ready(args, server.url)
                    return _serve(args, server)
                finally:
                    from reelforge.local_pack import speech
                    server.stop()
                    speech.stop()
                    _say('Dashboard listener closed' if not server._thread.is_alive() else 'Stop timed out')
    except (RuntimeError, ValueError, OSError, ImportError, DesktopError) as exc:
        _say(f'Launch failed: {exc}')
        if not args.no_window and not args.exit_when_ready:
            _alert('ReelForge', f'Cannot open dashboard: {exc}\nCheck the port, permissions and browser. '
                   f'Retry the shortcut. Log: {_log_path()}')
        return 1


def _open_dashboard(args, url, alive):
    if args.browser or sys.platform != 'win32' or not open_window(url, alive=alive):
        _browse(url)


def _browse(url):
    if webbrowser.open(url) is False:
        raise DesktopError('Set a default browser and retry')


def _ready(args, url):
    _say(f'ReelForge is running at {url}')
    # The self-test in `reelforge.package` cannot see stdout of a windowed
    # build, so the URL also lands in a file it passes in and polls.
    ready = args.ready_file or os.environ.get("REELFORGE_READY_FILE")
    if ready:
        try:
            Path(ready).write_text(url, encoding="utf-8")
        except OSError as exc:
            _say(f"warning: could not write ready file {ready}: {exc}")


def _serve(args, server):
    if args.exit_when_ready:
        return 0
    if not args.no_window:
        _open_dashboard(args, server.url, server._thread.is_alive)
    try:
        while server._thread.is_alive():
            time.sleep(.25)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
