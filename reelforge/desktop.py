"""The one-click GUI: a local web app wrapped in a native window.

ReelForge already ships a FastAPI job API (`reelforge.web.server`). The desktop
app is that API plus a single-page UI, served on loopback, opened in a native
webview window when one is available and in the default browser otherwise.

Design constraints that shaped this module:

* No framework, no build step, no `node_modules`. The whole UI is one HTML
  document with inline CSS/JS that is packaged as a data file, so the desktop
  binary is still `import reelforge` + stdlib + the web extras.
* Loopback only. The API is unauthenticated and can read/write local files, so
  binding it anywhere else is refused (same rule as `reelforge serve`).
* Free port, real readiness check. Opening a window before `uvicorn` is
  listening produces a blank page, and hard-coding 8787 fails whenever that
  port is taken.
* Clean shutdown. A webview window closed by the user must stop the server and
  exit, and Ctrl+C in a terminal must not leave a thread pool behind.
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

        return user_data_dir() / "logs" / "desktop.log"
    except Exception:  # noqa: BLE001 - config must never block startup
        return None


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
            opened = open(path, "a", encoding="utf-8", buffering=1)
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
            with urllib.request.urlopen(url, timeout=1.0) as resp:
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
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(
            target=self._server.run, name="reelforge-desktop", daemon=True
        )

    @property
    def url(self) -> str:
        """The bound URL; `port` is resolved by `start()` once uvicorn binds."""
        if self.port is None:
            raise DesktopError("server not started yet (no bound port)")
        return f"http://{self.host}:{self.port}/"

    def _wait_bound(self, *, timeout: float = 30.0) -> None:
        """Resolve `self.port` from uvicorn's actually-bound socket.

        The OS assigns the ephemeral port exactly once, inside uvicorn's own
        bind, so there is no window in which another process can take it.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._thread.is_alive() and self.port is None:
                raise DesktopError("uvicorn exited before binding a socket")
            try:
                sockets = self._server.servers[0].sockets
                if sockets:
                    self.port = int(sockets[0].getsockname()[1])
                    return
            except (AttributeError, IndexError):
                pass
            time.sleep(0.01)
        raise DesktopError("uvicorn never bound a socket")

    def start(self, *, timeout: float = 30.0) -> "LocalServer":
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

    def __enter__(self) -> "LocalServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# --------------------------------------------------------------------------
# window
# --------------------------------------------------------------------------
def open_window(url: str, *, title: str = "ReelForge") -> bool:
    """Show `url` in a native window; return False when no webview exists.

    pywebview is an optional dependency (`pip install reelforge[desktop]`).
    Falling back to a browser tab is deliberate: the app is fully usable there,
    and a missing GUI toolkit must never be the difference between "works" and
    "crashes on launch".
    """
    try:
        import webview  # type: ignore
    except ImportError:
        return False
    try:
        webview.create_window(title, url, width=1180, height=820, min_size=(900, 640))
        webview.start()
    except Exception as exc:  # noqa: BLE001 - no display, no GTK, etc.
        _say(f"[reelforge] native window unavailable: {exc}")
        return False
    return True


def ui_available() -> bool:
    return INDEX_HTML.is_file()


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
            ctypes.windll.user32.MessageBoxW(None, message, title, 0x10 | 0x10000 | 0x4000)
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
        description="ReelForge desktop app (local web UI in a native window).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="loopback host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="port (default: any free one)")
    parser.add_argument("--browser", action="store_true", help="always use the default browser")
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
        return 1

    app = web.create_app()
    server = LocalServer(app, args.host, args.port)
    try:
        server.start()
    except DesktopError as exc:
        _say(f"error: {exc}")
        return 1

    _say(f"ReelForge is running at {server.url}")
    # The self-test in `reelforge.package` cannot see stdout of a windowed
    # build, so the URL also lands in a file it passes in and polls.
    ready = args.ready_file or os.environ.get("REELFORGE_READY_FILE")
    if ready:
        try:
            Path(ready).write_text(server.url, encoding="utf-8")
        except OSError as exc:
            _say(f"warning: could not write ready file {ready}: {exc}")
    if args.exit_when_ready:
        server.stop()
        return 0
    if args.no_window:
        # Serve without a window and stay up: this is what the packaging
        # endpoint check drives. Exiting here (the earlier behaviour) made the
        # check race a server that was already gone.
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()
        return 0

    try:
        displayed = False
        if not args.browser:
            displayed = open_window(server.url)
        if not displayed:
            if _frozen() and not args.browser:
                # A packaged app that cannot open a window must not become an
                # invisible server the user can only kill from Task Manager.
                server.stop()
                _alert(
                    "ReelForge",
                    "ReelForge could not open its window.\n\n"
                    "On Windows this usually means the Microsoft Edge WebView2 "
                    "runtime is missing - install it from "
                    "https://developer.microsoft.com/microsoft-edge/webview2/\n\n"
                    "You can also start it with --browser to use your default browser.",
                )
                return 1
            webbrowser.open(server.url)
            _say("(opened in your browser - close it and press Ctrl+C to quit)")
            while True:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
