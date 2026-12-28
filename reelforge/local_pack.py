"""Versioned offline assets beside ReelForge.exe. No model imports on dashboard startup."""

import atexit
import os
import secrets
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


def pack() -> Path | None:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent / "local"
    if root := os.getenv('REELFORGE_LOCAL_PACK'):
        return Path(root).expanduser().resolve()
    return None


def speech_python(root: Path) -> Path:
    source = root / 'python/Scripts/python.exe'
    if os.name == 'nt' and not getattr(sys, 'frozen', False) and source.is_file():
        return source
    return root / ('python/python.exe' if os.name == 'nt' else 'python/bin/python')


def asset(name: str) -> Path | None:
    root = pack()
    if root and (root / name).is_file():
        return root / name
    return None


def denoiser():
    if asset("DeepFilterNet3/config.ini") and (
        checkpoint := asset("DeepFilterNet3/checkpoints/model_120.ckpt.best")
    ):
        return checkpoint.parent.parent
    return None


def edge_available():
    if sys.platform != "win32":
        return False
    import winreg

    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for flag in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
            try:
                subkey = r"SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
                with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ | flag) as key:
                    if winreg.QueryValueEx(key, "pv")[0] not in ("", "0.0.0.0"):
                        return True
            except OSError:
                continue
    return False


def bundled_ming():
    if "REELFORGE_LOCAL_MING_PORT" in os.environ or not asset("ming/server.py"):
        return None
    return pack() / "ming"


def ming_installed(root: Path | None) -> bool:
    """Check the same prerequisites as the launcher without starting a child."""
    return bool(root and speech_python(root).is_file() and all(
        (root / name).is_file() for name in (
            'server.py', 'src/ming_tts.py', 'model/config.json', 'model/model.safetensors',
            'model/campplus.onnx',
        )
    ))


class SpeechWorker:
    """One lazy, CPU-only child. Never attach to, stop or reconfigure an external service."""

    def __init__(self):
        self.lock = threading.Lock()
        self.child = None
        self.connection = None

    def _stop(self):
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            self.child.wait(timeout=10)
        self.child = self.connection = None

    def stop(self):
        with self.lock:
            self._stop()

    def start(self, root: Path):
        with self.lock:
            if self.child is not None and self.child.poll() is None:
                return self.connection
            exe = speech_python(root)
            if not ming_installed(root):
                raise RuntimeError("Incomplete local Ming pack. Repair with the full offline installer.")
            # Do not pass provider credentials, external Python paths or user-site packages.
            allowed = {
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "LOCALAPPDATA",
                "USERPROFILE",
                "APPDATA",
                "NUMBER_OF_PROCESSORS",
                "PROCESSOR_ARCHITECTURE",
                "COMSPEC",
                "SYSTEMDRIVE",
            }
            env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
            if os.name != 'nt':
                env.update(HOME=str(Path.home()), TMPDIR=tempfile.gettempdir())
            secret = secrets.token_hex(32)
            with tempfile.TemporaryDirectory(prefix="rf-speech-") as tmp:
                ready = Path(tmp) / "port"
                env.update(
                    RF_MING_READY=str(ready),
                    RF_MING_SECRET=secret,
                    HF_HUB_OFFLINE="1",
                    HF_HUB_DISABLE_TELEMETRY="1",
                    OMP_NUM_THREADS=str(min(os.cpu_count() or 1, 6)),
                    PATH=os.pathsep.join(
                        [str(exe.parent), str(Path(os.environ.get("SystemRoot", "/")) / "System32")]
                        if os.name == 'nt' else [str(exe.parent), '/usr/bin', '/bin', '/opt/homebrew/bin',
                                                '/usr/local/bin']
                    ),
                )
                args = [
                    str(exe),
                    "-I",
                    "-B",
                    "-X",
                    "utf8",
                    str(root / "server.py"),
                    "--port",
                    "0",
                    "--upstream",
                    str(root / "src"),
                    "--checkpoint",
                    str(root / "model"),
                    "--device",
                    "cpu",
                    "--speaker",
                    "UK_George",
                ]
                self.child = subprocess.Popen(
                    args,
                    env=env,
                    cwd=root,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                try:
                    end = time.monotonic() + 120
                    while not ready.exists():
                        if self.child.poll() is not None:
                            raise RuntimeError(
                                "Local Ming could not load. Check free RAM and repair the offline pack."
                            )
                        if time.monotonic() >= end:
                            raise RuntimeError("Local Ming startup timed out. Free RAM and retry.")
                        time.sleep(0.1)
                    port = int(ready.read_text("ascii"))
                    if not 1 <= port <= 65535:
                        raise RuntimeError("Invalid speech worker response")
                    self.connection = (port, secret)
                    return self.connection
                except BaseException:
                    self._stop()
                    raise


speech = SpeechWorker()
atexit.register(speech.stop)
