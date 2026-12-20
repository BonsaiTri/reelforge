"""One dashboard owner per work root. Never signal a PID read from disk."""

from __future__ import annotations

import json
import os
import secrets
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from .config import user_data_dir
from .engine.cache_lock import FileLock, LockBusy


def workspace():
    home = Path(os.getenv("REELFORGE_HOME") or user_data_dir())
    return Path(os.getenv("REELFORGE_WORK") or home / "work").expanduser().resolve()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def verify(record):
    url = record["url"]
    addr = urlsplit(url)
    if addr.scheme != "http" or addr.hostname not in {"127.0.0.1", "localhost", "::1"} or not addr.port:
        return False
    if addr.username or addr.password or addr.path != "/" or addr.query or addr.fragment:
        return False
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with client.open(url + "api/system", timeout=1) as response:
        data = json.loads(response.read(4096))
    return data.get("owner") == record["owner"] and not data.get("policy")


@contextmanager
def ownership(root, timeout=30):
    record = root / ".desktop.json"
    lock = FileLock(root / ".desktop.lock", timeout=0)
    end = time.monotonic() + timeout
    while True:
        try:
            lock.__enter__()
            break
        except LockBusy:
            try:
                entry = json.loads(record.read_text("utf8"))
                attached = verify(entry)
            except (OSError, ValueError, KeyError, TypeError):
                attached = False
            if attached:
                yield entry["url"], None
                return
            if time.monotonic() >= end:
                raise RuntimeError("Dashboard busy or not responding; check desktop.log") from None
            time.sleep(0.15)
    try:
        record.unlink(missing_ok=True)

        def publish(app, url):
            entry = {"owner": app.state.owner, "url": url}
            if not verify(entry):
                raise RuntimeError("Dashboard identity check failed")
            tmp = record.with_suffix(".tmp-" + secrets.token_hex(6))
            with tmp.open("x", encoding="utf8") as f:
                json.dump(entry, f)
            tmp.replace(record)

        yield None, publish
    finally:
        try:
            record.unlink(missing_ok=True)
        finally:
            lock.__exit__(None, None, None)


@contextmanager
def owned_tools():
    """Windows GUI process only. Enrol children before their first instruction.

    CPython subprocess ultimately calls CreateProcess here, even for modules
    which have already imported Popen. ShellExecute (default browser) is NOT
    part of this job. Closing its only handle reaps any remaining descendants.
    """
    if os.name != "nt":
        yield None
        return
    import _winapi
    import ctypes as c
    from ctypes import wintypes as w

    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = w.HANDLE
    handle = kernel.CreateJobObjectW(None, None)
    if not handle:
        raise c.WinError(c.get_last_error())
    job = w.HANDLE(handle)
    original = _winapi.CreateProcess
    try:
        # JOBOBJECT_EXTENDED_LIMIT_INFORMATION for Windows x64. The first
        # two fields are LARGE_INTEGER time limits followed by LimitFlags.
        if c.sizeof(c.c_void_p) != 8:
            raise RuntimeError("This desktop build requires Windows x64")
        limits = (w.DWORD * 36)()
        limits[4] = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())

        def spawn(app, cmd, pa, ta, inherit, flags, *rest):
            flags = (flags & ~0x10) | 0x08000000 | 4  # no console + suspended
            result = original(app, cmd, pa, ta, inherit, flags, *rest)
            proc, thread = result[:2]
            try:
                if not kernel.AssignProcessToJobObject(job, w.HANDLE(proc)):
                    raise c.WinError(c.get_last_error())
                if kernel.ResumeThread(w.HANDLE(thread)) == -1:
                    raise c.WinError(c.get_last_error())
            except BaseException:
                kernel.TerminateProcess(w.HANDLE(proc), 1)
                _winapi.CloseHandle(thread)
                _winapi.CloseHandle(proc)
                raise
            return result

        def stop_tools():
            if not kernel.TerminateJobObject(job, 1):
                raise c.WinError(c.get_last_error())

        _winapi.CreateProcess = spawn
        yield stop_tools
    finally:
        _winapi.CreateProcess = original
        kernel.CloseHandle(job)
