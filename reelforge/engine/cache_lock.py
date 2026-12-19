"""Local-filesystem advisory locks. Lock files are permanent coordination points.

Never unlink them: waiters could otherwise lock different inodes/handles for
one key. The OS releases the lock when its owner closes the handle or dies.
"""

from __future__ import annotations

import os
import time
from pathlib import Path


class LockBusy(TimeoutError):
    """Another owner holds the lock."""


if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
            ("offset", wintypes.DWORD), ("offset_high", wintypes.DWORD),
            ("event", wintypes.HANDLE),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _lock = _kernel.LockFileEx
    _lock.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                      wintypes.DWORD, ctypes.POINTER(_Overlapped))
    _lock.restype = wintypes.BOOL
    _unlock = _kernel.UnlockFileEx
    _unlock.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                        wintypes.DWORD, ctypes.POINTER(_Overlapped))
    _unlock.restype = wintypes.BOOL

    def _release(fd: int) -> None:
        offset = _Overlapped()
        if not _unlock(msvcrt.get_osfhandle(fd), 0, 1, 0, ctypes.byref(offset)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _try_lock(fd: int, shared: bool) -> bool:
        offset = _Overlapped()
        flags = 1 if shared else 3  # FAIL_IMMEDIATELY, optionally EXCLUSIVE_LOCK
        if _lock(msvcrt.get_osfhandle(fd), flags, 0, 1, 0, ctypes.byref(offset)):
            return True
        error = ctypes.get_last_error()
        if error == 33:  # ERROR_LOCK_VIOLATION
            return False
        raise ctypes.WinError(error)
else:
    import fcntl

    def _try_lock(fd: int, shared: bool) -> bool:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _release(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class FileLock:
    def __init__(self, path: Path, *, timeout: float, poll: float = 0.05, shared: bool = False) -> None:
        self.path = path
        self.timeout = timeout
        self.poll = poll
        self.shared = shared
        self._fd: int | None = None

    def __enter__(self) -> FileLock:
        deadline = time.monotonic() + self.timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            while not _try_lock(fd, self.shared):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LockBusy(f"cache lock timeout after {self.timeout:g}s: {self.path.name}")
                time.sleep(min(self.poll, remaining))
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            try:
                _release(fd)
            finally:
                os.close(fd)
