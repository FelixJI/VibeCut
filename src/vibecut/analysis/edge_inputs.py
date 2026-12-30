"""Own the read handles used by one set of local picture checks."""

from __future__ import annotations

import os
from contextlib import ExitStack

from vibecut.analysis.errors import SourceUnavailableError


def _read_only_fd(path, _flags):
    # A normal open on Windows permits an in-place writer. Even a copy
    # and restore with ordinary file utilities can restore all timestamps.
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # GENERIC_READ, FILE_SHARE_READ only, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL.
    handle = create(os.fsdecode(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        # Ownership transfers to the descriptor, then to open().
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise


def _stamp(stream):
    # A change can veto publication. This is neither content validation
    # nor part of the persistent cache key.
    info = os.fstat(stream.fileno())
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class EdgeInputs:
    """Keep the validated asset and any original used in proofs alive.

    Children share the file offset. They run serially and exit before the
    next seek. POSIX name changes cannot redirect an open descriptor.
    """

    def __init__(self):
        self._stack = ExitStack()
        self._files = {}

    def rewind(self, path):
        if path not in self._files:
            opener = _read_only_fd if os.name == "nt" else None
            stream = self._stack.enter_context(open(path, "rb", buffering=0, opener=opener))
            self._files[path] = stream, _stamp(stream)
        stream, _ = self._files[path]
        stream.seek(0)
        return stream

    def verify(self):
        for path, (stream, before) in self._files.items():
            with open(path, "rb") as current:
                if _stamp(stream) != before or _stamp(current) != before:
                    raise SourceUnavailableError("media changed during local checks", code="source-changed")

    def close(self):
        self._stack.close()
