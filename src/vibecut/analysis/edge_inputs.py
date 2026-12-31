"""Own the read handles used by one set of local picture checks."""

from __future__ import annotations

import os
from contextlib import ExitStack

from vibecut.analysis.errors import SourceUnavailableError
from vibecut.core.output_paths import guarded_read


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
            stream = self._stack.enter_context(guarded_read(path))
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
