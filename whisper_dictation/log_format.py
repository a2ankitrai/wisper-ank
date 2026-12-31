"""Puts the time in front of every line in the log file."""

from __future__ import annotations

import sys
import threading
import time


class TimestampedStream:
    """Wraps stdout/stderr; everything but write() goes to the real stream."""

    def __init__(self, stream):
        self._stream = stream
        self._at_line_start = True
        # Reentrant: a signal handler may print while this thread is printing.
        self._lock = threading.RLock()

    def write(self, text: str) -> int:
        with self._lock:
            out = []
            for line in text.splitlines(keepends=True):
                if self._at_line_start and line.strip():
                    out.append(time.strftime("%m-%d %H:%M:%S "))
                out.append(line)
                self._at_line_start = line.endswith("\n")
            self._stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install() -> None:
    """Timestamp our output when it goes to the log rather than a terminal."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not stream.isatty():
            setattr(sys, name, TimestampedStream(stream))
