"""Shared low-level utilities (Qt-free, hardware-free)."""

from __future__ import annotations

import os
import re
import sys
import threading
from contextlib import contextmanager

_stdio_lock = threading.Lock()


@contextmanager
def suppress_c_output(stdout: bool = False, stderr: bool = False):
    """Thread-safely redirect C-level stdout/stderr file descriptors to /dev/null."""
    with _stdio_lock:
        saved: dict[int, int] = {}
        devnull_fd = None
        try:
            if stdout:
                sys.stdout.flush()
            if stderr:
                sys.stderr.flush()
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            for flag, fd in ((stdout, 1), (stderr, 2)):
                if flag:
                    saved[fd] = os.dup(fd)
                    os.dup2(devnull_fd, fd)
        except OSError:
            pass
        try:
            yield
        finally:
            try:
                if stdout:
                    sys.stdout.flush()
                if stderr:
                    sys.stderr.flush()
            except OSError:
                pass
            for fd, orig in saved.items():
                try:
                    os.dup2(orig, fd)
                    os.close(orig)
                except OSError:
                    pass
            if devnull_fd is not None:
                try:
                    os.close(devnull_fd)
                except OSError:
                    pass


def normalize_speech_text(text: str) -> str:
    """Lowercase and strip punctuation, collapsing whitespace."""
    return " ".join(re.sub(r"[^a-z0-9\s]", "", str(text or "").lower()).split())
