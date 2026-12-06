"""
file_tail.py – Bounded log tail reads and simple size-based rotation.

Shared by launch.py (llama-server.log) and proxy_request_log.py so neither has to
import the other. Kept dependency-free on purpose.
"""

from __future__ import annotations

import os
from typing import List, Optional

# Read at most this many trailing bytes, then hand back the last *n* whole lines.
DEFAULT_TAIL_MAX_BYTES = 1_048_576  # 1 MiB


def tail_lines(
    path: str,
    n_lines: int = 200,
    max_bytes: int = DEFAULT_TAIL_MAX_BYTES,
) -> List[str]:
    """Return the last *n_lines* of *path*, reading at most *max_bytes* from the end.

    Reads in binary and seeks backwards so a large log costs one bounded read
    instead of a full file parse. Undecodable bytes become U+FFFD rather than
    raising, matching the previous ``errors="replace"`` behaviour.
    """
    if not path or not os.path.isfile(path):
        return []
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if max_bytes and size > max_bytes:
                f.seek(size - max_bytes)
                # Drop the first partial line: seeking mid-line yields garbage.
                f.readline()
            raw = f.read()
    except OSError:
        return []

    text = raw.decode("utf-8", errors="replace")
    if not text:
        return []
    lines = text.splitlines()
    # A trailing newline produces no empty final element with splitlines, but a
    # file ending mid-line can; keep behaviour simple and just slice.
    return lines[-n_lines:] if n_lines > 0 else []


def rotate_log(path: str, keep: int = 2) -> bool:
    """Rotate *path* to ``.log.1`` (``.log.2`` … ``.log.<keep>``), oldest dropped.

    Returns True when the live file was rotated away. Windows refuses to rename a
    file another process holds open, so this can legitimately fail (e.g. a previous
    llama-server is still running); callers that then open the same path with "w"
    should be ready to fall back.
    """
    if not path or not os.path.isfile(path):
        return False
    try:
        oldest = f"{path}.{keep}"
        if os.path.isfile(oldest):
            os.remove(oldest)
        for i in range(keep - 1, 0, -1):
            src = f"{path}.{i}"
            if os.path.isfile(src):
                os.replace(src, f"{path}.{i + 1}")
        os.replace(path, f"{path}.1")
        return True
    except OSError:
        # Rotation is best-effort; never let it break a start or a log write.
        return False


def log_size(path: Optional[str]) -> int:
    """Current size in bytes, or 0 when missing/unreadable."""
    if not path:
        return 0
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


__all__ = [
    "DEFAULT_TAIL_MAX_BYTES",
    "tail_lines",
    "rotate_log",
    "log_size",
]