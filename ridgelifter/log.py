"""One place for the engine's quiet failures (v6.2 R8).

Some things must never break an edit or an evaluation: a dead WebSocket client, a layer-order hint, a picture panel that could not be drawn. Those are caught, but not silently:
`swallowed(where, why)` writes the reason and the traceback to the `ridgelifter` logger, and an Engine attaches `engine.log` in its working folder to that logger, so a
quietly skipped step can still be found afterwards. Imports nothing from the project.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

log = logging.getLogger("ridgelifter")
_LOCK = threading.Lock()
_ATTACHED: set[str] = set()


def swallowed(where: str, why: str) -> None:
    """Record a failure that is deliberately not raised. Call it inside the `except` block (the traceback is taken from the exception being handled)."""
    log.warning("%s: %s", where, why, exc_info=True)


def attach_file(path: Path) -> None:
    """Send the logger's output to this file as well (once per file per process). A folder that cannot be written to is not an error: the log just stays in memory."""
    key = str(path)
    with _LOCK:
        if key in _ATTACHED:
            return
        _ATTACHED.add(key)
        try:
            h = logging.FileHandler(path, encoding="utf-8", delay=True)
        except OSError:
            return
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
        if log.level == logging.NOTSET or log.level > logging.INFO:
            log.setLevel(logging.INFO)
