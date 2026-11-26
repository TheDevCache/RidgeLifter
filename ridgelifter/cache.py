"""A small bounded cache that is safe to use from several threads (v6.2 S0, 5.3d section 3.2).

Background jobs evaluate the layer stack on a job thread while editor requests evaluate on server threads, so a cache that lives in a module must not be changed by two
threads at once. Every get, put and clear takes the cache's own lock; the values themselves are never modified by the cache.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any


class BoundedCache:
    """Least-recently-used cache bounded by item count, by bytes, or both.

    `put(key, value, nbytes)`: `nbytes` is the caller's estimate of the value's size (0 when only the item count matters). A value bigger than a quarter of `limit_bytes` is not
    stored at all, so one huge value cannot flush everything else. `get` returns None for a miss, so store () or a tuple, never a bare None, for "computed, nothing there".
    """

    def __init__(self, max_items: int | None = None, limit_bytes: int | None = None):
        self.max_items = max_items
        self.limit_bytes = limit_bytes
        self._d: "OrderedDict[str, tuple[Any, int]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: str):
        with self._lock:
            hit = self._d.get(key)
            if hit is None:
                return None
            self._d.move_to_end(key)
            return hit[0]

    def put(self, key: str, value: Any, nbytes: int = 0) -> bool:
        """Store; returns False when the value was too big to keep."""
        if self.limit_bytes is not None and nbytes > self.limit_bytes // 4:
            return False
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old[1]
            self._d[key] = (value, nbytes)
            self._bytes += nbytes
            while len(self._d) > 1 and (
                (self.max_items is not None and len(self._d) > self.max_items)
                or (self.limit_bytes is not None and self._bytes > self.limit_bytes)
            ):
                _, (_, nb) = self._d.popitem(last=False)
                self._bytes -= nb
        return True

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._d)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._d
