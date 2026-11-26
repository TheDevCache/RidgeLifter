"""v7.2 A4: a reply that is too big is replaced by what it holds (counts, ranges, the first items) and a way to get the rest.

An agent call whose reply is over `CAP` bytes as JSON comes back as a summary. Asking again with `page=0`, `page=1`, ... gives the biggest list in the reply a page at a time. The editor (`who: "user"`) is
not capped: it needs whole replies (the guide-mesh contours, a layer's geometry).
"""

from __future__ import annotations

import json
from typing import Any

from ridgelifter.kernel import ModelError

CAP = 64 * 1024
_PAGE_FILL = 0.8  # a page is filled up to this share of the cap


def _size(x: Any) -> int:
    return len(json.dumps(x, default=str, separators=(",", ":")))


def _short(x: Any, depth: int = 0) -> Any:
    """A reply cut down to its outline: scalars as they are, long text clipped, a list as its count, its number range and its first items, a dict key by key."""
    if isinstance(x, str):
        return x if len(x) <= 240 else x[:240] + f"... ({len(x)} characters)"
    if isinstance(x, dict):
        if depth >= 3:
            return {"keys": len(x), "first_keys": list(x)[:8]}
        return {k: _short(v, depth + 1) for k, v in list(x.items())[:40]} | ({"more_keys": len(x) - 40} if len(x) > 40 else {})
    if isinstance(x, (list, tuple)):
        out: dict = {"count": len(x)}
        nums = [v for v in x if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if nums and len(nums) == len(x):
            out["range"] = [min(nums), max(nums)]
        flat = x[0] if x and isinstance(x[0], (list, tuple)) else None
        if flat is not None and all(isinstance(v, (list, tuple)) for v in x[:50]):
            out["row_length"] = len(flat)
        if x:
            out["first"] = [_short(v, depth + 1) for v in x[:3]]
        return out
    return x


def _biggest_list(out: Any, path: str = "", depth: int = 0) -> tuple[str, list] | None:
    """The list a page cuts: the reply itself, or the biggest list anywhere in it (its dotted path, "" for the reply itself)."""
    if isinstance(out, list):
        return path, out
    best: tuple[str, list] | None = None
    if isinstance(out, dict) and depth < 4:
        for k, v in out.items():
            sub = _biggest_list(v, f"{path}.{k}" if path else str(k), depth + 1) if isinstance(v, (dict, list)) else None
            if sub is not None and len(sub[1]) > 1 and (best is None or _size(sub[1]) > _size(best[1])):
                best = sub
    return best


def _pages(items: list) -> list[tuple[int, int]]:
    budget = int(CAP * _PAGE_FILL)
    spans, start, used = [], 0, 0
    for i, it in enumerate(items):
        n = _size(it) + 1
        if used + n > budget and i > start:
            spans.append((start, i))
            start, used = i, 0
        used += n
    spans.append((start, len(items)))
    return spans


def cap(out: Any, page: int | None, what: str) -> Any:
    """The reply as the agent gets it. `page` None: the reply itself when it fits, else its summary. `page` n: page n of its biggest list."""
    if not isinstance(out, (dict, list)):
        if page is not None:
            raise ModelError(f"{what} has no list to page; page is for replies that came back as a summary")
        return out
    size = _size(out)
    if page is None:
        if size <= CAP:
            return out
        found = _biggest_list(out)
        hint = {"truncated": True, "bytes": size, "limit_bytes": CAP, "summary": _short(out)}
        if found is None:
            hint["how_to_get_the_rest"] = f"this reply has no list to page; ask {what} for less (a smaller region, fewer layers, a summary or a coarser step)"
            return hint
        key, items = found
        key = key or None
        n = len(_pages(items))
        hint["how_to_get_the_rest"] = f"call {what} again with page=0 .. {n - 1} ({n} pages of {len(items)} {key or 'items'}), or ask for less"
        return hint
    found = _biggest_list(out)
    if found is None:
        if size <= CAP and page == 0:
            return out
        raise ModelError(f"{what} has no list to page (page={page}); the reply is {size} bytes")
    path, items = found
    spans = _pages(items)
    if not 0 <= page < len(spans):
        raise ModelError(f"page {page} does not exist: {what} has {len(spans)} pages (0 .. {len(spans) - 1})")
    a, b = spans[page]
    head = {"page": page, "pages": len(spans), "list": path or None, "items": f"{a}..{b - 1} of {len(items)}"}
    if page == 0 and path:
        head["rest_of_reply"] = _short(_without(out, path.split(".")))
    return {**head, "values": items[a:b]}


def _without(out: Any, keys: list[str]) -> Any:
    """The reply with the list at that path left out."""
    if not keys or not isinstance(out, dict):
        return out
    if len(keys) == 1:
        return {k: v for k, v in out.items() if k != keys[0]}
    return {k: (_without(v, keys[1:]) if k == keys[0] else v) for k, v in out.items()}
