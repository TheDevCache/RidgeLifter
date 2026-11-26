"""The guide-testing harness (v7.1): run a guide's runnable calls in order on a fresh project and check each `expect` block (the format is in ridgelifter/guides.py)."""

from __future__ import annotations

import json

from ridgelifter import guides as G
from ridgelifter.tools import call_tool


def _dig(obj, path: str):
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            if part not in cur:
                return _MISSING
            cur = cur[part]
        elif isinstance(cur, (list, tuple)):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return _MISSING
        else:
            return _MISSING
    return cur


_MISSING = object()
_TYPES = {"string": str, "number": (int, float), "list": list, "object": dict, "bool": bool, "null": type(None)}


def _close(a, b, tol) -> bool:
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return isinstance(a, (int, float)) and abs(float(a) - float(b)) <= tol


def _matches(got, want) -> str | None:
    """None when `got` satisfies `want`, else why not."""
    if isinstance(want, dict) and want and set(want) <= {"approx", "tol", "contains", "len", "type", "gt", "lt", "absent"}:
        if want.get("absent"):
            return None if got is _MISSING else f"expected nothing there, got {got!r}"
        if got is _MISSING:
            return "missing"
        if "approx" in want and not _close(got, want["approx"], float(want.get("tol", 1e-6))):
            return f"expected about {want['approx']} (tol {want.get('tol', 1e-6)}), got {got!r}"
        if "contains" in want and want["contains"] not in (json.dumps(got) if not isinstance(got, str) else got):
            return f"expected it to contain {want['contains']!r}, got {str(got)[:200]!r}"
        if "len" in want and (not hasattr(got, "__len__") or len(got) != want["len"]):
            return f"expected length {want['len']}, got {got!r}"
        if "type" in want and (not isinstance(got, _TYPES[want["type"]]) or (want["type"] == "number" and isinstance(got, bool))):
            return f"expected a {want['type']}, got {got!r}"
        if "gt" in want and not (isinstance(got, (int, float)) and got > want["gt"]):
            return f"expected > {want['gt']}, got {got!r}"
        if "lt" in want and not (isinstance(got, (int, float)) and got < want["lt"]):
            return f"expected < {want['lt']}, got {got!r}"
        return None
    if got is _MISSING:
        return "missing"
    return None if got == want else f"expected {want!r}, got {got!r}"


def run_guide(eng, name: str) -> list[str]:
    """Run a guide's runnable calls in order on `eng` (a fresh project) and return what went wrong; [] = the guide still matches the interface."""
    g = G.load(name)
    problems: list[str] = []
    for b in g.blocks:
        if not b.runnable:
            continue
        where = f"{name} line {b.line} ({b.call['tool']})"
        try:
            reply = call_tool(eng, b.call["tool"], b.call.get("args") or {})
        except Exception as e:  # noqa: BLE001: any failure is a drifted guide
            problems.append(f"{where}: raised {type(e).__name__}: {e}")
            break  # later calls build on this one
        got = getattr(reply, "info", reply)
        doc = None
        for path, want in b.expect.items():
            if path.startswith("@"):
                doc = doc if doc is not None else eng.project.to_dict()
                value = _dig(doc, path[1:])
            else:
                value = _dig(got, path)
            why = _matches(value, want)
            if why:
                problems.append(f"{where}: {path}: {why}")
        if not b.expect and isinstance(got, dict) and got.get("ok") is False:
            problems.append(f"{where}: reply says ok false: {got}")
    return problems
