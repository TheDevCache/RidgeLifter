"""The size and layering limits. Pure AST, no engine needed.

A file over 800 lines or a function over 150 lines fails unless it is listed below WITH A REASON. The lists only shrink: remove an entry when the code is split.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE_DIRS = ("ridgelifter", "core")
MAX_FILE_LINES = 800
MAX_FUNCTION_LINES = 150

# file -> why it is allowed to be long
LONG_FILES: dict[str, str] = {}

# "file::function" -> why it is allowed to be long
LONG_FUNCTIONS: dict[str, str] = {
    "core/erosion.py::run": "the numba-compiled erosion loop: one nopython function, because splitting it adds call overhead inside the hot loop and numba cannot inline across the pieces",
    "core/erosion.py::_simulate_droplet": "one droplet's walk, numba-compiled; the steps share about twenty local scalars, so pieces would have to pass them all",
}


def _files():
    for d in CODE_DIRS:
        for p in sorted((REPO / d).rglob("*.py")):
            if "__pycache__" not in p.parts:
                yield p


def test_no_file_is_longer_than_the_limit():
    bad = []
    for p in _files():
        rel = p.relative_to(REPO).as_posix()
        n = len(p.read_text(encoding="utf-8").splitlines())
        if n > MAX_FILE_LINES and rel not in LONG_FILES:
            bad.append((rel, n))
    assert not bad, f"files over {MAX_FILE_LINES} lines (split them, or list them in LONG_FILES with a reason): {bad}"


def test_no_function_is_longer_than_the_limit():
    bad = []
    for p in _files():
        rel = p.relative_to(REPO).as_posix()
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n = node.end_lineno - node.lineno + 1
                if n > MAX_FUNCTION_LINES and f"{rel}::{node.name}" not in LONG_FUNCTIONS:
                    bad.append((f"{rel}::{node.name}", n))
    assert not bad, f"functions over {MAX_FUNCTION_LINES} lines (split them, or list them in LONG_FUNCTIONS with a reason): {bad}"


def test_the_allow_lists_only_hold_entries_that_still_apply():
    stale = []
    for rel in LONG_FILES:
        if len((REPO / rel).read_text(encoding="utf-8").splitlines()) <= MAX_FILE_LINES:
            stale.append(rel)
    found = set()
    for p in _files():
        rel = p.relative_to(REPO).as_posix()
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno + 1 > MAX_FUNCTION_LINES:
                found.add(f"{rel}::{node.name}")
    stale += [k for k in LONG_FUNCTIONS if k not in found]
    assert not stale, f"remove these from the allow-lists, they no longer apply: {stale}"


def test_every_allowed_long_thing_has_a_reason():
    assert all(len(v) > 20 for v in {**LONG_FILES, **LONG_FUNCTIONS}.values())


def test_the_layer_types_do_not_import_the_tool_layer():
    bad = []
    for p in (REPO / "ridgelifter" / "layers").glob("*.py"):
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            mods = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for m in mods:
                if m.startswith(("ridgelifter.tools", "ridgelifter.server", "ridgelifter.mcp_server", "ridgelifter.engine")):
                    bad.append((p.name, m))
    assert not bad, f"a layer type reaches up into the tools, server or engine: {bad}"
