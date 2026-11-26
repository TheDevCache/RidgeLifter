"""No silent catch-all (v6.2 R8): an `except Exception` / `except BaseException` / bare `except` must re-raise, log through ridgelifter.log.swallowed, use the exception it caught
(report it), or say why in a `noqa: BLE001 - reason` comment on the same line. Pure AST."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("ridgelifter", "core")
BROAD = {"Exception", "BaseException"}


def _broad(h: ast.ExceptHandler) -> bool:
    if h.type is None:
        return True
    names = [h.type] if not isinstance(h.type, ast.Tuple) else list(h.type.elts)
    return any(isinstance(n, ast.Name) and n.id in BROAD for n in names)


def _reports(h: ast.ExceptHandler) -> bool:
    for n in ast.walk(ast.Module(body=h.body, type_ignores=[])):
        if isinstance(n, ast.Raise):
            return True
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name in ("swallowed", "exception", "warning", "error"):
                return True
        if h.name and isinstance(n, ast.Name) and n.id == h.name and isinstance(n.ctx, ast.Load):
            return True
    return False


def _has_reason(line: str) -> bool:
    if "noqa: BLE001" not in line:
        return False
    tail = line.split("noqa: BLE001", 1)[1].strip(" :-–")
    return len(tail) >= 12


def test_every_catch_all_reports_or_says_why():
    bad = []
    for pk in PACKAGES:
        for f in sorted((REPO / pk).rglob("*.py")):
            text = f.read_text(encoding="utf-8")
            lines = text.splitlines()
            for n in ast.walk(ast.parse(text)):
                if isinstance(n, ast.ExceptHandler) and _broad(n) and not _reports(n) and not _has_reason(lines[n.lineno - 1]):
                    bad.append(f"{f.relative_to(REPO)}:{n.lineno}")
    assert not bad, f"a catch-all that neither re-raises, logs (ridgelifter.log.swallowed), uses the exception, nor explains itself on the same line with `# noqa: BLE001 - reason`: {bad}"
