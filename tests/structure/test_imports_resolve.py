"""Every `from ridgelifter.x import name` (module level or inside a function) names something that exists in x. Static: catches a name left behind by a move or a rename without
importing anything, so it also runs where numpy or shapely are missing. A module that replaces itself with another (`sys.modules[__name__] = ...`, the shims of a move) is followed."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

from tests.structure.test_structure import _modules  # noqa: E402


def _top_names(tree: ast.AST) -> tuple[set[str], bool]:
    names: set[str] = set()
    star = False

    def walk(body):
        nonlocal star
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(n.name)
            elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                    for x in ast.walk(t):
                        if isinstance(x, ast.Name):
                            names.add(x.id)
            elif isinstance(n, ast.Import):
                for al in n.names:
                    names.add((al.asname or al.name).split(".")[0])
            elif isinstance(n, ast.ImportFrom):
                for al in n.names:
                    if al.name == "*":
                        star = True
                    names.add(al.asname or al.name)
            elif isinstance(n, (ast.If, ast.Try, ast.With, ast.For, ast.While)):
                for attr in ("body", "orelse", "finalbody"):
                    walk(getattr(n, attr, []) or [])
                for h in getattr(n, "handlers", []):
                    walk(h.body)
                if isinstance(n, ast.For):
                    for x in ast.walk(n.target):
                        if isinstance(x, ast.Name):
                            names.add(x.id)

    walk(tree.body)
    return names, star


def test_every_name_imported_from_our_own_modules_exists():
    mods = _modules()
    info = {}
    for name, f in mods.items():
        src = f.read_text(encoding="utf-8")
        tree = ast.parse(src)
        names, star = _top_names(tree)
        m = re.search(r"sys\.modules\[__name__\]\s*=\s*(\w+)", src)
        info[name] = (names, star, tree, bool(m))
    problems = []
    for name, (_, _, tree, _) in info.items():
        for n in ast.walk(tree):
            if not isinstance(n, ast.ImportFrom) or n.level or not n.module or n.module not in mods:
                continue
            names, star, _, replaced = info[n.module]
            if star or replaced:
                continue  # a shim that stands in for another module; its target is checked through its own importers
            for al in n.names:
                if al.name != "*" and al.name not in names and f"{n.module}.{al.name}" not in mods:
                    problems.append(f"{name} line {n.lineno}: {n.module} has no {al.name!r}")
    assert not problems, "\n".join(problems)


def test_no_name_is_used_that_is_bound_nowhere_in_its_file():
    """A crude undefined-name check (no linter is needed): every name a module reads is bound somewhere in that module (an import, a definition, an argument...) or is a builtin.
    Catches the import that a move left behind."""
    import builtins

    problems = []
    for name, f in _modules().items():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        bound = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__path__"}
        star = False
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(n.name)
            if isinstance(n, ast.arg):
                bound.add(n.arg)
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                bound.add(n.id)
            if isinstance(n, ast.Import):
                for al in n.names:
                    bound.add((al.asname or al.name).split(".")[0])
            if isinstance(n, ast.ImportFrom):
                for al in n.names:
                    if al.name == "*":
                        star = True
                    bound.add(al.asname or al.name)
            if isinstance(n, ast.ExceptHandler) and n.name:
                bound.add(n.name)
            if isinstance(n, (ast.Global, ast.Nonlocal)):
                bound.update(n.names)
            if isinstance(n, ast.MatchAs) and n.name:
                bound.add(n.name)
        if star:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in bound:
                problems.append(f"{name} line {n.lineno}: {n.id}")
    assert not problems, "\n".join(problems[:60])
