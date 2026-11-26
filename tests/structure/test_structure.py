"""v6.2 structure checks (5.3d section 2.3, 3.2 and 5.4): import cycles, the end of v2, shared mutable state.

Pure AST, no engine needed, so this runs everywhere (the sandbox too). Each list below is TODAY's state; the tests fail when something NEW appears and pass when something goes away.
Deleting an entry from a list is how a step records that it removed a cycle, a v2 import or a piece of shared state. At the end of R2 `ALLOWED_CYCLES_*` must be empty, at the end of R7
`ALLOWED_V2_EDGES` must be empty (5.3d sections 5 and 9).
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGES = ("ridgelifter", "core")

# --- today's state (2026-10-10, v6.2 S0) ---------------------------------------------------------------------------------------------------------------------------------------------------

ALLOWED_CYCLES_MODULE_LEVEL: list = []

# v7 E16: no cycle of any kind (function-level imports count too), and no function-level import of our own modules: they are all at the top of the file.
ALLOWED_CYCLES_ANY_IMPORT: list = []

# (module, name, kind) of shared mutable state: caches, lazily built kernels, locks, context variables. A new module-level cache must be a BoundedCache (ridgelifter/cache.py).
ALLOWED_SHARED_STATE = [('ridgelifter.layers.dunes', '_BODY_CACHE', 'BoundedCache'),
 ('ridgelifter.layers.dunes', '_CREST_CACHE', 'BoundedCache'),
 ('ridgelifter.layers.dunes_sweep', '_JIT', 'global-write'),
 ('ridgelifter.layers.dunes_sweep', '_JIT', 'lazy-None'),
 ('ridgelifter.layers.dunes_sweep', '_JIT_LOCK', 'threading.Lock'),
 ('ridgelifter.engine', '_WHO', 'contextvars.ContextVar'),
 ('ridgelifter.engine', '_LABEL', 'contextvars.ContextVar'),
 ('ridgelifter.guide', '_CACHE', 'BoundedCache'),
 ('ridgelifter.guide', '_NB', 'global-write'),
 ('ridgelifter.guide', '_NB', 'lazy-None'),
 ('ridgelifter.guide', '_NB_LOCK', 'threading.Lock'),
 ('ridgelifter.guide', '_ROOT', 'global-write'),
 ('ridgelifter.guide', '_ROOT', 'lazy-None'),
 ('ridgelifter.guide', '_ACCESS', 'global-write'),
 ('ridgelifter.guide', '_ACCESS', 'lazy-None'),
 ('ridgelifter.gullies', '_KERNELS', 'literal'),
 ('ridgelifter.gullies', '_KERNELS_LOCK', 'threading.Lock'),
 ('ridgelifter.jobs', 'CURRENT', 'contextvars.ContextVar'),
 ('ridgelifter.log', '_ATTACHED', 'set'),  # the log files already attached to the process-wide logger
 ('ridgelifter.log', '_LOCK', 'threading.Lock'),
 ('ridgelifter.mcp_server', '_client', 'global-write'),
 ('ridgelifter.mcp_server', '_client', 'lazy-None'),
 ('ridgelifter.partition', '_CACHE', 'BoundedCache'),
 ('ridgelifter.preview', '_FINE_LOCK', 'threading.Lock'),
 ('ridgelifter.render', '_RAMP_LOCK', 'threading.Lock'),
 ('ridgelifter.render', '_RAMP_LUT', 'global-write'),
 ('ridgelifter.render', '_RAMP_LUT', 'lazy-None'),
 ('ridgelifter.toolkit', '_ENGINE', 'contextvars.ContextVar'),
 ('ridgelifter.toolkit', '_NOTES', 'contextvars.ContextVar'),  # warnings about the running call's own input (W_TINY_METRES), attached to its reply
 ('ridgelifter.outside_files', '_CACHES', 'literal'),  # v7.2 A5: the caches of what was read from files outside the project; each registers itself so project(action="reload") can empty them all
 ('ridgelifter.reference_base', '_IMG_CACHE', 'BoundedCache')]


# --- the scanners ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _modules() -> dict[str, Path]:
    mods: dict[str, Path] = {}
    for pk in PACKAGES:
        if not (REPO / pk).is_dir():
            continue
        for f in (REPO / pk).rglob("*.py"):
            parts = list(f.relative_to(REPO).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts = parts[:-1]
            mods[".".join(parts)] = f
    return mods


def import_graph() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """(module-level imports, all imports) between our own modules."""
    mods = _modules()
    top: dict[str, set[str]] = {}
    every: dict[str, set[str]] = {}
    for name, f in mods.items():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        t: set[str] = set()
        a: set[str] = set()

        def targets(n: ast.AST) -> list[str]:
            if isinstance(n, ast.Import):
                return [al.name for al in n.names]
            assert isinstance(n, ast.ImportFrom)
            if n.level:
                base = name.split(".") if f.name == "__init__.py" else name.split(".")[:-1]
                base = base[: len(base) - (n.level - 1)]
                mod = ".".join(base + ([n.module] if n.module else []))
            else:
                mod = n.module or ""
            return [mod] + [mod + "." + al.name for al in n.names]

        def visit(node: ast.AST, in_func: bool) -> None:
            for ch in ast.iter_child_nodes(node):
                fn = in_func or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                if isinstance(ch, (ast.Import, ast.ImportFrom)):
                    for target in targets(ch):
                        if target in mods:
                            # importing a.b.c also runs the __init__ of a and a.b, unless this module is inside that package already
                            parts = target.split(".")
                            for k in range(1, len(parts) + 1):
                                anc = ".".join(parts[:k])
                                if anc in mods and not name.startswith(anc + "."):
                                    a.add(anc)
                                    if not in_func:
                                        t.add(anc)
                visit(ch, fn)

        visit(tree, False)
        top[name], every[name] = t - {name}, a - {name}
    return top, every


def cycle_groups(graph: dict[str, set[str]]) -> list[frozenset[str]]:
    """Strongly connected groups of more than one module (Tarjan)."""
    import sys

    sys.setrecursionlimit(max(sys.getrecursionlimit(), 10000))
    idx: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on: set[str] = set()
    out: list[frozenset[str]] = []
    counter = [0]

    def sc(v: str) -> None:
        idx[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on.add(v)
        for w in graph.get(v, ()):
            if w not in idx:
                sc(w)
                low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], idx[w])
        if low[v] == idx[v]:
            comp = []
            while True:
                w = stack.pop()
                on.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(frozenset(comp))

    for v in graph:
        if v not in idx:
            sc(v)
    return out


_STATE_CALLS = {"dict", "list", "set", "OrderedDict", "defaultdict", "collections.OrderedDict", "BoundedCache", "threading.Lock", "ContextVar", "contextvars.ContextVar", "deque", "collections.deque"}
_STATE_WORDS = ("CACHE", "KERNEL", "LUT", "STATE", "REGISTRY", "MEMO")


def shared_state() -> set[tuple[str, str, str]]:
    """Module-level names that look like shared mutable state: caches, lazy builds (`global` writes), locks, context variables."""
    out: set[tuple[str, str, str]] = set()
    for mod, f in _modules().items():
        if not mod.startswith(("ridgelifter", "core")):
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for n in tree.body:
            tg = val = None
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                tg, val = n.targets[0].id, n.value
            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None:
                tg, val = n.target.id, n.value
            if tg is None:
                continue
            kind = None
            if isinstance(val, (ast.Dict, ast.List, ast.Set)):
                kind = "literal" if any(w in tg for w in _STATE_WORDS) else None
            elif isinstance(val, ast.Call):
                fn = ast.unparse(val.func)
                kind = fn if fn in _STATE_CALLS else None
            elif isinstance(val, ast.Constant) and val.value is None and tg.startswith("_"):
                kind = "lazy-None"
            if kind:
                out.add((mod, tg, kind))
        for n in ast.walk(tree):
            if isinstance(n, ast.Global):
                for nm in n.names:
                    out.add((mod, nm, "global-write"))
    return out


# --- the tests ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def _check_cycles(graph: dict[str, set[str]], allowed: list[list[str]], what: str) -> None:
    allowed_sets = [frozenset(a) for a in allowed]
    for grp in cycle_groups(graph):
        assert any(grp <= a for a in allowed_sets), f"a new import cycle ({what}): {sorted(grp)}. Break it (move the shared piece into a module both can import), do not add it to the allow-list."


def test_no_new_import_cycles_at_module_level():
    top, _ = import_graph()
    _check_cycles(top, ALLOWED_CYCLES_MODULE_LEVEL, "module level")


def test_no_new_import_cycles_through_function_level_imports():
    _, every = import_graph()
    _check_cycles(every, ALLOWED_CYCLES_ANY_IMPORT, "any import")


def test_no_function_level_imports_of_our_own_modules():
    """Only imports of optional packages may sit inside a function: our own modules are imported at the top of the file."""
    mods = _modules()
    bad: list[str] = []
    for name, f in sorted(mods.items()):
        tree = ast.parse(f.read_text(encoding="utf-8"))

        def visit(node: ast.AST, in_func: bool) -> None:
            for ch in ast.iter_child_nodes(node):
                fn = in_func or isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
                if in_func and isinstance(ch, (ast.Import, ast.ImportFrom)):
                    if isinstance(ch, ast.ImportFrom):
                        m = ch.module or ""
                        own = bool(ch.level) or m in mods or any(f"{m}.{a.name}" in mods for a in ch.names)
                    else:
                        own = any(a.name in mods for a in ch.names)
                    if own:
                        bad.append(f"{name}:{ch.lineno} {ast.unparse(ch)[:80]}")
                visit(ch, fn)

        visit(tree, False)
    assert not bad, "move these imports to the top of their file:\n" + "\n".join(bad)


def test_the_cycle_allow_lists_only_list_cycles_that_still_exist():
    top, every = import_graph()
    now_top = cycle_groups(top)
    now_any = cycle_groups(every)
    for a in ALLOWED_CYCLES_MODULE_LEVEL:
        assert any(frozenset(a) & g for g in now_top), f"this module-level cycle is gone, remove it from ALLOWED_CYCLES_MODULE_LEVEL: {a}"
    for a in ALLOWED_CYCLES_ANY_IMPORT:
        assert any(frozenset(a) & g for g in now_any), f"this cycle is gone, remove it from ALLOWED_CYCLES_ANY_IMPORT: {a}"


def test_core_imports_nothing_from_ridgelifter():
    _, every = import_graph()
    bad = sorted((m, t) for m, ts in every.items() if m.split(".")[0] == "core" for t in ts if t.split(".")[0] in ("ridgelifter",))
    assert not bad, f"core must stay below ridgelifter and must not use v2 code: {bad}"


def test_shared_mutable_state_is_only_what_is_listed():
    now = shared_state()
    allowed = {tuple(e) for e in ALLOWED_SHARED_STATE}
    new = sorted(now - allowed)
    assert not new, f"new module-level shared state {new}: use a BoundedCache (ridgelifter/cache.py) or put it on the Engine, then add it here with the reason"
    gone = sorted(allowed - now)
    assert not gone, f"gone, remove from ALLOWED_SHARED_STATE: {gone}"


def test_kernel_imports_nothing_from_ridgelifter():
    _, every = import_graph()
    bad = sorted((m, t) for m, ts in every.items() if m == "ridgelifter.kernel" for t in ts if t.split(".")[0] in ("ridgelifter", "core"))
    assert not bad, f"kernel is the bottom of ridgelifter and imports no project code: {bad}"
