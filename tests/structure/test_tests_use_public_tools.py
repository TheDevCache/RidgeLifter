"""v6.2 R6: the tests drive the engine through the 28 public tools, as an agent does, not through the original tools behind them.

The few original tools listed here have no public form, each with the reason. This file does not import the engine: it reads `PUBLIC` out of tools.py and scans the other test
files for tool names given to `C(eng, "name", ...)` / `call_tool(eng, "name", ...)` and for `{"tool": "name"}` batch operations. The editor-call list is the place that names internal tools on purpose.
"""

from __future__ import annotations

import ast
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
API = TESTS.parent / "ridgelifter" / "tools.py"

ORIGINAL_ON_PURPOSE = {
    "set_agent_limits": "the person's limits on what an agent may change in one step; there is no public tool for it, so that an agent cannot widen its own limits",
}
NOT_A_TOOL = {"no_such_tool"}  # the registry tests ask for a tool that does not exist
EXEMPT_FILES = {"structure/test_editor_calls.py", "structure/test_tests_use_public_tools.py"}


def _public() -> set[str]:
    for node in ast.parse(API.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PUBLIC" for t in node.targets):
            return {e.value for e in node.value.elts}
    raise AssertionError("PUBLIC not found in tools.py")


def _names_used(path: Path) -> list[tuple[int, str]]:
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
            if ast.unparse(node.func) in ("C", "call_tool"):
                out.append((node.lineno, node.args[1].value))
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "tool" and isinstance(v, ast.Constant) and isinstance(v.value, str):
                    out.append((node.lineno, v.value))
    return out


def test_the_tests_call_only_public_tools_except_the_listed_ones():
    pub = _public()
    bad = []
    for f in sorted(TESTS.rglob("*.py")):
        rel = f.relative_to(TESTS).as_posix()
        if rel in EXEMPT_FILES:
            continue
        bad += [f"{rel}:{ln} {n}" for ln, n in _names_used(f) if n not in pub and n not in ORIGINAL_ON_PURPOSE and n not in NOT_A_TOOL]
    assert not bad, "use the public tool (schema / the dispatch table in tools.py show how), or list the name above with a reason: " + "; ".join(bad[:20])


def test_the_original_tools_listed_here_are_still_used():
    used = {n for f in TESTS.rglob("*.py") if f.relative_to(TESTS).as_posix() not in EXEMPT_FILES for _, n in _names_used(f)}
    stale = [n for n in ORIGINAL_ON_PURPOSE if n not in used]
    assert not stale, f"remove from ORIGINAL_ON_PURPOSE, no test calls these any more: {stale}"
