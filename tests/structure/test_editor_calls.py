"""The editor calls the engine through the public tools.

`editor/src/api_tools.ts` is generated from the Python signatures (scripts/make_api_types.py), so the TypeScript compiler checks every tool name and argument key.
This test checks that the editor uses only public tool names, except for the few listed here WITH THE REASON they have no public form yet. The list only shrinks.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "editor" / "src"

EDITOR_INTERNAL = {
    "layer_geometry": "the whole-project geometry in one call; get_layer detail=geometry takes one layer",
    "set_agent_limits": "the agent's edit limits (project settings) have no public tool, on purpose: an agent must not be able to widen its own limits",
}

CALL = re.compile(r"\b(?:call|act|mk|createAndSelect)(?:<[^>(]*>)?\(\s*\"(\w+)\"")


def _public() -> set[str]:
    text = (SRC / "api_tools.ts").read_text(encoding="utf-8")
    block = text.split("export type PublicTool =")[1].split(";")[0]
    return set(re.findall(r'"(\w+)"', block))


def _used() -> dict[str, set[str]]:
    used: dict[str, set[str]] = {}
    for p in sorted(SRC.glob("*.ts")):
        if p.name == "api_tools.ts":
            continue
        for m in CALL.finditer(p.read_text(encoding="utf-8")):
            used.setdefault(m.group(1), set()).add(p.name)
    return used


def test_the_editor_calls_only_public_tools_except_the_listed_ones():
    pub = _public()
    bad = {n: sorted(f) for n, f in _used().items() if n not in pub and n not in EDITOR_INTERNAL}
    assert not bad, f"the editor calls tools that are not public (use the public tool, or list the name in EDITOR_INTERNAL with a reason): {bad}"


def test_the_editor_internal_list_only_holds_tools_the_editor_still_calls():
    used = _used()
    stale = [n for n in EDITOR_INTERNAL if n not in used]
    assert not stale, f"remove these from EDITOR_INTERNAL, the editor no longer calls them: {stale}"


def test_there_are_28_public_tools():
    assert len(_public()) == 28


def test_the_typed_client_is_up_to_date_with_the_python_signatures():
    import importlib.util
    import sys

    pytest = __import__("pytest")
    pytest.importorskip("shapely")
    spec = importlib.util.spec_from_file_location("make_api_types", REPO / "scripts" / "make_api_types.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_api_types"] = mod
    spec.loader.exec_module(mod)
    assert (SRC / "api_tools.ts").read_text(encoding="utf-8") == mod.render(), "editor/src/api_tools.ts is out of date: run update_tool_surface.bat"
