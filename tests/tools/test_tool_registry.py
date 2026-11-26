"""The tool registry: documented, typed, callable only through the registry; the MCP list matches the public tools."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.model import ModelError
from ridgelifter.tools import TOOLS, ImageResult, call_tool
from tests.fixtures import mk_core as mk  # noqa: E402


def test_every_tool_is_documented_typed_and_edit_tools_take_a_reason():
    import inspect

    assert len(TOOLS) >= 30
    for name, spec in TOOLS.items():
        assert len(spec.doc) > 30, name
        assert spec.kind in ("edit", "read", "image", "file")
        assert spec.fn.__annotations__.get("return") not in ("str", str), f"{name}: a '-> str' annotation breaks image tools"
        for p in spec.signature.parameters.values():
            assert p.annotation is not inspect.Parameter.empty, f"{name}.{p.name} needs a type annotation"
        if spec.kind == "edit":
            assert "reason" in spec.signature.parameters, f"{name}: edit tools must take a reason (it lands in the activity feed)"


def test_tools_can_be_called_from_the_registry_only(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        call_tool(eng, "no_such_tool", {})
    with pytest.raises(ModelError):
        call_tool(eng, "render", {"nonsense": 1})
    r = call_tool(eng, "render", {"view": "hillshade", "size": 256})
    assert isinstance(r, ImageResult) and r.png[:4] == b"\x89PNG"


def test_mcp_tool_list_matches_the_registry():
    import asyncio

    import ridgelifter.mcp_server as m

    tools = asyncio.run(m.mcp.list_tools())
    public = {n for n, sp in TOOLS.items() if sp.public}
    assert {t.name for t in tools} == public  # the hidden originals are not offered to an agent
    for t in tools:
        spec = TOOLS[t.name]
        takes_label = "edit" in (spec.kind, *(spec.kinds or {}).values()) and "label" not in spec.signature.parameters
        assert set(t.inputSchema.get("properties", {})) == set(spec.signature.parameters) | ({"label"} if takes_label else set()) | {"page"} | ({"dry_run"} if "edit" in (spec.kind, *(spec.kinds or {}).values()) and t.name != "batch" else set()), t.name  # every edit also takes a group label
        assert t.description and t.description.startswith(spec.doc[:40])
