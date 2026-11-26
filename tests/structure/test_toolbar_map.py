"""The toolbar's one tool-to-layer-type mapping (v7 E15): declared by each layer-type module, served by `schema`, and every id it names is a tool the editor has."""

import re
from pathlib import Path

from ridgelifter import registry
from ridgelifter.schema_ops import layer_tools

SRC = Path(__file__).resolve().parents[2] / "editor" / "src"
GROUPS = {"Terrain", "Water and ways", "Surface", "Structure", "Notes"}


def _editor_ids() -> set[str]:
    ids = set(re.findall(r'id: "(\w+)"', (SRC / "tooldefs.ts").read_text(encoding="utf-8")))
    ids |= set(re.findall(r'id: "(mk_\w+)"', (SRC / "markupmap.ts").read_text(encoding="utf-8")))
    ctx = (SRC / "toolbar_ctx.ts").read_text(encoding="utf-8")
    ids |= set(re.findall(r'"(act:\w+)":', ctx)) | {"ui:palette", "ui:surface", "ui:brushr"}
    return ids


def test_every_declared_tool_exists_in_the_editor():
    known = _editor_ids()
    for name, info in layer_tools().items():
        for tid in info["tools"] + info["creates"]:
            assert tid in known, f"layer type {name!r} names the tool {tid!r}, which the editor does not have"


def test_creating_types_have_an_add_menu_group():
    registry.load()
    for name, info in layer_tools().items():
        if info["creates"]:
            assert info["group"] in GROUPS, f"{name}: group {info['group']!r} is not an Add-menu group {sorted(GROUPS)}"


def test_the_schema_serves_the_mapping():
    lt = layer_tools()
    assert lt["dunes"]["tools"] == ["dunecrest"] and "dunes" in lt["dunes"]["creates"]
    assert set(lt) == set(registry.TYPES)
