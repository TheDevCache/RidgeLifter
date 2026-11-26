"""v6.2 R9 (5.3d section 13): the item tools take their lists from the registry. Pure AST and registry checks, no engine."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import pytest  # noqa: E402

pytest.importorskip("shapely")

from ridgelifter import registry  # noqa: E402

API = REPO / "ridgelifter" / "tools_items.py"
ITEM_TOOLS = ("add_item", "update_item", "remove_item", "edit_graph")
OLD_NAMES = ("_ADD", "_UPD", "_REM", "_SPLIT")
OLD_TOOLS = ("add_node", "set_node", "remove_node", "connect", "disconnect", "split_link", "add_ridge_node", "set_ridge_node", "remove_ridge_node", "split_ridge_link", "add_line_node",
             "set_line_node", "remove_line_node", "split_line_link", "add_dune_crest", "add_dune_node", "set_dune_node", "remove_dune_node", "split_dune_link", "connect_dune_nodes", "add_spot",
             "set_spot", "remove_spot", "set_shore_segment", "add_partition_line", "set_partition_line", "remove_partition_line", "set_cell_label", "remove_cell_label", "add_pair", "update_pair",
             "remove_pair", "move_vertex", "insert_vertex", "delete_vertex")


def _tree() -> ast.Module:
    return ast.parse(API.read_text(encoding="utf-8"))


def _all_lists() -> set[str]:
    registry.load()
    return {name for t in registry.TYPES.values() for name in t.items}


def test_the_item_tools_have_no_type_and_list_table():
    names = {n.id for n in ast.walk(_tree()) if isinstance(n, ast.Name)}
    assert not names & set(OLD_NAMES), f"tools_items.py still has the old tables: {sorted(names & set(OLD_NAMES))}"
    for d in (n for n in ast.walk(_tree()) if isinstance(n, ast.Dict)):
        tuple_keys = [k for k in d.keys if isinstance(k, ast.Tuple) and len(k.elts) == 2 and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in k.elts)]
        assert not tuple_keys, f"tools_items.py line {d.lineno} has a (layer type, list) table: the lists come from the registry"


def test_the_item_tools_name_no_list_themselves():
    lists = _all_lists()
    fns = {n.name: n for n in _tree().body if isinstance(n, ast.FunctionDef) and n.name in ITEM_TOOLS}
    assert set(fns) == set(ITEM_TOOLS)
    for name, fn in fns.items():
        body = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) else fn.body  # without the docstring
        for stmt in body:
            for c in ast.walk(stmt):
                if isinstance(c, ast.Constant) and isinstance(c.value, str):
                    assert c.value not in lists, f"{name} (line {c.lineno}) names the list {c.value!r}: look it up with registry.get(type).items"


def test_the_old_item_tools_are_gone():
    from ridgelifter import tools  # noqa: F401  (registers every tool)
    from ridgelifter.toolkit import TOOLS

    assert not [n for n in OLD_TOOLS if n in TOOLS], f"old item tools still registered: {[n for n in OLD_TOOLS if n in TOOLS]}"


def test_every_item_list_is_complete():
    registry.load()
    for tname, t in registry.TYPES.items():
        for lname, il in t.items.items():
            assert callable(il.add), f"{tname}.{lname} has no add"
            assert isinstance(il.fields, dict) and il.fields, f"{tname}.{lname} describes no fields (schema and errors use them)"
            assert isinstance(il.prefix, str)
        if t.graph is not None:
            assert callable(t.graph.connect) and callable(t.graph.disconnect) and callable(t.graph.split)
            assert "nodes" in t.items, f"{tname} has a node graph but no nodes list"


def test_the_types_with_nodes_declare_a_graph():
    registry.load()
    assert {n for n, t in registry.TYPES.items() if t.graph is not None} == {"network", "ridge", "line", "dunes"}


def test_the_item_handlers_do_not_import_the_engine_or_the_tools():
    for f in sorted((REPO / "ridgelifter" / "layers").glob("*_items.py")) + [REPO / "ridgelifter" / "layers" / "reference.py", REPO / "ridgelifter" / "layers" / "markup.py"]:
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            mods = [n.module] if isinstance(n, ast.ImportFrom) and n.module else [a.name for a in n.names] if isinstance(n, ast.Import) else []
            bad = [m for m in mods if m.startswith(("ridgelifter.engine", "ridgelifter.tools", "ridgelifter.toolkit"))]
            assert not bad, f"{f.name} imports {bad}: an item handler works on the layer dict only"
