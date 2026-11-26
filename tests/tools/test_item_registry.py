"""v6.2 R9 (5.3d section 13): add_item, update_item, remove_item and edit_graph run the registry's item lists in one edit each, under the public tool's name."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest  # noqa: E402

pytest.importorskip("shapely")

from ridgelifter.kernel import ModelError  # noqa: E402
from tests.fixtures import C, m, mk  # noqa: E402


def _river(eng):
    C(eng, "add_layer", type="network", name="R", points=[m(0.4, 0.4), m(0.5, 0.5), m(0.6, 0.45)], space="m", props={"kind": "river"})
    return "R"


def _links(eng, name):
    return eng.project.layer(name)["links"]


def test_one_edit_per_call_under_the_public_name(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    n0 = len(eng.history)
    r = C(eng, "add_item", layer="R", list_name="nodes", item={"x": 0.7, "y": 0.4, "flows_from": "n3"})
    assert r["node_id"] == "n4" and len(eng.history) == n0 + 1 and eng.history[-1]["tool"] == "add_item"
    C(eng, "edit_graph", layer="R", op="split", from_node="n1", to_node="n2", x=0.45, y=0.45)
    assert eng.history[-1]["tool"] == "edit_graph" and len(eng.history) == n0 + 2


def test_an_unknown_list_is_refused_naming_the_lists_of_that_type(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    with pytest.raises(ModelError, match=r"network layers have the item lists \['nodes', 'routes'\], not 'strokes'"):
        C(eng, "add_item", layer="R", list_name="strokes", item={})
    with pytest.raises(ModelError, match="no item lists"):
        C(eng, "add_layer", type="hill", name="H", points=[m(0.5, 0.5)], space="m")
        C(eng, "add_item", layer="H", list_name="nodes", item={"x": 0, "y": 0})


def test_removing_a_node_bridges_only_when_asked(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    C(eng, "remove_item", layer="R", path="nodes[n2]", bridge=True)
    assert _links(eng, "R") == [["n1", "n3"]]
    C(eng, "add_item", layer="R", list_name="nodes", item={"x": 0.55, "y": 0.5, "flows_from": "n1"})
    C(eng, "remove_item", layer="R", path="nodes[n1]")  # no bridge: the node and its links go
    assert all("n1" not in lk for lk in _links(eng, "R"))


def test_connect_disconnect_and_split_work_on_every_type_with_nodes(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="ridge", name="Rg", points=[m(0.3, 0.5), m(0.5, 0.5), m(0.7, 0.5)], space="m")
    C(eng, "edit_graph", layer="Rg", op="disconnect", from_node="n2", to_node="n3")
    C(eng, "edit_graph", layer="Rg", op="connect", from_node="n3", to_node="n2")
    assert len(eng.project.layer("Rg")["links"]) == 2
    r = C(eng, "edit_graph", layer="Rg", op="split", from_node="n1", to_node="n2")
    assert r["node"] == "n4"
    with pytest.raises(ModelError, match="no node graph"):
        C(eng, "edit_graph", layer="Isle", op="connect", from_node="a", to_node="b")


def test_a_locked_layer_refuses_every_item_edit(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    C(eng, "update_layer", layer="R", changes={"locked": True})
    for tool, args in (("add_item", {"list_name": "nodes", "item": {"x": 0.3, "y": 0.3}}), ("update_item", {"path": "nodes[n1]", "value": {"width_m": 3}}),
                       ("remove_item", {"path": "nodes[n1]", "bridge": True}), ("edit_graph", {"op": "connect", "from_node": "n1", "to_node": "n3"})):
        with pytest.raises(ModelError, match="locked"):
            C(eng, tool, layer="R", **args)


def test_a_vertex_is_moved_inserted_and_deleted_through_the_item_tools(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]], props={"height_m": 40})
    z = lambda: eng.project.layer("Z")["shape"]  # noqa: E731
    C(eng, "update_item", layer="Z", path="vertices[1].position", value=[4000.0, 3000.0], space="m")
    assert z()["points"][1] == pytest.approx([4000.0, 3000.0])
    r = C(eng, "add_item", layer="Z", list_name="vertices", item={"after": 1, "x": 5000.0, "y": 5000.0, "space": "m"})
    assert len(z()["points"]) == 5 and r["id"] in z()["vids"]
    C(eng, "remove_item", layer="Z", path=f"vertices[{r['id']}]")
    assert len(z()["points"]) == 4
    with pytest.raises(ModelError, match="at least 3"):
        C(eng, "remove_item", layer="Z", path="vertices[0]")
        C(eng, "remove_item", layer="Z", path="vertices[0]")


def test_the_schema_lists_the_item_lists_from_the_registry(tmp_path):
    eng = mk(tmp_path)
    s = C(eng, "schema", type="dunes")
    assert sorted(s["items"]) == ["crests", "nodes", "vertices"]
    assert s["items"]["crests"]["can"] == ["add"] and s["items"]["nodes"]["can"] == ["add", "update", "remove"]
    assert any(a.startswith("edit_graph connect") for a in s["acts_through"])
