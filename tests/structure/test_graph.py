"""ridgelifter/graph.py: the node-and-link bookkeeping that network, ridge, line and dunes layers share (v6.2 R3). Pure Python, no engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ridgelifter import graph as G  # noqa: E402
from ridgelifter.kernel import ModelError  # noqa: E402


def lay(nodes, links, name="L"):
    return {"name": name, "nodes": [{"id": i, "x": float(k), "y": 0.0} for k, i in enumerate(nodes)], "links": [list(x) for x in links]}


def test_next_id_takes_one_more_than_the_highest_or_the_lowest_gap():
    L = lay(["n1", "n3"], [])
    assert G.next_id(L, "n") == "n4"
    assert G.next_id(L, "n", reuse_gaps=True) == "n2"
    assert G.next_id(L["nodes"], "c") == "c1"
    assert G.next_id([{"id": "s2"}, {"id": "x"}], "s") == "s3"


def test_find_node_names_the_ids_there_are():
    L = lay(["a", "b"], [])
    assert G.find_node(L, "b")["id"] == "b"
    with pytest.raises(ModelError, match="nodes: \\['a', 'b'\\]"):
        G.find_node(L, "z")


def test_find_link_respects_direction_only_when_asked():
    L = lay(["a", "b"], [("a", "b")])
    assert G.find_link(L, "b", "a") == ["a", "b"]
    assert G.find_link(L, "b", "a", directed=True) is None
    assert G.find_link(L, "a", "b", directed=True) == ["a", "b"]


def test_removing_a_through_node_bridges_it():
    L = lay(["a", "b", "c"], [("a", "b"), ("b", "c")])
    assert sorted(G.remove_node(L, "b")) == ["a", "c"]
    assert L["links"] == [["a", "c"]] and G.node_ids(L) == ["a", "c"]


def test_removing_a_junction_or_an_end_does_not_bridge():
    L = lay(["a", "b", "c", "d"], [("a", "b"), ("b", "c"), ("b", "d")])
    G.remove_node(L, "b")
    assert L["links"] == []
    E = lay(["a", "b"], [("a", "b")])
    G.remove_node(E, "a")
    assert E["links"] == [] and G.node_ids(E) == ["b"]


def test_directed_bridge_needs_one_in_and_one_out_and_keeps_the_flow():
    L = lay(["a", "b", "c"], [("c", "b"), ("b", "a")])
    G.remove_node(L, "b", directed=True)
    assert L["links"] == [["c", "a"]]
    # two links pointing INTO the node: an undirected bridge would join them, a directed one must not
    M = lay(["a", "b", "c"], [("a", "b"), ("c", "b")])
    G.remove_node(M, "b", directed=True)
    assert M["links"] == []


def test_splitting_a_link_keeps_its_place_in_the_list():
    L = lay(["a", "b", "c"], [("a", "b"), ("b", "c")])
    G.split_link(L, L["links"][0], {"id": "m", "x": 0.5, "y": 0.0})
    assert L["links"] == [["a", "m"], ["m", "b"], ["b", "c"]]
    assert G.node_ids(L)[-1] == "m"


def test_chains_run_between_forks_and_ends():
    L = lay(["a", "b", "c", "d", "e"], [("a", "b"), ("b", "c"), ("c", "d"), ("c", "e")])
    got = {frozenset((c[0], c[-1])) for c in G.chains(L)}
    assert len(G.chains(L)) == 3 and got == {frozenset("ac"), frozenset("cd"), frozenset("ce")}


def test_a_lone_loop_is_one_closed_chain():
    L = lay(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    ch = G.chains(L)
    assert len(ch) == 1 and len(ch[0]) == 4 and ch[0][0] == ch[0][-1]


def test_components_and_degrees():
    L = lay(["a", "b", "c", "d"], [("a", "b"), ("c", "d")])
    comp = G.components(L)
    assert comp["a"] == comp["b"] != comp["c"] == comp["d"]
    assert G.degrees(L) == {"a": 1, "b": 1, "c": 1, "d": 1}


def test_remove_node_without_bridge_only_deletes_the_node_and_its_links():
    L = lay(["a", "b", "c"], [("a", "b"), ("b", "c")])
    G.remove_node(L, "b", bridge=False)
    assert L["links"] == [] and [n["id"] for n in L["nodes"]] == ["a", "c"]
    D = lay(["a", "b", "c"], [("a", "b"), ("b", "c")])
    G.remove_node(D, "b", directed=True, bridge=False)
    assert D["links"] == []


def test_connect_links_two_different_nodes_once_and_disconnect_removes_either_direction():
    L = lay(["a", "b", "c"], [("a", "b")])
    assert G.connect(L, "b", "c") is True and G.connect(L, "c", "b") is False and len(L["links"]) == 2
    with pytest.raises(ModelError, match="two different nodes"):
        G.connect(L, "a", "a")
    with pytest.raises(ModelError, match="no node"):
        G.connect(L, "a", "zz")
    assert G.disconnect(L, "b", "a") == ["a", "b"] and L["links"] == [["b", "c"]]
    with pytest.raises(ModelError, match="no link"):
        G.disconnect(L, "a", "b")
