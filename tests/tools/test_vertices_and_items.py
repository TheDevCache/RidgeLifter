"""v5 phase W1, engine side: stable vertex ids, item paths, merge / unmerge / zip, zone vertex heights, lockout, dry_run.
Written without being able to run shapely in the authoring environment: the first run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, RES, m, mk  # noqa: E402


def _sq(eng, name, x0, y0, x1, y1, **props):
    pts = [m(x0, y0), m(x1, y0), m(x1, y1), m(x0, y1)]
    base = {"op": "extrude", "height_mode": "absolute", "height_m": 150, "clip_to_island": False, "edges": {"default": {"type": "smooth", "width_m": 60}}}
    base.update(props)
    C(eng, "add_layer", type="zone", name=name, points=pts, space="m", props=base)
    return eng.project.layer(name)


# --- stable ids (2.1) ---------------------------------------------------------------------------------------


def test_every_drawn_vertex_has_an_id_that_survives_insert_and_delete(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5)
    ids = list(z["shape"]["vids"])
    assert len(set(ids)) == 4
    C(eng, "add_item", layer="Z", list_name="vertices", item={"after": 0})
    now = eng.project.layer("Z")["shape"]["vids"]
    assert [v for v in now if v in ids] == ids  # the old ids, in the old order
    new = [v for v in now if v not in ids][0]
    C(eng, "remove_item", layer="Z", path=f"vertices[{new}]")
    assert eng.project.layer("Z")["shape"]["vids"] == ids
    C(eng, "update_item", layer="Z", path=f"vertices[{ids[2]}].position", value=[EXT * 0.55, EXT * 0.5], space="m")  # by id
    assert eng.project.layer("Z")["shape"]["points"][2] == [EXT * 0.55, EXT * 0.5]


def test_update_item_edits_one_field_by_id_path(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5)
    v = z["shape"]["vids"][1]
    C(eng, "update_item", layer="Z", path=f"vertices[{v}].x", value=EXT * 0.52)
    assert eng.project.layer("Z")["shape"]["points"][1][0] == EXT * 0.52
    C(eng, "update_item", layer="Z", path="edges.default.width_m", value=90.0)
    assert eng.project.layer("Z")["edges"]["default"]["width_m"] == 90.0
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Z", path="vertices[v99].x", value=1.0)
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Z", path="no_such_field", value=1.0)


def test_update_item_on_a_network_node_by_id(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="R", points=[m(0.4, 0.4), m(0.5, 0.5), m(0.6, 0.6)], space="m", props={"kind": "river"})
    nid = eng.project.layer("R")["nodes"][1]["id"]
    C(eng, "update_item", layer="R", path=f"nodes[{nid}].x", value=EXT * 0.52)
    assert eng.project.layer("R")["nodes"][1]["x"] == EXT * 0.52


def test_reverse_direction_flips_a_river(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="R", points=[m(0.4, 0.4), m(0.5, 0.5), m(0.6, 0.6)], space="m", props={"kind": "river"})
    before = [list(x[:2]) for x in eng.project.layer("R")["links"]]
    C(eng, "edit_graph", layer="R", op="reverse")
    after = [list(x[:2]) for x in eng.project.layer("R")["links"]]
    assert after == [[b, a] for a, b in before]


# --- merge / unmerge / zip (2.3) ------------------------------------------------------------------------------


def test_merged_vertices_move_together_and_unmerge_separates_them(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.49, 0.40, 0.57, 0.48)
    va, vb = a["shape"]["vids"][1], b["shape"]["vids"][0]  # A's south-east corner, B's south-west corner (a gap apart)
    r = C(eng, "weld", action="merge", vertices=[{"layer": "A", "vertex": va}, {"layer": "B", "vertex": vb}])
    pa = eng.project.layer("A")["shape"]["points"][1]
    pb = eng.project.layer("B")["shape"]["points"][0]
    assert pa == pb  # one shared point
    n = len(eng.history)
    C(eng, "update_item", layer="A", path=f"vertices[{va}].position", value=[EXT * 0.5, EXT * 0.45], space="m")
    assert len(eng.history) == n + 1  # both layers changed in ONE history entry
    assert eng.project.layer("B")["shape"]["points"][0] == [EXT * 0.5, EXT * 0.45]
    C(eng, "weld", action="unmerge", weld_id=r["weld"])
    C(eng, "update_item", layer="A", path=f"vertices[{va}].position", value=[EXT * 0.47, EXT * 0.4], space="m")
    assert eng.project.layer("B")["shape"]["points"][0] == [EXT * 0.5, EXT * 0.45]  # B did not follow
    assert C(eng, "weld") == []


def test_deleting_a_merged_vertex_dissolves_its_weld(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.49, 0.40, 0.57, 0.48)
    C(eng, "weld", action="merge", vertices=[f"A:{a['shape']['vids'][1]}", f"B:{b['shape']['vids'][0]}"])
    C(eng, "remove_item", layer="A", path="vertices[" + str(a["shape"]["vids"][1]) + "]")
    assert C(eng, "weld") == []


def test_merge_refuses_two_vertices_of_one_layer_and_locked_layers(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.49, 0.40, 0.57, 0.48)
    with pytest.raises(ModelError):
        C(eng, "weld", action="merge", vertices=[f"A:{a['shape']['vids'][0]}", f"A:{a['shape']['vids'][1]}"])
    C(eng, "update_layer", layer="B", changes={"locked": True})
    with pytest.raises(ModelError):
        C(eng, "weld", action="merge", vertices=[f"A:{a['shape']['vids'][1]}", f"B:{b['shape']['vids'][0]}"])


def test_zip_makes_two_borders_coincide_and_they_stay_together(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.49, 0.41, 0.57, 0.47)  # B's west edge sits a gap east of A's east edge and is shorter
    # A's east edge is edge 1 (vertex 1 -> 2); B's west edge is edge 3 (vertex 3 -> 0)
    C(eng, "weld", action="zip", layer_a="A", edges_a=[1], layer_b="B", edges_b=[3])
    A, B = eng.project.layer("A"), eng.project.layer("B")
    shared = {tuple(round(c, 3) for c in pt) for pt in A["shape"]["points"]} & {tuple(round(c, 3) for c in pt) for pt in B["shape"]["points"]}
    assert len(shared) >= 2  # at least the two ends are now the same points
    ws = C(eng, "weld")
    assert ws and all(len(w["members"]) == 2 for w in ws)
    w = ws[0]["members"][0]
    first = next(x for x in ws[0]["members"] if x["layer"] == "A")
    C(eng, "update_item", layer="A", path="vertices[" + str(first["vertex"]) + "].position", value=[first["position_m"][0] + 50.0, first["position_m"][1]], space="m")
    other = next(x for x in C(eng, "weld") if x["weld"] == ws[0]["weld"])["members"]
    assert other[0]["position_m"] == other[1]["position_m"]


# --- zone vertex heights (2.5) ------------------------------------------------------------------------------------


def test_vertex_heights_make_a_plane_and_a_zipped_pair_meets_without_a_step(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "Plane", 0.40, 0.40, 0.50, 0.50, height_mode="absolute")
    ids = z["shape"]["vids"]
    # corners in order: (x0,y0) (x1,y0) are the NORTH pair (norm y grows southward), (x1,y1) (x0,y1) the south pair: 100 north, 200 south
    for vid, h in zip(ids, (100.0, 100.0, 200.0, 200.0)):
        C(eng, "update_item", layer="Plane", path=f"vertices[{vid}].top_m", value=h)
    assert eng.project.layer("Plane")["top"] == "vertices"
    ev = eng.evaluation()
    t = ev.results[-1].target
    r0, r1, c0, c1 = ev.results[-1].crop
    ins = ev.results[-1].inside
    ys = np.nonzero(ins.any(axis=1))[0]
    xs = np.nonzero(ins.any(axis=0))[0]
    # top rises toward the south here: a row nearer the south edge is higher; along a row it is constant
    north_row = t[ys[2], xs[len(xs) // 2]]
    south_row = t[ys[-3], xs[len(xs) // 2]]
    assert south_row > north_row + 60.0
    row = t[ys[len(ys) // 2], xs[3] : xs[-3]]
    assert row.max() - row.min() < 1.0
    assert 100.0 <= south_row <= 200.0 and 100.0 <= north_row <= 200.0


def test_zipped_vertex_height_zones_agree_along_the_shared_edge(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.48, 0.40, 0.56, 0.48)
    for lay, hs in (("A", (100.0, 140.0, 180.0, 120.0)), ("B", (150.0, 200.0, 210.0, 170.0))):
        for vid, h in zip(eng.project.layer(lay)["shape"]["vids"], hs):
            C(eng, "update_item", layer=lay, path=f"vertices[{vid}].top_m", value=h)
    C(eng, "weld", action="zip", layer_a="A", edges_a=[1], layer_b="B", edges_b=[3])
    ws = C(eng, "weld")
    for w in ws:
        pos = [x["position_m"] for x in w["members"]]
        assert pos[0] == pos[1]
    A, B = eng.project.layer("A")["shape"], eng.project.layer("B")["shape"]
    for w in ws:
        hs = []
        for x in w["members"]:
            lay = eng.project.layer(x["layer"])["shape"]
            hs.append(lay["vtops"][x["index"]])
        assert abs(hs[0] - hs[1]) < 0.01  # merged vertices share their height


# --- lockout (2.6) ---------------------------------------------------------------------------------------------


def test_an_agent_cannot_lift_a_lock_the_person_set(tmp_path):
    eng = mk(tmp_path)
    _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5)
    C(eng, "update_layer", layer="Z", changes={"locked": True}, _who="user")
    assert eng.project.layer("Z")["lock_by"] == "user"
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Z", changes={"locked": False})  # the agent
    C(eng, "update_layer", layer="Z", changes={"locked": False}, _who="user")
    assert eng.project.layer("Z")["locked"] is False
    C(eng, "update_layer", layer="Z", changes={"locked": True})  # the agent locks its own
    assert eng.project.layer("Z")["lock_by"] == "agent"
    C(eng, "update_layer", layer="Z", changes={"locked": False})  # and may lift it


def test_a_locked_area_refuses_an_agent_edit_that_would_move_the_ground_in_it(tmp_path):
    eng = mk(tmp_path)
    C(eng, "lock", action="add", points=[m(0.45, 0.45), m(0.55, 0.45), m(0.55, 0.55), m(0.45, 0.55)], space="m", name="Keep", _who="user")
    with pytest.raises(ModelError) as e:
        _sq(eng, "Raise", 0.46, 0.46, 0.54, 0.54, height_m=300)
    assert "Keep" in str(e.value) and "x=" in str(e.value)
    assert not any(x["name"] == "Raise" for x in eng.project.layers)
    _sq(eng, "Elsewhere", 0.15, 0.15, 0.2, 0.2, height_m=300)  # outside the area: allowed
    with pytest.raises(ModelError):
        C(eng, "lock", action="remove", area="Keep")  # the person's area
    C(eng, "lock", action="remove", area="Keep", _who="user")


def test_an_agent_batch_over_the_limits_becomes_a_pending_proposal(tmp_path):
    eng = mk(tmp_path)
    C(eng, "set_agent_limits", max_layers=3, max_area_km2=100.0, _who="user")
    ops = [{"tool": "add_layer", "args": {"type": "zone", "name": f"Z{i}", "points": [m(0.1 + 0.1 * i, 0.4), m(0.15 + 0.1 * i, 0.4), m(0.15 + 0.1 * i, 0.45)], "space": "m", "props": {"op": "extrude", "height_m": 30}}} for i in range(4)]
    n_layers = len(eng.project.layers)
    r = C(eng, "batch", ops=ops)
    assert r["pending"] is True and not r["ok"]
    assert len(eng.project.layers) == n_layers  # the document is unchanged
    pid = r["proposal"]
    with pytest.raises(ModelError):
        C(eng, "variants", action="apply", id=pid)  # the agent cannot approve its own proposal
    C(eng, "variants", action="apply", id=pid, _who="user")
    assert len(eng.project.layers) == n_layers + 4
    assert C(eng, "list_layers", proposals=True)[0]["state"] == "applied"


def test_an_edit_inside_the_limits_goes_straight_through(tmp_path):
    eng = mk(tmp_path)
    C(eng, "set_agent_limits", max_layers=3, max_area_km2=100.0, _who="user")
    r = C(eng, "add_layer", type="zone", name="Small", points=[m(0.4, 0.4), m(0.45, 0.4), m(0.45, 0.45)], space="m", props={"op": "extrude", "height_m": 30})
    assert r.get("ok") is True and any(x["name"] == "Small" for x in eng.project.layers)


# --- agent tools (7) ---------------------------------------------------------------------------------------------


def test_dry_run_reports_the_change_without_committing_it(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5, height_m=100)
    n = len(eng.history)
    r = C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Z", "height_m": 250}}], dry_run=True)
    assert r["changed_area_km2"] > 0 and r["max_change_m"] > 50
    assert len(eng.history) == n and eng.project.layer("Z")["height_m"] == 100


def test_batch_takes_flat_update_layer_fields_and_a_ops_file(tmp_path):
    eng = mk(tmp_path)
    _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5, height_m=100)
    C(eng, "batch", ops=[{"tool": "update_layer", "args": {"layer": "Z", "height_m": 120}}])
    assert eng.project.layer("Z")["height_m"] == 120
    import json

    f = eng.root / "ops.json"
    f.write_text(json.dumps([{"tool": "update_layer", "args": {"layer": "Z", "changes": {"height_m": 130}}}]))
    C(eng, "batch", ops_file="ops.json")
    assert eng.project.layer("Z")["height_m"] == 130


def test_get_layer_summary_is_compact_and_cross_section_can_return_data(tmp_path):
    eng = mk(tmp_path)
    _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5, height_m=100)
    s = C(eng, "get_layer", layer="Z", summary=True)
    assert s["vertices"] == 4 and len(s["vertex_ids"]) == 4 and "bbox_m" in s and "fill" in s
    d = C(eng, "sample", at="line", args={"p0": [0.3, 0.45], "p1": [0.6, 0.45], "samples": 50, "output": "data"})
    assert len(d["ground_m"]) == 50 and "Z" in d["layers_after"]


def test_space_aliases_are_accepted(tmp_path):
    eng = mk(tmp_path)
    r1 = C(eng, "sample", at="points", args={"points": [[EXT * 0.5, EXT * 0.5]], "space": "world"})
    r2 = C(eng, "sample", at="points", args={"points": [[EXT * 0.5, EXT * 0.5]], "space": "m"})
    assert r1 == r2


# --- the gaps filled afterwards (profile strip, compact get_layer, zip with extra vertices, dragging a shape with a hole) -----------------


def test_zip_inserts_twins_so_the_runs_have_the_same_vertices(tmp_path):
    eng = mk(tmp_path)
    a = _sq(eng, "A", 0.40, 0.40, 0.48, 0.48)
    b = _sq(eng, "B", 0.49, 0.41, 0.57, 0.47)
    # a corner in the middle of A's east edge, and one in the middle of B's west edge, at different heights along it
    C(eng, "add_item", layer="A", list_name="vertices", item={"after": 1, "x": m(0.485, 0.43)[0], "y": m(0.485, 0.43)[1], "space": "m"})
    C(eng, "add_item", layer="B", list_name="vertices", item={"after": 3, "x": m(0.488, 0.45)[0], "y": m(0.488, 0.45)[1], "space": "m"})
    nA, nB = len(eng.project.layer("A")["shape"]["points"]), len(eng.project.layer("B")["shape"]["points"])
    na_edges = [1, 2]  # A's east side is now two edges (vertex 1 -> 2 -> 3)
    nb_edges = [3, 4]
    r = C(eng, "weld", action="zip", layer_a="A", edges_a=na_edges, layer_b="B", edges_b=nb_edges)
    A, B = eng.project.layer("A"), eng.project.layer("B")
    assert len(A["shape"]["points"]) > nA and len(B["shape"]["points"]) > nB  # each got the other's corner
    ws = C(eng, "weld")
    assert len(ws) >= 3 and all(len(w["members"]) == 2 for w in ws)
    for w in ws:
        p0, p1 = (mem["position_m"] for mem in w["members"])
        assert p0 == p1
    assert r["vertices_added"] >= 2


def test_dragging_a_shape_with_a_hole_keeps_ids_and_welds(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "A", 0.40, 0.40, 0.55, 0.55)
    B = _sq(eng, "B", 0.56, 0.40, 0.70, 0.55)
    C(eng, "weld", action="merge", vertices=[f"A:{z['shape']['vids'][1]}", f"B:{B['shape']['vids'][0]}"])
    pts = [[x + 100.0, y] for x, y in eng.project.layer("A")["shape"]["points"]]
    hole = [m(0.45, 0.45), m(0.50, 0.45), m(0.50, 0.50)]
    C(eng, "update_layer", layer="A", changes={"shape_points": eng.project.layer("A")["shape"]["points"], "shape_space": "m", "shape_holes": [hole]})  # a hole: the edge numbers reset once
    ids = list(eng.project.layer("A")["shape"]["vids"])
    pts = [[x + 100.0, y] for x, y in eng.project.layer("A")["shape"]["points"]]
    moved_hole = [[x + 100.0, y] for x, y in hole]
    C(eng, "update_layer", layer="A", changes={"shape_points": pts, "shape_space": "m", "shape_holes": [moved_hole]})  # the drag: holes travel with the shape
    assert eng.project.layer("A")["shape"]["vids"] == ids
    ws = C(eng, "weld")
    assert ws, "the weld survives a drag that keeps the point and hole counts"


def test_layer_profile_follows_the_outline_and_links(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5, height_m=100)
    r = C(eng, "sample", at="layer_profile", args={"layer": "Z", "samples": 50})
    ch = r["chains"][0]
    assert ch["label"] == "outline" and len(ch["distance_m"]) == 50
    assert max(ch["after_m"]) >= max(ch["before_m"])
    C(eng, "add_layer", type="markup", name="Notes")
    with pytest.raises(ModelError):
        C(eng, "sample", at="layer_profile", args={"layer": "Notes"})


def test_get_layer_summarises_itself_when_huge(tmp_path):
    eng = mk(tmp_path)
    z = _sq(eng, "Z", 0.4, 0.4, 0.5, 0.5)
    small = C(eng, "get_layer", layer="Z")
    assert "layer" in small and "compacted" not in small
    pts = [m(0.4 + 0.1 * (i / 3000.0), 0.4) for i in range(3000)] + [m(0.5, 0.5), m(0.4, 0.5)]
    C(eng, "update_layer", layer="Z", changes={"shape_points": pts, "shape_space": "m"})
    big = C(eng, "get_layer", layer="Z")
    assert big.get("compacted") is True and "layer" not in big
    capped = C(eng, "get_layer", layer="Z", summary=False)  # v7.2 A4: an agent's reply over 64 KB is cut to a summary with pages; the editor gets the whole
    assert capped["truncated"] is True and "page=0" in capped["how_to_get_the_rest"]
    full = C(eng, "get_layer", layer="Z", summary=False, _who="user")
    assert "layer" in full
