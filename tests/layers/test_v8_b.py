"""v8 phase B: named routes (B1), pinned and capped road heights (B2), GeoJSON in (B3) and out (B4)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ridgelifter import geo
from ridgelifter.kernel import ModelError
from tests.fixtures import C, mk


def road(eng, name="Rd", pts=((3000, 4000), (3300, 4000), (3600, 4000)), **props):
    C(eng, "add_layer", type="network", name=name, space="m", points=[list(p) for p in pts], props={"kind": "path", "defaults": {"width_m": 8, "max_grade": 0.1}, **props})


def net(eng, name="Rd"):
    p = eng.project
    return eng.evaluation().results[p.index_of(p.layer(name)["id"])].data["net"]


# --- B1: routes ---------------------------------------------------------------------------------------------------------------------------


def test_a_route_is_a_named_list_of_nodes_and_may_run_through_a_junction(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    C(eng, "add_item", layer="Rd", list_name="nodes", item={"x": 3300, "y": 4500, "space": "m", "flows_from": "n2"})
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Main Street", "nodes": ["n1", "n2", "n3"]})
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Hill Road", "nodes": ["n2", "n4"]})
    assert [r["name"] for r in eng.project.layer("Rd")["routes"]] == ["Main Street", "Hill Road"]
    with pytest.raises(ModelError, match="not joined by a link"):
        C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Bad", "nodes": ["n1", "n3"]})
    with pytest.raises(ModelError, match="used by another route"):
        C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Main Street", "nodes": ["n3", "n2"]})


def test_a_chain_without_a_route_is_named_by_its_first_node_and_the_name_holds(tmp_path):
    from ridgelifter.layers.network_routes import route_of_link

    eng = mk(tmp_path)
    road(eng)
    lay = eng.project.layer("Rd")
    assert route_of_link(lay, "n1", "n2")["name"] == "chain-n1" == route_of_link(lay, "n3", "n2")["name"]
    C(eng, "edit_graph", layer="Rd", op="split", from_node="n1", to_node="n2", x=3150, y=4000, space="m")
    assert route_of_link(eng.project.layer("Rd"), "n1", "n4")["name"] == "chain-n1"  # a node in the middle of the chain does not rename it


def test_splitting_a_link_and_removing_a_node_keep_the_routes_whole(tmp_path):
    eng = mk(tmp_path)
    road(eng, pts=((3000, 4000), (3300, 4000), (3600, 4000), (3900, 4000)))
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Main", "nodes": ["n1", "n2", "n3", "n4"]})
    C(eng, "edit_graph", layer="Rd", op="split", from_node="n1", to_node="n2", x=3150, y=4000, space="m")
    assert eng.project.layer("Rd")["routes"][0]["nodes"] == ["n1", "n5", "n2", "n3", "n4"]
    C(eng, "remove_item", layer="Rd", path="nodes[n3]")
    routes = eng.project.layer("Rd")["routes"]
    assert routes[0]["nodes"] == ["n1", "n5", "n2"]  # the piece of one node left on the far side is dropped


def test_a_steep_warning_names_the_road(tmp_path):
    eng = mk(tmp_path)
    road(eng, pts=((3000, 4000), (3300, 4000), (3600, 4000)))
    C(eng, "update_layer", layer="Rd", changes={"defaults": {"max_grade": 0.02}})
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Ridge Road", "nodes": ["n1", "n2", "n3"]})
    msgs = [w["message"] for w in eng.warnings() if w["code"] == "W_PATH_STEEP"]
    assert msgs and all("Ridge Road" in m for m in msgs)


def test_layer_profile_names_the_route_of_each_link(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Main Street", "nodes": ["n1", "n2", "n3"]})
    prof = C(eng, "sample", at="layer_profile", args={"layer": "Rd"})
    assert {c["route"] for c in prof["chains"]} == {"Main Street"}


# --- B2: pins -----------------------------------------------------------------------------------------------------------------------------


def test_a_pinned_node_is_exactly_at_its_height_and_the_road_keeps_its_grade(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    C(eng, "update_item", layer="Rd", path="nodes[n1].surface_m", value=60.0)
    C(eng, "update_item", layer="Rd", path="nodes[n3].surface_m", value=50.0)
    nd = net(eng)
    assert abs(nd.bed[0] - 60.0) < 1e-6 and abs(nd.bed[-1] - 50.0) < 1e-6
    steps = np.abs(np.diff(nd.bed)) / np.maximum(np.diff(nd.along), 1e-6)
    steps = steps[np.diff(nd.along) > 1e-3]
    assert steps.max() <= 0.1 + 1e-6
    assert not [w for w in eng.warnings() if w["code"] == "W_PATH_PIN_UNREACHABLE"]


def test_a_cap_holds_the_road_below_or_above_a_height(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    free = float(net(eng).bed[nd_mid(eng)])
    C(eng, "update_item", layer="Rd", path="nodes[n2].max_m", value=free - 10.0)
    assert net(eng).bed[nd_mid(eng)] <= free - 10.0 + 1e-6


def nd_mid(eng, name="Rd"):
    return net(eng, name).links[0][3]


def test_a_pin_the_grade_cannot_reach_says_which_node_and_how_steep(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    C(eng, "update_item", layer="Rd", path="nodes[n1].surface_m", value=100.0)
    C(eng, "update_item", layer="Rd", path="nodes[n3].surface_m", value=0.0)
    w = [x for x in eng.warnings() if x["code"] == "W_PATH_PIN_UNREACHABLE"]
    assert w and "grade of" in w[0]["message"] and "max_grade" in w[0]["message"] and "Rd" in w[0]["message"]
    nd = net(eng)
    assert abs(nd.bed[0] - 100.0) < 1e-6 and abs(nd.bed[-1]) < 1e-6  # the pins are kept


def deck(eng, name="D", x0=2900, x1=3010, top=70.0, **props):
    C(eng, "add_layer", type="deck", name=name, space="m", points=[[x0, 3950, top], [x1, 3950, top], [x1, 4050, top], [x0, 4050, top]], props={"kind": "bridge", "thickness_m": 1.5, **props})


def test_a_road_that_meets_a_deck_lands_on_its_top_within_five_centimetres(tmp_path):
    eng = mk(tmp_path)
    deck(eng, top=30.4)
    road(eng)
    C(eng, "update_item", layer="Rd", path="nodes[n1].meets", value={"deck": "D"})
    nd = net(eng)
    assert abs(nd.bed[0] - 30.4) < 0.05


def test_a_road_under_a_deck_keeps_its_clearance(tmp_path):
    eng = mk(tmp_path)
    deck(eng, x0=3250, x1=3350, top=80.0)  # underside 78.5
    road(eng)
    C(eng, "update_item", layer="Rd", path="nodes[n2].under", value={"deck": "D", "clearance_m": 6.0})
    nd = net(eng)
    assert nd.bed[nd_mid(eng)] <= 78.5 - 6.0 + 1e-6


def test_a_pin_to_a_deck_that_is_missing_or_not_under_the_node_warns(tmp_path):
    eng = mk(tmp_path)
    road(eng)
    C(eng, "update_item", layer="Rd", path="nodes[n1].meets", value={"deck": "Nope"})
    w = [x["message"] for x in eng.warnings() if x["code"] == "W_PATH_PIN_UNREACHABLE"]
    assert w and "no deck named 'Nope'" in w[0]
    deck(eng, x0=100, x1=200)
    C(eng, "update_item", layer="Rd", path="nodes[n1].meets", value={"deck": "D"})
    w = [x["message"] for x in eng.warnings() if x["code"] == "W_PATH_PIN_UNREACHABLE"]
    assert w and "not over deck" in w[0]


def test_rivers_do_not_take_road_pins(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="R", space="m", points=[[3000, 4000], [3300, 4000]], props={"kind": "river"})
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="R", path="nodes[n1].surface_m", value=10.0)


# --- B3: GeoJSON in -----------------------------------------------------------------------------------------------------------------------

ORIGIN = [-85.3, 35.05]


def town(frame="m"):
    pts = {"A": [[3000, 4000], [3300, 4100], [3600, 4000]], "B": [[3600, 4000], [3900, 4300]], "C": [[3300, 4100], [3300, 4500]]}

    def cv(q):
        if frame == "m":
            return q
        lon, lat = geo.to_lonlat(ORIGIN, np.array([q[0]]), np.array([q[1]]))
        return [float(lon[0]), float(lat[0])]

    def poly(x0, y0, s):
        return {"type": "Polygon", "coordinates": [[cv(q) for q in [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s], [x0, y0]]]]}

    feats = [{"type": "Feature", "properties": {"name": n, "width": w}, "geometry": {"type": "LineString", "coordinates": [cv(q) for q in pts[k]]}} for k, n, w in (("A", "Main Street", 9), ("B", "Side Road", 6), ("C", "Third Lane", 6))]
    feats += [{"type": "Feature", "properties": {"name": "Plaza", "level": 70}, "geometry": poly(5000, 5000, 100)}, {"type": "Feature", "properties": {"name": "Yard", "level": 55}, "geometry": poly(5300, 5000, 100)},
              {"type": "Feature", "properties": {"name": "Far"}, "geometry": {"type": "Polygon", "coordinates": [[cv(q) for q in [[99000, 99000], [99100, 99000], [99100, 99100], [99000, 99000]]]]}}]
    return {"type": "FeatureCollection", "features": feats}


@pytest.mark.parametrize("frame", ["m", "lonlat"])
def test_a_geojson_of_roads_and_polygons_becomes_a_network_and_zones(tmp_path, frame):
    eng = mk(tmp_path)
    (eng.root / "town.geojson").write_text(json.dumps(town(frame)))
    args = {"path": "town.geojson", "kind": "path", "name_from": "name", "map": {"width": "width_m"}, "frame": frame, **({"origin": ORIGIN} if frame == "lonlat" else {})}
    r = C(eng, "project", action="import", args={**args, "as": "network"})
    lay = eng.project.layer("town")
    assert [x["name"] for x in lay["routes"]] == ["Main Street", "Side Road", "Third Lane"]
    assert len(lay["nodes"]) == 5 and len(lay["links"]) == 4  # the three roads share two junctions
    assert {n["width_m"] for n in lay["nodes"] if n["id"] in lay["routes"][0]["nodes"]} == {9.0}
    assert {s["name"] for s in r["skipped"]} == {"Plaza", "Yard", "Far"} and all("Polygon" in s["why"] for s in r["skipped"])
    assert abs(lay["nodes"][0]["x"] - 3000) < 0.01 and abs(lay["nodes"][0]["y"] - 4000) < 0.01  # lonlat comes back to the same metres
    r = C(eng, "project", action="import", args={**args, "as": "zones", "map": {"level": "height_m"}, "props": {"op": "set", "height_mode": "absolute"}})
    names = {x["layer"]: x for x in r["made"]}
    assert set(names) == {"Plaza", "Yard"}
    assert eng.project.layer("Plaza")["height_m"] == 70.0 and eng.project.layer("Yard")["height_m"] == 55.0
    assert {s["name"] for s in r["skipped"] if "outside the map" in s["why"]} == {"Far"}
    if frame == "lonlat":
        assert eng.project.world["geo_origin"] == ORIGIN


def test_a_second_import_names_its_duplicates_with_a_number_and_one_undo_takes_back_the_whole_import(tmp_path):
    eng = mk(tmp_path)
    (eng.root / "town.geojson").write_text(json.dumps(town()))
    a = {"path": "town.geojson", "name_from": "name", "map": {"level": "height_m"}, "as": "zones"}
    C(eng, "project", action="import", args=a)
    n = len(eng.project.layers)
    C(eng, "project", action="import", args=a)
    assert {x["name"] for x in eng.project.layers} >= {"Plaza", "Plaza 2", "Yard", "Yard 2"}
    C(eng, "history", action="undo", id=eng.history[-1]["id"])
    assert len(eng.project.layers) == n


def test_an_import_says_what_it_refuses(tmp_path):
    eng = mk(tmp_path)
    (eng.root / "x.geojson").write_text(json.dumps(town("lonlat")))
    with pytest.raises(ModelError, match="origin"):
        C(eng, "project", action="import", args={"path": "x.geojson", "as": "network", "frame": "lonlat"})
    with pytest.raises(ModelError, match="`as`"):
        C(eng, "project", action="import", args={"path": "x.geojson"})
    (eng.root / "bad.geojson").write_text("{nope")
    with pytest.raises(ModelError, match="not readable"):
        C(eng, "project", action="import", args={"path": "bad.geojson", "as": "network"})


def test_the_geographic_conversion_round_trips_and_is_where_it_should_be():
    x, y = np.array([0.0, 20000.0, 50000.0]), np.array([0.0, 30000.0, 10000.0])
    lon, lat = geo.to_lonlat(ORIGIN, x, y)
    bx, by = geo.from_lonlat(ORIGIN, lon, lat)
    assert np.allclose(bx, x, atol=1e-6) and np.allclose(by, y, atol=1e-6)
    assert abs(lat[1] - lat[0] - 30000.0 / 111000.0) < 0.004 and lon[0] == pytest.approx(ORIGIN[0])


# --- B4: GeoJSON out ----------------------------------------------------------------------------------------------------------------------


def test_the_export_writes_lines_geojson_with_route_names_in_metres_and_in_lonlat(tmp_path):
    eng = mk(tmp_path)
    road(eng, pts=((3000, 4000), (3300, 4000), (3600, 4000)))
    C(eng, "add_item", layer="Rd", list_name="nodes", item={"x": 3300, "y": 4400, "space": "m", "flows_from": "n2"})
    C(eng, "add_item", layer="Rd", list_name="routes", item={"name": "Main Street", "nodes": ["n1", "n2", "n3"]})
    C(eng, "export", out_dir="ex", lines=["path"])
    out = eng.root / "ex"
    doc = json.loads((out / "lines.geojson").read_text())
    names = [f["properties"]["route"] for f in doc["features"]]
    assert names[0] == "Main Street" and "chain-n2" in names  # the road with a name, then the link no route covers
    lines = json.loads((out / "lines.json").read_text())["lines"]
    assert [ln["route"] for ln in lines] == names
    f0 = doc["features"][0]
    assert f0["geometry"]["type"] == "LineString" and all(len(c) == 3 for c in f0["geometry"]["coordinates"])
    assert f0["geometry"]["coordinates"][0][:2] == pytest.approx([lines[0]["points"][0][0], lines[0]["points"][0][1]], abs=1e-3)
    assert "route" in (out / "lines.csv").read_text().splitlines()[0]
    with pytest.raises(ModelError, match="geo_origin"):
        C(eng, "export", out_dir="ex2", lines=["path"], crs="lonlat")
    C(eng, "project", action="world", args={"changes": {"geo_origin": ORIGIN}})
    C(eng, "export", out_dir="ex3", lines=["path"], crs="lonlat")
    ll = json.loads((eng.root / "ex3" / "lines.geojson").read_text())
    lon, lat = ll["features"][0]["geometry"]["coordinates"][0][:2]
    x, y = geo.from_lonlat(ORIGIN, np.array([lon]), np.array([lat]))
    assert (float(x[0]), float(y[0])) == pytest.approx(tuple(lines[0]["points"][0][:2]), abs=0.01)


# --- 5.8a item 96: the import joins ends and crossings, never neighbours along one line ----------------------------------------------------


def _import_lines(eng, name, coords_by_line, **args):
    feats = [{"type": "Feature", "properties": {"name": f"L{i}"}, "geometry": {"type": "LineString", "coordinates": c}} for i, c in enumerate(coords_by_line)]
    (eng.root / f"{name}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    return C(eng, "project", action="import", args={"path": f"{name}.geojson", "as": "network", "name_from": "name", **args})


def test_a_densely_drawn_line_keeps_every_vertex_at_the_default_tolerance(tmp_path):
    eng = mk(tmp_path)
    dense = [[3000 + 1.5 * k, 4000 + 0.2 * k] for k in range(400)]  # a vertex every 1.5 m: closer than the 5 m tolerance
    _import_lines(eng, "dense", [dense])
    assert len(eng.project.layer("dense")["nodes"]) == 400


def test_lines_still_join_at_their_ends_and_where_they_cross(tmp_path):
    eng = mk(tmp_path)
    r = _import_lines(eng, "cross", [[[3000, 4000], [3500, 4000]], [[3502, 4001], [4000, 4000]],  # end to end, 2 m apart
                                      [[3250, 3800], [3250, 4200]],  # crosses the first line with no shared vertex
                                      [[3800, 3900], [3800, 3998]]])  # its end comes up to the side of the second line (2 m)
    lay = eng.project.layer("cross")
    assert r["made"][0]["routes"] and len(r["skipped"]) == 0
    ids = {n["id"]: (n["x"], n["y"]) for n in lay["nodes"]}
    near = lambda a, b: abs(a[0] - b[0]) < 6 and abs(a[1] - b[1]) < 6  # noqa: E731
    deg = {}
    for a, b in lay["links"]:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    junctions = [ids[n] for n, d in deg.items() if d >= 3]
    assert any(near(j, (3250, 4000)) for j in junctions)  # the crossing
    assert any(near(j, (3800, 4000)) for j in junctions)  # the T


def test_simplify_thins_a_line_but_keeps_its_ends_and_its_junctions(tmp_path):
    eng = mk(tmp_path)
    straight = [[3000 + 5 * k, 4000 + (0.05 if k % 2 else 0.0)] for k in range(101)]  # 500 m, wobbling by 5 cm
    branch = [[3250, 4000], [3250, 4300]]  # leaves the line at a vertex in its middle
    _import_lines(eng, "thin", [straight, branch], simplify_m=0.5)
    lay = eng.project.layer("thin")
    assert len(lay["nodes"]) <= 6
    xs = sorted(round(n["x"]) for n in lay["nodes"])
    assert xs[0] == 3000 and 3500 in xs and any(abs(x - 3250) <= 3 for x in xs)  # both ends and the junction stay


def test_the_lines_the_export_writes_import_at_the_default_tolerance(tmp_path):
    eng = mk(tmp_path)
    road(eng, pts=((3000, 4000), (3300, 4000), (3600, 4000)))
    C(eng, "add_item", layer="Rd", list_name="nodes", item={"x": 3300, "y": 4400, "space": "m", "flows_from": "n2"})
    C(eng, "export", out_dir="ex", lines=["path"])
    r = C(eng, "project", action="import", args={"path": "ex/lines.geojson", "as": "network", "kind": "path", "name": "back"})
    assert r["skipped"] == [] and eng.project.layer("back")["links"]
