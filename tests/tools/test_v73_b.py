"""v7.3 phase B: keys nothing reads are refused with their path, settings that do nothing say so, vertex heights go in with add_layer, and one error lists every bad field."""

from __future__ import annotations

import pytest

from ridgelifter.kernel import ModelError
from tests.fixtures import C, mk

SQ = [[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]]


def _codes(eng, code):
    return [w for w in C(eng, "check", kinds=["warnings"], args={"warnings": {"compact": False}}) if w.get("code") == code]


def test_an_unknown_key_inside_shape_names_the_path_and_the_accepted_keys(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match=r"shape has unknown field.*'vtop'.*accepts.*vtops"):
        C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"shape": {"vtop": [1, 2, 3, 4]}})


def test_an_unknown_key_inside_edges_and_coast_is_refused(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match=r"edges has unknown field.*'width_m'.*accepts.*default"):
        C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"edges": {"width_m": 300}})
    with pytest.raises(ModelError, match=r"coast has unknown field.*'anchor'"):
        C(eng, "update_layer", layer="Isle", changes={"coast": {"anchor": "top"}})


def test_every_bad_field_comes_back_in_one_error(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError) as e:
        C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"edges": {"width_m": 300}, "shape": {"vtop": 1}, "op": "bulldoze"})
    msg = str(e.value)
    assert "3 problems" in msg and "edges" in msg and "shape" in msg and "op" in msg


def test_a_zone_with_per_vertex_heights_keeps_them(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.3, 0.3, 10.0], [0.7, 0.3, 30.0], [0.7, 0.7, 50.0], [0.3, 0.7, None]], props={"height_m": 20.0})
    z = C(eng, "get_layer", layer="Z", detail="full")["layer"]
    assert z["top"] == "vertices" and z["shape"]["vtops"] == [10.0, 30.0, 50.0, None]
    assert not _codes(eng, "W_ZONE_NO_VERTEX_TOPS")
    C(eng, "add_layer", type="zone", name="Z2", points=SQ, props={"vertex_tops": [1, 2, 3, 4]})
    assert C(eng, "get_layer", layer="Z2", detail="full")["layer"]["shape"]["vtops"] == [1.0, 2.0, 3.0, 4.0]


def test_vertex_heights_need_one_per_point_and_a_zone(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match="one height per point"):
        C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"vertex_tops": [1, 2]})
    with pytest.raises(ModelError, match="not a mix"):
        C(eng, "add_layer", type="zone", name="Z", points=[[0.3, 0.3, 5.0], [0.7, 0.3], [0.7, 0.7]])
    with pytest.raises(ModelError, match="top is 'flat'"):
        C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"vertex_tops": [1, 2, 3, 4], "top": "flat"})


def test_top_vertices_with_no_heights_warns(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"top": "vertices"})
    assert _codes(eng, "W_ZONE_NO_VERTEX_TOPS")


def test_a_lake_zone_says_its_height_settings_are_ignored_and_the_edit_still_goes_in(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Lake", points=SQ, props={"water": {"level": "fill"}})
    assert not _codes(eng, "W_FIELD_IGNORED")
    out = C(eng, "update_layer", layer="Lake", changes={"height_m": 55.0, "op": "inset"})
    fields = {w["field"] for w in _codes(eng, "W_FIELD_IGNORED")}
    assert fields == {"height_m", "op"}
    assert {w["code"] for w in out.get("new_warnings", [])} == {"W_FIELD_IGNORED"}
    assert C(eng, "get_layer", layer="Lake", detail="full")["layer"]["height_m"] == 55.0


def test_flatten_ignores_height_and_the_other_ops_ignore_their_settings(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=SQ, props={"op": "flatten", "height_m": 80.0, "smooth_radius_m": 250.0})
    assert {w["field"] for w in _codes(eng, "W_FIELD_IGNORED")} == {"height_m"}
    C(eng, "update_layer", layer="Z", changes={"op": "extrude", "height_m": 80.0, "strength": 0.5})
    assert {w["field"] for w in _codes(eng, "W_FIELD_IGNORED")} == {"strength", "smooth_radius_m"}


def test_a_river_ignores_valley_settings_a_canyon_does_not(tmp_path):
    eng = mk(tmp_path)
    nodes = [{"id": "n1", "x": 3000.0, "y": 3000.0}, {"id": "n2", "x": 5000.0, "y": 5000.0}]
    props = {"nodes": nodes, "links": [["n1", "n2"]], "defaults": {"valley_depth_m": 120.0}}
    C(eng, "add_layer", type="network", name="R", props={"kind": "river", **props})
    C(eng, "add_layer", type="network", name="Cn", props={"kind": "canyon", **props})
    got = {(w["layer"], w["field"]) for w in _codes(eng, "W_FIELD_IGNORED")}
    assert got == {("R", "defaults.valley_depth_m")}


def test_land_and_relief_settings_that_the_mode_does_not_read(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="land", name="Ld", props={"edge": "open", "edge_m": 1500.0, "noise": "fbm", "warp_m": 100.0})
    assert {w["field"] for w in _codes(eng, "W_FIELD_IGNORED")} == {"edge_m", "warp_m"}


def test_an_ops_file_that_is_not_there_says_where_it_should_be(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError, match=r"must be a file under the data folder.*ops/my_batch.json"):
        C(eng, "batch", ops_file="nope.json")
