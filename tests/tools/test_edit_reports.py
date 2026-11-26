"""v7.2 C: an edit's reply says what it broke (new_warnings, resolved_warnings, reached); a dry run says the same and changes nothing. The four cases of 5.8.1h 0.2."""

from __future__ import annotations

import pytest

from ridgelifter.engine import Engine
from ridgelifter.model import new_project
from tests.fixtures import C, EXT, MPP, RES, ISLAND, m, _river


def flat(tmp_path, base=60):
    e = Engine(tmp_path, new_project(RES, MPP))
    C(e, "add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": base, "fill": {"type": "flat"}})
    return e


def codes(rep, key="new_warnings"):
    return [w["code"] for w in rep[key]]


def test_a_valley_laid_across_a_river_reports_it_in_the_edit_that_did_it(tmp_path):
    e = flat(tmp_path)
    _river(e, pts=[m(0.5, 0.3), m(0.5, 0.5), m(0.5, 0.7)])
    args = dict(type="line", name="V", points=[[*m(0.3, 0.5), 40.0, 300.0], [*m(0.7, 0.5), 40.0, 300.0]], space="m", props={"kind": "valley", "clip_to_island": False})
    dry = C(e, "add_layer", dry_run=True, **args)
    assert "W_LINE_ACROSS_RIVER" in codes(dry) and e.project.layers[-1]["name"] == "R"  # nothing applied
    rep = C(e, "add_layer", **args)
    assert "W_LINE_ACROSS_RIVER" in codes(rep)
    assert e.project.layers[-1]["name"] == "V"


def test_a_zone_above_a_river_that_raises_the_ground_reports_floating_water_and_what_it_reached(tmp_path):
    e = flat(tmp_path)
    _river(e, pts=[m(0.5, 0.3), m(0.5, 0.5), m(0.5, 0.7)])
    rep = C(e, "add_layer", type="zone", name="Pit", points=[[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]], space="norm", props={"op": "inset", "height_m": 40, "edges": {"default": {"type": "smooth", "width_m": 100}}})
    assert "W_RIVER_WATER_FLOATING" in codes(rep)
    assert not any(x.get("layer") == "R" for x in rep["reached"])  # the river sits below the pit: what IT adds did not change (v7.3 D1)
    assert any("the changed area but didn't change" in x.get("note", "") for x in rep["reached"])


def test_a_max_zone_under_higher_ground_reports_it(tmp_path):
    e = flat(tmp_path, base=150)
    rep = C(e, "add_layer", type="zone", name="Mesa", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], space="norm", props={"op": "extrude", "height_m": 100, "height_mode": "absolute", "combine": "max", "edges": {"default": {"type": "smooth", "width_m": 100}}})
    assert "W_ZONE_BELOW_GROUND" in codes(rep)


def test_raising_the_ground_round_a_lake_reports_the_spill_and_the_lake_as_reached(tmp_path):
    e = flat(tmp_path)
    C(e, "add_layer", type="zone", name="Lake", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]], space="norm", props={"op": "inset", "height_m": 5, "water": {"kind": "lake", "level": "absolute", "level_m": 58.0}})
    assert "W_LAKE_SPILLS" not in [w["code"] for w in e.warnings()]
    rep = C(e, "add_layer", type="zone", name="Cut", points=[[0.505, 0.38], [0.7, 0.38], [0.7, 0.52], [0.505, 0.52]], space="norm", props={"op": "set", "height_m": 50, "height_mode": "absolute", "edges": {"default": {"type": "smooth", "width_m": 50}}})
    assert "W_LAKE_SPILLS" in codes(rep)
    assert not any(x.get("layer") == "Lake" for x in rep["reached"])  # the lake is below the cut: its own contribution did not change


def test_a_dry_run_gives_the_same_report_and_changes_nothing(tmp_path):
    e = flat(tmp_path)
    _river(e, pts=[m(0.5, 0.3), m(0.5, 0.5), m(0.5, 0.7)])
    before = e.project.to_dict()
    dry = C(e, "add_layer", dry_run=True, type="zone", name="Pit", points=[[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]], space="norm", props={"op": "inset", "height_m": 40, "edges": {"default": {"type": "smooth", "width_m": 100}}})
    assert e.project.to_dict() == before
    assert "W_RIVER_WATER_FLOATING" in codes(dry) and dry["reached"]


def test_a_dry_run_of_a_read_is_refused(tmp_path):
    e = flat(tmp_path)
    with pytest.raises(Exception, match="dry_run"):
        C(e, "check", kinds=["warnings"], dry_run=True)


def test_the_editor_gets_no_report(tmp_path):
    e = flat(tmp_path)
    out = C(e, "add_layer", type="hill", name="H", props={"center": [0.5, 0.5], "radius_m": 200, "height_m": 20}, space="norm", _who="user")
    assert "new_warnings" not in out


def test_a_layer_above_is_reached_when_what_it_adds_changes(tmp_path):
    """v7.3 D1: a flatten zone above settles the ground below it, so raising that ground changes the flatten zone's own contribution; a hill beside it does not."""
    e = flat(tmp_path)
    C(e, "add_layer", type="zone", name="Base", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]], space="norm", props={"op": "extrude", "height_m": 20, "fill": {"type": "dome", "rise_m": 40}, "edges": {"default": {"type": "smooth", "width_m": 100}}})
    C(e, "add_layer", type="zone", name="Level", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], space="norm", props={"op": "flatten", "smooth_radius_m": 600.0, "edges": {"default": {"type": "smooth", "width_m": 50}}})
    rep = C(e, "update_layer", layer="Base", changes={"fill": {"type": "dome", "rise_m": 300}})
    got = [x for x in rep["reached"] if x.get("layer") == "Level"]
    assert got and got[0]["max_change_m"] > 0.1


def test_a_batch_reports_the_warnings_it_makes_like_a_single_edit(tmp_path):  # 5.8a item 100
    e = flat(tmp_path)
    _river(e, pts=[m(0.5, 0.3), m(0.5, 0.5), m(0.5, 0.7)])
    pit = {"tool": "add_layer", "args": {"type": "zone", "name": "Pit", "points": [[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]], "space": "norm",
                                         "props": {"op": "inset", "height_m": 40, "edges": {"default": {"type": "smooth", "width_m": 100}}}}}
    rep = C(e, "batch", ops=[pit])
    assert rep["ok"] and "W_RIVER_WATER_FLOATING" in codes(rep) and "reached" in rep and "resolved_warnings" in rep
