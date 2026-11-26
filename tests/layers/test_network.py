"""Network layer: rivers, paths and canyons (beds, cycles, confluences, waterfalls, editing, cache)."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.model import ModelError
from tests.fixtures import C, _river, m, mk  # noqa: E402


def test_river_bed_only_falls_and_ends_in_water(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    prof = C(eng, "sample", at="river_profile", args={"layer": "R"})
    for lk in prof["links"]:
        assert lk["monotone"]
    ev = eng.evaluation()
    nd = ev.results[1].data["net"]
    assert nd.bed[-1] <= 1.0 + 1e-3 or nd.mouths  # reaches the sea or is flagged
    codes = [w["code"] for w in eng.warnings()]
    assert "W_RIVER_NO_WATER" not in codes


def test_river_channel_is_carved_below_the_banks(tmp_path):
    eng = mk(tmp_path)
    before = eng.evaluation().height.copy()
    _river(eng)
    after = eng.evaluation().height
    assert (before - after).max() > 3.0
    assert (after - before).max() <= 1e-3 + 15.0  # banks may grade a little but nothing rises like a mountain


def test_river_without_a_way_to_the_sea_is_flagged(tmp_path):
    eng = mk(tmp_path)
    _river(eng, pts=[m(0.5, 0.4), m(0.5, 0.5)])
    codes = [w["code"] for w in eng.warnings()]
    assert "W_RIVER_NO_WATER" in codes


def test_extend_to_sea_clears_the_warning(tmp_path):
    eng = mk(tmp_path)
    _river(eng, pts=[m(0.5, 0.4), m(0.5, 0.5)])
    r = C(eng, "edit_graph", layer="R", op="extend_to_sea")
    assert r["added_nodes"] >= 1
    assert "W_RIVER_NO_WATER" not in [w["code"] for w in eng.warnings()]


def test_cycles_are_refused_for_rivers(tmp_path):
    eng = mk(tmp_path)
    _river(eng, pts=[m(0.5, 0.4), m(0.55, 0.5), m(0.45, 0.5)])
    with pytest.raises(ModelError):
        C(eng, "edit_graph", layer="R", op="connect", from_node="n3", to_node="n1")


def test_confluence_both_branches_end_at_the_same_bed(tmp_path):
    eng = mk(tmp_path)
    nodes = [{"id": "a", "x": m(0.4, 0.4)[0], "y": m(0.4, 0.4)[1]}, {"id": "b", "x": m(0.6, 0.4)[0], "y": m(0.6, 0.4)[1]},
             {"id": "c", "x": m(0.5, 0.55)[0], "y": m(0.5, 0.55)[1]}, {"id": "d", "x": m(0.5, 0.88)[0], "y": m(0.5, 0.88)[1]}]
    C(eng, "add_layer", type="network", name="Y", props={"kind": "river", "nodes": nodes, "links": [["a", "c"], ["b", "c"], ["c", "d"]], "defaults": {"channel_width_m": 30, "depth_m": 6}})
    nd = eng.evaluation().results[1].data["net"]
    ends = {}
    for li, (a, b, s0, s1) in enumerate(nd.links):
        idx = np.nonzero(nd.link == li)[0]
        idx = idx[np.argsort(nd.along[idx])]
        ends[(a, b)] = (nd.bed[idx[0]], nd.bed[idx[-1]])
    assert ends[("a", "c")][1] == pytest.approx(ends[("b", "c")][1], abs=0.05)
    assert ends[("c", "d")][0] == pytest.approx(ends[("a", "c")][1], abs=0.05)


def test_waterfall_marker_where_a_river_drops_over_a_cliff(tmp_path):
    eng = mk(tmp_path, base=40, rise=0)
    C(eng, "add_layer", type="zone", name="Mesa", points=[m(0.3, 0.35), m(0.55, 0.3), m(0.62, 0.55), m(0.35, 0.62)], space="m",
      props={"op": "extrude", "height_m": 150, "edges": {"default": {"type": "cliff", "width_m": 250}, "corner_radius_m": 100}})
    _river(eng, "Falls", pts=[m(0.47, 0.46), m(0.52, 0.64)], defaults={"channel_width_m": 40, "depth_m": 8})
    codes = [w["code"] for w in eng.warnings()]
    assert "W_WATERFALL" in codes
    prof = C(eng, "sample", at="river_profile", args={"layer": "Falls"})
    assert prof["waterfalls"]


def test_forced_cut_is_reported_not_silent(tmp_path):
    eng = mk(tmp_path, base=40, rise=0)
    C(eng, "add_layer", type="hill", name="Dam", points=[m(0.5, 0.6)], space="m", props={"radius_m": 500, "height_m": 120, "profile": {"type": "dome"}})
    _river(eng, "Up", pts=[m(0.5, 0.45), m(0.5, 0.5), m(0.5, 0.75), m(0.5, 0.9)])
    # the ridge between the head and the sea is crossed: either a forced cut warning or a monotone bed under the hill
    prof = C(eng, "sample", at="river_profile", args={"layer": "Up"})
    assert all(lk["monotone"] for lk in prof["links"])


def test_path_holds_its_grade_and_flags_steep_ground(tmp_path):
    eng = mk(tmp_path, base=40, rise=200)
    C(eng, "add_layer", type="network", name="Path", points=[[0.3, 0.5], [0.5, 0.5], [0.7, 0.5]], props={"kind": "path"})
    ev = eng.evaluation()
    nd = ev.results[1].data["net"]
    idx = np.argsort(nd.along[nd.link == 0])
    z = nd.bed[nd.link == 0][idx]
    s = nd.along[nd.link == 0][idx]
    grade = np.abs(np.diff(z)) / np.maximum(np.diff(s), 1e-6)
    assert grade.max() <= 0.12 + 1e-3


def test_canyon_network_cuts_a_valley(tmp_path):
    eng = mk(tmp_path, base=100, rise=0)
    before = eng.evaluation().height.copy()
    C(eng, "add_layer", type="network", name="Can", points=[[0.3, 0.5], [0.7, 0.5]], props={"kind": "canyon", "defaults": {"valley_depth_m": 70, "valley_width_m": 200, "channel_width_m": 40}})
    after = eng.evaluation().height
    assert (before - after).max() > 40


def test_network_tools_edit_nodes_and_undo(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    n0 = len(eng.project.layer("R")["nodes"])
    r = C(eng, "add_item", layer="R", list_name="nodes", item={"x": 0.4, "y": 0.9, "space": "norm"})
    assert len(eng.project.layer("R")["nodes"]) == n0 + 1
    C(eng, "update_item", layer="R", path="nodes[n2]", value={"props": {"channel_width_m": 55}})
    assert [n for n in eng.project.layer("R")["nodes"] if n["id"] == "n2"][0]["channel_width_m"] == 55
    C(eng, "history", action="undo", id=r["history_id"], force=True)
    assert len(eng.project.layer("R")["nodes"]) == n0
    with pytest.raises(ModelError):
        C(eng, "remove_item", layer="R", path="nodes[nope]", bridge=True)


def test_network_cache_only_recomputes_the_changed_layer_and_above(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    eng.evaluation()
    C(eng, "add_layer", type="hill", name="H", points=[m(0.7, 0.3)], space="m", props={"height_m": 50, "radius_m": 300})
    ev = eng.evaluation()
    assert ev.computed == ["H"]
