"""v5 phases W3 (automatic spurs, keep-out check) and W4 (waterfall steps, lake level from an outlet), engine side.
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
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402


def _ridge(eng):
    a, b = m(0.3, 0.5), m(0.7, 0.5)
    C(eng, "add_layer", type="ridge", name="R", points=[[*a, 400, 900], [*b, 400, 900]], space="m", props={"flank_relief": False})


# --- W3 ------------------------------------------------------------------------------------------------------


def test_spurs_are_off_by_default_and_add_ground_when_set(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng)
    assert eng.project.layer("R")["spurs"] == []
    before = eng.evaluation().height.copy()
    C(eng, "generate", kind="ridge_spurs", layer="R", args={"link": ["n1", "n2"], "count": 4})
    after = eng.evaluation().height
    assert (after > before + 1.0).sum() > 100
    assert np.all(after >= before - 1e-3)  # a ridge only ever adds


def test_spurs_are_deterministic_and_removable(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng)
    C(eng, "generate", kind="ridge_spurs", layer="R", args={"link": ["n1", "n2"], "count": 3, "seed": 5})
    h1 = eng.evaluation().height.copy()
    C(eng, "generate", kind="ridge_spurs", layer="R", args={"link": ["n1", "n2"], "count": 3, "seed": 5})  # the same call again replaces, not adds
    assert np.array_equal(h1, eng.evaluation().height)
    C(eng, "generate", kind="ridge_spurs", layer="R", args={"link": ["n1", "n2"], "remove": True})
    assert eng.project.layer("R")["spurs"] == []


def test_spurs_reject_a_link_that_is_not_there(tmp_path):
    eng = mk(tmp_path)
    _ridge(eng)
    with pytest.raises(ModelError):
        C(eng, "generate", kind="ridge_spurs", layer="R", args={"link": ["n1", "n9"]})


def test_keep_out_warning_when_a_ridge_node_sits_in_the_corridor(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="network", name="Val", points=[m(0.3, 0.5), m(0.7, 0.5)], space="m", props={"kind": "canyon", "keep_out_m": 800.0, "defaults": {"channel_width_m": 40, "valley_depth_m": 40, "valley_width_m": 200}})
    _ridge(eng)  # the ridge lies right on the canyon
    assert "W_RIDGE_KEEPOUT" in [w["code"] for w in eng.warnings()]


# --- W4 ------------------------------------------------------------------------------------------------------


def _river(eng, drop=None):
    nodes = [{"id": "a", "x": m(0.4, 0.4)[0], "y": m(0.4, 0.4)[1]}, {"id": "b", "x": m(0.5, 0.5)[0], "y": m(0.5, 0.5)[1]}, {"id": "c", "x": m(0.6, 0.6)[0], "y": m(0.6, 0.6)[1]}]
    if drop:
        nodes[1].update(drop)
    C(eng, "add_layer", type="network", name="Riv", props={"kind": "river", "nodes": nodes, "links": [["a", "b"], ["b", "c"]], "defaults": {"channel_width_m": 30, "depth_m": 6}})


def test_step_node_makes_a_designed_waterfall_with_pools(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng, {"drop_m": 60.0, "run_m": 40.0, "pool_radius_m": 60.0, "pool_depth_m": 5.0, "lip_pool_radius_m": 40.0, "lip_pool_depth_m": 3.0})
    ev = eng.evaluation()
    nd = ev.results[1].data["net"]
    assert nd.steps
    wf = [w for w in nd.waterfalls if w.get("designed")]
    assert len(wf) == 1 and wf[0]["drop_m"] == pytest.approx(60.0, abs=8.0)
    assert len(nd.pools) == 2 and any(p.get("lip") for p in nd.pools)
    assert "W_WATERFALL" in [w["code"] for w in eng.warnings()]


def test_step_bed_never_rises_downstream(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng, {"drop_m": 60.0})
    nd = eng.evaluation().results[1].data["net"]
    for li in range(len(nd.links)):
        b = nd.bed[nd.link == li]
        assert np.all(np.diff(b) <= 1e-4)


def test_step_node_fields_validate(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng)
    C(eng, "update_item", layer="Riv", path="nodes[b]", value={"props": {"drop_m": 40.0, "pool_radius_m": 50.0, "pool_depth_m": 4.0}})
    assert eng.project.layer("Riv")["nodes"][1]["drop_m"] == 40.0
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Riv", path="nodes[b]", value={"props": {"drop_m": -5.0}})


def test_lake_level_from_outlet_node(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng)
    pts = [m(0.35, 0.35), m(0.45, 0.35), m(0.45, 0.45), m(0.35, 0.45)]
    C(eng, "add_layer", type="zone", name="Lake", points=pts, space="m", props={"op": "inset", "height_mode": "relative", "height_m": 40, "clip_to_island": False})
    r = C(eng, "update_layer", layer="Lake", changes={"outlet": {"outlet_layer": "Riv", "outlet_node": "a"}})
    assert r["outlet"]["level"] == "outlet"
    assert eng.project.layer("Lake")["water"]["level"] == "outlet"
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Lake", changes={"outlet": {"outlet_layer": "Riv", "outlet_node": "zz"}})
    C(eng, "update_layer", layer="Lake", changes={"outlet": {}})
    assert eng.project.layer("Lake")["water"]["level"] == "fill"


def test_missing_outlet_is_warned(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng)
    pts = [m(0.35, 0.35), m(0.45, 0.35), m(0.45, 0.45), m(0.35, 0.45)]
    C(eng, "add_layer", type="zone", name="Lake", points=pts, space="m", props={"op": "inset", "height_mode": "relative", "height_m": 40, "clip_to_island": False, "water": {"kind": "lake", "level": "outlet", "outlet": {"layer": "Riv", "node": "q"}}})
    assert "W_LAKE_NO_OUTLET" in [w["code"] for w in eng.warnings()]
