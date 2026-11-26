"""v4 phase V2: no automatic lakes, lakes as a zone flag, beds you can set."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, _river, mk  # noqa: E402

BOX = [[0.42, 0.42], [0.58, 0.42], [0.58, 0.58], [0.42, 0.58]]


def _basin(eng, water=None):
    props = {"op": "inset", "height_m": 25, "height_mode": "relative"}
    if water is not None:
        props["water"] = water
    C(eng, "add_layer", type="zone", name="Basin", points=BOX, props=props)


def test_no_automatic_lakes(tmp_path):
    eng = mk(tmp_path)
    _basin(eng)  # a hollow with no lake flag
    fin = eng.finished()
    assert fin.meta["water"]["lake_pixels"] == 0
    assert fin.meta["water"]["lakes"] == []


def test_flagged_zone_holds_a_lake_that_fills_to_the_spill_point(tmp_path):
    eng = mk(tmp_path)
    _basin(eng, {"kind": "lake", "level": "fill"})
    fin = eng.finished()
    w = fin.meta["water"]
    assert w["lake_pixels"] > 0
    rec = w["lakes"][0]
    assert rec["layer"] == "Basin" and rec["area_m2"] > 0
    # the lake never rises above the lowest rim ground
    assert np.nanmax(fin.water_surface[fin.water_mask & (fin.height > 0)]) <= rec["level_m"] + 0.05


def test_absolute_lake_level_is_used_and_needs_level_m(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        _basin(eng, {"kind": "lake", "level": "absolute"})
    _basin(eng, {"kind": "lake", "level": "absolute", "level_m": 30.0})
    rec = eng.finished().meta["water"]["lakes"][0]
    assert rec["level_m"] == 30.0


def test_old_water_settings_are_refused_or_dropped(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        _basin(eng, {"kind": "pond"})


def test_water_m_pins_the_water_surface_and_fades_along_the_neighbours(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    k = [i for i, x in enumerate(eng.project.layers) if x["name"] == "R"][0]
    free = eng.evaluation().results[k].data["net"].water.copy()
    C(eng, "update_item", layer="R", path="nodes[n3]", value={"props": {"water_m": 12.0}})
    nd = eng.evaluation().results[k].data["net"]
    assert np.isfinite(nd.water).all()
    assert np.abs(nd.water - free).max() > 0.5  # the pin moved the surface, fading along the neighbouring links
    assert abs(nd.node_water["n3"] - (eng.project.world["sea_level_m"] + 12.0)) < 0.05  # the node sits exactly at the pin
    assert np.allclose(nd.bed, nd.water - nd.dch)  # the bed is the surface less the channel depth


def test_even_grade_river_falls_evenly_and_ends_at_sea_level(tmp_path):
    eng = mk(tmp_path)
    _river(eng, grade="even")
    prof = C(eng, "sample", at="river_profile", args={"layer": "R"})
    for lk in prof["links"]:
        assert lk["monotone"]
    k = [i for i, x in enumerate(eng.project.layers) if x["name"] == "R"][0]
    nd = eng.evaluation().results[k].data["net"]
    sea = eng.project.world["sea_level_m"]
    assert float(nd.water[nd.T > sea].min()) >= sea - 0.5  # on land the surface never dips below the sea it runs to
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="R", changes={"grade": "steep"})
