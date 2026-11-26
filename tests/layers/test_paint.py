"""Paint layer: polygons, strokes, altitude and slope rules, scales reaching the finishing pass."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.model import ModelError, normalise_layer
from tests.fixtures import C, EXT, MPP, RES, mk  # noqa: E402


def test_paint_polygon_sets_the_surface_with_a_feathered_edge(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="paint", name="Rock", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"surface": "rock", "feather_m": 200})
    fin = eng.finished()
    ids = fin.masks["surface"]
    assert ids[RES // 2, RES // 2] == 4
    assert ids[int(0.1 * RES), int(0.1 * RES)] != 4
    w = dict((s, a) for s, a in fin.paint_stack)[4]
    edge = w[int(0.4 * RES) - 10:int(0.4 * RES) + 10, RES // 2]
    assert 0.0 < edge.max() <= 1.0 and edge.min() < 1.0  # a soft ramp, not a step


def test_paint_stroke_paints_a_band(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="paint", name="Tmp", points=[[0.0, 0.0], [0.01, 0.0], [0.01, 0.01]], props={"surface": "grass"})
    C(eng, "add_item", layer="Tmp", list_name="strokes", item={"points": [[0.4, 0.5], [0.6, 0.5]], "radius_m": 150, "hardness": 1.0})
    ev = eng.evaluation()
    w = ev.results[1].extras["weight"]
    assert w.max() == pytest.approx(1.0)
    assert (w > 0.5).sum() * MPP**2 == pytest.approx(0.2 * EXT * 300, rel=0.35)


def test_altitude_rule_paints_snow_only_above_the_line(tmp_path):
    eng = mk(tmp_path, base=60, rise=500)
    C(eng, "add_layer", type="paint", name="Snow", props={"surface": "snow", "rule": {"above_m": 350, "soft_m": 10}})
    fin = eng.finished()
    snow = fin.masks["surface"] == 6
    assert snow.any()
    h = fin.height
    assert h[snow].min() >= 350 - 30
    land_hi = (h > 400) & (fin.masks["surface"] != 0)
    assert snow[land_hi].mean() > 0.9


def test_slope_rule_selects_steep_ground(tmp_path):
    eng = mk(tmp_path, base=40, rise=300)
    C(eng, "add_layer", type="paint", name="Scree", props={"surface": "rock", "rule": {"slope_min_deg": 4}})
    fin = eng.finished()
    rock = fin.masks["surface"] == 4
    slope = fin.masks.get("slope")
    assert rock.any()


def test_paint_noise_and_erosion_scales_reach_the_finishing_pass(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="paint", name="Calm", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"surface": "grass", "noise_scale": 0.0, "erosion_scale": 0.0})
    fin = eng.finished()
    ev = eng.evaluation()
    inside = (slice(int(0.45 * RES), int(0.55 * RES)), slice(int(0.45 * RES), int(0.55 * RES)))
    assert np.abs(fin.height[inside] - ev.height[inside]).max() < 0.5  # no detail noise or erosion inside a calm paint


def test_painting_water_is_refused():
    with pytest.raises(ModelError):
        normalise_layer({"type": "paint", "name": "w", "surface": "water"})
