"""v7 phase B: the lake basin and shore, on a fine synthetic grid; the outlet level agrees with the river's waterline."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.geom import Grid  # noqa: E402
import ridgelifter.layers.lake as LK  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, mk  # noqa: E402

RES, MPP = 513, 0.5
GRID = Grid(RES, MPP)
XG, YG = np.broadcast_arrays(GRID.xs(0, RES)[None, :], GRID.ys(0, RES)[:, None])
LEVEL = 45.0


def _lake(**over):
    w = LK.normalise_water({"kind": "lake", "level": "absolute", "level_m": 0, "shelf_width_m": 10, "shelf_depth_m": 2, "dropoff_deg": 30, "max_depth_m": 12, "variation": 0,
                            "shore_width_m": 12, "shore_height_m": 1, "shore_shape": "flat", "approach_width_m": 30, "approach_fade_m": 20, **over})
    ground = np.full((RES, RES), 50.0)
    inside = np.hypot(XG - 128, YG - 128) <= 60
    d_in = ndimage.distance_transform_edt(inside) * MPP
    d_out = ndimage.distance_transform_edt(~inside) * MPP
    res, S = LK.surface(w, LEVEL, inside, d_in, d_out, np.zeros(inside.shape, int), ground, XG, YG, GRID, 1)
    return w, ground, inside, d_in, d_out, res, S


def test_shelf_and_dropoff_match_the_settings():
    w, ground, inside, d_in, _, res, _ = _lake()
    row = res[256, :]
    s = d_in[256, :]
    depth = LEVEL - row
    at = lambda m: float(depth[np.argmin(np.abs(np.where(inside[256], s, 1e9) - m)[: 256])])  # noqa: E731 - depth at m metres in from the west shore
    assert at(10.0) == pytest.approx(2.0, abs=MPP)  # the shelf ends at its depth
    a, b = at(14.0), at(24.0)
    assert math.degrees(math.atan((b - a) / 10.0)) == pytest.approx(30.0, abs=2.0)  # the drop-off angle
    assert depth[inside[256]].max() <= 12.0 + MPP  # never deeper than max_depth


def test_water_is_below_the_surface_inside_and_ground_is_only_cut():
    w, ground, inside, d_in, _, res, _ = _lake()
    assert np.all(res[inside & (d_in >= 3.0)] <= LEVEL - 0.5)  # no water on top: past the first 3 m of the shelf the floor is half a metre down
    assert np.all(res <= ground + 1e-6)  # only ever cuts


def test_shore_stands_above_the_water_and_meets_the_ground():
    w, ground, inside, _, d_out, res, S = _lake()
    ring = (~inside) & (d_out > 2.0) & (d_out < 10.0)
    assert np.all(res[ring] >= LEVEL + 0.5)  # the shore (1 m above the water) never dips into it
    far = d_out > LK.reach(w) - 2.0
    assert np.allclose(res[far], ground[far])  # unchanged beyond its reach
    step = np.abs(np.diff(res[256, :]))
    assert step.max() < 1.0 * MPP * 4  # continuous: no step at the shore or approach


def test_outlet_level_equals_the_river_waterline(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    from tests.fixtures import m
    nodes = [{"id": "a", "x": m(0.4, 0.4)[0], "y": m(0.4, 0.4)[1]}, {"id": "b", "x": m(0.6, 0.6)[0], "y": m(0.6, 0.6)[1]}]
    C(eng, "add_layer", type="network", name="Riv", props={"kind": "river", "nodes": nodes, "links": [["a", "b"]], "defaults": {"channel_width_m": 20, "depth_m": 4}})
    pts = [m(0.2, 0.2), m(0.3, 0.2), m(0.3, 0.3), m(0.2, 0.3)]
    C(eng, "add_layer", type="zone", name="Lake", points=pts, space="m", props={"op": "inset", "height_mode": "relative", "height_m": 40, "clip_to_island": False,
                                                                                  "water": {"kind": "lake", "level": "outlet", "outlet": {"layer": "Riv", "node": "a"}}})
    ev = eng.evaluation()
    names = [lay["name"] for lay in eng.project.layers]
    water = float(ev.results[names.index("Riv")].data["net"].node_water["a"])
    assert ev.results[names.index("Lake")].info["lake_level_m"] == pytest.approx(water, abs=1e-3)
    assert "W_LAKE_NO_OUTLET" not in [w["code"] for w in eng.warnings()]


def test_lake_settings_are_checked():
    for bad in ({"dropoff_deg": 2}, {"variation": 2}, {"shore_shape": "moat"}, {"approach_deg": 90}):
        with pytest.raises(ModelError):
            LK.normalise_water({"kind": "lake", **bad})
    with pytest.raises(ModelError):
        LK.normalise_water({"kind": "lake", "level": "outlet"})
