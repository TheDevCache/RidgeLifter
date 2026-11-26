"""v7.3 phase C: a lake's outlet is not a spill, a lake can have several outlets, and the level does not depend on whether the river sits above or below the lake."""

from __future__ import annotations

import pytest

from ridgelifter.kernel import ModelError
from tests.fixtures import C, m, mk

LAKE = [m(0.2, 0.2), m(0.3, 0.2), m(0.3, 0.3), m(0.2, 0.3)]


def _river(eng, name, a, b, water_m=None, **defaults):
    nodes = [{"id": "a", "x": m(*a)[0], "y": m(*a)[1], **({"water_m": water_m} if water_m is not None else {})}, {"id": "b", "x": m(*b)[0], "y": m(*b)[1]}]
    C(eng, "add_layer", type="network", name=name, props={"kind": "river", "nodes": nodes, "links": [["a", "b"]], "defaults": {"channel_width_m": 20, "depth_m": 4, **defaults}})


def _lake(eng, water, name="Lake"):
    C(eng, "add_layer", type="zone", name=name, points=LAKE, space="m", props={"op": "inset", "height_mode": "relative", "height_m": 40, "clip_to_island": False, "water": {"kind": "lake", **water}})


def _level(eng, name="Lake"):
    ev = eng.evaluation()
    return ev.results[[x["name"] for x in eng.project.layers].index(name)].info["lake_level_m"]


def test_outlet_is_a_one_item_shorthand_of_outlets(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng, "Riv", (0.25, 0.25), (0.6, 0.6))
    _lake(eng, {"level": "outlet", "outlet": {"layer": "Riv", "node": "a"}})
    w = eng.project.layer("Lake")["water"]
    assert w["outlets"] == [{"layer": "Riv", "node": "a"}] and "outlet" not in w
    with pytest.raises(ModelError, match="outlets"):
        C(eng, "update_layer", layer="Lake", changes={"water": {"outlets": [{"layer": "Riv"}]}})


def test_a_lake_with_two_outlets_stands_at_the_lower_and_reports_the_higher(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _river(eng, "Low", (0.25, 0.25), (0.6, 0.6))
    _river(eng, "High", (0.27, 0.27), (0.6, 0.3), water_m=60.0)
    _lake(eng, {"level": "outlet", "outlets": [{"layer": "Low", "node": "a"}, {"layer": "High", "node": "a"}]})
    ev = eng.evaluation()
    names = [x["name"] for x in eng.project.layers]
    lows = float(ev.results[names.index("Low")].data["net"].node_water["a"])
    highs = float(ev.results[names.index("High")].data["net"].node_water["a"])
    assert _level(eng) == pytest.approx(min(lows, highs), abs=1e-3)
    if abs(highs - lows) > 0.5:
        assert "W_LAKE_OUTLETS_DIFFER" in [w["code"] for w in eng.warnings()]


def test_the_level_is_the_same_with_the_river_above_or_below_the_lake(tmp_path):
    levels = []
    for order in ("river_first", "lake_first"):
        eng = mk(tmp_path / order, base=300, rise=0)
        if order == "river_first":
            _river(eng, "Riv", (0.25, 0.25), (0.6, 0.6))
            _lake(eng, {"level": "outlet", "outlets": [{"layer": "Riv", "node": "a"}]})
        else:
            _lake(eng, {"level": "outlet", "outlets": [{"layer": "Riv", "node": "a"}]})
            _river(eng, "Riv", (0.25, 0.25), (0.6, 0.6))
        levels.append(_level(eng))
        assert "W_LAKE_NO_OUTLET" not in [w["code"] for w in eng.warnings()]
    assert levels[0] == pytest.approx(levels[1], abs=1e-3)


def test_editing_the_river_above_the_lake_moves_the_lake_level(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    _lake(eng, {"level": "outlet", "outlets": [{"layer": "Riv", "node": "a"}]})
    _river(eng, "Riv", (0.25, 0.25), (0.6, 0.6))
    before = _level(eng)
    nodes = [dict(n) for n in eng.project.layer("Riv")["nodes"]]
    nodes[0]["water_m"] = before + 2.0
    C(eng, "update_layer", layer="Riv", changes={"nodes": nodes})
    assert _level(eng) == pytest.approx(before + 2.0, abs=0.6)  # a stale level (the river's old water) would survive the edit if the river were not part of the lake's key


def test_a_fill_lake_is_not_levelled_by_its_outlet_channel(tmp_path):
    eng = mk(tmp_path / "a", base=300, rise=0)
    _river(eng, "Riv", (0.25, 0.25), (0.6, 0.6), depth_m=30)
    _lake(eng, {"level": "fill"})
    with_cut = _level(eng)
    eng2 = mk(tmp_path / "b", base=300, rise=0)
    _river(eng2, "Riv", (0.25, 0.25), (0.6, 0.6), depth_m=30)
    _lake(eng2, {"level": "fill", "outlets": [{"layer": "Riv", "node": "a"}]})
    assert _level(eng2) >= with_cut - 1e-6
