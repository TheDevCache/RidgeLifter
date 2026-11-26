"""v7.2 A9: four things seen on the live engine, each reproduced first. Two are by design and are pinned and documented; one was a real fault (a valley cutting the ground out from under a river's water)."""

from __future__ import annotations

import numpy as np
import pytest

from ridgelifter.engine import Engine
from ridgelifter.model import new_project
from tests.fixtures import C, EXT, ISLAND, MPP, RES, _river, m


def flat_island(tmp_path, base=60):
    e = Engine(tmp_path, new_project(RES, MPP))
    C(e, "add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": base, "fill": {"type": "flat"}})
    return e


def row(y):
    return int(round((1 - y / EXT) * (RES - 1)))


# -- 1. the end of a river: a round cap -----------------------------------------------------------------------------------------------

def test_a_river_ends_in_a_round_cap_and_nothing_is_carved_past_the_bank_and_approach(tmp_path):
    pts = [m(0.5, 0.3), m(0.5, 0.45), m(0.5, 0.6)]
    plain = flat_island(tmp_path / "a").evaluation().height
    e = flat_island(tmp_path / "b")
    _river(e, pts=pts, defaults={"channel_width_m": 40, "depth_m": 8, "bank_width_m": 25, "approach_width_m": 60, "approach_fade_m": 60})
    cut = plain - e.evaluation().height
    end_y = pts[-1][1]
    reach = 20 + 25 + 60 + 60 + 2 * MPP  # half the water, the bank, the approach, its fade, and two pixels
    for dist in (reach, reach + 100, reach + 300):
        assert cut[row(end_y - dist), RES // 2] == pytest.approx(0.0, abs=0.01), dist
    assert cut[row(end_y), RES // 2] > 5.0  # and the cut itself reaches the node


def test_the_cap_is_documented():
    from ridgelifter import field_docs as FD

    assert "round" in FD.SUMMARIES["network"] and "end" in FD.SUMMARIES["network"]


# -- 2. a zone's height: measured from the ground, plus its fill --------------------------------------------------------------------

def zone_top(tmp_path, **props):
    e = flat_island(tmp_path, 60)
    C(e, "add_layer", type="zone", name="Z", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]], space="norm", props={"op": "extrude", "height_m": 100, "edges": {"default": {"type": "smooth", "width_m": 400}}, **props})
    return float(e.evaluation().height.max())


def test_a_max_zone_reaches_exactly_its_height_when_the_height_is_absolute_and_the_fill_is_flat(tmp_path):
    assert zone_top(tmp_path / "a", combine="max", height_mode="absolute") == pytest.approx(100.0, abs=0.01)
    assert zone_top(tmp_path / "b", combine="over", height_mode="absolute") == pytest.approx(100.0, abs=0.01)


def test_the_overshoot_is_the_ground_below_and_the_fill_relief(tmp_path):
    assert zone_top(tmp_path / "a", combine="max") == pytest.approx(160.0, abs=0.01)  # relative: 60 m of ground + 100 m
    assert zone_top(tmp_path / "b", combine="max", height_mode="absolute", fill={"type": "dome", "rise_m": 30}) == pytest.approx(130.0, abs=0.01)  # the dome's rise is added on top


def test_height_m_says_the_fill_is_added_on_top():
    from ridgelifter.layers.zone import FIELDS

    assert "fill" in FIELDS["height_m"]["desc"] and "above" in FIELDS["height_m"]["desc"]


# -- 3. a valley line must not cut the ground out from under a river's water ---------------------------------------------------------

def test_a_valley_across_a_river_leaves_the_ground_under_the_water(tmp_path):
    e = flat_island(tmp_path)
    _river(e, pts=[m(0.5, 0.3), m(0.5, 0.5), m(0.5, 0.7)])
    before = e.evaluation().height.copy()
    C(e, "add_layer", type="line", name="V", points=[[*m(0.3, 0.5), 40.0, 300.0], [*m(0.7, 0.5), 40.0, 300.0]], space="m", props={"kind": "valley", "clip_to_island": False})
    ev = e.evaluation()
    river = next(r for r in ev.results if r.name == "R")
    lv = river.extras["level"]
    r0, r1, c0, c1 = river.crop
    ground = ev.height[r0:r1, c0:c1]
    wet = np.isfinite(lv) & (lv > -1e8)
    assert wet.any()
    assert np.all(ground[wet] >= before[r0:r1, c0:c1][wet] - 0.01), "the valley cut under the water"
    assert np.all(ground[wet] <= lv[wet] + 0.01)  # the water is never below its bed
    assert (before - ev.height).max() > 10.0  # the valley itself is still cut either side
    assert "W_LINE_ACROSS_RIVER" in str(C(e, "check", kinds=["warnings"]))


# -- 4. a lake whose level is above the ground just outside it spills: reported -----------------------------------------------------

def test_a_lake_above_the_ground_outside_it_is_reported_as_spilling(tmp_path):
    e = flat_island(tmp_path)
    C(e, "add_layer", type="zone", name="Lake", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], space="norm", props={"op": "inset", "height_m": 5, "water": {"kind": "lake", "level": "absolute", "level_m": 75.0}})
    assert "W_LAKE_SPILLS" in str(C(e, "check", kinds=["warnings"]))
