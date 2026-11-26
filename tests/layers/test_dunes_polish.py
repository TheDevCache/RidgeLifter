"""v7 phase C: dune polish C1 to C6. The pure parts on synthetic arrays, the layer parts on the small test island."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
import ridgelifter.layers.dunes_polish as DP  # noqa: E402
from ridgelifter.layers.dunes_body import thin_factor  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402

FOOT = [m(0.3, 0.3), m(0.7, 0.3), m(0.7, 0.7), m(0.3, 0.7)]


# --- C1: centred -------------------------------------------------------------------------------------------------


def _field(tmp_path, **props):
    eng = mk(tmp_path, base=300, rise=0)
    C(eng, "add_layer", type="dunes", name="Dunes", points=FOOT, space="m", props={"height_m": [8.0, 60.0], "grow_distance_m": 2500.0, "wind_from": 270.0, **props})
    cx = EXT * 0.5
    C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[cx, EXT * 0.4], [cx, EXT * 0.5], [cx, EXT * 0.6]], "heights": [40.0] * 3, "space": "m"})
    ev = eng.evaluation()
    k = eng.project.index_of(eng.project.layer("Dunes")["id"])
    return eng, ev.results[k], ev.results[k].H_after - ev.results[k - 1].H_after


def test_a_centred_field_rises_and_falls_about_the_ground(tmp_path):
    _, r0, D0 = _field(tmp_path / "a")
    eng, r1, D1 = _field(tmp_path / "b", datum="centred")
    core = r0.extras["sand"] > 0.99  # the footprint's core
    cr0 = r0.crop
    assert D0.min() >= -1e-3 and D0[cr0[0]:cr0[1], cr0[2]:cr0[3]][core].mean() > 10.0  # added only
    assert D1.min() < -3.0  # now there are hollows below the ground
    assert abs(float(D1[cr0[0]:cr0[1], cr0[2]:cr0[3]][core].mean())) < 0.25 * float(D0[cr0[0]:cr0[1], cr0[2]:cr0[3]][core].mean())
    assert "centred_mean_m" in r1.info


def test_a_centred_field_never_digs_the_land_below_the_sea():
    T = np.full((60, 60), 30.0)
    w = np.ones((60, 60))
    Hb = np.full((60, 60), 5.0)  # 5 m above the sea
    xs, ys = np.arange(60) * 12.0, np.arange(60) * -12.0
    T[:, :30] = 80.0  # a big step: the mean is far above the left half's own value
    layer = {"generator": {"spacing_start_m": 200.0, "spacing_full_m": 700.0}, "centre_strength": 1.0}
    Tc, rep = DP.centre(T, w, Hb, 12.0, 0.0, layer, xs, ys)
    assert (Hb + Tc).min() >= DP.CENTRE_FLOOR_M - 1e-6 and rep["centred_held_cells"] > 0 and "centred_held_at" in rep


# --- C2: up-slope ramps ------------------------------------------------------------------------------------------


def _at(n=40):
    return {"h": np.full(n, 40.0), "tan_s": np.full(n, math.tan(math.radians(33))), "ang_w": np.full(n, math.radians(12)), "brink": np.full(n, 4.0)}


def test_a_crest_running_up_a_slope_becomes_a_low_ramp_and_one_running_down_does_not():
    ys = np.arange(100) * -12.0 + 1200.0
    xs = np.arange(100) * 12.0
    S = np.tile(np.tan(math.radians(15)) * xs, (100, 1))  # rising to the east
    C_ = np.stack([np.linspace(300, 800, 40), np.full(40, 600.0)], 1)
    for wind_x, ramped in ((1.0, True), (-1.0, False)):
        at = _at()
        share = DP.ramp(S, xs, ys, 12.0, C_, np.full(40, wind_x), np.zeros(40), at, {"upslope_ramp": 1.0, "ramp_slope_deg": 14.0})
        if ramped:
            assert share > 0.9 and at["h"].max() < 0.45 * 40.0 and at["tan_s"].max() < math.tan(math.radians(33)) and at["brink"].min() > 8.0
        else:
            assert share == 0.0 and np.allclose(at["h"], 40.0)
    at = _at()
    assert DP.ramp(S, xs, ys, 12.0, C_, np.ones(40), np.zeros(40), at, {"upslope_ramp": 0.0}) == 0.0 and np.allclose(at["h"], 40.0)  # off


# --- C3: variety -------------------------------------------------------------------------------------------------


def test_long_crests_are_split_and_the_shapes_vary_deterministically():
    line = np.stack([np.linspace(0, 6000, 400), np.zeros(400)], 1)
    sp = lambda x, y: 300.0  # noqa: E731
    down = np.array([1.0, 0.0])
    off = DP.vary_chains([line], {"variety": 0.0, "max_crest_length_m": 0.0}, 1, sp, down)
    assert len(off) == 1 and off[0] is line  # both off: as traced
    a = DP.vary_chains([line], {"variety": 0.0, "max_crest_length_m": 1500.0}, 1, sp, down)
    assert len(a) >= 3 and all(DP._length(p) <= 1500 * 1.3 + 30 for p in a)
    assert all(np.hypot(*(a[i + 1][0] - a[i][-1])) > 30.0 for i in range(len(a) - 1))  # a gap between pieces
    b1 = DP.vary_chains([line], {"variety": 1.0, "max_crest_length_m": 1500.0}, 1, sp, down)
    b2 = DP.vary_chains([line], {"variety": 1.0, "max_crest_length_m": 1500.0}, 1, sp, down)
    assert len(b1) == len(b2) and all(np.array_equal(p, q) for p, q in zip(b1, b2))
    assert any(np.abs(p[:, 1]).max() > 5.0 for p in b1)  # some pieces left the straight line


# --- C5: heights follow the real spacing -------------------------------------------------------------------------


def test_generated_heights_are_capped_by_the_spacing_to_the_nearest_unjoined_crest():
    nodes = [{"id": "a", "x": 0.0, "y": 0.0, "height_m": 60.0}, {"id": "b", "x": 400.0, "y": 0.0, "height_m": 60.0},
             {"id": "c", "x": 0.0, "y": 100.0, "height_m": 60.0}, {"id": "d", "x": 400.0, "y": 100.0, "height_m": 60.0}]
    links = [["a", "b"], ["c", "d"]]
    n = DP.cap_heights(nodes, links, 0.15)
    assert n == 4 and all(abs(x["height_m"] - 15.0) < 1e-6 for x in nodes)  # 100 m apart: 15% = 15 m
    nodes2 = [dict(x, height_m=60.0) for x in nodes]
    assert DP.cap_heights(nodes2, [["a", "b"], ["b", "d"], ["d", "c"]], 0.15) == 0  # one network (joined): they are not rivals


# --- C6: no silent erasing ---------------------------------------------------------------------------------------


def test_a_crest_over_bare_high_ground_is_reported_with_its_place():
    xs, ys = np.arange(50) * 12.0, np.arange(50) * -12.0 + 600.0
    thin = np.ones((50, 50))
    thin[:, 20:] = 0.0
    C_ = np.stack([np.linspace(100, 500, 60), np.full(60, 300.0)], 1)
    w = DP.erased([{"chain": ["n1", "n2", "n3"], "C": C_}], thin, xs, ys, 12.0)
    assert w and w[0]["code"] == "W_DUNE_ERASED" and w[0]["crest"] == ["n1", "n2", "n3"] and w[0]["at"][0] > 240.0
    assert DP.erased([{"chain": ["n1"], "C": C_}], np.ones((50, 50)), xs, ys, 12.0) == []


def test_a_coastal_slope_is_not_high_ground_but_a_hill_is():
    mpp = 12.0
    x = np.arange(400) * mpp
    coast = np.tile(np.clip((x - 1200.0) * 0.02, -10.0, None), (400, 1))  # sea floor, then a 2% coastal slope rising inland
    layer = {"thin_over_m": 35.0, "thin_radius_m": 1500.0}
    t = thin_factor(coast, mpp, layer, sea=0.0)
    assert t[200, 90:300].min() > 0.9  # the land above the shore counts as ordinary
    hill = coast.copy()
    yy, xx = np.mgrid[0:400, 0:400]
    hill += 150.0 * np.exp(-((xx - 300) ** 2 + (yy - 200) ** 2) / (2 * 12.0**2))
    assert thin_factor(hill, mpp, layer, sea=0.0)[200, 300] < 0.1  # a 150 m knoll stays bare


def test_the_steepest_slope_is_where_the_sand_makes_it():
    xs, ys = np.arange(50) * 12.0, np.arange(50) * -12.0
    Hb = np.zeros((50, 50))
    Hb[:, 40:] = 400.0  # a cliff of the ground's own
    T = np.zeros((50, 50))
    T[10:30, 10:30] = 20.0
    r = DP.steepest(Hb + T, Hb, T, np.ones((50, 50), bool), 12.0, xs, ys, 33.0)
    assert 10 * 12.0 <= r["steepest_at"][0] <= 30 * 12.0 and r["steepest_sand_slope_deg"] < 85.0


# --- C4: fill gaps only ------------------------------------------------------------------------------------------


def test_fill_gaps_keeps_every_crest_byte_for_byte_and_only_adds(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    C(eng, "add_layer", type="dunes", name="Dunes", points=FOOT, space="m", props={"height_m": [8.0, 60.0], "grow_distance_m": 2500.0, "wind_from": 270.0})
    cx = EXT * 0.5
    C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[cx, EXT * 0.4], [cx, EXT * 0.6]], "heights": [40.0, 40.0], "space": "m"})
    C(eng, "generate", kind="dune_crests", layer="Dunes", args={"keep_edited": True})
    before = [dict(n) for n in eng.project.layer("Dunes")["nodes"]]
    r = C(eng, "generate", kind="dune_crests", layer="Dunes", args={"mode": "gaps"})
    after = eng.project.layer("Dunes")["nodes"]
    assert r["ok"] and all(n in after for n in before)  # nothing re-rolled
    assert len(after) >= len(before)
    with pytest.raises(ModelError):
        C(eng, "generate", kind="dune_crests", layer="Dunes", args={"mode": "sometimes"})
