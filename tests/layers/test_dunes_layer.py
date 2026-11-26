"""v6 phase X1 (kept in 6.1): the Dunes layer at layer level. 6.1 replaced the placed crescents and linear ridges with one sand body plus crest lines (5u): the layer is built and its settings checked
here; the crest network itself is in test_v6_1_engine.py and test_v6_1_pure.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
import shapely  # noqa: E402

from ridgelifter.layers import dunes as DU  # noqa: E402
from ridgelifter import lattice as LAT  # noqa: E402
from ridgelifter.compose import LayerCache, evaluate  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402

FOOT = [m(0.02, 0.02), m(0.98, 0.02), m(0.98, 0.98), m(0.02, 0.98)]  # bigger than the island: clipped to it


def _dunes(eng, name="Dunes", **props):
    base = {"height_m": [8.0, 80.0], "grow_distance_m": 2500.0}
    base.update(props)
    C(eng, "add_layer", type="dunes", name=name, points=FOOT, space="m", props=base)
    return eng.project.layer(name)


def _flat(tmp_path):
    return mk(tmp_path, base=40, rise=0)


def _field(eng, name="Dunes"):
    ev = eng.evaluation()
    k = eng.project.index_of(eng.project.layer(name)["id"])
    return ev, k, ev.results[k].H_after - ev.results[k - 1].H_after


# --- the layer exists and builds ---------------------------------------------------------------------------


def _gen(eng, name="Dunes", **settings):
    C(eng, "generate", kind="dune_crests", layer=name, args={"settings": settings or None})


def test_dunes_layer_builds_and_reports(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _gen(eng)
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    assert info["crests"] >= 3 and "problem" not in info
    assert info["wind"] == "onshore"
    ev, k, T = _field(eng)
    assert T.min() >= -1e-4  # dunes only ever add sand
    assert (T > 1.0).sum() > 500


def test_no_footprint_is_a_clear_problem_not_a_crash(tmp_path):
    eng = _flat(tmp_path)
    C(eng, "add_layer", type="dunes", name="Empty")
    assert "footprint" in C(eng, "get_layer", layer="Empty", detail="stats")["problem"]


def test_dunes_never_build_into_the_sea(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _gen(eng)
    ev, k, T = _field(eng)
    land = ev.results[0].inside
    r0, r1, c0, c1 = ev.results[0].crop
    full = np.zeros(T.shape, dtype=bool)
    full[r0:r1, c0:c1] = land
    assert float(np.abs(T[~full]).max()) < 1e-3


# --- acceptance ----------------------------------------------------------------------------------------


def test_no_slope_exceeds_the_angle_of_repose_plus_one_degree(tmp_path):
    eng = _flat(tmp_path)
    lay = _dunes(eng)
    _gen(eng)
    ev, k, T = _field(eng)
    S = ev.results[k].H_after.astype(np.float64)
    gy, gx = np.gradient(S, MPP)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    sand = T > 0.5
    assert sand.any()
    assert slope[sand].max() <= lay["slip_deg"] + 1.0
    assert np.percentile(slope[sand], 99) >= lay["slip_deg"] - 2.0  # the slip faces do reach (nearly) the angle of repose


def test_crests_grow_inland_from_the_shore(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _gen(eng)
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    near, full = info.get("height_near_start_m"), info.get("height_at_full_size_m")
    if near and full:
        assert sum(near) / 2 < 0.7 * sum(full) / 2


def test_moving_a_footprint_vertex_only_changes_heights_near_that_edge(tmp_path):
    eng = _flat(tmp_path)
    foot = [m(0.15, 0.15), m(0.85, 0.15), m(0.85, 0.85), m(0.15, 0.85)]
    C(eng, "add_layer", type="dunes", name="Dunes", points=foot, space="m", props={"height_m": [8.0, 80.0], "grow_distance_m": 2500.0})
    _gen(eng)
    before = eng.evaluation().height.copy()
    moved = [list(p) for p in foot]
    moved[2] = [moved[2][0] - 600.0, moved[2][1] - 600.0]
    C(eng, "update_layer", layer="Dunes", changes={"shape": {"kind": "polygon", "points": moved, "holes": []}})
    after = eng.evaluation().height
    diff = np.abs(after - before) > 1e-2  # a centimetre: the up-slope ramp (v7 C2) turns far-off numerical noise in the sand surface into changes of a few millimetres
    assert diff.any()
    rr, cc = np.nonzero(diff)
    res = eng.project.world["resolution"]
    xs, ys = cc * MPP, EXT - rr * MPP
    boundary = shapely.union(shapely.LineString(foot + [foot[0]]), shapely.LineString(moved + [moved[0]]))
    d = shapely.distance(boundary, shapely.points(xs, ys))
    assert d.max() <= 1400.0  # nothing changed far from the edges (the crests are stored, so they do not move with the footprint)
    assert res > 0


def test_the_same_project_gives_the_same_bytes(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _gen(eng)
    a = eng.evaluation().height.copy()
    b = evaluate(eng.project, LayerCache()).height
    assert np.array_equal(a, b)


# --- options ------------------------------------------------------------------------------------------------


def test_a_dunes_layer_has_no_crests_until_you_generate_or_draw_them(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    assert C(eng, "get_layer", layer="Dunes", detail="stats")["crests"] == 0
    _gen(eng)
    assert C(eng, "get_layer", layer="Dunes", detail="stats")["crests"] >= 3


def test_a_bearing_sets_the_wind_for_the_whole_field(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, wind_from=270.0)  # from the west: blows toward the east (90)
    assert C(eng, "get_layer", layer="Dunes", detail="stats")["wind_toward_deg"] == pytest.approx(90.0, abs=1.0)


def test_supply_makes_the_sand_deeper(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    lo = _flat(tmp_path / "a")
    hi = _flat(tmp_path / "b")
    _dunes(lo, supply=0.05)
    _dunes(hi, supply=0.95)
    area = lambda e: float((_field(e)[2] > 1.0).sum())  # noqa: E731
    assert area(hi) > 1.15 * area(lo)


def test_the_sand_body_is_thin_near_the_shore_and_deep_inland(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    assert info["sand_depth_max_m"] > 3.0 * max(info["sand_depth_min_m"], 0.1)


def test_grow_from_a_line(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, grow_from="line", grow_line=[m(0.1, 0.5), m(0.1, 0.9)], grow_distance_m=3000.0)
    _gen(eng)
    assert C(eng, "get_layer", layer="Dunes", detail="stats")["crests"] >= 1


def test_bad_settings_are_rejected(tmp_path):
    eng = _flat(tmp_path)
    with pytest.raises(ModelError):
        _dunes(eng, wind_from="sideways")
    with pytest.raises(ModelError):
        _dunes(eng, name="B", slip_deg=10.0)  # not steeper than the 12 degree back
    with pytest.raises(ModelError):
        _dunes(eng, name="C", height_m=[10.0])
    with pytest.raises(ModelError):
        _dunes(eng, name="D", grow_curve=[[0.2, 0.0], [1.0, 1.0]])
    with pytest.raises(ModelError):
        _dunes(eng, name="E", depth_start_m=-1.0)
    with pytest.raises(ModelError):
        _dunes(eng, name="F", generator={"spacing_start_m": 100.0, "nonsense": 1})


# --- pieces (no engine) ----------------------------------------------------------------------------------------


def test_hash_is_a_pure_function_of_the_cell():
    ix, iy = np.arange(-5, 6), np.arange(3, 14)
    a = LAT._u01(ix, iy, 7, 2, 1)
    assert np.array_equal(a, LAT._u01(ix, iy, 7, 2, 1))
    assert (a >= 0).all() and (a < 1).all() and len(set(a.tolist())) == len(a)
    assert not np.array_equal(a, LAT._u01(ix, iy, 8, 2, 1))


def test_relaxation_numpy_and_the_sweep_agree_and_obey_the_limit():
    n = 40
    Hb = np.zeros((n, n))
    T = np.zeros((n, n))
    T[18:22, 18:22] = 30.0  # a 30 m high, 40 m wide block: steeper than repose on every side
    out_sweep = DU.relax(Hb, T, 33.0, 10.0)
    S = (Hb + T).astype(np.float64)
    DU.clamp_numpy(S, math.tan(math.radians(33.0)) * 10.0 * 0.95)
    assert np.allclose(np.maximum(S - Hb, 0.0), out_sweep, atol=1e-3)
    gy, gx = np.gradient(out_sweep.astype(np.float64), 10.0)
    assert np.degrees(np.arctan(np.hypot(gx, gy)))[out_sweep > 0.5].max() <= 34.0
    assert out_sweep.max() < 30.0 and out_sweep.max() > 0  # the wall is cut back to a repose slope, not removed


def test_piling_ramps_sand_up_a_wall_downwind():
    n = 80
    Hb = np.zeros((n, n))
    Hb[:, :20] = 100.0  # a wall in the west; the wind blows west
    w = np.ones((n, n), dtype=np.float32)
    lay = {"pile_min_slope_deg": 20.0, "windward_deg": 12.0, "pile_fraction": 0.6, "pile_distance_m": 600.0}
    out = DU.piling(Hb, w, -np.ones((n, n), np.float32), np.zeros((n, n), np.float32), 12.0, lay)
    assert out[:, 20:26].max() > 30.0  # right at the foot: a good fraction of the wall's rise
    assert out[:, 60:].max() < 1.0  # far downwind of nothing: no sand
    assert out[:, 20:60].mean() > out[:, 60:].mean()


# --- the finished result sees the sand ------------------------------------------------------------------------


def test_the_finished_surface_is_sand_over_the_field(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, height_m=[20.0, 60.0])
    _gen(eng)
    fin = eng.finished()
    ev, k, T = _field(eng)
    surf = fin.masks["surface"]
    sand_id = 1
    on = (T > 3.0) & ~fin.water_mask
    assert on.any() and float((surf[on] == sand_id).mean()) > 0.8
