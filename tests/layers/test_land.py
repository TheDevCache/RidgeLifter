"""v7 phase E1/E7: terrain without an island, from procedural noise, with a choice of map edge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
pytest.importorskip("shapely")

from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.model import ModelError, new_project  # noqa: E402
from ridgelifter.layers import land as LD  # noqa: E402
from tests.fixtures import C, EXT, MPP, m  # noqa: E402

RES = 257


def _eng(tmp_path, **props):
    eng = Engine(tmp_path, new_project(RES, 48.0))
    C(eng, "add_layer", type="land", name="Land", props=props)
    return eng


def _h(eng):
    return eng.evaluation().height.astype(np.float64)


def test_every_noise_kind_is_bounded_deterministic_and_different():
    X, Y = np.meshgrid(np.arange(200) * 20.0, np.arange(200) * 20.0)
    fields = {}
    for k in LD.NOISES:
        a = LD.noise_field(k, X, Y, 800.0, 4, 7, 400.0)
        assert np.array_equal(a, LD.noise_field(k, X, Y, 800.0, 4, 7, 400.0)) and np.abs(a).max() <= 1.0 + 1e-9 and a.std() > 0.1, k
        assert not np.array_equal(a, LD.noise_field(k, X, Y, 800.0, 4, 8, 400.0)), k  # the seed matters
        fields[k] = a
    ks = list(fields)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert np.abs(fields[ks[i]] - fields[ks[j]]).max() > 0.2, (ks[i], ks[j])


def test_a_world_anchored_tile_matches_the_same_place_in_the_whole():
    X, Y = np.meshgrid(np.arange(100) * 24.0, np.arange(100) * 24.0)
    whole = LD.noise_field("warped", X, Y, 900.0, 4, 3, 300.0)
    tile = LD.noise_field("warped", X[20:60, 30:70], Y[20:60, 30:70], 900.0, 4, 3, 300.0)
    assert np.allclose(whole[20:60, 30:70], tile)


def test_a_map_with_no_island_gets_ground_from_the_land_layer(tmp_path):
    eng = _eng(tmp_path, base_m=100.0, amplitude_m=50.0)
    h = _h(eng)
    assert eng.project.island() is None
    assert 40.0 < h.mean() < 160.0 and h.max() > h.min() + 20.0
    assert not any(w["code"] == "W_NO_ISLAND" for w in C(eng, "check"))  # nothing is missing: there are no zones to be homeless


def test_the_map_edge_can_run_off_fade_or_fall_to_the_sea(tmp_path):
    sea = 0.0
    e_open = _h(_eng(tmp_path / "a", edge="open", base_m=100.0))
    e_fade = _h(_eng(tmp_path / "b", edge="fade", edge_m=1200.0, edge_height_m=15.0, base_m=100.0))
    e_sea = _h(_eng(tmp_path / "c", edge="sea", edge_m=1200.0, edge_depth_m=40.0, base_m=100.0))
    mid = RES // 2
    assert e_open[mid, 0] > 20.0 and np.allclose(e_open[mid, mid], e_fade[mid, mid]) and np.allclose(e_open[mid, mid], e_sea[mid, mid])  # the middle is the same
    assert e_fade[mid, 0] == pytest.approx(sea + 15.0, abs=0.01) and e_sea[mid, 0] == pytest.approx(sea - 40.0, abs=0.01)
    assert e_sea[:, 0].max() < 0.0 and e_sea[0, :].max() < 0.0  # water all round
    assert (e_sea[mid, mid] > 0.0)


def test_a_polygon_limits_the_land_and_add_mode_lays_noise_on_the_ground(tmp_path):
    eng = _eng(tmp_path)
    C(eng, "update_layer", layer="Land", changes={"base_m": 80.0, "amplitude_m": 30.0, "shape": {"kind": "polygon", "points": [m(0.3, 0.3), m(0.7, 0.3), m(0.7, 0.7), m(0.3, 0.7)]}, "feather_m": 100.0})
    h = _h(eng)
    c = RES // 2
    assert h[c, c] > 30.0 and h[3, 3] < -100.0 and h[RES - 4, c] < -100.0  # outside the polygon: the bare map's sea floor
    C(eng, "update_layer", layer="Land", changes={"mode": "add", "shape": {"kind": "polygon", "points": []}, "edge": "open", "amplitude_m": 10.0})
    base = _h(eng) + 200.0  # on a bare map the ground is -200 m
    assert np.abs(base).max() <= 10.0 + 1e-6 and base.std() > 1.0


def test_bad_settings_are_refused(tmp_path):
    for bad in ({"noise": "perlin"}, {"edge": "wall"}, {"mode": "x"}, {"octaves": 0}, {"wavelength_m": 1.0}):
        with pytest.raises(ModelError):
            _eng(tmp_path / "x", **bad)


def test_the_finished_ground_and_a_ridge_work_without_an_island(tmp_path):
    eng = _eng(tmp_path, base_m=60.0, amplitude_m=20.0, edge="sea", edge_m=900.0)
    C(eng, "add_layer", type="ridge", name="Range", points=[[0.2 * EXT, 0.5 * EXT, 300.0, 600.0], [0.8 * EXT, 0.5 * EXT, 300.0, 600.0]], space="m", props={"clip_to_island": False})
    fin = eng.finished()
    assert fin.height.max() > 250.0 and (fin.height < 0).any() and fin.water_mask.any()
