"""v4 phase V4 (5q sections 5 and 7): mountains along a spine, scale / offset heights, relative_to, radius_range_m, the frozen reference overlay.
Written without being able to run shapely in the authoring environment: the first run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter import fills as F  # noqa: E402
from ridgelifter.model import ModelError, normalise_fill  # noqa: E402
from tests.fixtures import C, mk  # noqa: E402
from tests.layers.test_reference import solved  # noqa: E402,F401  (a fixture)

# ---------------------------------------------------------------------------------------------
# mountain fill along a stored spine (the crest-line mode went with the Ridge layer; v6.2 R7)
# ---------------------------------------------------------------------------------------------

MPP = 20.0
N = 200


def _grid():
    xs = np.arange(N) * MPP
    X, Y = np.meshgrid(xs, (N - 1 - np.arange(N)) * MPP)
    return X, Y


def _range(**extra):
    from scipy import ndimage

    X, Y = _grid()
    inside = (X > 300) & (X < 3700) & (Y > 300) & (Y < 3700)
    d_in = ndimage.distance_transform_edt(inside) * MPP
    fill = normalise_fill({"type": "mountain", "rise_m": 400.0, "jaggedness": 0.0, "spine": [[800, 2000], [3200, 2000]], **extra})
    off, info = F.mountain(fill, X, Y, d_in, float(d_in.max()), inside, None, MPP, 7)
    return X, Y, inside, off, info


def test_the_mountain_fill_has_no_crest_mode_any_more():
    f = normalise_fill({"type": "mountain"})
    assert "crests" not in f and "crest_half_width_m" not in f and "sharpness" not in f


def test_the_range_runs_along_the_spine_and_is_deterministic():
    X, Y, inside, off, _ = _range()
    along = off[N - 1 - int(2000 / MPP)]
    away = off[N - 1 - int(3300 / MPP)]
    assert along.max() > 2.0 * away.max()
    assert off[~inside].max() == 0.0
    assert np.array_equal(off, _range()[3])


# ---------------------------------------------------------------------------------------------
# 7.2 radius_range_m, relative_to
# ---------------------------------------------------------------------------------------------


def test_radius_range_m_is_validated():
    g = normalise_fill({"type": "hills", "radius_range_m": [50, 80]})
    assert g["radius_range_m"] == [50.0, 80.0]
    with pytest.raises(ModelError):
        normalise_fill({"type": "hills", "radius_range_m": [90, 20]})


def _bumpy_and_child(eng, relative_to):
    C(eng, "add_layer", type="zone", name="Bumpy", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
      props={"op": "extrude", "height_mode": "absolute", "height_m": 200, "clip_to_island": False, "fill": {"type": "dome", "rise_m": 80.0}})
    pid = eng.project.layer("Bumpy")["id"]
    C(eng, "add_layer", type="zone", name="Child", points=[[0.5, 0.45], [0.62, 0.45], [0.62, 0.55], [0.5, 0.55]],
      props={"op": "extrude", "height_mode": "relative", "height_m": 10, "parent": pid, "combine": "over", "clip_to_island": False, "relative_to": relative_to})
    h = eng.evaluation().height
    ext = (h.shape[0] - 1)
    a, b = int(0.52 * ext), int(0.60 * ext)
    r0, r1 = int(0.47 * ext), int(0.53 * ext)
    return h[ext - r1 : ext - r0, a:b]


def test_relative_to_base_ignores_the_parents_bumps_and_surface_follows_them(tmp_path):
    flat = _bumpy_and_child(mk(tmp_path / "a"), "base")
    bumpy = _bumpy_and_child(mk(tmp_path / "b"), "surface")
    assert flat.std() < 1.0 and abs(flat.mean() - 210.0) < 2.0
    assert bumpy.std() > 3.0


def test_a_layer_saved_before_v4_keeps_measuring_from_the_parents_ground():
    from ridgelifter.model import default_layer, normalise_layer

    d = default_layer("zone")
    d["name"] = "Old"
    del d["relative_to"]
    assert normalise_layer(d)["relative_to"] == "surface"


# ---------------------------------------------------------------------------------------------
# 7.1 scale / offset heights
# ---------------------------------------------------------------------------------------------


def _scene(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Mesa", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]], props={"op": "extrude", "height_m": 50, "group": "Land"})
    C(eng, "add_layer", type="zone", name="Mountains", points=[[0.5, 0.5], [0.7, 0.5], [0.7, 0.6], [0.5, 0.6]],
      props={"op": "extrude", "height_m": 20, "group": "Hi", "fill": {"type": "mountain", "rise_m": 300.0, "snowline_m": 250.0}})
    C(eng, "add_layer", type="zone", name="Pad", points=[[0.3, 0.3], [0.4, 0.3], [0.4, 0.35], [0.3, 0.35]], props={"op": "extrude", "height_mode": "absolute", "height_m": 100, "group": "Land"})
    return eng


def test_scale_all_except_mountains_is_one_history_entry(tmp_path):
    eng = _scene(tmp_path)
    n = len(eng.history)
    r = C(eng, "adjust_heights", op="scale", value=2, all_except=["Mountains"])
    assert len(eng.history) == n + 1
    p = eng.project
    assert p.layer("Mesa")["height_m"] == 100.0 and p.layer("Pad")["height_m"] == 200.0
    assert p.layer("Mountains")["height_m"] == 20.0 and p.layer("Mountains")["fill"]["rise_m"] == 300.0
    assert p.island()["base_height_m"] == 120.0 and p.island()["fill"]["rise_m"] == 240.0
    assert {x["layer"] for x in r["layers"]} >= {"Mesa", "Pad", "Isle"}


def test_scale_a_group_and_undo(tmp_path):
    eng = _scene(tmp_path)
    r = C(eng, "adjust_heights", op="scale", value=0.5, group="Land")
    assert eng.project.layer("Mesa")["height_m"] == 25.0 and eng.project.layer("Pad")["height_m"] == 50.0
    assert eng.project.layer("Mountains")["height_m"] == 20.0
    C(eng, "history", action="undo", id=r["history_id"])
    assert eng.project.layer("Mesa")["height_m"] == 50.0


def test_scale_about_parent_leaves_absolute_heights_alone(tmp_path):
    eng = _scene(tmp_path)
    C(eng, "adjust_heights", op="scale", value=2, layers=["Mesa", "Pad"], about="parent")
    assert eng.project.layer("Mesa")["height_m"] == 100.0  # measured from the layer below: scaled
    assert eng.project.layer("Pad")["height_m"] == 100.0  # metres above sea: not touched


def test_scale_the_mountain_scales_rise_and_snowline(tmp_path):
    eng = _scene(tmp_path)
    C(eng, "adjust_heights", op="scale", value=2, layers=["Mountains"])
    f = eng.project.layer("Mountains")["fill"]
    assert f["rise_m"] == 600.0 and f["snowline_m"] == 500.0 and eng.project.layer("Mountains")["height_m"] == 40.0


def test_offset_moves_base_heights_not_relief(tmp_path):
    eng = _scene(tmp_path)
    C(eng, "adjust_heights", op="offset", value=30, layers=["Mountains", "Pad"])
    assert eng.project.layer("Mountains")["height_m"] == 50.0 and eng.project.layer("Mountains")["fill"]["rise_m"] == 300.0
    assert eng.project.layer("Pad")["height_m"] == 130.0


def test_scale_selection_errors_are_plain(tmp_path):
    eng = _scene(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "adjust_heights", op="scale", value=2)  # no selection
    with pytest.raises(ModelError):
        C(eng, "adjust_heights", op="scale", value=2, group="Nope")
    with pytest.raises(ModelError):
        C(eng, "adjust_heights", op="scale", value=-1, group="Land")


def test_locked_layers_are_skipped(tmp_path):
    eng = _scene(tmp_path)
    C(eng, "update_layer", layer="Mesa", changes={"locked": True})
    r = C(eng, "adjust_heights", op="scale", value=2, group="Land")
    assert eng.project.layer("Mesa")["height_m"] == 50.0 and eng.project.layer("Pad")["height_m"] == 200.0
    assert {"layer": "Mesa", "skipped": "locked"} in r["layers"]


# ---------------------------------------------------------------------------------------------
# 5 the frozen overlay
# ---------------------------------------------------------------------------------------------


def test_solving_freezes_the_overlay_and_terrain_edits_do_not_move_it(solved):
    from ridgelifter import reference_ops

    eng, _, _ = solved
    lay = eng.project.layer("coast photo")
    ob = lay["overlay_basis"]
    assert ob["mode"] == "frozen" and (eng.root / ob["file"]).exists()
    before, reg0, _ = reference_ops.warp_rgba(eng, "coast photo", 256, None)
    C(eng, "update_layer", layer="Isle", changes={"base_height_m": 150})
    after, reg1, _ = reference_ops.warp_rgba(eng, "coast photo", 256, None)
    assert eng.project.layer("coast photo")["overlay_basis"]["terrain_hash"] == ob["terrain_hash"]
    assert before == after and reg0 == reg1  # a terrain edit moved no overlay pixel


def test_live_overlay_follows_the_terrain_and_frozen_goes_back(solved):
    from ridgelifter import reference_ops

    eng, _, _ = solved
    C(eng, "update_layer", layer="coast photo", changes={"set_overlay_basis": "live"})
    a, _, _ = reference_ops.warp_rgba(eng, "coast photo", 256, None)
    C(eng, "update_layer", layer="Isle", changes={"base_height_m": 220})
    b, _, _ = reference_ops.warp_rgba(eng, "coast photo", 256, None)
    assert a != b
    C(eng, "update_layer", layer="coast photo", changes={"set_overlay_basis": "frozen"})
    assert eng.project.layer("coast photo")["overlay_basis"]["mode"] == "frozen"


def test_refresh_overlay_asks_first_when_markup_was_drawn_on_the_old_basis(solved):
    eng, _, _ = solved
    lay = eng.project.layer("coast photo")
    old = lay["overlay_basis"]["terrain_hash"]
    C(eng, "markup", action="add", args={"kind": "line", "points": [[0.4, 0.4], [0.6, 0.6]], "drawn_on": {"reference": lay["id"], "basis": old}})
    item = C(eng, "markup", action="list", args={"compact": False})[0]
    assert item["drawn_on"] == {"reference": lay["id"], "basis": old}
    C(eng, "update_layer", layer="Isle", changes={"base_height_m": 150})
    r = C(eng, "align", layer="coast photo", op="refresh_overlay")
    assert r["needs_confirm"] and r["stale_markup"] == 1
    assert eng.project.layer("coast photo")["overlay_basis"]["terrain_hash"] == old  # nothing changed
    r2 = C(eng, "align", layer="coast photo", op="refresh_overlay", args={"confirm": True})
    assert r2["refreshed"] and eng.project.layer("coast photo")["overlay_basis"]["terrain_hash"] != old
