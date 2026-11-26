"""v3 phase P6 engine tests: the flying check: aspect / lee conventions on known grids, faces, launches and landing fields on a
layout with a known ridge, the tunable config, W_SOARING, the overlay image. Headless; small grids."""

from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import soaring as SO
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, new_project
from ridgelifter.tools import ImageResult, call_tool

RES, MPP = 257, 32.0
EXT = (RES - 1) * MPP  # 8192 m


def C(eng, _tool, **a):
    return call_tool(eng, _tool, a)


def ridge_island(tmp_path) -> Engine:
    """A flat island with one N-S ridge (a 5.5 km x 0.9 km zone, 300 m high, smooth 600 m flanks) in the middle."""
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "add_layer", type="island", name="Isle", points=[[0.06, 0.06], [0.94, 0.06], [0.94, 0.94], [0.06, 0.94]], props={"base_height_m": 15, "fill": {"type": "flat"}, "coast": {"default": {"type": "beach", "shore_ramp_m": 200}}})
    C(eng, "add_layer", type="zone", name="Spine", points=[[0.45, 0.17], [0.56, 0.17], [0.56, 0.83], [0.45, 0.83]], props={"op": "extrude", "height_m": 300, "height_mode": "relative", "edges": {"default": {"type": "smooth", "width_m": 600}}})
    return eng


# -- conventions on known grids ----------------------------------------------------------------------------------------------


def test_aspect_is_the_downhill_compass_bearing():
    n, cell = 65, 30.0
    xs = np.arange(n) * cell
    X, Y = np.meshgrid(xs, (n - 1) * cell - xs)  # row 0 = north
    g = lambda h: SO.Grid(h, cell, (n - 1) * cell, 0.0)  # noqa: E731
    sl, asp = SO.slope_aspect(g(0.5 * X + 50))  # rises to the east: faces WEST (270)
    assert asp[32, 32] == pytest.approx(270.0, abs=1.0) and sl[32, 32] == pytest.approx(np.degrees(np.arctan(0.5)), abs=0.5)
    _, asp = SO.slope_aspect(g(0.5 * Y + 50))  # rises to the north: faces SOUTH
    assert asp[32, 32] == pytest.approx(180.0, abs=1.0)
    _, asp = SO.slope_aspect(g(0.5 * (X + Y) + 50))  # rises to the north-east: faces SOUTH-WEST
    assert asp[32, 32] == pytest.approx(225.0, abs=1.0)


def test_shelter_looks_upwind():
    n, cell = 129, 30.0
    h = np.zeros((n, n))
    h[:, 60:64] = 300.0  # a N-S wall of 300 m, 4 cells thick
    g = SO.Grid(h, cell, (n - 1) * cell, 0.0)
    west = SO.shelter_angle(g, 270.0, 4000.0, 100.0)  # a westerly: the wind comes from the west, the lee is EAST of the wall
    assert west[60, 70] > 10.0 > west[60, 40]  # east of the wall sheltered, west of it not
    east = SO.shelter_angle(g, 90.0, 4000.0, 100.0)  # an easterly: the lee is WEST of the wall
    assert east[60, 40] > 10.0 > east[60, 70]
    south = SO.shelter_angle(g, 180.0, 4000.0, 100.0)  # along the wall's length: no shelter from it
    assert south[60, 70] < 5.0


@pytest.mark.parametrize("given,want", [("W", "W"), ("west", "W"), ("270", "W"), (268, "W"), ("sw", "SW"), (300, "NW"), (359, "N")])
def test_direction_names(given, want):
    from ridgelifter.soaring_ops import _dir_name

    assert _dir_name(given) == want


# -- the check on a layout with a known ridge -----------------------------------------------------------------------------------


def dirs(r):
    return {d["direction"]: d for d in r["directions"]}


def test_ridge_faces_and_lee_for_each_wind(tmp_path):
    eng = ridge_island(tmp_path)
    r = C(eng, "check", kinds=["soaring"])
    d = dirs(r)
    # a westerly hits the spine's west flank, an easterly its east flank: both ~5.5 km long and ~300 m high
    for k in ("W", "E"):
        best = d[k]["faces"]["best"]
        assert best is not None and 4800 < best["length_m"] < 6600 and 250 < best["rise_m"] < 330, (k, best)
    assert abs(dirs(r)["W"]["faces"]["best"]["aspect_deg"] - 270) < 25 and abs(dirs(r)["E"]["faces"]["best"]["aspect_deg"] - 90) < 25
    # no launch is tagged anywhere: every direction fails on that
    assert not r["ok"] and all("launch" in x["missing"] for x in r["directions"])
    assert r["grid"]["cell_m"] >= 24 and r["config"]["min_rise_m"] == 80


def test_tagged_launch_faces_by_its_slope_and_by_override(tmp_path):
    eng = ridge_island(tmp_path)
    # a zone in group 'launch' on the WEST flank: it faces west, so it serves a westerly (and the neighbours within 45 degrees)
    C(eng, "add_layer", type="zone", name="Ramp", points=[[0.40, 0.45], [0.43, 0.45], [0.43, 0.50], [0.40, 0.50]], props={"op": "flatten", "height_m": 80, "height_mode": "relative", "edges": {"default": {"type": "smooth", "width_m": 150}}})
    C(eng, "update_layer", layer="Ramp", changes={"group": "launch"})
    r = C(eng, "check", kinds=["soaring"])
    d = dirs(r)
    f = r["launch_places"][0]["facing_deg"]
    assert f is not None and abs(((f - 270 + 180) % 360) - 180) < 40, f
    assert d["W"]["launches"]["count"] == 1 and d["E"]["launches"]["count"] == 0 and d["S"]["launches"]["count"] == 0
    # a markup pin with an explicit facing serves the winds it faces, not those of the slope under it
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.58, 0.3]], "space": "norm", "text": "east launch", "props": {"tag": "launch", "facing_deg": 90}, "purpose": "pins"})
    r = C(eng, "check", kinds=["soaring"])
    assert dirs(r)["E"]["launches"]["count"] == 1 and dirs(r)["SE"]["launches"]["count"] == 1 and dirs(r)["NE"]["launches"]["count"] == 1 and dirs(r)["W"]["launches"]["count"] == 1


def test_landing_fields_respect_the_lee(tmp_path):
    eng = ridge_island(tmp_path)
    r = C(eng, "check", kinds=["soaring"])
    d = dirs(r)
    assert r["flat_fields_total"] >= 1
    for k in ("W", "E"):
        assert d[k]["landings"]["flat_areas"] >= 1 and d[k]["landings"]["best_flat_area"]["lee_fraction"] < 0.5
    # a landing place tagged INSIDE the lee of the spine fails for that wind only
    C(eng, "add_layer", type="zone", name="Landing east", points=[[0.66, 0.40], [0.74, 0.40], [0.74, 0.46], [0.66, 0.46]], props={"op": "flatten", "height_m": 15, "height_mode": "absolute"})
    C(eng, "update_layer", layer="Landing east", changes={"group": "landing"})
    r2 = C(eng, "check", kinds=["soaring"], args={"soaring": {"config": {"lee_range_m": 4000}}})
    names_w = [x["name"] for x in dirs(r2)["W"]["landings"]["tagged"]]
    names_e = [x["name"] for x in dirs(r2)["E"]["landings"]["tagged"]]
    assert "Landing east" not in names_w and "Landing east" in names_e


def test_complete_layout_passes_a_direction_and_reports_the_rest(tmp_path):
    eng = ridge_island(tmp_path)
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.40, 0.5]], "space": "norm", "text": "west launch", "props": {"tag": "launch", "facing_deg": 270}, "purpose": "pins"})
    r = C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}})
    assert len(r["directions"]) == 1 and r["directions"][0]["ok"] is True and r["ok"] is True
    full = C(eng, "check", kinds=["soaring"])
    assert dirs(full)["W"]["ok"] and not full["ok"] and "W" not in full["failed_directions"]
    assert "E" in full["failed_directions"]


# -- config, warnings --------------------------------------------------------------------------------------------------------------


def test_thresholds_are_tunable_and_validated(tmp_path):
    eng = ridge_island(tmp_path)
    assert dirs(C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}}))["W"]["faces"]["count"] >= 1
    r = C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W", "config": {"min_length_m": 20000}}})
    assert dirs(r)["W"]["faces"]["count"] == 0 and "soarable face" in dirs(r)["W"]["missing"]
    r = C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W", "config": {"slope_min_deg": 40, "slope_max_deg": 45}}})
    assert dirs(r)["W"]["faces"]["count"] == 0
    with pytest.raises(ModelError, match="unknown soaring setting"):
        C(eng, "check", kinds=["soaring"], args={"soaring": {"config": {"wind": 3}}})
    with pytest.raises(ModelError, match="non-negative number"):
        C(eng, "project", action="world", args={"soaring": {"min_rise_m": -5}})
    with pytest.raises(ModelError, match="below"):
        C(eng, "project", action="world", args={"soaring": {"slope_min_deg": 50}})
    # sticky, undoable, resettable, saved with the document
    ent = C(eng, "project", action="world", args={"soaring": {"min_rise_m": 500}})
    assert C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}})["config"]["min_rise_m"] == 500
    assert dirs(C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}}))["W"]["faces"]["count"] == 0
    C(eng, "history", action="undo", id=ent["history_id"])
    assert C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}})["config"]["min_rise_m"] == 80
    C(eng, "project", action="world", args={"soaring": {"min_rise_m": 500}})
    f = tmp_path / "s.rl.json"
    C(eng, "project", action="save", args={"path": str(f)})
    eng2 = Engine(tmp_path / "w2", new_project(65, 100), root=tmp_path)
    C(eng2, "project", action="open", args={"path": str(f)})
    assert C(eng2, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}})["config"]["min_rise_m"] == 500
    C(eng, "project", action="world", args={"soaring": {"min_rise_m": 500}})
    C(eng, "project", action="world", args={"soaring": {"min_rise_m": None}})
    assert C(eng, "check", kinds=["soaring"], args={"soaring": {"direction": "W"}})["config"]["min_rise_m"] == 80


def test_w_soaring_only_when_enabled(tmp_path):
    eng = ridge_island(tmp_path)
    assert not [w for w in C(eng, "check", kinds=["warnings"]) if w["code"] == "W_SOARING"]
    C(eng, "project", action="world", args={"soaring": {"enabled": True}})
    def soaring():  # v7.2 A6: check groups by code; each wind's message is kept in `messages`
        return [m for w in C(eng, "check", kinds=["warnings"]) if w["code"] == "W_SOARING" for m in (w.get("messages") or [w["message"]])]

    ws = soaring()
    assert len(ws) == 8 and all("launch" in m for m in ws)
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.40, 0.5]], "space": "norm", "text": "west launch", "props": {"tag": "launch", "facing_deg": 270}, "purpose": "pins"})
    ws = soaring()
    # a launch facing 270 serves the winds within 45 degrees of it: W, SW and NW
    assert not any(f"from the {k} (" in m for m in ws for k in ("W", "SW", "NW")) and len(ws) == 5
    C(eng, "project", action="world", args={"soaring": {"enabled": False}})
    assert not [w for w in C(eng, "check", kinds=["warnings"]) if w["code"] == "W_SOARING"]


# -- the picture ---------------------------------------------------------------------------------------------------------------------


def test_overlay_image_shows_faces_lee_and_numbers(tmp_path):
    eng = ridge_island(tmp_path)
    r = C(eng, "render", view="soaring:west", size=700)
    assert isinstance(r, ImageResult) and r.info["direction"]["direction"] == "W"
    a = np.asarray(Image.open(io.BytesIO(r.png)).convert("RGB")).astype(int)
    green = ((a[..., 1] > 180) & (a[..., 0] < 120) & (a[..., 2] < 140)).mean()
    blue = ((a[..., 2] > 150) & (a[..., 0] < 110) & (a[..., 1] < 150)).mean()
    assert green > 0.002  # the west face is drawn
    # the lee (east of the spine) is shaded: the right half is bluer than the left half
    left, right = a[:, : a.shape[1] // 2, 2].mean() - a[:, : a.shape[1] // 2, 0].mean(), a[:, a.shape[1] // 2:, 2].mean() - a[:, a.shape[1] // 2:, 0].mean()
    assert blue >= 0 and right != left
    with pytest.raises(ModelError, match="use N, NE"):
        C(eng, "render", view="soaring:upwards")


def test_check_is_fast_enough_on_the_real_grid(tmp_path):
    from ridgelifter.compose import evaluate  # noqa: F401

    eng = Engine(tmp_path, new_project(1009, 12.0))
    C(eng, "add_layer", type="island", name="Isle", points=[[0.1, 0.3], [0.3, 0.1], [0.7, 0.1], [0.92, 0.35], [0.85, 0.8], [0.5, 0.92], [0.15, 0.75]], shape_kind="spline", props={"base_height_m": 60, "fill": {"type": "mountain"}})
    eng.evaluation()
    t0 = time.time()
    r = C(eng, "check", kinds=["soaring"])
    dt = time.time() - t0
    assert dt < 3.0, dt  # all eight directions at the analysis grid, not the document's
    assert r["grid"]["cell_m"] >= 24 and len(r["directions"]) == 8
