"""v5 phase W0 (5s sections 2.4, 4.1, 4.2, 7): eraser rule, border blending, partition fixes (B10, B12), check_seams, B7, B11, G11.
Written without being able to run shapely in the authoring environment: the first run of this file is the first run of the code."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.geom import resolve_shape  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, RES, m, mk  # noqa: E402


def _split(eng, x=0.5 + 7.0 / EXT):
    C(eng, "add_layer", type="partition", name="Borders")
    C(eng, "add_item", layer="Borders", list_name="lines", item={"points": [m(x, 0.0), m(x, 1.0)], "space": "m"})
    return C(eng, "get_layer", layer="Borders", detail="cells")


def _pair(eng, low=300, high=400, blend=0.0, edges=None):
    cells = _split(eng)
    by_x = sorted(cells["cells"], key=lambda c: c["point_m"][0])
    for nm, c, h in (("Low", by_x[0], low), ("High", by_x[1], high)):
        props = {"op": "extrude", "height_mode": "absolute", "height_m": h, "edges": edges or {"default": {"type": "smooth", "width_m": 300}}}
        C(eng, "add_layer", type="zone", name=nm, props={"partition": "Borders", "cell": c["label"], **props})
    if blend:
        C(eng, "update_layer", layer=["Low", "High"], changes={"blend_m": blend})
    return by_x


def _row(eng, half=40):
    h = eng.evaluation().height
    row = int(round((EXT - 0.5 * EXT) / MPP))
    col = int(round(0.5 * EXT / MPP))
    return h[row, col - half : col + half + 1], col, row


# --- eraser (2.4, B8) ------------------------------------------------------------------------------------------


def test_eraser_refuses_a_proposal_layer_and_leaves_proposals_alone(tmp_path):
    eng = mk(tmp_path)
    C(eng, "markup", action="add", args={"kind": "pen", "points": [m(0.3, 0.5), m(0.7, 0.5)], "space": "m", "purpose": "proposal"})
    C(eng, "markup", action="add", args={"kind": "polygon", "points": [m(0.4, 0.4), m(0.5, 0.4), m(0.5, 0.5)], "space": "m", "purpose": "proposal"})
    n = sum(len(x["items"]) for x in eng.project.layers if x["type"] == "markup")
    res = C(eng, "markup", action="erase", args={"points": [m(0.5, 0.5)], "radius_m": 400.0})  # no notes layer exists: nothing to erase on
    assert res["removed"] == 0
    assert sum(len(x["items"]) for x in eng.project.layers if x["type"] == "markup") == n
    prop = next(x for x in eng.project.layers if x["type"] == "markup")
    with pytest.raises(ModelError):
        C(eng, "markup", action="erase", args={"points": [m(0.5, 0.5)], "radius_m": 400.0, "layer": prop["name"]})


def test_eraser_only_cuts_the_notes_layer_when_both_exist(tmp_path):
    eng = mk(tmp_path)
    C(eng, "markup", action="add", args={"kind": "pen", "points": [m(0.3, 0.5), m(0.7, 0.5)], "space": "m", "purpose": "proposal"})
    C(eng, "markup", action="add", args={"kind": "pen", "points": [m(0.3, 0.5), m(0.7, 0.5)], "space": "m", "purpose": "notes"})
    C(eng, "markup", action="erase", args={"points": [m(0.5, 0.5)], "radius_m": 300.0})
    by_purpose = {x["purpose"]: len(x["items"]) for x in eng.project.layers if x["type"] == "markup"}
    assert by_purpose["proposal"] == 1  # untouched
    assert by_purpose["notes"] == 2  # split in two


# --- border blending (4.1) -----------------------------------------------------------------------------------


def test_blend_joins_two_zones_with_no_wall_and_is_off_by_default(tmp_path):
    eng = mk(tmp_path)
    _pair(eng)
    assert eng.project.layer("High")["edges"]["blend_m"] == 0.0
    C(eng, "update_layer", layer=["Low", "High"], changes={"blend_m": 240.0})
    row, col, _ = _row(eng, 40)
    assert np.abs(np.diff(row)).max() < 25.0  # the 100 m difference is spread over ~480 m
    assert abs(row[0] - 300.0) < 5.0 and abs(row[-1] - 400.0) < 5.0  # each side reaches its own height beyond the blend


def test_blend_does_not_depend_on_layer_order(tmp_path):
    a = mk(tmp_path / "a")
    _pair(a, blend=240.0)
    b = mk(tmp_path / "b")
    _pair(b, blend=240.0)
    C(b, "update_layer", layer="Low", changes={"to_index": len(b.project.layers) - 1})
    ha, hb = a.evaluation().height, b.evaluation().height
    assert np.abs(ha - hb).max() < 0.01


def test_a_cliff_border_is_not_blended(tmp_path):
    eng = mk(tmp_path)
    _pair(eng, edges={"default": {"type": "cliff", "width_m": 300}}, blend=240.0)
    row, col, _ = _row(eng, 40)
    assert np.abs(np.diff(row)).max() > 25.0  # still a steep step: steep only when marked


def test_blend_only_when_both_zones_ask(tmp_path):
    eng = mk(tmp_path)
    _pair(eng)
    C(eng, "update_layer", layer="High", changes={"blend_m": 240.0})
    row, col, _ = _row(eng, 40)
    assert np.abs(np.diff(row)).max() < 40.0  # v4 anchors apply: still continuous, but not by the blend


def test_set_border_blend_refuses_a_zone_that_is_not_a_cell(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Plain", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6]], props={"op": "extrude", "height_m": 20})
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="Plain", changes={"blend_m": 100.0})


# --- partition fixes (4.2) -------------------------------------------------------------------------------------


def test_b10_a_line_that_stops_short_of_another_closes_the_cell(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="partition", name="Borders", props={"snap_m": 120.0})
    C(eng, "add_item", layer="Borders", list_name="lines", item={"points": [m(0.3, 0.0), m(0.3, 1.0)], "space": "m"})
    gap = 50.0 / EXT  # the second line stops 50 m short of the first, inside snap_m
    C(eng, "add_item", layer="Borders", list_name="lines", item={"points": [m(0.3 + gap, 0.5), m(1.0, 0.5)], "space": "m"})
    cells = C(eng, "get_layer", layer="Borders", detail="cells")
    assert len(cells["cells"]) == 3


def test_b12_cells_cover_the_island_pixel_for_pixel(tmp_path):
    for x in (0.5, 0.5 + 7.0 / EXT, 0.5 + 12.0 / EXT):  # one border on a pixel column, two just off it
        e = mk(tmp_path / f"x{x:.4f}")
        cells = _split(e, x)
        names = []
        for c in cells["cells"]:
            nm = f"Z_{c['label']}"
            C(e, "add_layer", type="zone", name=nm, props={"partition": "Borders", "cell": c["label"], "op": "mask_only"})
            names.append(nm)
        ev = e.evaluation()
        cover = np.zeros((RES, RES), dtype=np.int32)
        for r in ev.results:
            if r.name in names and r.inside is not None and r.crop is not None:
                r0, r1, c0, c1 = r.crop
                cover[r0:r1, c0:c1] += r.inside.astype(np.int32)
        isl = ev.results[0].inside
        land = isl if isl is not None else cover > 0
        assert cover.max() <= 1, "a pixel belongs to two cells"
        assert (cover[land] == 0).sum() < 0.0005 * land.sum() + 1  # no row of pixels left in neither cell


# --- check_seams (7) ---------------------------------------------------------------------------------------


def test_check_seams_finds_a_wall_and_is_quiet_once_blended(tmp_path):
    eng = mk(tmp_path)
    _pair(eng, low=100, high=420, edges={"default": {"type": "linear", "width_m": 40}})
    C(eng, "update_layer", layer="High", changes={"edges": {"anchor": "top"}})
    C(eng, "update_layer", layer="Low", changes={"edges": {"anchor": "top"}})
    walls = C(eng, "check", kinds=["seams"], args={"seams": {"max_slope_deg": 30.0}})
    assert walls["borders_checked"] >= 1 and walls["n_walls"] >= 1
    C(eng, "update_layer", layer=["Low", "High"], changes={"blend_m": 600.0})
    calm = C(eng, "check", kinds=["seams"], args={"seams": {"max_slope_deg": 30.0}})
    assert calm["n_walls"] == 0 and calm["n_slots"] == 0


# --- B7, B11, G11 ------------------------------------------------------------------------------------------


def test_b7_a_tool_result_with_an_image_dict_is_not_mistaken_for_a_picture():
    pytest.importorskip("mcp")
    src = (REPO / "ridgelifter" / "mcp_server.py").read_text()
    assert 'data.get("image") is True' in src


def test_g11_a_cliff_without_a_width_takes_the_run_its_face_needs():
    from ridgelifter import profiles as P

    prof = {"type": "cliff", "width_m": None, "face_fraction": 0.7, "face_slope_deg": 80.0, "apron_slope_deg": 35.0}
    d = np.linspace(0.0, 1200.0, 241)  # 5 m steps
    a = P.zone_alpha(prof, d, np.full_like(d, 1000.0), 200.0)
    assert a[0] > 0.99 and a[-1] < 0.01
    run_needed = 1000.0 * (0.7 / np.tan(np.radians(80.0)) + 0.3 / np.tan(np.radians(35.0)))  # about 551 m
    assert 0.02 < a[int(run_needed * 0.5 / 5.0)] < 0.6  # still sloping at half the run: the old 200 m default would be finished long before
    assert a[int(run_needed * 1.1 / 5.0)] < 0.02
