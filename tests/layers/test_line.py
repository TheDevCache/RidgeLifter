"""v6 phase X4: the Line layer (valley, cliff) and turning a proposed edge into a feature.
The evaluator tests build the layer directly on synthetic ground; the engine tests need shapely like all the others.
Written without being able to run the engine part in the authoring environment: the first run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.layers import line as LN  # noqa: E402
from ridgelifter import sections as PF  # noqa: E402
from ridgelifter.geom import Grid  # noqa: E402
from ridgelifter.model import ModelError, default_layer, normalise_layer  # noqa: E402

RES, MPP = 300, 10.0


class _P(SimpleNamespace):
    def index_of(self, i):
        return [x["id"] for x in self.layers].index(i)


def _layer(kind="valley", **kw):
    d = default_layer("line")
    d.update({"name": "L", "kind": kind, "nodes": [{"id": "a", "x": 500.0, "y": 1500.0}, {"id": "b", "x": 2500.0, "y": 1500.0}], "links": [["a", "b"]], "clip_to_island": False})
    d.update(kw)
    return normalise_layer(d)


def _eval(lay, H0=None):
    grid = Grid(RES, MPP)
    y, x = np.mgrid[0:RES, 0:RES] * MPP
    H = (100.0 + 0.0 * x).astype(np.float32) if H0 is None else H0
    return H, LN.eval_line(_P(layers=[lay]), lay, H, grid, 1, []), grid


ROW = int((RES - 1) * MPP - 1500.0) // int(MPP)  # the row of the line (y = 1500 m; the grid's y runs up, so rows run south)


# --- profiles ------------------------------------------------------------------------------------------------------------------


def test_side_shapes_run_from_the_floor_to_the_ground_and_are_ordered():
    x = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ids = {k: np.full(5, PF.SHAPE_ID[k]) for k in PF.SIDE_SHAPES}
    v, u, b = (PF.rise(ids[k], x) for k in ("v", "u", "box"))
    for a in (v, u, b):
        assert a[0] == pytest.approx(0.0) and a[-1] == pytest.approx(1.0) and (np.diff(a) >= -1e-9).all()
    assert (u[1:-1] < v[1:-1]).all() and (b[1:3] < u[1:3]).all()  # a U has a rounder floor than a V, a box the flattest (near the floor; the box then climbs steeply)
    assert PF.edge_fade(np.array([0.0, 0.8, 1.0, 1.5])).tolist() == pytest.approx([1.0, 1.0, 0.0, 0.0])
    assert float(PF.smooth_min(np.array(5.0), np.array(60.0), 40.0)) == pytest.approx(5.0)


# --- valley -------------------------------------------------------------------------------------------------------------------------


def test_a_valley_cuts_to_its_depth_on_the_line_and_ends_on_the_ground():
    lay = _layer(defaults={"height_m": 30.0, "width_m": 300.0, "profile": "v"})
    H, r, grid = _eval(lay)
    d = H - r.H_after
    assert d[ROW, 150] == pytest.approx(30.0, abs=1.0)
    assert d[ROW + 15, 150] == pytest.approx(15.0, abs=2.0)  # half way out a V: half the depth
    assert d.min() >= -1e-4  # a valley only ever lowers
    assert float(d[ROW + 36:, :].max()) == 0.0 and float(d[:ROW - 36, :].max()) == 0.0  # beyond the reach nothing moves
    assert float(d[:, :15].max()) == 0.0 and float(d[:, 285:].max()) == 0.0  # nor beyond the ends (a width past them)
    # no wall: the cut changes by no more than its own slope from cell to cell, all the way out
    col = d[:, 150]
    assert float(np.abs(np.diff(col)).max()) <= 30.0 / 30.0 * 2.0


def test_the_section_shape_changes_the_floor():
    cuts = {}
    for prof in ("v", "u", "box"):
        lay = _layer(defaults={"height_m": 30.0, "width_m": 300.0, "profile": prof})
        H, r, _ = _eval(lay)
        cuts[prof] = float((H - r.H_after)[ROW + 15, 150])
    assert cuts["v"] < cuts["u"] < cuts["box"] + 1e-6 and cuts["box"] > 27.0


def test_node_heights_and_widths_vary_along_the_line():
    lay = _layer(nodes=[{"id": "a", "x": 500.0, "y": 1500.0, "height_m": 10.0, "width_m": 150.0}, {"id": "b", "x": 2500.0, "y": 1500.0, "height_m": 40.0, "width_m": 400.0}])
    H, r, _ = _eval(lay)
    d = H - r.H_after
    assert d[ROW, 60] == pytest.approx(10.0 + (60 * MPP - 500.0) / 2000.0 * 30.0, abs=2.0)
    assert d[ROW, 240] > d[ROW, 60] + 15.0
    assert (d[ROW + 25, 240] > 10.0) and (d[ROW + 25, 60] == 0.0)  # 250 m off the line: inside the wide end, outside the narrow one


def test_a_valley_on_sloping_ground_still_ends_on_the_ground():
    y, x = np.mgrid[0:RES, 0:RES] * MPP
    H0 = (100.0 + 0.3 * y + 5.0 * np.sin(x / 90.0)).astype(np.float32)  # steep and bumpy
    lay = _layer(defaults={"height_m": 25.0, "width_m": 250.0, "profile": "u"})
    H, r, _ = _eval(lay, H0)
    d = H - r.H_after
    assert d[ROW, 150] > 15.0 and d.min() >= -1e-4
    assert float(d[ROW + 30:, :].max()) == 0.0 and float(d[:ROW - 30, :].max()) == 0.0
    assert float(np.abs(np.diff(d[:, 150])).max()) < 8.0  # the cut dies away without a step, however rough the ground


# --- cliff -------------------------------------------------------------------------------------------------------------------------


def _cliff(**kw):
    base = {"defaults": {"height_m": 60.0, "width_m": 200.0, "profile": "v"}, "face": "right", "face_deg": 70.0, "scree_m": 30.0, "reach_m": 200.0}
    base.update(kw)
    return _layer("cliff", **base)


def test_a_cliff_drops_on_its_face_side_only():
    H, r, _ = _eval(_cliff())
    d = H - r.H_after
    assert float(d[:ROW - 1, :].max()) == 0.0  # nothing on the other (north) side of a right-facing line running east
    assert float(d[ROW + 4:ROW + 12, 150].max()) > 40.0  # the face has dropped most of its height within about 100 m
    assert float(d[ROW, 150]) < 1.0  # the top itself has not moved


def test_the_face_stands_at_its_angle_and_ends_on_the_ground():
    lay = _cliff(face_deg=60.0)
    H, r, _ = _eval(lay)
    d = (H - r.H_after)[:, 150].astype(np.float64)
    first = float(d[ROW + 1] - d[ROW])  # the drop over the first 10 m cell south of the top
    assert np.degrees(np.arctan(first / MPP)) == pytest.approx(60.0, abs=8.0)
    assert float(d[ROW + 80:].max()) < 2.0  # the lowered ground has merged back over its reach (200 m past the foot)
    assert float(np.abs(np.diff(d)).max()) < MPP * np.tan(np.radians(60.0)) + 2.5  # and nowhere is steeper than the face itself


def test_a_left_facing_cliff_drops_to_the_north():
    H, r, _ = _eval(_cliff(face="left"))
    d = H - r.H_after
    assert float(d[ROW + 1:, :].max()) == 0.0 and float(d[ROW - 12:ROW - 4, 150].max()) > 40.0


def test_a_cliff_meets_lower_ground_instead_of_digging_below_it():
    y, x = np.mgrid[0:RES, 0:RES] * MPP
    H0 = np.where(y < 2000.0, 160.0, 120.0).astype(np.float32)  # a 40 m step 500 m south of the line; the cliff only reaches 80 m below its top
    lay = _cliff(defaults={"height_m": 80.0, "width_m": 200.0, "profile": "v"}, nodes=[{"id": "a", "x": 500.0, "y": 1500.0}, {"id": "b", "x": 2500.0, "y": 1500.0}])
    H, r, _ = _eval(lay, H0)
    d = H - r.H_after
    assert float(d[ROW + 60:, 150].max()) == 0.0  # the low ground far south is not touched
    assert float(r.H_after.min()) >= 160.0 - 80.0 - 1.0  # never deeper than its own height below the top


# --- the model ----------------------------------------------------------------------------------------------------------------------


def test_settings_are_checked():
    for bad in ({"kind": "ridge"}, {"face": "up"}, {"face_deg": 5.0}, {"follow": "R", "kind": "cliff"}, {"defaults": {"profile": "w"}}, {"defaults": {"depth": 3}}, {"clip_to_island": 1}):
        with pytest.raises(ModelError):
            _layer(**bad)
    with pytest.raises(ModelError):
        _layer(nodes=[{"id": "a", "x": 0.0, "y": 0.0, "profile_l": "z"}, {"id": "b", "x": 1.0, "y": 1.0}], links=[["a", "b"]])
    with pytest.raises(ModelError):
        _layer(links=[["a", "nope"]])


# --- the engine -------------------------------------------------------------------------------------------------------------------


def _parts():
    from tests.fixtures import C, EXT, MPP as M, m, mk

    return C, EXT, M, m, mk


def test_add_line_builds_a_valley_cliff_or_ridge(tmp_path):
    C, EXT, M, m, mk = _parts()
    eng = mk(tmp_path, base=100, rise=0)
    before = eng.evaluation().height.copy()
    a, b = m(0.3, 0.5), m(0.7, 0.5)
    C(eng, "add_layer", type="line", name="V", points=[[*a, 25.0, 300.0], [*b, 25.0, 300.0]], space="m", props={"kind": "valley", "clip_to_island": False})
    assert eng.project.layer("V")["type"] == "line"
    info = C(eng, "get_layer", layer="V", detail="stats")
    assert info["chains"] == 1 and info["max_cut_m"] == pytest.approx(25.0, abs=2.0) and "problem" not in info
    C(eng, "add_layer", type="line", name="C", points=[[*m(0.3, 0.3), 50.0, 200.0], [*m(0.7, 0.3), 50.0, 200.0]], space="m", props={"kind": "cliff", "face": "left", "clip_to_island": False})
    assert C(eng, "get_layer", layer="C", detail="stats")["max_cut_m"] > 30.0
    C(eng, "add_layer", type="line", name="Rg", points=[[*m(0.3, 0.7), 300.0, 800.0], [*m(0.7, 0.7), 300.0, 800.0]], space="m", props={"kind": "ridge"})
    assert eng.project.layer("Rg")["type"] == "ridge"
    assert not np.array_equal(before, eng.evaluation().height)
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="line", name="X", points=[[0.1, 0.1], [0.2, 0.2]], props={"kind": "canal"})
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="line", name="X", points=[[0.1, 0.1], [0.2, 0.2]])


def test_node_tools_change_the_result(tmp_path):
    C, EXT, M, m, mk = _parts()
    eng = mk(tmp_path, base=100, rise=0)
    a, b = m(0.3, 0.5), m(0.7, 0.5)
    C(eng, "add_layer", type="line", name="V", points=[[*a, 20.0, 300.0], [*b, 20.0, 300.0]], space="m", props={"kind": "valley", "clip_to_island": False})
    d0 = C(eng, "get_layer", layer="V", detail="stats")["max_cut_m"]
    C(eng, "update_item", layer="V", path="nodes[n1]", value={"height_m": 45.0})
    assert C(eng, "get_layer", layer="V", detail="stats")["max_cut_m"] > d0 + 15.0
    r = C(eng, "edit_graph", layer="V", op="split", from_node="n1", to_node="n2")
    assert len(eng.project.layer("V")["nodes"]) == 3
    C(eng, "remove_item", layer="V", path="nodes[" + str(r["node"]) + "]", bridge=True)
    assert len(eng.project.layer("V")["nodes"]) == 2 and len(eng.project.layer("V")["links"]) == 1
    C(eng, "add_item", layer="V", list_name="nodes", item={"x": b[0] + 500, "y": b[1] + 500, "space": "m", "from_node": "n2"})
    assert len(eng.project.layer("V")["links"]) == 2
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="V", path="nodes[n1]", value={"profile_l": "zig"})


def test_a_valley_that_follows_a_river_tracks_its_bed(tmp_path):
    from ridgelifter.compose import LayerCache, evaluate, undeclared_reads

    C, EXT, M, m, mk = _parts()
    eng = mk(tmp_path, base=100, rise=0)
    pts = [m(0.3, 0.45), m(0.5, 0.55), m(0.7, 0.45)]
    C(eng, "add_layer", type="network", name="Riv", points=pts, space="m", props={"kind": "river"})
    river_only = eng.evaluation().height.copy()
    C(eng, "add_layer", type="line", name="Vly", points=[], props={"kind": "valley", "follow": "Riv", "defaults": {"height_m": 20.0, "width_m": 400.0, "profile": "u"}, "clip_to_island": False})
    info = C(eng, "get_layer", layer="Vly", detail="stats")
    assert "problem" not in info and "note" not in info and info["chains"] >= 1
    after = eng.evaluation().height
    d = river_only - after
    assert d.min() >= -1e-4 and d.max() > 5.0  # the ground beside the river came down toward its bed
    # on the river itself nothing is dug deeper (the bed is the floor)
    mid = m(0.5, 0.55)
    r_, c_ = int(round((EXT - mid[1]) / M)), int(round(mid[0] / M))
    assert abs(float(d[r_, c_])) < 1.5
    ev = evaluate(eng.project, LayerCache(), verify=False, record_reads=True)
    assert undeclared_reads(eng.project, ev.reads) == []
    # a river that is not there, or that lies above the valley, is said, not guessed
    C(eng, "update_layer", layer="Vly", changes={"follow": "Nope"})
    assert "no river" in C(eng, "get_layer", layer="Vly", detail="stats")["problem"] or "named" in C(eng, "get_layer", layer="Vly", detail="stats")["problem"]
    C(eng, "update_layer", layer="Vly", changes={"follow": "Riv"})
    C(eng, "update_layer", layer="Vly", changes={"to_index": 1})  # below the river
    assert "ABOVE" in C(eng, "get_layer", layer="Vly", detail="stats")["note"]


def test_a_traced_edge_becomes_a_cliff_when_the_person_says_so(tmp_path):
    from tests.layers.test_relief import _mesh, _scarp

    C, EXT, M, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    _mesh(eng, C, _scarp)
    r = C(eng, "generate", kind="traced_edges", args={"mesh": "Guide", "min_break_deg": 25.0, "min_length_m": 500.0})
    assert r["written"] >= 1
    top = max(r["lines"], key=lambda ln: ln["break_deg"])
    before = eng.evaluation().height.copy()
    out = C(eng, "markup", action="build", item=top["item_id"], args={"kind": "cliff", "height_m": 50.0})
    lay = eng.project.layer(out["layer"])
    assert lay["type"] == "line" and lay["kind"] == "cliff"
    left_steeper = top["slope_left_deg"] > top["slope_right_deg"]
    assert lay["face"] == ("left" if left_steeper else "right")  # the side the trace measured as steeper
    ml = next(x for x in eng.project.layers if x["type"] == "markup" and x["purpose"] == "proposal")
    assert next(it for it in ml["items"] if it["id"] == top["item_id"])["status"] == "done"
    assert C(eng, "get_layer", layer=lay["name"], detail="stats")["max_cut_m"] > 10.0 and not np.array_equal(before, eng.evaluation().height)
    out2 = C(eng, "markup", action="build", item=r["lines"][-1]["item_id"], args={"kind": "ridge", "height_m": 250.0, "width_m": 500.0})
    assert eng.project.layer(out2["layer"])["type"] == "ridge"
    with pytest.raises(ModelError):
        C(eng, "markup", action="build", item=r["lines"][-1]["item_id"], args={"kind": "moat"})
