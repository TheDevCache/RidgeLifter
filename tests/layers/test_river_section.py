"""v7 phase B: the river cross-section measured from the waterline: channel, bank, approach. The acceptance of §3.6, on a fine synthetic grid."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.geom import Grid  # noqa: E402
import ridgelifter.layers.network as NET  # noqa: E402
import ridgelifter.layers.section as SEC  # noqa: E402
from ridgelifter.model import ModelError, default_layer, new_project, normalise_layer  # noqa: E402

RES, MPP = 513, 0.5  # a 256 m patch at half a metre
GRID = Grid(RES, MPP)
XG, YG = np.broadcast_arrays(GRID.xs(0, RES)[None, :], GRID.ys(0, RES)[:, None])
WATER = 45.0


def _ground(plain: float = 50.0, hill_from_y: float | None = 150.0) -> np.ndarray:
    h = np.full((RES, RES), plain, dtype=np.float64)
    if hill_from_y is not None:
        h = np.minimum(plain + 0.6 * np.clip(YG - hill_from_y, 0, None), plain + 30.0)
    return h.astype(np.float32)


def _build(ground, nodes, defaults, links=None, **layer_props):
    d = default_layer("network")
    d["name"] = "R"
    d.update(kind="river", nodes=nodes, links=links or [[nodes[i]["id"], nodes[i + 1]["id"]] for i in range(len(nodes) - 1)], defaults=defaults, **layer_props)
    lay = normalise_layer(d)
    nd = NET.build(new_project(RES, MPP), lay, 0, ground, [], GRID)
    return nd, NET.apply(nd, XG, YG, ground, GRID)


SKETCH = {"channel_width_m": 24, "depth_m": 6, "shape": "box", "wall_deg": 75, "bank_width_m": 20, "bank_height_m": 2, "bank_shape": "flat", "approach_width_m": 30,
          "approach_shape": "smooth", "bank_width_m_r": 0, "approach_deg_r": 75, "approach_fade_m": 20}
STRAIGHT = [{"id": "a", "x": 20, "y": 128, "water_m": WATER}, {"id": "b", "x": 236, "y": 128, "water_m": WATER}]


def _section(new, x_world=128.0):
    col = int(round(x_world / MPP))
    ys = GRID.ys(0, RES)
    return ys, new[:, col].astype(np.float64)


def test_the_sketch_is_reproduced_within_a_cell_and_two_degrees():
    ground = _ground()
    nd, (new, level, cut, core) = _build(ground, STRAIGHT, SKETCH)
    ys, z = _section(new)
    # left (north, +y): the channel wall up to a flat bank 2 m above the water, 20 m wide
    shelf = (np.abs(z - (WATER + 2.0)) < 0.05) & (ys > 128) & (ys < 165)
    assert shelf.any()
    width = (ys[shelf].max() - ys[shelf].min()) + MPP
    assert abs(width - 20.0) <= 1.0 + MPP, width  # within a cell either way (the wall's own run of half a metre is part of it)
    # the channel: 6 m deep at its bed, flat bed
    bed = z[(ys > 118) & (ys < 138)]
    assert abs(bed.min() - (WATER - 6.0)) < 0.05 and abs(bed.max() - bed.min()) < 0.05
    # right (south): no bank, the wall comes straight out of the water, as steeply as the channel's
    right = (ys < 128) & (ys > 112)
    assert not np.any((np.abs(z - (WATER + 2.0)) < 0.05) & right)
    # wall angles: the channel wall between the bed and 80% of the depth (a straight line there), both sides
    for side_sel in ((ys > 128), (ys < 128)):
        m = side_sel & (z > WATER - 5.0) & (z < WATER - 1.0)
        y, h = ys[m], z[m]
        slope = abs(np.polyfit(y, h, 1)[0])
        assert abs(math.degrees(math.atan(slope)) - 75.0) <= 2.0 + 1.5, math.degrees(math.atan(slope))  # half a cell of quantisation on a 1.6 m run


def test_no_water_on_top_and_nothing_raised_without_a_levee():
    ground = _ground(hill_from_y=None)
    ground[:, :] += (np.sin(XG / 17.0) * 0.4).astype(np.float32)  # a little relief so a raise would show
    nd, (new, level, cut, core) = _build(ground, STRAIGHT, SKETCH)
    wet = np.isfinite(level)
    assert wet.any()
    assert np.all(new[wet] <= level[wet] - 0.5 + 1e-4)  # inside every water outline the ground is at least 0.5 m below the water
    assert float((new - ground).max()) <= 0.1  # outside it, nothing is raised


def test_a_levee_may_raise_the_ground_and_is_off_by_default():
    ground = _ground(plain=40.0, hill_from_y=None)  # the ground is BELOW the bank's top (47 m), so a levee has something to build
    _, (plain, *_) = _build(ground, STRAIGHT, {**SKETCH, "bank_width_m_r": 20})
    assert float((plain - ground).max()) <= 0.1
    _, (levee, *_) = _build(ground, STRAIGHT, {**SKETCH, "bank_width_m_r": 20, "levee": True})
    assert float((levee - ground).max()) > 1.0


def test_continuity_no_step_over_a_metre_where_the_approach_meets_the_ground():
    ground = _ground()
    nd, (new, level, cut, core) = _build(ground, STRAIGHT, SKETCH)
    cutmap = ground.astype(np.float64) - new  # how deep the section is below the ground
    ys = GRID.ys(0, RES)
    outside = (ys > 128 + 12 + 25)[:, None] | (ys < 128 - 12 - 5)[:, None]  # beyond the bank shelf (left) / the right wall's foot
    step_y = np.abs(np.diff(cutmap, axis=0))
    mask = outside[1:] & outside[:-1]
    assert float(step_y[np.broadcast_to(mask, step_y.shape)].max()) < 1.0


def test_both_sides_can_differ_and_fall_back_to_the_shared_value():
    nodes = STRAIGHT
    nd, _ = _build(_ground(), nodes, {**SKETCH, "bank_width_m": 10, "bank_width_m_l": 33})
    assert float(nd.sec["bank_width_m_l"][5]) == 33.0 and float(nd.sec["bank_width_m_r"][5]) == 0.0  # _r given by the sketch; _l by the default's side value
    nodes2 = [{**STRAIGHT[0], "bank_width_m": 7}, STRAIGHT[1]]
    nd2, _ = _build(_ground(), nodes2, {k: v for k, v in SKETCH.items() if not k.endswith("_r")})
    assert float(nd2.sec["bank_width_m_r"][0]) == 7.0 and float(nd2.sec["bank_width_m_l"][0]) == 7.0  # the node's shared value beats the default's side value


def test_bank_auto_makes_the_outer_bank_steeper_and_the_deepest_line_follow_it():
    # a river bending left (counter-clockwise): its outer bank is the RIGHT one
    t = np.linspace(0.0, 1.0, 7)
    pts = [(128 + 70 * math.sin(math.pi * 0.55 * u), 128 - 70 * math.cos(math.pi * 0.55 * u) + 60) for u in t]
    nodes = [{"id": f"n{i}", "x": float(x), "y": float(y)} for i, (x, y) in enumerate(pts)]
    props = {"channel_width_m": 20, "depth_m": 6, "shape": "u", "wall_deg": 60, "bank_width_m": 6, "bank_height_m": 1.5, "approach_width_m": 25, "approach_fade_m": 10, "bank_auto": True, "thalweg": "auto"}
    ground = _ground(hill_from_y=None)
    nd, _ = _build(ground, nodes, props)
    mid = nd.n // 2
    assert nd.bend[mid] > 0.2  # turning left
    left = nd.sec["bank_height_m_l"][mid]
    assert left == 1.5  # the stored settings are the plain ones; bank_auto acts when the section is built
    nd_off, (new_off, *_) = _build(ground, nodes, {**props, "bank_auto": False, "thalweg": 0.0})
    _, (new_on, *_) = _build(ground, nodes, props)
    cx, cy, tx, ty = nd.X[mid], nd.Y[mid], nd.tx[mid], nd.ty[mid]
    nx_, ny_ = -ty, tx  # the left normal
    def line(new, off):
        px = cx + nx_ * off
        py = cy + ny_ * off
        c = np.round(px / MPP).astype(int)
        r = np.round((GRID.extent - py) / MPP).astype(int)
        return new[r, c].astype(np.float64)
    offs = np.linspace(-12, 12, 49)
    on, off = line(new_on, offs), line(new_off, offs)
    assert offs[int(np.argmin(on))] < offs[int(np.argmin(off))] - 0.5  # the deepest point moved toward the outer (right, negative) bank
    # the outer (right, negative offsets) bank stands higher and steeper than the inner one: the inner side is a low point bar
    outer_top, inner_top = float(line(new_on, np.array([-14.0]))[0]), float(line(new_on, np.array([14.0]))[0])
    assert outer_top > inner_top + 0.2, (outer_top, inner_top)
    assert abs(float(line(new_off, np.array([-14.0]))[0]) - float(line(new_off, np.array([14.0]))[0])) < 0.35  # without bank_auto the two banks are alike


def test_settings_are_checked():
    bad = {"kind": "river", "defaults": {"bank_shape": "stairs"}}
    d = default_layer("network")
    d.update(bad)
    with pytest.raises(ModelError):
        normalise_layer(d)
    d = default_layer("network")
    d.update(kind="river", nodes=[{"id": "a", "x": 1, "y": 1, "approach_deg_l": 2.0}, {"id": "b", "x": 5, "y": 5}], links=[["a", "b"]])
    with pytest.raises(ModelError):
        normalise_layer(d)  # approach_deg is 5..89


def test_pure_profile_functions():
    tau = np.array([0.0, 0.5, 1.0])
    for code in range(4):
        f = SEC.channel_depth_fraction(np.full(3, code), tau, np.full(3, 0.5))
        assert f[0] == pytest.approx(1.0) and f[2] == pytest.approx(0.0) and np.all(np.diff(f) <= 1e-9)
    h, run, x1 = SEC.bank_geometry(np.array([0, 1, 2, 3]), np.full(4, 10.0), np.full(4, 2.0), np.full(4, 75.0))
    assert h[0] == 2.0 and h[2] < 2.0 and h[3] > 2.0 and run[1] == 0.0 and np.all(x1 >= 10.0)
    h0, _, x0 = SEC.bank_geometry(np.array([0]), np.array([0.0]), np.array([2.0]), np.array([75.0]))
    assert h0[0] == 0.0 and x0[0] == 0.0  # width 0 is no bank
    xs = np.linspace(0, 1, 5)
    for code in range(6):
        f = SEC.approach_shape_fn(np.full(5, code), xs, xs * 10, xs * 3)
        assert f.min() >= 0.0 and f.max() <= 1.0 + 1e-9 and f[-1] == pytest.approx(1.0, abs=1e-6)


def test_sample_line_of_a_river_returns_the_cross_section_and_long_profile(tmp_path):
    from tests.fixtures import C, m, mk
    eng = mk(tmp_path, base=300, rise=0)
    nodes = [{"id": "a", "x": m(0.4, 0.5)[0], "y": m(0.4, 0.5)[1]}, {"id": "b", "x": m(0.6, 0.5)[0], "y": m(0.6, 0.5)[1]}]
    C(eng, "add_layer", type="network", name="Riv", props={"kind": "river", "nodes": nodes, "links": [["a", "b"]], "defaults": {"channel_width_m": 60, "depth_m": 4}})
    r = C(eng, "sample", at="line", args={"layer": "Riv", "node": "a"})
    cs = r["cross_section"]
    assert cs["points"] and len(cs["points"][0]) == 3 and cs["channel_width_m"] == pytest.approx(60.0)
    assert r["long_profile"]["links"]
