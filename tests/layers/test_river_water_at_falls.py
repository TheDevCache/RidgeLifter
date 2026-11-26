"""v7.2 A10: the water of a river over a designed fall follows the ground below it; a water height set partway is held to the ground at the node, with a warning."""

from __future__ import annotations

import numpy as np

from tests.fixtures import C, EXT, MPP, RES, m, mk


def river(eng, drop=None, water=None):
    pts = [m(0.5, 0.5), m(0.6, 0.5), m(0.7, 0.5), m(0.97, 0.5)]
    nodes = [{"id": f"n{i + 1}", "x": x, "y": y} for i, (x, y) in enumerate(pts)]
    if drop:
        nodes[2]["drop_m"] = drop
    if water is not None:
        nodes[1]["water_m"] = water
    C(eng, "add_layer", type="network", name="R", props={"kind": "river", "nodes": nodes, "links": [["n1", "n2"], ["n2", "n3"], ["n3", "n4"]], "defaults": {"channel_width_m": 30, "depth_m": 6}})


def along(eng):
    ev = eng.evaluation()
    R = ev.results[1]
    r0, r1, c0, c1 = R.crop
    row = int(round((1 - m(0.5, 0.5)[1] / EXT) * (RES - 1)))
    out = []
    for nx in np.arange(0.52, 0.93, 0.02):
        if abs(nx - 0.7) < 0.011:
            continue  # the fall and its pool: the water is meant to stand above the bed there
        c = int(nx * (RES - 1))
        out.append((R.extras["level"][row - r0, c - c0], R.H_after[row, c]))
    return out


def test_water_below_a_designed_fall_never_floats_above_the_ground(tmp_path):
    eng = mk(tmp_path)
    river(eng, drop=8)
    for w, g in along(eng):
        if np.isfinite(w):
            assert w - g < 6.0 + 1.0, (w, g)  # the channel is 6 m deep: the water is never more than that above the bed


def test_a_high_water_height_partway_is_held_to_the_ground_with_a_warning(tmp_path):
    eng = mk(tmp_path)
    river(eng, water=400.0)
    for w, g in along(eng):
        if np.isfinite(w):
            assert w - g < 7.0
    w = [x for x in eng.warnings() if x["code"] == "W_RIVER_WATER_CAPPED"]
    assert w and "n2" in w[0]["message"] and "400" in w[0]["message"]


def test_a_river_over_a_cliff_has_no_water_above_the_ground_along_the_fall(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="zone", name="Mesa", points=[[0.3, 0.3], [0.62, 0.3], [0.62, 0.7], [0.3, 0.7]], space="norm", props={"op": "extrude", "height_m": 120, "edges": {"default": {"type": "cliff", "width_m": 120}}})
    nodes = [{"id": f"n{i + 1}", "x": x, "y": y} for i, (x, y) in enumerate([m(0.4, 0.5), m(0.5, 0.5), m(0.7, 0.5)])]
    C(eng, "add_layer", type="network", name="R", props={"kind": "river", "nodes": nodes, "links": [["n1", "n2"], ["n2", "n3"]], "defaults": {"channel_width_m": 30, "depth_m": 6}})
    ev = eng.evaluation()
    R = ev.results[2]
    r0, r1, c0, c1 = R.crop
    row = int(round((1 - m(0.4, 0.5)[1] / EXT) * (RES - 1)))
    wf = ev.results[2].data["net"].waterfalls[0]
    lo, hi = wf["x"] - 2 * MPP, wf["foot_x"] + 100.0  # the fall itself and its plunge pool: the water stands above the bed there by design
    bad = []
    for c in range(int(0.42 * (RES - 1)), int(0.68 * (RES - 1))):
        if lo <= c * MPP <= hi:
            continue
        w = R.extras["level"][row - r0, c - c0]
        if np.isfinite(w) and w - R.H_after[row, c] > 6.0 + 2.0:
            bad.append((c, float(w), float(R.H_after[row, c])))
    assert not bad, bad[:5]
