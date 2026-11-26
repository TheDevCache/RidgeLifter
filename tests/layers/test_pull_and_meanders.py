"""v7.2 E: `pull` toward a height (E1), meanders on a river or path link (E2), and traced lines that keep their bends (E3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import curves
from ridgelifter import field_docs as FD
from ridgelifter.layers import network as NET
from ridgelifter.model import ModelError
from tests.fixtures import C, EXT, MPP, mk

BOX = [[0.35, 0.35], [0.65, 0.35], [0.65, 0.65], [0.35, 0.65]]


def _rough(tmp_path):
    """An island with fine detail on it (a rough zone laid over the whole land) so a pull has something to keep."""
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="rough", points=[[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], space="norm",
      props={"op": "extrude", "height_m": 5, "height_mode": "relative", "fill": {"type": "flat", "roughness_m": 14.0, "wavelength_m": 160.0}, "clip_to_island": False,
             "edges": {"default": {"type": "smooth", "width_m": 100}}})
    return eng


def _ground(eng):
    return eng.evaluation().height.astype(np.float64)


def _interior(shape, lo=0.42, hi=0.58):
    m = np.zeros(shape, dtype=bool)
    n = shape[0]
    m[int(lo * n): int(hi * n), int(lo * n): int(hi * n)] = True
    return m


# -- E1 ----------------------------------------------------------------------------------------------------------------------


def test_pull_at_full_strength_without_detail_is_the_same_as_set(tmp_path):
    a, b = mk(tmp_path / "a"), mk(tmp_path / "b")
    props = {"height_mode": "absolute", "height_m": 150, "edges": {"default": {"type": "smooth", "width_m": 300}}}
    C(a, "add_layer", type="zone", name="z", points=BOX, space="norm", props={"op": "set", **props})
    C(b, "add_layer", type="zone", name="z", points=BOX, space="norm", props={"op": "pull", "strength": 1.0, "keep_detail_m": 0.0, **props})
    assert np.abs(_ground(a) - _ground(b)).max() < 1e-3


def test_pull_at_half_lands_halfway_at_the_broad_scale_and_keeps_the_detail(tmp_path):
    eng = _rough(tmp_path)
    before = _ground(eng)
    C(eng, "add_layer", type="zone", name="pull", points=BOX, space="norm",
      props={"op": "pull", "height_mode": "absolute", "height_m": 300.0, "strength": 0.5, "keep_detail_m": 480.0, "edges": {"default": {"type": "smooth", "width_m": 300}}})
    after = _ground(eng)
    sig = 480.0 / MPP
    inner = _interior(before.shape)
    broad_b, broad_a = ndimage.gaussian_filter(before, sig, mode="nearest"), ndimage.gaussian_filter(after, sig, mode="nearest")
    want = broad_b + 0.5 * (300.0 - broad_b)
    # halfway at the broad scale, to within a few metres of a 100 m move
    assert np.abs(broad_a[inner] - want[inner]).max() < 4.0, np.abs(broad_a[inner] - want[inner]).max()
    assert abs(float((after - before)[inner].mean()) - 0.5 * float((300.0 - broad_b)[inner].mean())) < 2.0
    # the fine detail keeps its spread
    det_b, det_a = (before - broad_b)[inner].std(), (after - broad_a)[inner].std()
    assert det_b > 1.0 and abs(det_a / det_b - 1.0) < 0.10, (det_b, det_a)
    # and a plain set would have flattened it
    flat = mk(tmp_path / "flat")
    C(flat, "add_layer", type="zone", name="z", points=BOX, space="norm", props={"op": "set", "height_mode": "absolute", "height_m": 300.0})
    assert _ground(flat)[inner].std() < 0.5 * det_b + 1.0


def test_pull_fields_are_documented_and_the_worked_examples_run(tmp_path):
    eng = mk(tmp_path)
    s = C(eng, "schema", type="zone", field="keep_detail_m")
    assert "finer" in str(s) and "pull" in str(s)
    assert "pull" in str(C(eng, "schema", type="zone", field="op"))
    for ex in FD.EXAMPLES["zone"]:
        e2 = mk(tmp_path / ex["title"][:6].replace(" ", "_"))
        for call in ex["calls"]:
            assert C(e2, call["tool"], **call["args"])["ok"], ex["title"]
        e2.evaluation()
    assert C(eng, "schema", type="zone")["examples"] == FD.EXAMPLES["zone"]
    with pytest.raises(ModelError, match="keep_detail_m"):
        C(eng, "add_layer", type="zone", name="bad", points=BOX, space="norm", props={"op": "pull", "keep_detail_m": -5})


def test_pull_is_not_reused_across_an_edit_next_to_it(tmp_path):
    """A pull reads the ground around it (a blur), so it must be recomputed when a layer below changes nearby: the series equals a fresh evaluation."""
    from ridgelifter import compose

    eng = _rough(tmp_path)
    C(eng, "add_layer", type="zone", name="pull", points=BOX, space="norm", props={"op": "pull", "height_mode": "absolute", "height_m": 200.0, "strength": 0.6, "keep_detail_m": 300.0})
    eng.evaluation()
    C(eng, "update_layer", layer="rough", changes={"height_m": 25})
    fresh = compose.evaluate(eng.project)
    assert np.abs(eng.evaluation().height - fresh.height).max() < 1e-4


# -- E2 ----------------------------------------------------------------------------------------------------------------------


def _river(tmp_path, meander=None, nodes=None, width=40):
    eng = mk(tmp_path)
    pts = nodes or [[0.25, 0.5], [0.75, 0.5]]
    props = {"kind": "river", "defaults": {"channel_width_m": width}, "smooth": True}
    if meander:
        props["defaults"]["meander"] = meander
    C(eng, "add_layer", type="network", name="r", points=pts, space="norm", props=props)
    return eng


def _centreline(eng, step=10.0):
    lay = eng.project.layer("r")
    tg = NET._tangents(lay)
    parts = [NET.link_polyline(lay, a, b, step, tg) for a, b in lay["links"]]
    return np.vstack([parts[0]] + [p[1:] for p in parts[1:]]), lay


def test_a_meander_swings_the_course_and_ends_exactly_on_the_nodes(tmp_path):
    eng = _river(tmp_path, {"amplitude_m": 200, "wavelength_m": 1200, "seed": 3})
    pl, lay = _centreline(eng)
    a, b = lay["nodes"][0], lay["nodes"][1]
    assert np.allclose(pl[0], [a["x"], a["y"]], atol=1e-9) and np.allclose(pl[-1], [b["x"], b["y"]], atol=1e-9)
    assert np.abs(pl[:, 1] - a["y"]).max() > 100  # it really swings
    assert LineString(pl).is_simple
    again, _ = _centreline(eng)
    assert np.array_equal(pl, again)  # the same values give the same curve


def test_a_different_seed_gives_a_different_course_and_zero_amplitude_none(tmp_path):
    a, _ = _centreline(_river(tmp_path / "a", {"amplitude_m": 200, "wavelength_m": 1200, "seed": 1}))
    b, _ = _centreline(_river(tmp_path / "b", {"amplitude_m": 200, "wavelength_m": 1200, "seed": 2}))
    n = min(len(a), len(b))
    assert np.abs(a[:n] - b[:n]).max() > 20
    z, lay = _centreline(_river(tmp_path / "z", {"amplitude_m": 0, "wavelength_m": 1200, "seed": 1}))
    assert np.abs(z[:, 1] - lay["nodes"][0]["y"]).max() < 1e-6


def test_the_amplitude_is_cut_down_so_the_channel_never_crosses_itself(tmp_path):
    eng = _river(tmp_path, {"amplitude_m": 4000, "wavelength_m": 700, "seed": 5}, width=120)
    pl, lay = _centreline(eng)
    assert LineString(pl).is_simple
    k = np.abs(curves.curvature(pl))[3:-3]
    assert k.max() * 1.25 * 60.0 < 1.0  # no tighter than the channel (half width 60 m) can follow
    # no two stretches of the course closer than a channel's width
    s = curves.arc_length(pl)
    pairs = cKDTree(pl).query_pairs(r=100.0, output_type="ndarray")
    assert not len(pairs) or (np.abs(s[pairs[:, 0]] - s[pairs[:, 1]]) < 5.0 * 60.0).all()
    assert np.abs(pl[:, 1] - lay["nodes"][0]["y"]).max() < 4000


def test_a_node_can_set_or_switch_off_its_own_meander_and_the_river_still_evaluates(tmp_path):
    nodes = [[0.15, 0.5], [0.35, 0.5], [0.55, 0.5], [0.75, 0.5]]
    eng = _river(tmp_path, {"amplitude_m": 220, "wavelength_m": 1300, "seed": 4}, nodes=nodes)
    C(eng, "update_item", layer="r", path="nodes[n2].meander", value={"amplitude_m": 0, "wavelength_m": 1300, "seed": 0})
    lay = eng.project.layer("r")
    tg = NET._tangents(lay)
    l1 = NET.link_polyline(lay, "n1", "n2", 10.0, tg)
    l2 = NET.link_polyline(lay, "n2", "n3", 10.0, tg)
    assert np.abs(l1[:, 1] - lay["nodes"][0]["y"]).max() > 60  # n1's meander
    assert np.abs(l2[:, 1] - lay["nodes"][1]["y"]).max() < 1e-6  # n2 switched it off
    pl, _ = _centreline(eng)
    assert LineString(pl).is_simple
    eng.evaluation()
    with pytest.raises(ModelError, match="meander"):
        C(eng, "update_item", layer="r", path="nodes[n1].meander", value={"amplitude_m": 10})
    with pytest.raises(ModelError, match="unknown"):
        C(eng, "update_item", layer="r", path="nodes[n1].meander", value={"amplitude_m": 10, "wavelength_m": 500, "phase": 1})


def test_meander_is_documented_and_its_example_runs(tmp_path):
    eng = mk(tmp_path)
    assert "side" in str(C(eng, "schema", type="network", field="defaults.meander"))
    for ex in FD.EXAMPLES["network"]:
        for call in ex["calls"]:
            assert C(eng, call["tool"], **call["args"])["ok"]
    eng.evaluation()

# -- E2 traced and E3 smoothing --------------------------------------------------------------------------------------------------


def _traced(tmp_path, noise=0.0, n=300, node_m=None, seed=1):
    eng = mk(tmp_path)
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.2, 0.8, n)
    clean = np.c_[xs, 0.5 + 0.04 * np.sin(2 * np.pi * xs / 0.15)] * EXT
    pts = clean + rng.normal(0, noise, clean.shape)
    r = C(eng, "markup", action="add", args={"kind": "pen", "points": pts.tolist(), "space": "m", "text": "river course"})
    a = {"type": "river"}
    if node_m:
        a["node_m"] = node_m
    b = C(eng, "markup", action="build", item=r["item_id"], args=a)
    lay = eng.project.layer(b["layer"])
    tg = NET._tangents(lay)
    parts = [NET.link_polyline(lay, x, y, 10.0, tg) for x, y in lay["links"]]
    pl = np.vstack([parts[0]] + [p[1:] for p in parts[1:]])
    return eng, lay, pl, clean


def _true_curvature_at(pl):
    A, w = 0.04 * EXT, 0.15 * EXT
    t = np.linspace(0.2, 0.8, 20000)
    cl = np.c_[t, 0.5 + 0.04 * np.sin(2 * np.pi * t / 0.15)] * EXT
    d, i = cKDTree(cl).query(pl)
    ph = 2 * np.pi * t[i] / 0.15
    return d, -A * (2 * np.pi / w) ** 2 * np.sin(ph) / (1 + (A * 2 * np.pi / w * np.cos(ph)) ** 2) ** 1.5


def test_a_traced_river_keeps_its_bends_within_10_percent_of_their_curvature(tmp_path):
    eng, lay, pl, clean = _traced(tmp_path)
    assert lay["kind"] == "river" and len(lay["nodes"]) > 50
    d, kt = _true_curvature_at(pl)
    k = curves.curvature(pl)
    inn = slice(20, -20)
    assert abs(np.abs(k[inn]).max() / np.abs(kt[inn]).max() - 1.0) < 0.10
    assert d.max() < 8.0  # and it stays on the line that was drawn


def test_a_jittery_trace_loses_its_kinks_but_not_its_bends(tmp_path):
    eng, lay, pl, clean = _traced(tmp_path, noise=6.0)
    d, kt = _true_curvature_at(pl)
    k = curves.curvature(pl)
    inn = slice(20, -20)
    rough_k = np.sqrt(np.mean((k[inn] - kt[inn]) ** 2)) / np.abs(kt[inn]).max()
    assert rough_k < 0.12, rough_k  # most of the 6 m jitter is gone (unsmoothed it is several times the bend's own curvature)
    assert d.max() < 14.0


def test_node_m_limits_how_far_apart_the_traced_nodes_are(tmp_path):
    for node_m in (150.0, 400.0):
        eng, lay, pl, clean = _traced(tmp_path / str(int(node_m)), n=60, node_m=node_m)  # 60 points: a coarse trace, not a pen stroke
        xy = np.array([[n["x"], n["y"]] for n in lay["nodes"]])
        gaps = np.hypot(*np.diff(xy, axis=0).T)
        assert gaps.max() <= node_m * 1.001 and len(lay["nodes"]) > 20
        assert np.allclose(xy[0], clean[0], atol=1e-6) and np.allclose(xy[-1], clean[-1], atol=1e-6)


def test_the_curve_helpers_keep_a_bend_and_remove_a_zig_zag():
    t = np.linspace(0, 1, 400)
    bend = np.c_[t * 5000, 400 * np.sin(2 * np.pi * t * 2)]
    out = curves.smooth_keep_bends(bend, 50.0)
    k0, k1 = np.abs(curves.curvature(curves.resample(bend, 50.0)))[5:-5].max(), np.abs(curves.curvature(out))[5:-5].max()
    assert abs(k1 / k0 - 1.0) < 0.05
    zig = curves.resample(np.c_[np.linspace(0, 3000, 61), 0.0 * np.linspace(0, 1, 61)], 50.0)
    zig[1:-1:2, 1] += 15.0
    zig[2:-1:2, 1] -= 15.0
    assert np.abs(curves.taubin(zig)[3:-3, 1]).max() < 3.0
