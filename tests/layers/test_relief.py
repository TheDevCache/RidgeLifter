"""v6 phase X3: the Relief layer (heights from a guide mesh under a mask) and edge tracing.
The edge-tracing and filter tests at the top need only numpy and scipy; the engine tests need shapely like all the others.
Written without being able to run the engine part in the authoring environment: the first run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import edges as E  # noqa: E402
from ridgelifter.layers import relief as RL  # noqa: E402


# --- edge tracing on synthetic ground ---------------------------------------------------------------------------------------


def _cliff(res=200, mpp=10.0, x_cliff=800.0, drop=100.0, deg=60.0):
    y, x = np.mgrid[0:res, 0:res] * mpp
    run = drop / np.tan(np.radians(deg))
    return np.where(x < x_cliff, 150.0, 150.0 - np.clip((x - x_cliff) / run * drop, 0, drop)).astype(np.float32), (res - 1) * mpp


def test_a_cliff_gives_a_line_along_its_top_and_foot_with_the_slopes_on_both_sides():
    Z, ext = _cliff()
    out = E.trace(Z, 10.0, ext, None, 25.0, 150.0)
    lines = out["lines"]
    assert len(lines) >= 2
    top = min(lines, key=lambda ln: abs(np.mean([p[0] for p in ln["points"]]) - 800.0))
    assert abs(np.mean([p[0] for p in top["points"]]) - 800.0) <= 25.0
    assert top["length_m"] > 1500.0 and top["break_deg"] > 40.0
    assert max(top["slope_left_deg"], top["slope_right_deg"]) > 45.0 and min(top["slope_left_deg"], top["slope_right_deg"]) < 5.0


def test_flat_or_gentle_ground_gives_no_lines():
    assert E.trace(np.full((120, 120), 50.0, np.float32), 10.0, 1190.0, None, 25.0, 100.0)["total"] == 0
    y, x = np.mgrid[0:120, 0:120] * 10.0
    assert E.trace((x * 0.1).astype(np.float32), 10.0, 1190.0, None, 25.0, 100.0)["total"] == 0  # a plane tilted 6 degrees: no break anywhere


def test_a_knife_crest_is_found_and_a_higher_threshold_drops_it():
    y, x = np.mgrid[0:160, 0:160] * 10.0
    Z = np.maximum(0.0, 300.0 - np.abs(x - 800.0) * 0.8).astype(np.float32)  # a 39 degree roof
    ln = E.trace(Z, 10.0, 1590.0, None, 25.0, 150.0)["lines"]
    assert ln and any(abs(np.mean([p[0] for p in x["points"]]) - 800.0) <= 25.0 for x in ln)
    assert E.trace(Z, 10.0, 1590.0, None, 85.0, 150.0)["lines"] == []


def test_min_length_and_the_region_limit_what_is_proposed():
    Z, ext = _cliff()
    assert E.trace(Z, 10.0, ext, None, 25.0, 5000.0)["lines"] == []
    full = E.trace(Z, 10.0, ext, None, 25.0, 100.0)["lines"]
    part = E.trace(Z, 10.0, ext, (0, 60, 0, 200), 25.0, 100.0)["lines"]
    assert part and min(p[1] for ln in part for p in ln["points"]) >= ext - 600.0 - 40.0  # only inside the 60 northern rows
    assert max(ln["length_m"] for ln in part) < max(ln["length_m"] for ln in full)


def test_no_data_is_not_an_edge():
    Z, ext = _cliff()
    Z[:, 120:] = np.nan  # the mesh stops: the border of its coverage is not a slope break
    out = E.trace(Z, 10.0, ext, None, 25.0, 150.0)
    assert all(max(p[0] for p in ln["points"]) < 1150.0 for ln in out["lines"])


def test_the_trace_is_deterministic():
    Z, ext = _cliff()
    a = E.trace(Z, 10.0, ext, None, 25.0, 150.0)
    b = E.trace(Z, 10.0, ext, None, 25.0, 150.0)
    assert a == b


# --- the relief arithmetic ------------------------------------------------------------------------------------------------------


def test_bands_split_the_mesh_into_low_pass_and_detail():
    n = 120
    y, x = np.mgrid[0:n, 0:n] * 10.0
    M = (100.0 + 30.0 * np.sin(x / 300.0) + 3.0 * np.sin(x / 25.0) * np.cos(y / 30.0)).astype(np.float32)
    valid = np.ones(M.shape, bool)
    broad, det = RL.band_of(M, valid, "broad", 10.0), RL.band_of(M, valid, "detail", 10.0)
    assert np.allclose(broad + det, M, atol=1e-3)
    assert float(np.abs(det[20:-20, 20:-20]).max()) < 6.0 and float(np.abs(det).mean()) < float(np.abs(M - M.mean()).mean())
    assert np.array_equal(RL.band_of(M, valid, "full", 10.0), M)


def test_set_replaces_the_ground_band_and_add_adds_it():
    n = 100
    y, x = np.mgrid[0:n, 0:n] * 10.0
    ground = (50.0 + 0.02 * x + 2.0 * np.sin(y / 20.0)).astype(np.float32)
    B = np.full(ground.shape, 7.0, np.float32)
    assert np.allclose(RL.combine(ground, B, "add", "detail", 10.0), ground + 7.0)
    assert np.allclose(RL.combine(ground, B, "set", "full", 10.0), 7.0)
    low = ndimage.gaussian_filter(ground, 10.0, mode="nearest", truncate=3.0)
    assert np.allclose(RL.combine(ground, B, "set", "detail", 10.0), low + 7.0, atol=1e-3)  # the ground's own low-pass stays
    assert np.allclose(RL.combine(ground, B, "set", "broad", 10.0), (ground - low) + 7.0, atol=1e-3)  # the ground's own detail stays


# --- the engine --------------------------------------------------------------------------------------------------------------


def _parts():
    pytest.importorskip("shapely")
    from tests.fixtures import C, EXT, MPP, m, mk

    return C, EXT, MPP, m, mk


def _heightmap(eng, fn, name="hm.npy", z_scale=500.0):
    """A heightmap exactly on the project grid: fn(x_m, y_m) in metres above sea level, stored as 0..1 of z_scale."""
    res, mpp = eng.project.world["resolution"], eng.project.world["metres_per_pixel"]
    ext = (res - 1) * mpp
    y, x = np.mgrid[0:res, 0:res]
    X, Y = x * mpp, ext - y * mpp
    np.save(Path(eng.root) / name, (np.asarray(fn(X, Y)) / z_scale).astype(np.float32))
    return name


def _mesh(eng, C, fn, z_scale=500.0, name="Guide"):
    C(eng, "add_layer", type="mesh", name=name, props={"path": _heightmap(eng, fn, z_scale=z_scale)})
    C(eng, "align", layer=name, op="mesh", args={"z_scale": z_scale, "offset": [eng.project.extent_m / 2, eng.project.extent_m / 2], "space": "m", "sea_level_m": 0.0})
    return name


def _bumps(X, Y):
    sea = 0.0
    return sea + 120.0 + 30.0 * np.sin(X / 1500.0) + 6.0 * np.sin(X / 90.0) * np.cos(Y / 110.0)


def _mask(m, a=(0.3, 0.3), b=(0.7, 0.7)):
    return [m(a[0], a[1]), m(b[0], a[1]), m(b[0], b[1]), m(a[0], b[1])]


def test_a_mesh_alone_never_changes_the_ground(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    _mesh(eng, C, _bumps)
    assert np.array_equal(before, eng.evaluation().height)


def test_full_set_reproduces_the_mesh_inside_the_mask_and_leaves_the_rest(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    _mesh(eng, C, _bumps)
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m), space="m", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0, "clip_to_island": False})
    after = eng.evaluation().height
    res = eng.project.world["resolution"]
    y, x = np.mgrid[0:res, 0:res]
    X, Y = x * MPP, EXT - y * MPP
    inner = (X > 0.32 * EXT) & (X < 0.68 * EXT) & (Y > 0.32 * EXT) & (Y < 0.68 * EXT)
    assert np.abs(after[inner] - _bumps(X, Y)[inner]).max() < 0.5
    outer = (X < 0.28 * EXT) | (X > 0.72 * EXT) | (Y < 0.28 * EXT) | (Y > 0.72 * EXT)
    assert np.array_equal(after[outer], before[outer])  # nothing outside the mask
    info = C(eng, "get_layer", layer="Rel", detail="stats")
    assert "problem" not in info and info["covered_km2"] > 1.0 and info["max_change_m"] > 10.0


def test_detail_add_brings_only_the_fine_relief(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    _mesh(eng, C, _bumps)
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m), space="m", props={"mesh": "Guide", "band": "detail", "band_m": 600.0, "mode": "add", "feather_m": 0.0, "clip_to_island": False})
    d = eng.evaluation().height - before
    res = eng.project.world["resolution"]
    y, x = np.mgrid[0:res, 0:res]
    X, Y = x * MPP, EXT - y * MPP
    inner = (X > 0.35 * EXT) & (X < 0.65 * EXT) & (Y > 0.35 * EXT) & (Y < 0.65 * EXT)
    assert abs(float(d[inner].mean())) < 1.0  # the broad 30 m swell did not come in
    assert float(np.abs(d[inner]).max()) > 3.0  # the 6 m ripples did


def test_the_coast_fade_keeps_the_mesh_coast_out(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    _mesh(eng, C, _bumps)
    big = _mask(m, (0.05, 0.05), (0.95, 0.95))
    C(eng, "add_layer", type="relief", name="Rel", points=big, space="m", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0, "coast_fade_m": 1500.0})
    ev = eng.evaluation()
    d = np.abs(ev.height - before)
    land = ev.results[0].inside
    r0, r1, c0, c1 = ev.results[0].crop
    dist = ndimage.distance_transform_edt(land) * MPP
    dl = d[r0:r1, c0:c1]
    assert float(dl[land & (dist < 100.0)].max()) < 0.2 * float(dl.max())  # next to the coast: (almost) nothing
    assert float(dl[land & (dist > 1600.0)].max()) > 10.0  # well inland: the mesh


def test_where_the_mesh_has_no_data_nothing_changes(tmp_path):
    from tests.layers.test_mesh_and_shore import _pyramid

    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": _pyramid(eng)})  # a 2 km pyramid in the middle
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m, (0.05, 0.05), (0.95, 0.95)), space="m", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0, "clip_to_island": False})
    d = np.abs(eng.evaluation().height - before)
    res = eng.project.world["resolution"]
    y, x = np.mgrid[0:res, 0:res]
    X, Y = x * MPP, EXT - y * MPP
    far = (np.abs(X - EXT / 2) > 1200.0) | (np.abs(Y - EXT / 2) > 1200.0)
    assert float(d[far].max()) < 1e-3
    assert float(d[~far].max()) > 100.0


def test_a_problem_is_reported_not_raised(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    C(eng, "add_layer", type="relief", name="NoMesh", points=_mask(m), space="m", props={})
    assert "no mesh" in C(eng, "get_layer", layer="NoMesh", detail="stats")["problem"]
    C(eng, "add_layer", type="relief", name="Missing", points=_mask(m), space="m", props={"mesh": "Nope"})
    assert "no mesh layer" in C(eng, "get_layer", layer="Missing", detail="stats")["problem"]
    C(eng, "add_layer", type="relief", name="NoMask", props={"mesh": "Nope"})
    assert np.array_equal(eng.evaluation().height, before)
    _mesh(eng, C, _bumps)
    C(eng, "update_layer", layer="NoMask", changes={"mesh": "Guide"})
    assert "no mask" in C(eng, "get_layer", layer="NoMask", detail="stats")["problem"]


def test_settings_are_checked(tmp_path):
    from ridgelifter.model import ModelError

    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    for bad in ({"band": "wide"}, {"mode": "mix"}, {"band_m": 1.0}, {"feather_m": -5.0}, {"clip_to_island": "yes"}):
        with pytest.raises(ModelError):
            C(eng, "add_layer", type="relief", name="Bad", points=_mask(m), space="m", props=bad)


def test_moving_the_mesh_changes_the_result_and_no_read_is_undeclared(tmp_path):
    from ridgelifter.compose import LayerCache, evaluate, undeclared_reads

    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    _mesh(eng, C, _bumps)
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m), space="m", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0, "clip_to_island": False})
    a = eng.evaluation().height.copy()
    C(eng, "align", layer="Guide", op="mesh", args={"offset": [EXT / 2 + 3000.0, EXT / 2], "space": "m"})
    b = eng.evaluation().height
    assert not np.array_equal(a, b)  # the cache saw the mesh move
    ev = evaluate(eng.project, LayerCache(), verify=False, record_reads=True)
    assert undeclared_reads(eng.project, ev.reads) == []


def test_a_paint_layer_can_be_the_mask(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    before = eng.evaluation().height.copy()
    _mesh(eng, C, _bumps)
    C(eng, "add_layer", type="paint", name="Where", points=_mask(m, (0.4, 0.4), (0.6, 0.6)), space="m", props={"surface": "rock"})
    C(eng, "add_layer", type="relief", name="Rel", props={"mesh": "Guide", "band": "full", "mode": "set", "mask_layer": "Where", "clip_to_island": False})
    d = np.abs(eng.evaluation().height - before)
    res = eng.project.world["resolution"]
    y, x = np.mgrid[0:res, 0:res]
    X, Y = x * MPP, EXT - y * MPP
    outside = (X < 0.35 * EXT) | (X > 0.65 * EXT) | (Y < 0.35 * EXT) | (Y > 0.65 * EXT)
    assert float(d[outside].max()) < 1e-3 and float(d[~outside].max()) > 10.0


# --- trace_edges, the tool -----------------------------------------------------------------------------------------------------


def _scarp(X, Y):
    # a 120 m high plateau in the west, a 60 degree scarp at x = 40 % of the map, flat below
    x0 = 0.4 * X.max()
    run = 120.0 / np.tan(np.radians(60.0))
    return 140.0 - np.clip((X - x0) / run * 120.0, 0.0, 120.0)


def test_trace_edges_proposes_lines_and_changes_nothing(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    _mesh(eng, C, _scarp)
    before = eng.evaluation().height.copy()
    nlayers = len(eng.project.layers)
    r = C(eng, "generate", kind="traced_edges", args={"mesh": "Guide", "min_break_deg": 25.0, "min_length_m": 500.0})
    assert r["written"] >= 1 and r["markup_layer"]
    ml = eng.project.layer(r["markup_layer"])
    assert ml["type"] == "markup" and ml["purpose"] == "proposal"
    items = [it for it in ml["items"] if it["props"].get("from_mesh") == "Guide"]
    assert len(items) == r["written"] and all(it["kind"] == "line" and it["status"] == "open" for it in items)
    top = max(items, key=lambda it: it["props"]["break_deg"])
    xs = [p[0] for p in top["points"]]
    assert abs(float(np.mean(xs)) - 0.4 * EXT) <= 0.1 * EXT  # the scarp's line, near where the scarp is
    assert top["props"]["length_m"] >= 500.0 and "slope_left_deg" in top["props"] and "slope_right_deg" in top["props"]
    assert np.array_equal(before, eng.evaluation().height)  # nothing in the terrain moved
    assert len(eng.project.layers) == nlayers + (0 if r["markup_layer"] in [x["name"] for x in eng.project.layers[:nlayers]] else 1)


def test_trace_edges_region_and_threshold(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    _mesh(eng, C, _scarp)
    far = C(eng, "generate", kind="traced_edges", args={"mesh": "Guide", "region": [0.8, 0.2, 0.95, 0.8], "min_length_m": 300.0})  # a part of the map with no scarp
    assert far["written"] == 0
    none = C(eng, "generate", kind="traced_edges", args={"mesh": "Guide", "min_break_deg": 85.0, "min_length_m": 300.0})
    assert none["written"] == 0 and "lower" in none["note"]


# --- stamps (v7 E8): a source placed more than once ---------------------------------------------------------------------------


def test_a_stamp_is_placed_turned_and_enlarged_once_per_placement():
    from ridgelifter.layers.relief_items import stamp_grid

    res, mpp = 201, 10.0
    Z = np.full((res, res), np.nan, np.float32)
    Z[90:111, 80:121] = 5.0  # a source 400 m wide (x) and 200 m tall, centred on cell (100, 100)
    Z[100, 100] = 50.0  # a marker at its anchor
    assert stamp_grid(Z, [], mpp) is Z
    ext = (res - 1) * mpp
    out = stamp_grid(Z, [{"x": 500.0, "y": ext - 500.0, "rotation_deg": 0.0, "scale": 1.0}, {"x": 1500.0, "y": ext - 1500.0, "rotation_deg": 90.0, "scale": 2.0}], mpp)
    assert out[50, 50] == pytest.approx(50.0, abs=1.0) and out[150, 150] == pytest.approx(50.0, abs=1.0)  # the anchor lands on each placement
    ok = np.isfinite(out)
    assert not ok[100, 100] and ok[50, 50 + 15] and not ok[50 + 15, 50]  # the first is wide, not tall
    w2 = ok[150, :].sum(), ok[:, 150].sum()
    assert w2[1] > w2[0] * 1.5  # turned 90 degrees: tall, not wide (and about twice as big)
    assert ok[50, 50 + 15] and ok[150 + 30, 150] and not ok[150 + 5, 150 + 30]


def test_placements_are_items_of_a_relief_layer(tmp_path):
    C, EXT, MPP, m, mk = _parts()
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m), space="m", props={})
    r = C(eng, "add_item", layer="Rel", list_name="placements", item={"x": 0.4, "y": 0.5, "rotation_deg": 30.0})
    assert r["placement"] == "p1"
    C(eng, "add_item", layer="Rel", list_name="placements", item={"x": 6000.0, "y": 6000.0, "space": "m", "scale": 2.0})
    C(eng, "update_item", layer="Rel", path="placements[p1]", value={"scale": 1.5})
    lay = eng.project.layer("Rel")
    assert [p["id"] for p in lay["placements"]] == ["p1", "p2"] and lay["placements"][0]["scale"] == 1.5 and lay["placements"][1]["y"] == 6000.0
    C(eng, "remove_item", layer="Rel", path="placements[p1]")
    assert [p["id"] for p in eng.project.layer("Rel")["placements"]] == ["p2"]
    with pytest.raises(Exception):
        C(eng, "add_item", layer="Rel", list_name="placements", item={"x": 0.4, "y": 0.5, "scale": 100.0})
