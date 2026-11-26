"""v6.1 (5u): the dune crest engine's pure pieces (no shapely, no engine): the contour tracer, the crest profile, how crests combine, the sand body, the generator.
These run anywhere; the layer-level acceptance is in test_v6_1_engine.py."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.layers import dunes as DU  # noqa: E402
from ridgelifter import lattice as LAT  # noqa: E402
from ridgelifter.layers import dunes_gen as DG  # noqa: E402

SLIP, WIND = 32.0, 12.0


def _layer(**kw):
    base = {"depth_start_m": 3.0, "depth_full_m": 60.0, "supply": 0.8, "thin_over_m": 35.0, "shelter_factor": 0.3, "drape_m": 50.0, "height_m": [10.0, 60.0], "windward_deg": WIND, "slip_deg": SLIP, "brink_m": 4.0,
            "smooth_m": 15.0, "bowl_round_m": 3.0, "max_height_ratio": 0.15, "nodes": [], "links": [], "grow_from": "shore",
            "generator": {"spacing_start_m": 200.0, "spacing_full_m": 700.0, "sinuosity": 0.25, "horn": 0.45, "link_ratio": 0.4, "foredune": True, "foredune_m": 150.0, "seed_offset": 0}}
    base.update(kw)
    return base


def _grid(n=200, mpp=8.0):
    xs = np.arange(n) * mpp
    ys = n * mpp - np.arange(n) * mpp
    return xs, ys, mpp


def _wind_east(x, y):
    return np.ones_like(x, dtype=float), np.zeros_like(x, dtype=float)


# --- the tracer -----------------------------------------------------------------------------------------------


def test_a_circle_contour_is_a_closed_loop_of_the_right_length():
    n = 120
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    f = np.hypot(X - 60.0, Y - 60.0)
    lines = DG.trace_contours(f, 30.0)
    assert len(lines) == 1
    ln = lines[0]
    assert np.allclose(ln[0], ln[-1])
    length = float(np.hypot(*np.diff(ln, axis=0).T).sum())
    assert length == pytest.approx(2 * math.pi * 30.0, rel=0.01)


def test_the_mask_breaks_a_contour():
    n = 80
    X, Y = np.meshgrid(np.arange(n), np.arange(n))
    f = X.astype(float) + 0.3  # vertical lines at x = level - 0.3
    ok = np.ones((n - 1, n - 1), dtype=bool)
    assert len(DG.trace_contours(f, 40.0, ok)) == 1
    ok[30:35, :] = False
    pieces = DG.trace_contours(f, 40.0, ok)
    assert len(pieces) == 2
    assert all(abs(p[:, 1] - 39.7).max() < 1e-6 for p in pieces)


def test_resample_keeps_both_ends():
    pts = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]])
    r = DG.resample(pts, 20.0)
    assert np.allclose(r[0], pts[0]) and np.allclose(r[-1], pts[-1])
    assert len(r) == 11


# --- the graph ------------------------------------------------------------------------------------------------


def test_graph_info_finds_junctions_and_components():
    lay = {"nodes": [{"id": i, "x": 0, "y": 0} for i in "abcdefg"], "links": [["a", "b"], ["b", "c"], ["b", "d"], ["e", "f"]]}
    gi = DU.graph_info(lay)
    assert gi["junctions"] == ["b"]
    assert gi["comp"]["a"] == gi["comp"]["c"] == gi["comp"]["d"] != gi["comp"]["e"]
    assert gi["comp"]["g"] not in (gi["comp"]["a"], gi["comp"]["e"])


# --- one crest ------------------------------------------------------------------------------------------------


def _one_crest(h=40.0, ang=WIND, slip=SLIP, brink=4.0, free=(False, False), length=1600.0, along_wind=False):
    xs, ys, mpp = _grid(300, 8.0)
    if along_wind:
        pts = np.array([[500.0, 1200.0], [500.0 + length, 1200.0]])  # runs east = with the wind
    else:
        pts = np.array([[1200.0, 400.0], [1200.0, 400.0 + length]])  # runs north, across the east wind
    attrs = {"h": np.full(2, h), "ang_w": np.full(2, math.radians(ang)), "tan_s": np.full(2, math.tan(math.radians(slip))), "brink": np.full(2, brink)}
    C, Tg, at = DU.densify(pts, attrs, 4.0)
    wind = np.tile([1.0, 0.0], (len(C), 1))
    res = DU.crest_surface(C, Tg, at, wind, free[0], free[1], xs, ys)
    r0, r1, c0, c1, z, lee, d, hh = res
    full = np.zeros((len(ys), len(xs)))
    full[r0:r1, c0:c1] = z
    return xs, ys, mpp, full


def test_a_transverse_crest_has_a_steep_slip_face_downwind_and_a_long_gentle_back():
    xs, ys, mpp, R = _one_crest(h=40.0)
    row = int(np.argmin(np.abs(ys - 900.0)))
    prof = R[row]
    ix = int(np.argmin(np.abs(xs - 1200.0)))
    assert prof[ix] == pytest.approx(40.0, abs=1.5)  # the crest reaches its height
    # lee (east): after the rounded brink the face falls at tan(slip)
    a, b = ix + 1, ix + 5
    slope_lee = (prof[a] - prof[b]) / ((b - a) * mpp)
    assert math.degrees(math.atan(slope_lee)) == pytest.approx(SLIP, abs=1.5)
    # windward (west): reaches zero at about h / tan(windward), never below it
    assert prof.min() >= -1e-6
    toe = xs[np.nonzero(prof[:ix] < 0.2)[0].max()] if (prof[:ix] < 0.2).any() else None
    assert toe is not None
    assert 1200.0 - toe == pytest.approx(40.0 / math.tan(math.radians(WIND)), rel=0.2)
    assert (1200.0 - toe) > 2.5 * 40.0 / math.tan(math.radians(SLIP))  # the back is much longer than the slip face


def test_a_crest_along_the_wind_has_two_steep_sides():
    xs, ys, mpp, R = _one_crest(h=30.0, along_wind=True)
    col = int(np.argmin(np.abs(xs - 1100.0)))
    prof = R[:, col]
    iy = int(np.argmin(np.abs(ys - 1200.0)))
    up = (prof[iy] - prof[iy - 6]) / (6 * mpp)
    dn = (prof[iy] - prof[iy + 6]) / (6 * mpp)
    assert math.degrees(math.atan(up)) > 15.0 and math.degrees(math.atan(dn)) > 15.0
    assert abs(up - dn) < 0.25 * max(up, dn)  # about the same on both sides


def test_a_free_end_falls_away_along_the_line():
    xs, ys, mpp, R = _one_crest(h=40.0, free=(True, True))
    ix = int(np.argmin(np.abs(xs - 1200.0)))
    along = R[:, ix]
    mid = along[int(np.argmin(np.abs(ys - 1200.0)))]
    end = along[int(np.argmin(np.abs(ys - 340.0)))]  # 60 m past the end: it has fallen at about 26 degrees
    assert mid > 35.0 and end < 0.5 * mid


def test_the_crest_surface_is_never_negative_and_never_steeper_than_the_slip_angle_by_much():
    xs, ys, mpp, R = _one_crest(h=40.0, free=(True, True))
    assert R.min() >= -1e-6
    gy, gx = np.gradient(R, mpp)
    assert np.degrees(np.arctan(np.hypot(gx, gy))).max() <= SLIP + 3.0


def test_a_tight_bend_has_no_cliff_on_its_inside():
    # a U-shaped crest: its inside is within the windward reach of two different parts of the line
    xs, ys, mpp = _grid(300, 8.0)
    t = np.linspace(0.0, math.pi, 12)
    pts = np.stack([1200.0 + 250.0 * np.sin(t), 1000.0 - 250.0 * np.cos(t)], 1)
    n = len(pts)
    attrs = {"h": np.full(n, 50.0), "ang_w": np.full(n, math.radians(WIND)), "tan_s": np.full(n, math.tan(math.radians(SLIP))), "brink": np.full(n, 4.0)}
    C, Tg, at = DU.densify(pts, attrs, 4.0)
    wind = np.tile([1.0, 0.0], (len(C), 1))
    r0, r1, c0, c1, z, lee, d, hh = DU.crest_surface(C, Tg, at, wind, False, False, xs, ys)
    gy, gx = np.gradient(z, mpp)
    assert np.degrees(np.arctan(np.hypot(gx, gy))).max() <= SLIP + 6.0  # no vertical step anywhere (a Voronoi cliff would show as a slope far beyond repose)


# --- combining crests -----------------------------------------------------------------------------------------


def test_the_smooth_maximum_adds_nothing_over_flat_sand_and_rounds_a_meeting():
    a = np.array([0.0, 0.0, 30.0, 30.0])
    b = np.array([0.0, 30.0, 30.0, 0.0])
    out = DU._psmax(a, b, 8.0)
    assert out[0] == pytest.approx(0.0)  # two zero flanks: no lift
    assert out[1] == pytest.approx(30.0) and out[3] == pytest.approx(30.0)
    assert out[2] > 30.0 and out[2] <= 30.0 + 8.0 / 4.0 + 1e-9  # equal flanks meet in a rounded bump of at most k/4
    assert DU._psmax(np.array([-1e9]), np.array([5.0]), 8.0)[0] == pytest.approx(5.0)  # nothing yet: the first crest passes through


def test_build_crests_makes_a_network_and_the_floor_stays_at_or_above_the_sand():
    xs, ys, mpp = _grid(220, 8.0)
    S = np.zeros((len(ys), len(xs)))
    lay = _layer(nodes=[{"id": "a", "x": 500, "y": 600}, {"id": "b", "x": 800, "y": 900}, {"id": "c", "x": 1300, "y": 800}, {"id": "d", "x": 1000, "y": 1300}],
                 links=[["a", "b"], ["b", "c"], ["b", "d"]])
    cr = DU.build_crests(lay, S, xs, ys, mpp, 0.0, _wind_east, lambda x, y: np.full_like(x, 0.5, dtype=float))
    assert len(cr["lines"]) == 3 and cr["graph"]["junctions"] == ["b"]
    z = DU.finish_surface(S, cr, mpp, lay)
    assert z.min() >= -1e-9
    assert z.max() > 20.0
    # a junction peaks: the finished surface at the junction is as high as anywhere on the crests near it
    j = (int(np.argmin(np.abs(ys - 900.0))), int(np.argmin(np.abs(xs - 800.0))))
    assert z[j] > 0.7 * z.max()


def test_the_finish_keeps_the_brink_sharp_and_never_lowers_the_surface_below_the_sand():
    xs, ys, mpp, R = _one_crest(h=40.0)
    S = np.zeros_like(R)
    cr = {"R": np.where(R > 0, R, 0.0), "lee": np.zeros(R.shape, bool), "d": np.full(R.shape, 99.0), "h": np.full(R.shape, 40.0)}
    out = DU.finish_surface(S, cr, mpp, _layer())
    assert out.min() >= 0.0
    assert out.max() >= 0.8 * R.max()  # smoothing may not shave the crests off


# --- the sand body --------------------------------------------------------------------------------------------


def test_sand_depth_grows_with_the_size_gradient_and_falls_to_zero_with_the_footprint_weight():
    xs, ys, mpp = _grid(160, 8.0)
    X, _ = np.meshgrid(xs, ys)
    G = np.full(X.shape, 5.0)
    s = np.clip(X / xs[-1], 0.0, 1.0)
    w = np.clip(np.minimum(X - 300.0, xs[-1] - 300.0 - X) / 200.0, 0.0, 1.0)  # the footprint sits inside the window
    T = DU.sand_depth(G, w, s, 270.0, mpp, 0.0, _layer(shelter_factor=1.0))
    mid = T[80]
    assert mid[int(len(mid) * 0.7)] > 2.0 * mid[int(len(mid) * 0.15)]
    assert T[:, :30].max() < 0.5 and T[:, -30:].max() < 0.5  # zero outside the footprint (the first / last 30 columns are outside it)
    assert np.abs(np.diff(T, axis=1)).max() / mpp < 0.4  # and no step: the edge is a ramp of under about 20 degrees


def test_ground_standing_well_above_its_surroundings_stays_bare():
    xs, ys, mpp = _grid(300, 8.0)
    X, Y = np.meshgrid(xs, ys)
    G = 5.0 + 120.0 * np.exp(-(((X - 1200.0) ** 2 + (Y - 1200.0) ** 2) / (2 * 150.0**2)))  # a 120 m knob
    f = DU.thin_factor(G, mpp, _layer(thin_over_m=35.0))
    top = f[int(np.argmin(np.abs(ys - 1200.0))), int(np.argmin(np.abs(xs - 1200.0)))]
    far = f[5, 5]
    assert top < 0.05 and far > 0.95
    T = DU.sand_depth(G, np.ones_like(G), np.ones_like(G), 270.0, mpp, 0.0, _layer(shelter_factor=1.0))
    assert T[int(np.argmin(np.abs(ys - 1200.0))), int(np.argmin(np.abs(xs - 1200.0)))] < 1.0


def test_the_drape_follows_the_ground_and_never_goes_below_it():
    xs, ys, mpp = _grid(160, 8.0)
    X, Y = np.meshgrid(xs, ys)
    G = 10.0 * np.sin(X / 90.0)
    T = np.full(G.shape, 12.0)
    D = DU.drape(G, T, mpp, 50.0)
    assert D.min() >= 0.0
    S = G + D
    assert np.abs(np.gradient(S, mpp, axis=1)).max() < np.abs(np.gradient(G, mpp, axis=1)).max()  # smoother than the ground


# --- the generator --------------------------------------------------------------------------------------------


class _FakeFields:
    def __init__(self, ext, cs):
        from scipy import ndimage

        self._nd = ndimage
        self.cs, self.ext = cs, ext
        n = int(ext / cs)
        X = (np.arange(n) * cs)[None, :] + np.zeros((n, 1))
        self.dist = np.clip(X - 1000.0, 0, None).astype(np.float32)
        self.s = np.clip(self.dist / 3000.0, 0, 1).astype(np.float32)
        self.have_coast = True
        self.grid = type("G", (), {"extent": ext})

    def at(self, a, x, y):
        return self._nd.map_coordinates(a, [(self.ext - y) / self.cs, x / self.cs], order=1, mode="nearest")

    def wind_at(self, x, y):
        return np.ones_like(x, dtype=float), np.zeros_like(x, dtype=float)


def _ctx(seed=12345, ext=8000.0, mpp=8.0):
    n = int(ext / mpp)
    c = type("C", (), {})()
    c.F = _FakeFields(ext, mpp * 4)
    c.mpp, c.grid, c.seed = mpp, c.F.grid, seed
    c.xs, c.ys = np.arange(n) * mpp, ext - np.arange(n) * mpp
    X, Y = np.meshgrid(c.xs, c.ys)
    c.w = ((X > 1000) & (X < 7500) & (Y > 1500) & (Y < 6500)).astype(float)
    c.thin = np.ones_like(c.w)
    return c


def _linked_share(nodes, links):
    lay = {"nodes": nodes, "links": links}
    gi = DU.graph_info(lay)
    nd = {n["id"]: n for n in nodes}
    comp: dict[int, list[float]] = {}
    for ch in DU.chains_of(lay):
        L = sum(math.hypot(nd[a]["x"] - nd[b]["x"], nd[a]["y"] - nd[b]["y"]) for a, b in zip(ch[:-1], ch[1:]))
        comp.setdefault(gi["comp"][ch[0]], []).append(L)
    tot = sum(sum(v) for v in comp.values())
    return sum(sum(v) for v in comp.values() if len(v) >= 2) / tot


def test_the_generator_is_deterministic_and_marks_everything_generated():
    c = _ctx()
    a = DG.generate_nodes(c, _layer(supply=0.7))
    b = DG.generate_nodes(c, _layer(supply=0.7))
    assert a[0] == b[0] and a[1] == b[1]
    assert a[0] and all(n["generated"] for n in a[0])
    ids = {n["id"] for n in a[0]}
    assert all(x in ids and y in ids for x, y in a[1])
    assert a[2]["foredune_m"] == 150.0


def test_a_high_supply_links_the_crests_into_networks():
    c = _ctx()
    nodes, links, rep = DG.generate_nodes(c, _layer(supply=0.7))
    assert rep["junctions"] >= 5
    assert _linked_share(nodes, links) >= 0.7


def test_a_low_supply_leaves_isolated_crests_with_horns():
    c = _ctx()
    nodes, links, rep = DG.generate_nodes(c, _layer(supply=0.1))
    assert rep["horns"] > 0
    assert _linked_share(nodes, links) < 0.3


def test_crest_heights_follow_the_gradient_and_the_ratio_cap():
    c = _ctx()
    lay = _layer(supply=0.7)
    nodes, links, rep = DG.generate_nodes(c, lay)
    x = np.array([n["x"] for n in nodes])
    h = np.array([n["height_m"] for n in nodes])
    near, far = h[x < 2500], h[x > 5500]
    assert near.mean() < 0.6 * far.mean()
    assert h.max() <= 1.35 * 100.0 * 1.4  # the foredune may be taller than its neighbours, nothing is absurd
    assert (h >= 0.5).all()


def test_the_foredune_runs_parallel_to_the_shore_at_the_set_distance():
    c = _ctx()
    nodes, links, rep = DG.generate_nodes(c, _layer(supply=0.7))
    assert rep.get("foredune_pieces", 0) >= 1
    near = [n for n in nodes if abs(n["x"] - 1150.0) < 3.0]
    assert len(near) >= 8


def test_regenerating_around_kept_crests_leaves_them_alone_and_links_to_them():
    c = _ctx()
    keep = [{"id": "u1", "x": 4000.0, "y": 2000.0, "height_m": 50.0}, {"id": "u2", "x": 4000.0, "y": 3000.0, "height_m": 50.0}, {"id": "u3", "x": 4000.0, "y": 4000.0, "height_m": 50.0}]
    klinks = [["u1", "u2"], ["u2", "u3"]]
    nodes, links, rep = DG.generate_nodes(c, _layer(supply=0.7), None, keep, klinks)
    ids = {n["id"] for n in nodes}
    assert not ({"u1", "u2", "u3"} & ids)  # the kept nodes are not returned (they are not ours to change)
    assert all(not n.get("generated") is False for n in nodes)
    # nothing generated lies closer than 0.4 spacing to a kept crest
    kp = np.array([[4000.0, y] for y in np.linspace(2000, 4000, 200)])
    gen = np.array([[n["x"], n["y"]] for n in nodes])
    d = np.hypot(gen[:, None, 0] - kp[None, :, 0], gen[:, None, 1] - kp[None, :, 1]).min(1)
    assert d.min() > 0.3 * 200.0
    # and some new link reaches a kept node
    assert any(("u1" in lk or "u2" in lk or "u3" in lk) for lk in links)


def test_settings_change_the_crests():
    c = _ctx()
    a = DG.generate_nodes(c, _layer(supply=0.7))[0]
    b = DG.generate_nodes(c, _layer(supply=0.7), {"spacing_full_m": 400.0})[0]
    assert len(b) > len(a)  # tighter spacing: more crests
    d = DG.generate_nodes(c, _layer(supply=0.7), {"seed_offset": 5})[0]
    assert [(n["x"], n["y"]) for n in a] != [(n["x"], n["y"]) for n in d]


# --- relax and piling are kept from X1 --------------------------------------------------------------------------


def test_relaxation_numpy_and_the_sweep_agree_and_obey_the_limit():
    n = 40
    Hb = np.zeros((n, n))
    T = np.zeros((n, n))
    T[18:22, 18:22] = 30.0
    out_sweep = DU.relax(Hb, T, 33.0, 10.0)
    S = (Hb + T).astype(np.float64)
    DU.clamp_numpy(S, math.tan(math.radians(33.0)) * 10.0 * 0.95)
    assert np.allclose(np.maximum(S - Hb, 0.0), out_sweep, atol=1e-3)
    gy, gx = np.gradient(out_sweep.astype(np.float64), 10.0)
    assert np.degrees(np.arctan(np.hypot(gx, gy)))[out_sweep > 0.5].max() <= 34.0
    assert 0 < out_sweep.max() < 30.0


def test_hash_is_a_pure_function_of_the_cell():
    ix, iy = np.arange(-5, 6), np.arange(3, 14)
    a = LAT._u01(ix, iy, 7, 2, 1)
    assert np.array_equal(a, LAT._u01(ix, iy, 7, 2, 1))
    assert (a >= 0).all() and (a < 1).all() and len(set(a.tolist())) == len(a)
    assert not np.array_equal(a, LAT._u01(ix, iy, 8, 2, 1))


def test_the_noise_is_smooth_bounded_and_deterministic():
    x = np.linspace(0, 2000, 200)
    n1 = LAT.noise_at(x, np.full_like(x, 300.0), 5, 400.0)
    assert np.array_equal(n1, LAT.noise_at(x, np.full_like(x, 300.0), 5, 400.0))
    assert np.abs(n1).max() <= 1.0 and np.abs(np.diff(n1)).max() < 0.15
    assert not np.array_equal(n1, LAT.noise_at(x, np.full_like(x, 300.0), 6, 400.0))
