"""v6 phase X2: ridge flank relief and the gully finishing stage. Acceptance criteria are.
The tests of the gully kernel itself (the top half) need only numpy and scipy; the engine tests need shapely like all the others.
Written without being able to run the engine part in the authoring environment: the first run is the first run."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import gullies as GU  # noqa: E402


# --- the gully kernel on synthetic ground --------------------------------------------------------------------------------


def _flank(n=150, mpp=10.0, hollows=True, seed=3):
    """A ridge along x = 300 m: crest 450 m, a 1 km flank to the east, spurs and hollows across it."""
    y, x = np.mgrid[0:n, 0:n] * mpp
    d = np.abs(x - 300.0)
    xx = np.clip(d / 1000.0, 0, 1)
    base = 450.0 * (1 - xx) ** 1.3
    r = np.random.default_rng(seed).normal(size=(n // 2 + 3, n // 2 + 3))
    nz = ndimage.zoom(ndimage.gaussian_filter(r, 1.0) * 3, 2, order=3)[:n, :n]
    nn = np.sin((y + nz * 40.0) / 220.0 * 2 * np.pi) * 0.7 + 0.1 * nz if hollows else 0.0
    # the detail noise the finishing pass has already added by the time gullies run: a few metres at 40-120 m
    fine = ndimage.zoom(ndimage.gaussian_filter(np.random.default_rng(seed + 1).normal(size=(n // 5 + 3, n // 5 + 3)), 0.8) * 5.0, 5, order=3)[:n, :n]
    return (base + 0.5 * np.minimum(50.0, 0.3 * base) * 4 * xx * (1 - xx) * nn + 30.0 + fine * np.clip(xx * 4, 0, 1)).astype(np.float32)


def _apply(Z, density=0.8, depth=6.0, excl=None, mpp=10.0, **kw):
    p = dict(GU.GULLY_DEFAULTS)
    p.update(kw)
    ex = np.zeros(Z.shape, dtype=bool) if excl is None else excl
    return GU.apply(Z, 0.0, np.full(Z.shape, density, np.float32), np.full(Z.shape, depth, np.float32), ex, mpp, p)


def test_a_flank_with_hollows_grows_a_branching_network():
    Z = _flank()
    out, info = _apply(Z)
    assert info["channel_cells"] > 300
    assert info["strahler_max"] >= 3  # channels join channels
    assert 0.5 < info["max_cut_m"] <= GU.GULLY_DEFAULTS["max_depth_m"]
    assert (out <= Z + 1e-4).all()  # gullies only ever cut


def test_more_density_means_more_channel():
    Z = _flank()
    n = [_apply(Z, density=d)[1]["channel_cells"] for d in (0.3, 0.6, 0.9)]
    assert n[0] < n[1] < n[2]


def test_density_zero_changes_nothing():
    Z = _flank()
    out, info = _apply(Z, density=0.0)
    assert np.array_equal(out, Z) and info["channel_cells"] == 0


def test_nothing_is_cut_on_ground_flatter_than_the_minimum_slope():
    Z = _flank()
    out, _ = _apply(Z)
    gy, gx = np.gradient(Z.astype(np.float64), 10.0)
    flat = ndimage.maximum_filter(np.degrees(np.arctan(np.hypot(gx, gy))), size=3) < GU.GULLY_DEFAULTS["min_slope_deg"]
    assert flat.any()
    assert float(np.abs(Z - out)[flat].max()) < 1e-3


def test_excluded_cells_are_untouched_and_the_crest_stays():
    Z = _flank()
    ex = np.zeros(Z.shape, dtype=bool)
    ex[40:80, 40:100] = True  # a block in the middle of the flank
    out, _ = _apply(Z, excl=ex)
    assert float(np.abs(Z - out)[ex].max()) < 1e-3
    assert float(np.abs(Z - out)[:, 28:33].max()) < 2.0  # the crest keeps its elevation (within 2 m)
    assert float(np.abs(Z - out).max()) > 1.0  # and the rest of the flank was cut


def test_the_sea_is_untouched():
    Z = _flank()
    Z[:, 100:] = -5.0
    out, _ = _apply(Z)
    assert np.array_equal(out[:, 100:], Z[:, 100:])


def test_deterministic():
    Z = _flank()
    a, _ = _apply(Z)
    b, _ = _apply(Z)
    assert np.array_equal(a, b)


def test_the_cut_does_not_depend_on_the_resolution():
    # the same smooth ground sampled at 10 m and 5 m: the gullies are computed in metres (cell_m), so the two agree
    def ground(n, mpp):
        y, x = np.mgrid[0:n, 0:n] * mpp
        d = np.abs(x - 300.0)
        xx = np.clip(d / 1000.0, 0, 1)
        return (450.0 * (1 - xx) ** 1.3 + 40.0 * np.sin(y / 220.0 * 2 * np.pi) * 4 * xx * (1 - xx) + 30.0).astype(np.float32)

    a, _ = _apply(ground(120, 10.0), mpp=10.0)
    Zb = ground(240, 5.0)
    b, _ = _apply(Zb, mpp=5.0)
    land = b[::2, ::2][:120, :120] > 5.0
    diff = np.abs(a - b[::2, ::2][:120, :120])
    assert float(np.median(diff[land])) <= 5.0


def test_settings_are_checked():
    from ridgelifter.model import ModelError

    with pytest.raises(ModelError):
        GU.normalise({"density": 2.0})
    with pytest.raises(ModelError):
        GU.normalise({"width": 3})
    with pytest.raises(ModelError):
        GU.normalise_layer({"wall_deg": 30})  # a world setting, not a layer's
    assert GU.normalise_layer({"density": 0.4, "depth_m": None}) == {"density": 0.4}


def test_pits_are_filled_so_every_cell_drains():
    Z = np.add.outer(np.linspace(100, 0, 30), np.zeros(30)).astype(np.float64)
    Z[10:14, 10:14] -= 20.0  # a pit
    fixed = np.zeros(Z.shape, bool)
    fixed[-1, :] = True
    W = GU.fill_pits(Z, fixed)
    assert (W >= Z - 1e-9).all() and W[11, 11] > Z[11, 11] + 8.0
    recv, slope = GU.route(W, 10.0)
    area, order = GU.accumulate(W, recv)
    assert area[-1, :].sum() == pytest.approx(Z.size, abs=0.5)  # everything ends at the bottom row


# --- the ridge's relief and the engine ----------------------------------------------------------------------------------------


def _engine_parts():
    pytest.importorskip("shapely")
    from tests.fixtures import C, EXT, MPP, m, mk

    return C, EXT, MPP, m, mk


def _ridge(eng, C, m, relief, name="R", width=2400.0, **props):
    pr = {"flank_relief": relief}
    pr.update(props)
    C(eng, "add_layer", type="ridge", name=name, points=[[*m(0.2, 0.5), 400, width], [*m(0.8, 0.5), 400, width]], space="m", props={**pr})
    return eng.project.layer(name)


def test_a_new_ridge_has_relief_on_and_a_layer_without_the_field_gets_the_default(tmp_path):
    pytest.importorskip("shapely")
    from ridgelifter.model import default_layer, normalise_layer

    assert default_layer("ridge")["flank_relief"] is True
    d = default_layer("ridge")
    d.pop("flank_relief")
    d["name"] = "R"
    d["nodes"] = [{"id": "n1", "x": 100.0, "y": 100.0}]
    assert normalise_layer(d)["flank_relief"] is True  # no legacy handling since v6.2 R7: a missing field takes the default


def test_relief_leaves_the_crest_and_the_foot_alone_and_changes_the_flank(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    eng = mk(tmp_path, base=60, rise=0)  # one engine: layer ids are random and the noise is seeded from them, so two engines never agree
    _ridge(eng, C, m, False)
    Ho = eng.evaluation().height.copy()
    C(eng, "update_layer", layer="R", changes={"flank_relief": True, "relief_depth_m": 30.0})
    Hn = eng.evaluation().height
    diff = np.abs(Hn - Ho)
    rr = int(round((EXT - m(0.5, 0.5)[1]) / MPP))
    cc = int(round(m(0.5, 0.5)[0] / MPP))
    assert diff[rr, cc] < 2.0  # the crest keeps its elevation
    assert diff.max() > 3.0  # a hollow is cut somewhere on the flank
    beyond = np.abs(np.arange(Ho.shape[0]) - rr) * MPP > 1250.0  # the foot lies 1200 m from the crest: nothing beyond it moves
    assert diff[beyond, :].max() < 1e-3
    # and along the crest, mid-flank, the ground alternates between spurs and hollows
    along = (Hn - Ho)[rr + int(600 / MPP), :]
    live = along[np.abs(along) > 1e-6]
    assert live.size > 20 and live.max() > 1.0 and live.min() < -1.0


def test_flank_curve_bends_the_flank_but_not_the_crest(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, b = mk(tmp_path / "a", base=60, rise=0), mk(tmp_path / "b", base=60, rise=0)
    _ridge(a, C, m, False)
    _ridge(b, C, m, False, flank_curve=0.8)
    Ha, Hb = a.evaluation().height, b.evaluation().height
    rr = int(round((EXT - m(0.5, 0.5)[1]) / MPP))
    cc = int(round(m(0.5, 0.5)[0] / MPP))
    assert abs(Ha[rr, cc] - Hb[rr, cc]) < 2.0
    assert Hb[rr + int(600 / MPP), cc] > Ha[rr + int(600 / MPP), cc] + 5.0  # convex: higher on the flank


def _fin(eng):
    return eng.finished()


def _no_erosion(eng):
    C = _engine_parts()[0]
    # the step cap is its own feature (test_heightfix.py); here it would move the grounds with and without gullies differently
    C(eng, "project", action="world", args={"changes": {"detail": {"erosion": {"enabled": False, "cliff_cap_deg": 0, "spike_fix_m": 0}}}})


def test_gullies_are_off_unless_asked_for(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng, C, m, True)
    assert C(eng, "project")["finishing"]["gullies"] == "off"


def test_gullies_on_a_ridge_flank_make_a_branching_network(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng, C, m, True, gullies={"density": 0.8})
    _no_erosion(eng)
    info = C(eng, "project")["finishing"]
    assert info["gullies"] == "on"
    assert info["strahler_max"] >= 2 and info["channel_length_m"] > 2000.0  # at least one confluence; a smooth synthetic flank rarely gives a third order
    assert info["max_cut_m"] > 1.0


def _gully_pair(tmp_path, lock=False):
    """The finished ground of ONE engine with gullies off, then on (then on with an area locked): layer ids are random and seed the noise, so two engines never agree."""
    C, EXT, MPP, m, mk = _engine_parts()
    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng, C, m, True)
    _no_erosion(eng)
    Fo = _fin(eng).height.astype(np.float64).copy()
    C(eng, "update_layer", layer="R", changes={"gullies": {"density": 0.8}})
    Fn = _fin(eng).height.astype(np.float64).copy()
    return C, EXT, MPP, m, eng, Fo, Fn


def test_gullies_stay_inside_the_chosen_layer_and_off_flat_ground_and_the_crest(tmp_path):
    C, EXT, MPP, m, on, Fo, Fn = _gully_pair(tmp_path)
    diff = Fo - Fn
    assert diff.min() > -1e-3 and diff.max() > 1.0
    comp = on.evaluation()
    ridge_delta = comp.height - comp.results[0].H_after
    outside = ndimage.binary_dilation(ridge_delta > 0.01, iterations=3) == 0
    assert float(np.abs(diff[outside]).max()) < 1e-3  # nothing outside the ridge's own flanks
    gy, gx = np.gradient(Fo, MPP)
    flat = ndimage.maximum_filter(np.degrees(np.arctan(np.hypot(gx, gy))), size=5) < on.project.world["detail"].get("gullies", {}).get("min_slope_deg", GU.GULLY_DEFAULTS["min_slope_deg"]) * 0.6
    assert float(np.abs(diff[flat]).max()) < 0.05  # none on flat ground
    rr = int(round((EXT - m(0.5, 0.5)[1]) / MPP))
    n = diff.shape[1]
    assert float(np.abs(diff[rr - 1:rr + 2, int(0.25 * n):int(0.75 * n)]).max()) < 2.0  # the crest (between the ends of the ridge drawn from 0.2 to 0.8) is within 2 m of what the user drew


def test_a_locked_area_is_left_alone(tmp_path):
    C, EXT, MPP, m, eng, Fo, Fn = _gully_pair(tmp_path)
    pts = [m(0.4, 0.5), m(0.6, 0.5), m(0.6, 0.62), m(0.4, 0.62)]
    C(eng, "lock", action="add", points=pts, space="m")
    Fl = _fin(eng).height.astype(np.float64)
    xs = np.arange(Fo.shape[1]) * MPP
    ys = EXT - np.arange(Fo.shape[0]) * MPP
    X, Y = np.meshgrid(xs, ys)
    inside = (X > pts[0][0] + MPP) & (X < pts[1][0] - MPP) & (Y < pts[0][1] - MPP) & (Y > pts[3][1] + MPP)
    assert inside.any() and float(np.abs((Fo - Fn)[inside]).max()) > 1.0  # gullies did cut there before the lock
    assert float(np.abs((Fo - Fl)[inside]).max()) < 1e-3  # and not once it is locked
    assert (Fo - Fl).max() > 1.0  # but the flank outside the lock was cut


def test_the_world_default_gullies_cover_the_land_and_bad_settings_are_rejected(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    from ridgelifter.model import ModelError

    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng, C, m, True)
    C(eng, "project", action="world", args={"changes": {"detail": {"gullies": {"density": 0.8}, "erosion": {"enabled": False}}}})
    assert C(eng, "project")["finishing"]["gullies"] == "on"
    with pytest.raises(ModelError):
        C(eng, "project", action="world", args={"changes": {"detail": {"gullies": {"density": 3}}}})
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer="R", changes={"gullies": {"wall_deg": 30}})
    C(eng, "project", action="world", args={"changes": {"detail": {"gullies": {"density": None}}}})
    assert C(eng, "project")["finishing"]["gullies"] == "off"


def test_the_finished_result_with_gullies_is_deterministic(tmp_path):
    C, EXT, MPP, m, mk = _engine_parts()
    from ridgelifter.finish import finish

    eng = mk(tmp_path, base=60, rise=0)
    _ridge(eng, C, m, True, gullies={"density": 0.7})
    a = eng.finished().height.copy()
    b = finish(eng.project, eng.evaluation()).height
    assert np.array_equal(a, b)


# --- v7 D4: branching channels and smooth resampling ---------------------------------------------------------------------


def _planar_facets(n=200, mpp=3.0):
    """Planar flanks like a ridge before any erosion: a straight crest, no hollows, only a little fine noise."""
    y, x = np.mgrid[0:n, 0:n] * mpp
    z = np.maximum(380.0 - 0.45 * np.abs(x - n * mpp * 0.25), 5.0)
    fine = ndimage.zoom(ndimage.gaussian_filter(np.random.default_rng(1).normal(size=(n // 8 + 3, n // 8 + 3)), 0.8) * 2.0, 8, order=3)[:n, :n]
    return (z + fine).astype(np.float32)


def test_branching_zero_routes_in_one_direction_and_branching_makes_a_network():
    Z = _planar_facets()
    _, straight = _apply(Z, mpp=3.0, branching=0.0)
    _, branched = _apply(Z, mpp=3.0, branching=0.6)
    assert branched["channel_cells"] > straight["channel_cells"]
    assert branched["strahler_max"] >= max(2, straight["strahler_max"])


def test_a_channel_is_not_cut_into_dashes():
    """Every channel cell's downhill neighbour is a channel too (or the ground there is excluded / flat): count the separate pieces of the cut."""
    Z = _planar_facets()
    out, _ = _apply(Z, mpp=3.0, branching=0.6)
    cut = (Z - out) > 0.05
    lab, n = ndimage.label(cut, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:]
    assert n >= 1 and (sizes >= 12).mean() > 0.7  # most pieces are long runs, not specks


def test_the_cut_is_smooth_on_the_fine_grid():
    Z = _planar_facets()
    out, _ = _apply(Z, mpp=3.0)
    d = (Z - out).astype(np.float64)
    assert d.min() >= -1e-3
    # a cubic resample of a 9 m grid: no step between neighbouring 3 m cells is a large share of the deepest cut
    step = np.abs(np.diff(d, axis=1)).max()
    assert step < 0.6 * d.max()


def test_branching_is_a_checked_setting():
    with pytest.raises(Exception, match="branching"):
        GU.normalise({"branching": 1.5})
    assert GU.normalise({"branching": 0.3}) == {"branching": 0.3}
