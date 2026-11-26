"""v7 phase D: the heightmap clean-up for the game engine (D3), the relief band-pass (D1) and the ridge coast fade (D2).
The first group needs only numpy and scipy; the last test runs the engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import heightfix as HF  # noqa: E402
from ridgelifter.layers import relief as RL  # noqa: E402
from ridgelifter.layers import ridge as RG  # noqa: E402


def _wall(n=200, drop=400.0):
    h = np.zeros((n, n), np.float32)
    h[:, n // 2:] = drop
    return h


def test_a_wall_becomes_a_ramp_at_the_cap_and_nothing_else_moves():
    h = _wall()
    h[20, 20] = 0.0
    out, capped, rep = HF.limit_slope(h, 3.0, 72.0, -1000.0)
    assert HF.measure(out, 3.0, 600.0)["max_step_deg"] <= 72.01
    assert rep["spots"] == 1 and rep["unconverged"] == 0
    assert np.array_equal(out[:, :40], h[:, :40]) and np.array_equal(out[:, -40:], h[:, -40:])  # far from the wall: untouched
    assert capped[:, 90:110].any() and not capped[:, :20].any()


def test_beside_the_sea_the_coast_stays_and_only_the_high_side_comes_down():
    h = _wall()
    out, _, _ = HF.limit_slope(h, 3.0, 72.0, 0.0)
    assert out[:, :100].max() <= 0.0  # the sea floor is not raised
    assert out.max() <= 400.0 and HF.measure(out, 3.0, 600.0)["max_step_deg"] <= 72.01


def test_ground_under_the_cap_is_returned_unchanged_and_a_zero_cap_is_off():
    y, x = np.mgrid[0:100, 0:100]
    h = (x * 5.0).astype(np.float32)  # 59 degrees at 3 m
    out, capped, rep = HF.limit_slope(h, 3.0, 72.0, -100.0)
    assert np.array_equal(out, h) and not capped.any() and rep["spots"] == 0
    assert HF.limit_slope(_wall(), 3.0, 0.0, 0.0)[0].max() == 400.0


def test_locked_cells_keep_their_height():
    h = _wall()
    fz = np.zeros(h.shape, bool)
    fz[:, 95:105] = True
    out, _, _ = HF.limit_slope(h, 3.0, 72.0, -1000.0, fz)
    assert np.array_equal(out[fz], h[fz])


def test_one_pixel_spikes_and_notches_go_but_a_step_stays():
    h = np.zeros((50, 50), np.float32)
    h[:, 25:] = 30.0
    h[10, 10] = 40.0
    h[30, 40] = -50.0
    out, n = HF.despike(h, 5.0)
    assert n == 2 and out[10, 10] == 0.0 and out[30, 40] == 30.0
    assert out[20, 24] == 0.0 and out[20, 25] == 30.0  # the step is not a spike
    assert HF.despike(h, 0.0)[1] == 0


def test_measure_counts_and_places_the_worst_defects():
    h = np.zeros((60, 60), np.float32)
    h[20, 30] = 50.0
    m = HF.measure(h, 3.0, 177.0)
    assert m["spikes"] == {"10": 1, "20": 1, "40": 1} and m["notches"]["10"] == 0
    assert m["worst_spikes"][0]["px"] == [30, 20] and m["worst_spikes"][0]["x_m"] == 90.0 and m["worst_spikes"][0]["y_m"] == 117.0
    assert m["steeper_than"]["85"] == 5 and m["max_step_deg"] == pytest.approx(86.6, abs=0.1)


def test_a_bandpass_leaves_out_both_the_facets_and_the_overall_slope():
    y, x = np.mgrid[0:600, 0:600] * 10.0
    slope = (x * 0.2).astype(np.float32)  # coarse: a ramp over the whole window
    hump = (40.0 * np.exp(-(((x - 3000) ** 2 + (y - 3000) ** 2) / (2 * 150.0**2)))).astype(np.float32)  # 300 m wide
    facets = (4.0 * (((x // 20 + y // 20) % 2) - 0.5)).astype(np.float32)  # 20 m checkers
    valid = np.ones(slope.shape, bool)
    s_lo, s_hi = 80.0 / 2 / 10.0, 1200.0 / 2 / 10.0
    bp = RL.band_of(slope + hump + facets, valid, "bandpass", s_lo, s_hi)
    assert bp[300, 300] > 15.0  # the hump survives
    assert abs(bp[300, 200]) < 1.0 and abs(bp[300, 400]) < 1.0  # the ramp does not
    assert np.abs(bp - RL.band_of(slope + hump, valid, "bandpass", s_lo, s_hi)).max() < 1.0  # nor do the checkers
    new = RL.combine(np.zeros_like(bp), bp, "set", "bandpass", s_lo, s_hi)
    assert np.allclose(new, bp)


def test_the_ridge_fades_into_the_coast_instead_of_ending_in_a_wall():
    land = np.zeros((100, 100), np.float32)
    land[:, 40:] = 1.0
    active = np.zeros(land.shape, bool)
    active[:, 30:] = True
    f = RG.coast_fade(land, 10.0, 60.0, active)
    assert f[50, 39] == 0.0 and f[50, 40] < 0.1  # nothing at the coast
    assert f[50, 46] == pytest.approx(1.0, abs=1e-6) and np.all(np.diff(f[50, 40:47]) >= 0)  # full 60 m inland
    assert np.array_equal(RG.coast_fade(land, 10.0, 0.0, active), land)  # 0 = cut off, as before


def test_the_finished_ground_has_no_steps_over_the_cap_and_the_check_says_so(tmp_path):
    pytest.importorskip("shapely")
    from tests.fixtures import C, m, mk

    eng = mk(tmp_path, base=300, rise=0)
    C(eng, "add_layer", type="base", name="Base")
    C(eng, "add_item", layer="Base", list_name="ops", item={"op": "raise", "points": [m(0.4, 0.4), m(0.6, 0.4), m(0.6, 0.6), m(0.4, 0.6)], "space": "m", "value_m": 600.0, "feather_m": 0.0})
    out = C(eng, "check", kinds=["heightfield"])
    assert out["finish_pass"]["spots"] >= 1 and out["finish_pass"]["cells_moved"] > 0
    assert out["max_step_deg"] <= 72.5 and out["steeper_than"]["80"] == 0


def test_strata_cut_benches_at_fixed_heights_and_leave_the_sea_and_locked_cells():
    y, x = np.mgrid[0:100, 0:400]
    h = (x * 0.5 - 20.0).astype(np.float32)  # a plain slope from -20 m to 180 m
    out = HF.strata(h, 0.0, 40.0, 1.0, 0.5)
    assert np.array_equal(out[h <= 0.0], h[h <= 0.0])  # below the sea: nothing
    bench = (out[0, 100:160] - 0.0)  # h 30..60: the lower part of the band 40..80 sits at a bench height
    assert np.unique(np.round(out[0][(h[0] > 41) & (h[0] < 58)], 3)).size == 1 and abs(out[0][(h[0] > 41) & (h[0] < 58)][0] - 40.0) < 1e-3
    assert np.all(np.diff(out[0]) >= -1e-4)  # never runs downhill
    assert np.allclose(HF.strata(h, 0.0, 40.0, 0.0), h) and HF.strata(h, 0.0, 0.0) is h
    fz = np.zeros(h.shape, bool)
    fz[:, 100:140] = True
    assert np.array_equal(HF.strata(h, 0.0, 40.0, 1.0, 0.5, fz)[fz], h[fz])
