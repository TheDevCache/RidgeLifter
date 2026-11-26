"""Hill layer: profiles, footprint, height modes, asymmetry, validation."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import fills as F
from ridgelifter.model import ModelError, normalise_layer
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402


@pytest.mark.parametrize("prof", ["cone", "dome", "gaussian", "mesa", "volcanic", "drumlin"])
def test_hill_profiles_peak_and_foot(prof):
    r = np.array([0.0, 0.5, 1.0, 1.5])
    from ridgelifter.model import normalise_hill_profile

    f = F.hill_profile(normalise_hill_profile({"type": prof}, "p."), r, 400.0, 100.0)
    assert f[2] == pytest.approx(0.0, abs=1e-3)  # the foot is at r = 1
    assert f[3] == 0.0  # nothing outside
    assert f[0] >= f[1] - 1e-6  # monotone enough: the centre is not below the half radius (volcanic has a crater, so allow equality margin)
    assert 0.0 <= f.min() and f.max() <= 1.0 + 1e-6


def test_hill_footprint_is_exactly_the_ellipse_and_apex_height_holds(tmp_path):
    eng = mk(tmp_path, rise=0)
    C(eng, "add_layer", type="hill", name="H", points=[m(0.5, 0.5)], space="m", props={"radius_m": 600, "height_m": 100, "height_mode": "relative", "profile": {"type": "cone"}, "elongation": 2.0, "rotation_deg": 90})
    ev = eng.evaluation()
    res = ev.results[1]
    lay = eng.project.layer("H")
    base_h = ev.results[0].H_after
    delta = ev.height - base_h
    assert delta.max() == pytest.approx(100.0, abs=6.0)  # peak = height above the ground at the centre (grid sampling tolerance)
    ys, xs = np.nonzero(delta > 1e-3)
    wx = xs * MPP
    # long axis east-west (rotation 90 deg), elongation 2 at the same AREA as a circle of radius_m: 600*sqrt(2) along x, 600/sqrt(2) along y
    assert (wx.max() - wx.min()) / 2 == pytest.approx(600 * 2**0.5, abs=2 * MPP)
    assert (ys.max() - ys.min()) / 2 * MPP == pytest.approx(600 / 2**0.5, abs=2 * MPP)


def test_hill_absolute_height_mode_sets_the_summit_above_sea(tmp_path):
    eng = mk(tmp_path, rise=0)
    C(eng, "add_layer", type="hill", name="H", points=[m(0.5, 0.5)], space="m", props={"radius_m": 700, "height_m": 300, "height_mode": "absolute", "profile": {"type": "dome"}})
    assert eng.evaluation().height.max() == pytest.approx(300.0, abs=8.0)


def test_hill_asymmetry_moves_the_peak_toward_the_long_end(tmp_path):
    eng = mk(tmp_path, rise=0)
    C(eng, "add_layer", type="hill", name="H", points=[m(0.5, 0.5)], space="m", props={"radius_m": 800, "height_m": 100, "profile": {"type": "dome"}, "elongation": 2.0, "rotation_deg": 90, "asymmetry": 0.6})
    ev = eng.evaluation()
    d = ev.height - ev.results[0].H_after
    r0, c0 = np.unravel_index(np.argmax(d), d.shape)
    assert abs(c0 * MPP - EXT / 2) > 100  # the peak is off the centre along the long axis
    assert abs(r0 * MPP - EXT / 2) < 2 * MPP  # and still on the axis


def test_hill_validation():
    with pytest.raises(ModelError):
        normalise_layer({"type": "hill", "name": "x", "profile": {"type": "pyramid"}})
    with pytest.raises(ModelError):
        normalise_layer({"type": "hill", "name": "x", "radius_m": -5})
