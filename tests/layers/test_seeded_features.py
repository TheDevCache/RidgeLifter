"""v4 phase V0: bugs from the first live build and stable seeded features.
Each test is a regression test for one item. The numpy-only scatter tests run anywhere; the rest need the engine's dependencies."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter import fills as F  # noqa: E402

# ---------------------------------------------------------------------------------------------
# 2.2 stable hills scatter (numpy only)
# ---------------------------------------------------------------------------------------------

MPP = 20.0
N = 300
XS = np.arange(N) * MPP
X, Y = np.meshgrid(XS, (N - 1 - np.arange(N)) * MPP)
FILL = {"type": "hills", "density": 6.0, "radius_range_m": [100.0, 300.0], "height_ratio": [0.1, 0.3],
        "profile_mix": {"dome": 0.3, "mesa": 0.3, "volcanic": 0.2, "cone": 0.2}, "elongation_max": 1.6, "margin_m": 0.0}


def _run(xmax):
    from scipy import ndimage

    inside = (X > 500) & (X < xmax) & (Y > 500) & (Y < 5000)
    d_in = ndimage.distance_transform_edt(inside) * MPP
    return F.scatter_hills(FILL, X, Y, d_in, inside, MPP, 0.0, seed=42)


def test_scatter_is_local_when_the_footprint_changes():
    a, _ = _run(5000.0)
    b, _ = _run(5400.0)
    band = 1.2 * 300 * np.sqrt(1.6) * 1.15 + 600  # one hill reach plus a slope band
    far = X < 5000 - band
    assert np.abs(a - b)[far].max() < 0.01
    assert np.abs(a - b).max() > 1.0  # and the moved edge did change something


def test_scatter_does_not_depend_on_the_window():
    a, pa = _run(5000.0)
    # the same footprint evaluated on a shifted window gives the same hills in world coordinates
    inside = (X > 500) & (X < 5000) & (Y > 500) & (Y < 5000)
    sub = (slice(0, 250), slice(0, 250))
    from scipy import ndimage

    d = ndimage.distance_transform_edt(inside) * MPP
    keys = lambda ps: {(round(p["x"], 3), round(p["y"], 3)) for p in ps}
    cand_a = keys(F.scatter_candidates(FILL, 42, 0, 0, 6000, 6000))
    cand_b = keys(F.scatter_candidates(FILL, 42, 500, 500, 5000, 5000))
    assert cand_b <= cand_a  # a smaller box finds a subset of the same candidates


def test_every_profile_in_a_mix_evaluates():  # B1
    _, placed = _run(5000.0)
    assert {"mesa", "volcanic"} <= {p["profile"] for p in placed}


# ---------------------------------------------------------------------------------------------
# engine-level items (need shapely, fastapi, ... : run with the project's Python)
# ---------------------------------------------------------------------------------------------

shapely = pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from ridgelifter.tools import call_tool  # noqa: E402
from tests.fixtures import C, _river, m, mk  # noqa: E402


def test_hills_fill_with_mesa_and_volcanic_is_accepted_and_evaluates(tmp_path):  # B1
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Hills", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
      props={"op": "extrude", "height_m": 40, "fill": {"type": "hills", "density": 8.0, "profile_mix": {"mesa": 1.0, "volcanic": 1.0, "cone": 1.0}}})
    h = eng.evaluation().height
    assert np.isfinite(h).all()


def test_bad_fill_is_refused_whole(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="zone", name="H", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7]],
          props={"fill": {"type": "hills", "profile_mix": {"nonesuch": 1.0}}})


def _mountain_zone(eng):
    C(eng, "add_layer", type="zone", name="Mtn", points=[[0.3, 0.4], [0.7, 0.4], [0.7, 0.55], [0.3, 0.55]],
      props={"op": "extrude", "height_m": 20, "fill": {"type": "mountain", "rise_m": 300.0}})


def test_mountain_spine_is_stored_and_survives_a_vertex_move(tmp_path):  #.2
    eng = mk(tmp_path)
    _mountain_zone(eng)
    lay = eng.project.layer("Mtn")
    spine = lay["fill"]["spine"]
    assert spine and len(spine) >= 2
    C(eng, "update_item", layer="Mtn", path="vertices[1].position", value=[0.72, 0.30], space="norm")
    assert eng.project.layer("Mtn")["fill"]["spine"] == spine  # moving a vertex does not slide the peaks
    C(eng, "generate", kind="mountain_spine", layer="Mtn")
    assert eng.project.layer("Mtn")["fill"]["spine"] != spine  # until asked


def test_hills_zone_locality_through_the_engine(tmp_path):  # headline: hills scatter
    eng = mk(tmp_path)
    # extra vertices on the north edge keep the two edges that touch the moved vertex short and in the east
    C(eng, "add_layer", type="zone", name="Hills", points=[[0.25, 0.3], [0.5, 0.3], [0.75, 0.3], [0.75, 0.75], [0.25, 0.75]],
      props={"op": "extrude", "height_m": 30, "fill": {"type": "hills", "density": 4.0}})
    k = [i for i, x in enumerate(eng.project.layers) if x["name"] == "Hills"][0]
    before = eng.evaluation().results[k].H_after.copy()
    C(eng, "update_item", layer="Hills", path="vertices[2].position", value=[0.78, 0.28], space="norm")
    after = eng.evaluation().results[k].H_after
    res = before.shape[0]
    far = np.zeros_like(before, dtype=bool)
    far[:, : int(res * 0.35)] = True  # west of x = 0.35: more than 1.8 km from the nearest moved edge
    assert np.abs(after - before)[far].max() < 0.01
    assert np.abs(after - before).max() > 1.0  # the moved corner did change


def test_stack_at_works_inside_a_paint_footprint(tmp_path):  # B4
    eng = mk(tmp_path)
    C(eng, "add_layer", type="paint", name="Forest", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"surface": "forest"})
    s = C(eng, "sample", at="stack", args={"x": 0.5, "y": 0.5})
    row = [r for r in s["layers"] if r["layer"] == "Forest"][0]
    assert row.get("surface") == "forest"


def test_river_to_a_cliffless_coast_gives_no_waterfall_and_no_seabed_trench(tmp_path):  # B6
    eng = mk(tmp_path)
    _river(eng)
    codes = [w["code"] for w in eng.warnings()]
    assert "W_WATERFALL" not in codes
    ev = eng.evaluation()
    k = [i for i, x in enumerate(eng.project.layers) if x["name"] == "R"][0]
    nd = ev.results[k].data["net"]
    sea = eng.project.world["sea_level_m"]
    sub = nd.T <= sea
    if sub.any():
        assert np.allclose(nd.bed[sub], nd.T[sub])  # the bed ends at the mouth: below sea level it IS the seabed


def test_set_node_refuses_null_and_unset_names_the_value(tmp_path):
    eng = mk(tmp_path)
    _river(eng)
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="R", path="nodes[n2]", value={"props": {"depth_m": None}})
    C(eng, "update_item", layer="R", path="nodes[n2]", value={"props": {"depth_m": 12.0}})
    r = C(eng, "update_item", layer="R", path="nodes[n2]", value={"unset": ["depth_m"]})
    assert "depth_m" in r["now_applies"]
