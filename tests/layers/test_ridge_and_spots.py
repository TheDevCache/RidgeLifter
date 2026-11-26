"""v5 phase W2, engine side: ridges, spot heights.
Written without being able to run shapely in the authoring environment: the first run is the first run."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, RES, m, mk  # noqa: E402


def _h(eng, x, y):
    ev = eng.evaluation()
    c = int(round(x / MPP))
    r = int(round((EXT - y) / MPP))
    return float(ev.height[r, c])


def test_ridge_crest_reaches_node_elevation(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    a, b = m(0.35, 0.5), m(0.65, 0.5)
    C(eng, "add_layer", type="ridge", name="R", points=[[*a, 400, 1200], [*b, 400, 1200]], space="m", props={"flank_relief": False})
    assert _h(eng, EXT * 0.5, a[1]) == pytest.approx(400, abs=15)
    assert _h(eng, EXT * 0.5, a[1] + 1500) == pytest.approx(60, abs=5)  # beyond the foot nothing changes


def test_foot_offset_makes_one_side_steeper(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    a, b = m(0.35, 0.5), m(0.65, 0.5)
    C(eng, "add_layer", type="ridge", name="R", points=[[*a, 400, 1200], [*b, 400, 1200]], space="m", props={"flank_relief": False})
    y0 = a[1]
    sym = (_h(eng, EXT * 0.5, y0 + 400), _h(eng, EXT * 0.5, y0 - 400))
    assert sym[0] == pytest.approx(sym[1], abs=8)
    for n in ("n1", "n2"):  # move both feet north, so the north flank is longer and the south flank shorter
        C(eng, "update_item", layer="R", path=f"nodes[{n}]", value={"bx": a[0] if n == "n1" else b[0], "by": y0 + 300, "space": "m"})
    north, south = _h(eng, EXT * 0.5, y0 + 400), _h(eng, EXT * 0.5, y0 - 400)
    assert north > south


def test_fork_makes_a_saddle(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    a, b = m(0.3, 0.5), m(0.7, 0.5)
    r = C(eng, "add_layer", type="ridge", name="R", points=[[*a, 400, 1000], [*b, 400, 1000]], space="m", props={"flank_relief": False})
    c = m(0.5, 0.3)
    C(eng, "add_item", layer="R", list_name="nodes", item={"x": c[0], "y": c[1], "space": "m", "from_node": "n1", "elevation_m": 300, "width_m": 800})
    lay = eng.project.layer("R")
    assert len(lay["nodes"]) == 3 and len(lay["links"]) == 2
    assert eng.evaluation().height.max() >= 380


def test_spot_height_hard_passes_through_point(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    p = m(0.5, 0.5)
    C(eng, "add_layer", type="spots", name="Spots")
    C(eng, "add_item", layer="Spots", list_name="spots", item={"x": p[0], "y": p[1], "height_m": 250.0, "radius_m": 300.0, "mode": "hard", "space": "m"})
    assert eng.project.layer("Spots")["type"] == "spots"
    assert _h(eng, p[0], p[1]) == pytest.approx(250, abs=3)
    assert _h(eng, p[0] + 1500, p[1]) == pytest.approx(60, abs=3)


def test_spot_soft_moves_halfway(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    p = m(0.5, 0.5)
    C(eng, "add_layer", type="spots", name="Spots")
    C(eng, "add_item", layer="Spots", list_name="spots", item={"x": p[0], "y": p[1], "height_m": 260.0, "radius_m": 300.0, "mode": "soft", "space": "m"})
    assert _h(eng, p[0], p[1]) == pytest.approx(160, abs=6)


def test_node_edits_are_refused_on_a_layer_without_nodes(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Isle", path="nodes[n1]", value={"elevation_m": 10})
    C(eng, "add_layer", type="ridge", name="X", points=[[0.1, 0.1], [0.2, 0.2]])  # elevation and width are optional per point (add_layer's ridge form)


def test_ridge_geometry_and_brief(tmp_path):
    eng = mk(tmp_path)
    a, b = m(0.4, 0.5), m(0.6, 0.5)
    C(eng, "add_layer", type="ridge", name="R", points=[[*a, 300], [*b, 300]], space="m", props={"flank_relief": False})
    g = C(eng, "get_layer", layer="R", detail="geometry")[0]
    assert len(g["crest_lines"]) == 1 and len(g["crest_lines"][0]) == 2
    assert any(x["type"] == "ridge" for x in C(eng, "list_layers"))
