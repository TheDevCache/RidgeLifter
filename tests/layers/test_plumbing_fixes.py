"""Small fixes: read tools do not wrap results, ridge cache follows rivers, clip to the island, aspect windows, snapping."""

from __future__ import annotations

import sys
from pathlib import Path
import inspect
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from ridgelifter.tools import TOOLS  # noqa: E402
from tests.fixtures import C, m, mk  # noqa: E402


def test_no_read_tool_uses_ok():
    bad = [n for n, s in TOOLS.items() if s.kind in ("read", "image", "file") and not s.kinds and "_ok(" in inspect.getsource(s.fn)]
    assert bad == []


def test_mesh_info_does_not_raise_without_a_mesh_layer_error_type(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):  # no such layer is a ModelError, not a KeyError
        C(eng, "get_layer", layer="nothing", detail="stats")


def test_ridge_cache_follows_a_river_it_reads(tmp_path):
    """B15: a ridge reads the rivers (keep-out corridors); editing the river must change the ridge's result without a forced re-evaluation."""
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="ridge", name="R", points=[[*m(0.3, 0.5), 400, 900], [*m(0.7, 0.5), 400, 900]], space="m", props={"flank_relief": False})
    C(eng, "add_layer", type="network", name="Val", points=[m(0.5, 0.2), m(0.5, 0.8)], space="m", props={"kind": "canyon", "keep_out_m": 600.0, "defaults": {"channel_width_m": 40, "valley_depth_m": 20, "valley_width_m": 200}})
    h1 = eng.evaluation().height.copy()
    C(eng, "update_layer", layer="Val", changes={"keep_out_m": 0.0})
    h2 = eng.evaluation().height.copy()
    from ridgelifter.compose import LayerCache, evaluate

    fresh = evaluate(eng.project, LayerCache()).height
    assert np.array_equal(h2, fresh)
    assert not np.array_equal(h1, h2)


def test_ridge_and_spots_clip_to_the_island_by_default(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    C(eng, "add_layer", type="ridge", name="R", points=[[*m(0.5, 0.5), 300, 600], [*m(0.97, 0.5), 300, 600]], space="m", props={"flank_relief": False})
    assert eng.project.layer("R")["clip_to_island"] is True
    ev = eng.evaluation()
    res = eng.project.world["resolution"]
    c = int(0.985 * (res - 1))
    r = int(0.5 * (res - 1))
    assert ev.height[r, c] <= eng.project.world["sea_level_m"] + 1.0 or ev.height[r, c] < 100  # past the coast: no ridge built into the sea
    C(eng, "update_layer", layer="R", changes={"clip_to_island": False})
    assert eng.evaluation().height.max() >= ev.height.max()


def test_lake_cells_helper_exists_for_the_preview():
    from ridgelifter import finish

    assert callable(finish.lake_cells)


def test_aspect_window_of_360_is_the_whole_circle():
    from ridgelifter.layers import paint

    src = inspect.getsource(paint)
    assert "a1 - a0 < 360.0" in src


def test_snap_endpoint_to_sea_runs(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="Riv", points=[m(0.5, 0.5), m(0.9, 0.5)], space="m", props={"kind": "river"})
    r = C(eng, "edit_graph", layer="Riv", op="snap", node="n2", to="sea", tolerance_m=3000.0)
    assert r is not None
