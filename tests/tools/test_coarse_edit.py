"""v7.2 B4: change the grid, keep the map; info says what an evaluation costs and suggests editing coarse."""

from __future__ import annotations

import pytest

from tests.fixtures import C, EXT, mk


def test_changing_resolution_alone_keeps_the_extent(tmp_path):
    e = mk(tmp_path)
    C(e, "project", action="world", args={"changes": {"resolution": 257}})
    w = e.project.world
    assert w["resolution"] == 257 and e.project.extent_m == pytest.approx(EXT)
    assert e.evaluation().height.shape == (257, 257)


def test_giving_metres_per_pixel_changes_the_size_as_before(tmp_path):
    e = mk(tmp_path)
    C(e, "project", action="world", args={"changes": {"resolution": 257, "metres_per_pixel": 10.0}})
    assert e.project.extent_m == pytest.approx(2560.0)


def test_info_reports_the_evaluation_time_and_suggests_coarse_editing_on_a_big_slow_grid(tmp_path):
    e = mk(tmp_path)
    e.evaluation()
    from ridgelifter import project_ops as PO

    info = PO.project_info(e)
    assert info["last_evaluation_s"] is not None and "suggestion" not in info
    e.project.world["resolution"] = 2049
    e.eval_estimate_s = 30.0
    from ridgelifter import project_ops as PO

    assert "1025" in PO.project_info(e)["suggestion"]
