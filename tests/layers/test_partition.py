"""v4 phase V3: partitions, per-edge anchors, clip to the island, top and foot outlines.
Needs the engine's dependencies (shapely): run with the project's Python. Written without being able to run shapely in the authoring
environment, so the first run of this file is also the first run of the partition code."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.geom import resolve_shape  # noqa: E402
from ridgelifter.model import ModelError, normalise_layer, default_layer  # noqa: E402
from tests.fixtures import C, EXT, MPP, RES, m, mk  # noqa: E402


def _split(eng, x=0.5):
    """A partition with one north-south border through the island (it runs past both coasts)."""
    C(eng, "add_layer", type="partition", name="Borders")
    C(eng, "add_item", layer="Borders", list_name="lines", item={"points": [m(x, 0.0), m(x, 1.0)], "space": "m"})
    return C(eng, "get_layer", layer="Borders", detail="cells")


def _island_area(eng):
    return resolve_shape(eng.project, eng.project.island()).geom.area


def _zones(eng, cells, **props):
    names = []
    for c in cells["cells"]:
        nm = f"Z_{c['label']}"
        C(eng, "add_layer", type="zone", name=nm, props={"partition": "Borders", "cell": c["label"], **dict(props)})
        names.append(nm)
    return names


def test_one_border_cuts_the_island_in_two_and_the_cells_cover_it(tmp_path):
    eng = mk(tmp_path)
    cells = _split(eng)
    assert len(cells["cells"]) == 2
    assert all(c["label"] for c in cells["cells"])  # every cell got a stored label point
    assert abs(cells["area_sum_km2"] * 1e6 - _island_area(eng)) < 0.01 * _island_area(eng)
    assert cells["orphans"] == []


def test_zones_bound_to_cells_cover_the_island_with_no_gap_or_overlap(tmp_path):  #: partitions
    eng = mk(tmp_path)
    cells = _split(eng)
    names = _zones(eng, cells, op="extrude", height_m=30)
    polys = [resolve_shape(eng.project, eng.project.layer(n)).geom for n in names]
    isl = _island_area(eng)
    assert abs(sum(p.area for p in polys) - isl) < 0.01 * isl
    assert polys[0].intersection(polys[1]).area < 1.0  # they touch along the border only


def test_moving_a_shared_border_moves_both_neighbours(tmp_path):
    eng = mk(tmp_path)
    cells = _split(eng)
    names = _zones(eng, cells, op="extrude", height_m=30)
    before = [resolve_shape(eng.project, eng.project.layer(n)).geom.area for n in names]
    C(eng, "update_item", layer="Borders", path="lines[l1]", value={"points": [m(0.4, 0.0), m(0.4, 1.0)], "space": "m"})
    rss = [resolve_shape(eng.project, eng.project.layer(n)) for n in names]
    now = C(eng, "get_layer", layer="Borders", detail="cells")
    for rs in rss:
        assert rs.geom is not None, f"{rs.problem} | cells now: {[(c['label'], c['point_m'], c['area_km2']) for c in now['cells']]} orphans {now['orphans']} problem {now['problem']} | before: {[(c['label'], c['point_m']) for c in cells['cells']]}"
    after = [rs.geom.area for rs in rss]
    deltas = [a - b for a, b in zip(after, before)]
    assert min(deltas) < -1e5 and max(deltas) > 1e5  # one grew, the other shrank
    assert abs(sum(deltas)) < 0.01 * _island_area(eng)  # the total did not change: no gap, no overlap
    assert "W_PARTITION_ORPHAN" not in [w["code"] for w in eng.warnings()]


def test_cell_label_survives_a_small_border_move(tmp_path):
    eng = mk(tmp_path)
    cells = _split(eng)
    labels = sorted(c["label"] for c in cells["cells"])
    C(eng, "update_item", layer="Borders", path="lines[l1]", value={"points": [m(0.52, 0.0), m(0.52, 1.0)], "space": "m"})
    again = C(eng, "get_layer", layer="Borders", detail="cells")
    assert sorted(c["label"] for c in again["cells"]) == labels


def test_deleting_the_border_orphans_a_cell_and_the_zone_bound_to_it(tmp_path):
    eng = mk(tmp_path)
    cells = _split(eng)
    _zones(eng, cells, op="extrude", height_m=30)
    C(eng, "remove_item", layer="Borders", path="lines[l1]")
    codes = [w["code"] for w in eng.warnings()]
    assert "W_PARTITION_ORPHAN" in codes
    assert "W_ORPHAN_DERIVED" in codes  # the zone bound to the vanished cell


def test_zone_footprint_is_a_cell_only_through_the_tool(tmp_path):
    eng = mk(tmp_path)
    _split(eng)
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="zone", name="Nope", props={"partition": "Borders", "cell": "c99"})
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Borders", path="vertices[0].position", value=[0.1, 0.1], space="norm")  # a partition has no vertex list


def test_auto_anchor_ground_is_continuous_and_the_slope_is_in_the_higher_cell(tmp_path):
    eng = mk(tmp_path)
    cells = _split(eng, 0.5 + 7.0 / EXT)  # not exactly on a pixel column: a pixel centred on the border belongs to neither cell
    by_x = sorted(cells["cells"], key=lambda c: c["point_m"][0])
    west, east = by_x[0]["label"], by_x[1]["label"]
    C(eng, "add_layer", type="zone", name="Low", props={"partition": "Borders", "cell": west, "op": "extrude", "height_mode": "absolute", "height_m": 300, "edges": {"default": {"type": "smooth", "width_m": 300}}})
    C(eng, "add_layer", type="zone", name="High", props={"partition": "Borders", "cell": east, "op": "extrude", "height_mode": "absolute", "height_m": 400, "edges": {"default": {"type": "smooth", "width_m": 300}}})
    assert eng.project.layer("High")["edges"]["anchor"] == "auto"
    h = eng.evaluation().height
    row = int(round((EXT - 0.5 * EXT) / MPP))  # the middle of the map east-west row
    col = int(round(0.5 * EXT / MPP))
    steps = np.abs(np.diff(h[row, col - 12 : col + 13]))
    assert steps.max() < 40.0  # a hard 100 m step would show as ~100 between two cells
    west_side = h[row, col - 2]  # about 50 m west of the border, inside the low cell
    east_side = h[row, col + 2]
    assert abs(west_side - 300.0) < 5.0  # the low cell is flat at its own height right up to the border
    assert 300.0 <= east_side < 395.0  # the slope lies inside the higher cell
    assert abs(h[row, col + 25] - 400.0) < 5.0  # and it has reached the top within the 300 m run


def test_clip_to_island_keeps_a_big_zone_out_of_the_sea(tmp_path):
    eng = mk(tmp_path)
    corner = (int(0.04 * RES), int(0.04 * RES))  # open sea, north-west
    base = eng.evaluation().height[corner]
    C(eng, "add_layer", type="zone", name="Big", points=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], props={"op": "extrude", "height_mode": "absolute", "height_m": 50})
    assert eng.project.layer("Big")["clip_to_island"] is True
    clipped = eng.evaluation().height[corner]
    assert abs(clipped - base) < 0.01
    assert "W_ZONE_PAST_COAST" in [w["code"] for w in eng.warnings()]
    C(eng, "update_layer", layer="Big", changes={"clip_to_island": False})
    assert eng.evaluation().height[corner] > base + 1.0  # not clipped: it builds land into the sea


def test_a_layer_saved_before_v4_is_not_clipped(tmp_path):
    d = default_layer("zone")
    d["name"] = "Old"
    del d["clip_to_island"]
    assert normalise_layer(d)["clip_to_island"] is False  # existing projects build as they did
    d2 = default_layer("zone")
    d2["name"] = "New"
    assert normalise_layer(d2)["clip_to_island"] is True


def test_foot_outline_makes_the_slope_the_band_between_two_outlines(tmp_path):
    eng = mk(tmp_path)
    box = [[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]]
    C(eng, "add_layer", type="zone", name="Mesa", points=box, props={"op": "extrude", "height_mode": "absolute", "height_m": 500, "clip_to_island": False, "edges": {"default": {"type": "linear", "width_m": 100}}})
    C(eng, "update_layer", layer="Mesa", changes={"set_foot": {"derive_distance_m": 400}})
    h = eng.evaluation().height
    row = int(round(EXT * 0.5 / MPP))
    east_edge = int(round(0.55 * EXT / MPP))
    mid = h[row, east_edge + int(200 / MPP)]  # half way across the 400 m band
    far = h[row, east_edge + int(600 / MPP)]  # beyond the foot
    top = h[row, east_edge - 3]
    assert abs(top - 500.0) < 5.0
    assert far < mid < top  # a slope 400 m wide, not the 100 m edge width
    assert 100.0 < top - mid < 450.0
    assert "W_FOOT_INSIDE_TOP" not in [w["code"] for w in eng.warnings()]


def test_foot_that_does_not_enclose_the_top_warns(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Mesa", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"op": "extrude", "height_m": 80, "clip_to_island": False})
    C(eng, "update_layer", layer="Mesa", changes={"set_foot": {"points": [[0.45, 0.45], [0.55, 0.45], [0.55, 0.55], [0.45, 0.55]]}})
    assert "W_FOOT_INSIDE_TOP" in [w["code"] for w in eng.warnings()]


def test_bottom_anchor_slopes_inward(tmp_path):
    eng = mk(tmp_path)
    box = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
    C(eng, "add_layer", type="zone", name="Pad", points=box, props={"op": "extrude", "height_mode": "absolute", "height_m": 400, "clip_to_island": False, "edges": {"default": {"type": "linear", "width_m": 300}}})
    C(eng, "update_layer", layer="Pad", changes={"anchor": {"anchor": "bottom"}})
    h = eng.evaluation().height
    row = int(round(EXT * 0.5 / MPP))
    edge = int(round(0.6 * EXT / MPP))
    outside = h[row, edge + 4]  # 100 m outside: untouched by the zone
    inside_near = h[row, edge - 3]  # 70 m inside: on the slope, below the top
    inside_far = h[row, edge - int(400 / MPP)]  # 400 m inside: on the plateau
    assert outside < 300.0
    assert inside_near < 395.0
    assert abs(inside_far - 400.0) < 5.0


def test_partition_boundary_network_adds_its_links_as_borders(tmp_path):
    from ridgelifter import partition as PT
    from tests.fixtures import _river

    eng = mk(tmp_path)
    C(eng, "add_layer", type="partition", name="Borders")
    _river(eng, partition_boundary=True)
    srcs = PT.source_lines(eng.project, eng.project.layer("Borders"))
    assert len(srcs) == 4 and all(s[0].startswith("net:") for s in srcs)
