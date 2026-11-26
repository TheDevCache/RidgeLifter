"""v7.3 A2: no single layer may need more than 2 GB while it is evaluated at 4033, however many vertices or nodes it has. The first such failure was a (vertices x cells) array in a zone's
vertex heights (a 111-vertex range ran out of memory at 4033); this catches the next one here instead of in a user's export. Slow: it runs in the full suite."""

from __future__ import annotations

import math
import tracemalloc

import pytest

from ridgelifter.compose import LayerCache, evaluate
from ridgelifter.engine import Engine
from ridgelifter.model import Project, new_project
from ridgelifter.preview import at_resolution
from tests.fixtures import C

pytestmark = pytest.mark.slow

LIMIT = 2 * 1024**3
N = 150


def ring(n, cx=0.5, cy=0.5, r=0.3):
    return [[cx + r * (1 + 0.1 * math.sin(7 * i)) * math.cos(2 * math.pi * i / n), cy + r * (1 + 0.1 * math.sin(7 * i)) * math.sin(2 * math.pi * i / n)] for i in range(n)]


def wavy(n):
    return [[0.1 + 0.8 * i / (n - 1), 0.5 + 0.1 * math.sin(i / 9)] for i in range(n)]


def _island(eng, points):
    # a modest coast: the island raster window reaches 4 x shelf_width + 400 m past the map (3.6 km with the default shelf), which on a 4 km map at 1 m cells is a cost of its own (logged in 6.8c), not a per-vertex one
    C(eng, "add_layer", type="island", name="Isle", points=points, space="norm", shape_kind="polygon", props={"coast": {"default": {"shore_ramp_m": 150, "shelf_width_m": 100}}})


def _island_itself(eng):
    _island(eng, ring(N))


def _small_island(eng):
    _island(eng, ring(20))


def _zone(eng):
    _small_island(eng)
    C(eng, "add_layer", type="zone", name="T", points=ring(N, r=0.25), space="norm", props={"op": "extrude", "height_m": 80})


def _land(eng):
    _small_island(eng)
    C(eng, "add_layer", type="land", name="T", points=ring(N, r=0.25), space="norm")


def _paint(eng):
    _small_island(eng)
    C(eng, "add_layer", type="paint", name="T", points=ring(N, r=0.25), space="norm", props={"surface": "rock"})


def _relief(eng):
    _small_island(eng)
    C(eng, "add_layer", type="relief", name="T", points=ring(N, r=0.25), space="norm")


def _dunes(eng):
    _small_island(eng)
    C(eng, "add_layer", type="dunes", name="T", points=ring(N, r=0.25), space="norm", props={"height_m": [8.0, 40.0], "grow_distance_m": 1500.0})


def _ridge(eng):
    _small_island(eng)
    C(eng, "add_layer", type="ridge", name="T", points=wavy(N), space="norm")


def _network(eng):
    _small_island(eng)
    C(eng, "add_layer", type="network", name="T", points=wavy(N), space="norm", props={"kind": "river", "defaults": {"channel_width_m": 30, "depth_m": 4}})


def _line(eng):
    _small_island(eng)
    C(eng, "add_layer", type="line", name="T", points=wavy(N), space="norm", props={"kind": "valley"})


def _hill(eng):
    _small_island(eng)
    C(eng, "add_layer", type="hill", name="T", points=[[0.5, 0.5]], space="norm", props={"radius_m": 600, "height_m": 100})


def _spots(eng):
    _small_island(eng)
    C(eng, "add_layer", type="spots", name="T")
    for i, (x, y) in enumerate(ring(N, r=0.2)):
        C(eng, "add_item", layer="T", list_name="spots", item={"x": x, "y": y, "height_m": 20 + i % 7, "space": "norm"})


def _base(eng):
    _small_island(eng)
    C(eng, "add_layer", type="base", name="T")
    C(eng, "add_item", layer="T", list_name="ops", item={"op": "raise", "points": ring(N, r=0.22), "value_m": 20.0, "space": "norm"})


def _shore(eng):
    _small_island(eng)
    C(eng, "add_layer", type="shore", name="T")
    for i in range(N):
        C(eng, "add_item", layer="T", list_name="segments", item={"from_t": i / N, "to_t": (i + 0.5) / N, "kind": "beach"})


BUILDERS = {"island": _island_itself, "zone": _zone, "land": _land, "paint": _paint, "relief": _relief, "dunes": _dunes, "ridge": _ridge, "network": _network, "line": _line, "hill": _hill, "spots": _spots, "base": _base, "shore": _shore}


@pytest.mark.parametrize("kind", sorted(BUILDERS))
def test_no_layer_type_needs_more_than_2_gb_at_4033(kind, tmp_path):
    small = Engine(tmp_path / "small", new_project(257, 16.0))  # built on a coarse grid (each edit evaluates), then read at 4033 on the same 4 km
    BUILDERS[kind](small)
    fine = at_resolution(small.project, 4033)
    below = Project.from_dict({**fine.to_dict(), "layers": [x for x in fine.to_dict()["layers"] if x["name"] != "T"] if kind != "island" else []})
    cache = LayerCache(budget_bytes=4 * 1024**3)
    evaluate(below, cache)  # the layers under the one measured (the scaffolding island), not counted
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        evaluate(fine, cache, force=False)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < LIMIT, f"{kind}: {peak / 1024**3:.2f} GiB"
