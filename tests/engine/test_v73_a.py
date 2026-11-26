"""v7.3 A1 and A3: the vertex-height field is the same chunked or not, and a first look at a finer grid starts as a job."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import Polygon

from ridgelifter import mvc
from tests.fixtures import C, mk


def test_vertex_heights_in_chunks_are_byte_identical_to_one_piece(monkeypatch):
    rng = np.random.default_rng(2)
    ang = np.sort(rng.uniform(0, 2 * np.pi, 111))
    rad = 3000 + rng.uniform(-600, 600, 111)
    poly = np.c_[5000 + rad * np.cos(ang), 5000 + rad * np.sin(ang)]
    vals = rng.uniform(100, 600, 111)
    xs = np.linspace(0, 10000, 500)
    X, Y = np.meshgrid(xs, xs[::-1])
    inside = shapely.contains_xy(Polygon(poly), X, Y)
    monkeypatch.setattr(mvc, "MAX_CHUNK_BYTES", 10**12)
    whole = mvc.mean_value_field(poly, vals, X, Y, inside)
    monkeypatch.setattr(mvc, "MAX_CHUNK_BYTES", 1024 * 1024)  # many chunks
    chunked = mvc.mean_value_field(poly, vals, X, Y, inside)
    assert whole.tobytes() == chunked.tobytes() and inside.sum() > 50000


def test_the_first_export_grid_read_of_a_small_map_is_a_job(tmp_path):
    eng = mk(tmp_path, res=1009, mpp=4.0)
    eng.evaluation()
    out = C(eng, "render", view="hillshade", region=[0, 0, 800, 800], space="m", resolution="export")
    assert out["job"] and out["estimate_s"] > 15
    C(eng, "job", action="cancel", id=out["job"])  # it would evaluate 16 million cells
    plain = C(eng, "render", view="hillshade", size=256)  # the editing grid is as quick as before: an image, not a job
    assert not isinstance(plain, dict) or "job" not in plain
