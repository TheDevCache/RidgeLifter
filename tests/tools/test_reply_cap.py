"""v7.2 A4: a reply over 64 KB comes back as a summary and pages (agent calls); the guide mesh's contours come back as a picture; region samples carry their numbers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ridgelifter import reply_cap
from ridgelifter.kernel import ModelError
from ridgelifter.toolkit import ImageResult
from tests.fixtures import C, EXT, mk

PTS = [[0.1 + 0.8 * (i % 60) / 60, 0.1 + 0.8 * (i // 60) / 60] for i in range(3000)]


def test_a_big_reply_comes_back_as_a_summary_that_says_how_to_get_the_rest(tmp_path):
    eng = mk(tmp_path)
    out = C(eng, "sample", at="points", args={"points": PTS, "space": "norm"})
    assert out["truncated"] is True and out["bytes"] > reply_cap.CAP
    assert out["summary"]["count"] == 3000 and "page=0" in out["how_to_get_the_rest"]
    assert len(json.dumps(out)) < 8000


def test_the_pages_hold_every_item_once_and_each_page_fits(tmp_path):
    eng = mk(tmp_path)
    first = C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, page=0)
    n = first["pages"]
    got = list(first["values"])
    for k in range(1, n):
        pg = C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, page=k)
        got += pg["values"]
    assert len(got) == 3000 and n > 1
    assert all(len(json.dumps(C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, page=k))) <= reply_cap.CAP for k in range(n))
    with pytest.raises(ModelError, match="does not exist"):
        C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, page=n)


def test_a_small_reply_is_left_alone_and_a_bad_page_is_refused(tmp_path):
    eng = mk(tmp_path)
    out = C(eng, "sample", at="points", args={"points": [[0.5, 0.5]], "space": "norm"})
    assert isinstance(out, list) and "truncated" not in str(out)[:40]
    with pytest.raises(ModelError, match="whole number"):
        C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, page="x")


def test_the_editor_gets_the_whole_reply(tmp_path):
    eng = mk(tmp_path)
    out = C(eng, "sample", at="points", args={"points": PTS, "space": "norm"}, _who="user")
    assert isinstance(out, list) and len(out) == 3000


def _mesh(eng, tmp_path):
    n = 129
    y, x = np.mgrid[0:n, 0:n] / (n - 1.0)
    np.save(tmp_path / "g.npy", (0.15 + 0.5 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / 0.05)).astype(np.float32))
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": "g.npy"})
    C(eng, "align", layer="Guide", op="mesh", args={"z_scale": 400.0, "offset": [EXT / 2, EXT / 2], "space": "m", "sea_level_m": 0.0})


def test_the_mesh_contours_come_back_as_a_picture_for_an_agent_and_as_numbers_for_the_editor(tmp_path):
    eng = mk(tmp_path)
    _mesh(eng, tmp_path)
    pic = C(eng, "render", view="mesh_contours", args={"layer": "Guide", "interval_m": 40})
    assert isinstance(pic, ImageResult) and pic.info["levels_m"] and len(pic.png) < 3_000_000
    data = C(eng, "render", view="mesh_contours", args={"layer": "Guide", "interval_m": 40, "data": True})
    assert "levels" in data or data.get("truncated")
    ed = C(eng, "render", view="mesh_contours", args={"layer": "Guide", "interval_m": 40}, _who="user")
    assert isinstance(ed, dict) and ed["levels"]
