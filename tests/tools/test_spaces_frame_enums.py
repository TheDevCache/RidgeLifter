"""v7.1 phase A: positions take `space` in the same call (A2), the render draws its frame (A3), y is north in norm (A4), a wrong enum value is refused with the options (A5)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, new_project
from ridgelifter.tools import call_tool

EXT = 1024.0  # 129 samples x 8 m


@pytest.fixture()
def eng(tmp_path):
    e = Engine(tmp_path, new_project(129, 8.0))
    call_tool(e, "add_layer", {"type": "island", "name": "Isle", "points": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]})
    return e


def C(eng, tool, **a):
    return call_tool(eng, tool, a)


def test_a_hill_centre_in_norm_and_in_metres_lands_in_the_same_place(eng):
    C(eng, "add_layer", type="hill", name="a", points=[[0.3, 0.6]], space="norm")
    C(eng, "add_layer", type="hill", name="b", points=[[0.3 * EXT, 0.6 * EXT]], space="m")
    assert eng.project.layer("a")["center"] == pytest.approx(eng.project.layer("b")["center"])
    assert eng.project.layer("a")["center"] == pytest.approx([0.3 * EXT, 0.6 * EXT])  # y north: 0.6 is the north-ish side


def test_update_layer_takes_space_for_a_position_and_refuses_it_where_nothing_is_a_position(eng):
    C(eng, "add_layer", type="hill", name="h", points=[[0.5, 0.5]])
    C(eng, "update_layer", layer="h", changes={"center": [0.25, 0.75], "space": "norm"})
    assert eng.project.layer("h")["center"] == pytest.approx([0.25 * EXT, 0.75 * EXT])
    C(eng, "update_layer", layer="h", changes={"center": [100.0, 200.0], "space": "m"})
    assert eng.project.layer("h")["center"] == pytest.approx([100.0, 200.0])
    with pytest.raises(ModelError, match="nothing here is a position"):
        C(eng, "update_layer", layer="h", changes={"height_m": 5, "space": "m"})


def test_the_outside_agents_mistake_is_warned_about_and_the_edit_still_goes_in(eng):
    r = C(eng, "add_layer", type="hill", name="mistake", points=[[0.55, 0.45]], space="m")
    assert [w["code"] for w in r["warnings"]] == ["W_TINY_METRES"] and "norm" in r["warnings"][0]["message"]
    assert eng.project.layer("mistake")["center"] == [0.55, 0.45]
    ok = C(eng, "add_layer", type="hill", name="fine", points=[[0.55, 0.45]], space="norm")
    assert "warnings" not in ok
    small = Engine(eng.root, new_project(65, 1.0))  # a 64 m map: tiny coordinates are legitimate
    assert "warnings" not in C(small, "add_layer", type="hill", name="s", points=[[0.5, 1.0]], space="m")


def test_the_frame_is_drawn_and_can_be_turned_off(eng):
    on = C(eng, "render", size=400)
    off = C(eng, "render", size=400, grid=False)
    assert on.info["image_size"] == off.info["image_size"] and on.info["image_extent_m"] == off.info["image_extent_m"]  # the frame never moves the picture
    a = np.asarray(Image.open(io.BytesIO(on.png)).convert("L"), dtype=int)
    b = np.asarray(Image.open(io.BytesIO(off.png)).convert("L"), dtype=int)
    assert (a != b).sum() > 2000
    assert (a[:, 0] >= 200).sum() > 100 and (b[:, 0] >= 200).sum() < (a[:, 0] >= 200).sum()  # the frame's border line is on the edge only when drawn


def test_norm_y_points_north(eng):
    # a hill's centre at norm y 0.9 is near the TOP of the picture, and a probe at norm y 0.9 reads the same place
    C(eng, "add_layer", type="hill", name="n", points=[[0.5, 0.9]], space="norm")
    assert eng.project.layer("n")["center"][1] == pytest.approx(0.9 * EXT)
    pr = C(eng, "sample", at="points", args={"points": [[0.5, 0.9]], "space": "norm"})
    row = pr[0] if isinstance(pr, list) else pr["points"][0]
    assert row["point_m"] == pytest.approx([0.5 * EXT, 0.9 * EXT], abs=1.0) and row["point_norm"] == pytest.approx([0.5, 0.9])


def test_a_wrong_enum_value_is_refused_with_the_allowed_values_and_what_they_mean(eng):
    with pytest.raises(ModelError) as e:
        C(eng, "add_layer", type="zone", name="z", points=[[0.3, 0.3], [0.6, 0.3], [0.6, 0.6]], props={"op": "raise"})
    msg = str(e.value)
    assert "extrude: " in msg and "inset: " in msg and "schema(type='zone', field='op')" in msg
    with pytest.raises(ModelError, match="fills"):
        C(eng, "add_layer", type="zone", name="z", points=[[0.3, 0.3], [0.6, 0.3], [0.6, 0.6]], props={"fill": {"type": "bump"}})
