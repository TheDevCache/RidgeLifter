"""v7.2 A2: one shape path and one point path. Every layer type with an outline takes the same outline edits and gives the same result; every list that holds a position takes `position` and the
pair x, y, in the item, in the value and in the path."""

from __future__ import annotations

import numpy as np
import pytest

from ridgelifter.kernel import ModelError
from tests.fixtures import C, EXT, mk

SQUARE = [[0.3, 0.3], [0.5, 0.3], [0.5, 0.5], [0.3, 0.5]]
MOVED = [[0.35, 0.35], [0.55, 0.35], [0.55, 0.55], [0.35, 0.55]]


def metres(pts):
    return [[x * EXT, y * EXT] for x, y in pts]


@pytest.fixture()
def eng(tmp_path):
    e = mk(tmp_path)
    np.save(tmp_path / "g.npy", np.full((65, 65), 0.2, dtype=np.float32))
    C(e, "add_layer", type="mesh", name="Guide", props={"path": "g.npy"})
    C(e, "align", layer="Guide", op="mesh", args={"z_scale": 100.0, "offset": [EXT / 2, EXT / 2], "space": "m", "sea_level_m": 0.0})
    C(e, "add_layer", type="zone", name="zone", points=SQUARE, space="norm", props={"op": "extrude", "height_m": 20})
    C(e, "add_layer", type="paint", name="paint", points=SQUARE, space="norm", props={"surface": "rock"})
    C(e, "add_layer", type="dunes", name="dunes", points=SQUARE, space="norm")
    C(e, "add_layer", type="land", name="land", points=SQUARE, space="norm")
    C(e, "add_layer", type="relief", name="relief", points=SQUARE, space="norm", props={"mesh": "Guide"})
    return e


OUTLINES = ["zone", "paint", "dunes", "land", "relief"]


def shape(eng, name):
    return eng.project.layer(name)["shape"]["points"]


@pytest.mark.parametrize("name", OUTLINES)
def test_the_same_outline_edit_gives_the_same_result_on_every_outline_type(eng, name):
    assert np.allclose(shape(eng, name), metres(SQUARE))
    C(eng, "update_layer", layer=name, changes={"shape_points": MOVED, "shape_space": "norm"})
    assert np.allclose(shape(eng, name), metres(MOVED))
    vid = eng.project.layer(name)["shape"]["vids"][0]
    C(eng, "update_item", layer=name, path=f"vertices[{vid}].position", value=[0.31, 0.32], space="norm")
    assert np.allclose(shape(eng, name)[0], [0.31 * EXT, 0.32 * EXT])
    C(eng, "update_item", layer=name, path=f"vertices[{vid}]", value={"x": 0.32, "y": 0.33, "space": "norm"})
    assert np.allclose(shape(eng, name)[0], [0.32 * EXT, 0.33 * EXT])
    new = C(eng, "add_item", layer=name, list_name="vertices", item={"after": 0, "position": [0.4, 0.31], "space": "norm"})
    assert len(shape(eng, name)) == 5 and np.allclose(shape(eng, name)[1], [0.4 * EXT, 0.31 * EXT])
    C(eng, "remove_item", layer=name, path=f"vertices[{new['id']}]")
    assert len(shape(eng, name)) == 4


@pytest.mark.parametrize("name", OUTLINES)
def test_an_outline_can_be_derived_from_another_layer_on_every_outline_type(eng, name):
    C(eng, "derive_shape", layer=name, op="inset", parents=["zone"], distance_m=20.0) if name != "zone" else None
    if name != "zone":
        assert eng.project.layer(name)["shape"]["kind"] == "derived"


NODE_LISTS = [
    ("network", "nodes", "n2", {}),
    ("ridge", "nodes", "n2", {}),
    ("spots", "points", "s1", {"height_m": 10}),
]


def test_every_list_with_a_position_takes_position_and_x_y_in_the_item_the_value_and_the_path(eng):
    pts = [[0.2, 0.5, 300, 500], [0.8, 0.5, 300, 500]]
    C(eng, "add_layer", type="ridge", name="rg", points=pts, space="norm", props={"flank_relief": False})
    C(eng, "add_layer", type="network", name="net", points=[[0.2, 0.3], [0.5, 0.35], [0.8, 0.3]], space="norm", props={"kind": "river"})
    C(eng, "add_layer", type="spots", name="sp", props={})
    for layer, listname in (("rg", "nodes"), ("net", "nodes")):
        ids = [n["id"] for n in eng.project.layer(layer)[listname]]
        nid = ids[1] if len(ids) > 1 else ids[0]
        C(eng, "update_item", layer=layer, path=f"{listname}[{nid}].position", value=[0.51, 0.52], space="norm")
        n = next(n for n in eng.project.layer(layer)[listname] if n["id"] == nid)
        assert np.allclose([n["x"], n["y"]], [0.51 * EXT, 0.52 * EXT]), layer
        C(eng, "update_item", layer=layer, path=f"{listname}[{nid}]", value={"position": [0.53, 0.54], "space": "norm"})
        n = next(n for n in eng.project.layer(layer)[listname] if n["id"] == nid)
        assert np.allclose([n["x"], n["y"]], [0.53 * EXT, 0.54 * EXT]), layer
        C(eng, "update_item", layer=layer, path=f"{listname}[{nid}]", value={"x": 0.55, "y": 0.56, "space": "norm"})
        n = next(n for n in eng.project.layer(layer)[listname] if n["id"] == nid)
        assert np.allclose([n["x"], n["y"]], [0.55 * EXT, 0.56 * EXT]), layer
        out = C(eng, "add_item", layer=layer, list_name=listname, item={"position": [0.6, 0.7], "space": "norm"})
        assert out
        with pytest.raises(ModelError, match="not both"):
            C(eng, "update_item", layer=layer, path=f"{listname}[{nid}]", value={"position": [0.5, 0.5], "x": 0.4, "space": "norm"})
    C(eng, "add_item", layer="sp", list_name="spots", item={"position": [0.4, 0.4], "height_m": 12, "space": "norm"})
    s = eng.project.layer("sp")["points"][0]
    assert np.allclose([s["x"], s["y"]], [0.4 * EXT, 0.4 * EXT])
    C(eng, "update_item", layer="sp", path=f"spots[{s['id']}].position", value=[0.45, 0.46], space="norm")
    s = eng.project.layer("sp")["points"][0]
    assert np.allclose([s["x"], s["y"]], [0.45 * EXT, 0.46 * EXT])
    C(eng, "add_item", layer="relief", list_name="placements", item={"position": [0.4, 0.4], "space": "norm"})
    pl = eng.project.layer("relief")["placements"][0]
    assert np.allclose([pl["x"], pl["y"]], [0.4 * EXT, 0.4 * EXT])
