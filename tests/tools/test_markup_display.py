"""v4 phase V1 engine side: markup colour / opacity / eraser / hide-done, change outline, per-call image files."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from ridgelifter.tools import ImageResult  # noqa: E402
from tests.fixtures import C, m, mk  # noqa: E402


def _pen(eng, pts, **kw):
    return C(eng, "markup", action="add", args={"kind": "pen", "points": pts, "space": "m", "purpose": "notes", **kw})  # v5: the eraser only works on notes


def test_markup_stroke_keeps_its_own_colour(tmp_path):
    eng = mk(tmp_path)
    r = _pen(eng, [m(0.3, 0.3), m(0.5, 0.3)], colour="#00ff00", exact_colour=True)
    lay = eng.project.layer(r["layer"])
    assert lay["items"][0]["colour"] == "#00ff00"
    assert lay["colour"] != "#00ff00"  # the layer's own default is unchanged
    with pytest.raises(ModelError):
        _pen(eng, [m(0.3, 0.3), m(0.5, 0.3)], colour="mauve-ish")


def test_markup_layer_opacity_and_flags_validate(tmp_path):
    eng = mk(tmp_path)
    r = _pen(eng, [m(0.3, 0.3), m(0.5, 0.3)])
    C(eng, "update_layer", layer=r["layer"], changes={"opacity": 0.4, "hide_done": True, "in_renders": False})
    lay = eng.project.layer(r["layer"])
    assert (lay["opacity"], lay["hide_done"], lay["in_renders"]) == (0.4, True, False)
    with pytest.raises(ModelError):
        C(eng, "update_layer", layer=r["layer"], changes={"opacity": 2.0})


def test_eraser_splits_a_pen_stroke_in_one_history_entry(tmp_path):
    eng = mk(tmp_path)
    pts = [m(0.30, 0.5), m(0.70, 0.5)]
    r = _pen(eng, pts)
    n_hist = len(eng.history)
    mid = m(0.5, 0.5)
    res = C(eng, "markup", action="erase", args={"points": [mid], "radius_m": 300.0})
    assert len(eng.history) == n_hist + 1
    items = eng.project.layer(r["layer"])["items"]
    assert len(items) == 2  # one stroke became two
    xs = [[p[0] for p in it["points"]] for it in items]
    assert max(xs[0]) < mid[0] and min(xs[1]) > mid[0]
    assert res["split"] >= 1


def test_eraser_removes_whole_areas_only_on_a_click_and_never_touches_pins(tmp_path):  #.4 supersedes the v4 rule
    eng = mk(tmp_path)
    C(eng, "markup", action="add", args={"kind": "pin", "points": [m(0.4, 0.4)], "space": "m", "text": "a", "purpose": "pins"})
    C(eng, "markup", action="add", args={"kind": "polygon", "points": [m(0.2, 0.2), m(0.3, 0.2), m(0.3, 0.3)], "space": "m", "purpose": "notes"})
    C(eng, "markup", action="add", args={"kind": "polygon", "points": [m(0.6, 0.6), m(0.7, 0.6), m(0.7, 0.7)], "space": "m", "purpose": "notes"})
    C(eng, "markup", action="erase", args={"points": [m(0.4, 0.4), m(0.25, 0.23)], "radius_m": 200.0})  # a rub: leaves areas and pins alone
    kinds = sorted(it["kind"] for lay in eng.project.layers if lay["type"] == "markup" for it in lay["items"])
    assert kinds == ["pin", "polygon", "polygon"]
    C(eng, "markup", action="erase", args={"points": [m(0.25, 0.23)], "radius_m": 200.0})  # a click on the first area
    kinds = sorted(it["kind"] for lay in eng.project.layers if lay["type"] == "markup" for it in lay["items"])
    assert kinds == ["pin", "polygon"]
    C(eng, "markup", action="erase", args={"points": [m(0.4, 0.4)], "radius_m": 200.0})  # a click on the pin: pins are not on a notes layer
    assert sum(1 for lay in eng.project.layers if lay["type"] == "markup" for it in lay["items"] if it["kind"] == "pin") == 1


def test_render_markup_modes_differ(tmp_path):
    eng = mk(tmp_path)
    r = _pen(eng, [m(0.2, 0.5), m(0.8, 0.5)])
    it = eng.project.layer(r["layer"])["items"][0]
    C(eng, "markup", action="status", item=it["id"], args={"status": "done"})

    def png(**kw):
        res = C(eng, "render", size=256, grid=False, outlines=False, warnings=False, **kw)
        assert isinstance(res, ImageResult)
        return np.asarray(Image.open(io.BytesIO(res.png)).convert("RGB")).astype(int)

    all_, none, op = png(markup="all"), png(markup="none"), png(markup="open")
    assert np.abs(all_ - none).sum() > 0
    assert np.abs(op - none).sum() == 0  # the only item is done, so 'open' draws nothing
    C(eng, "update_layer", layer=r["layer"], changes={"hide_done": True})
    assert np.abs(png() - none).sum() == 0  # 'follow' respects hide_done
    with pytest.raises(ModelError):
        png(markup="nonsense")


def test_change_outline_after_a_terrain_edit(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.4, 0.4], [0.5, 0.4], [0.5, 0.5], [0.4, 0.5]], props={"op": "extrude", "height_m": 80})
    eng.evaluation()
    C(eng, "update_layer", layer="Z", changes={"height_m": 160})
    png, info = eng.change_outline()
    assert png is not None and info["area_km2"] > 0
    im = np.asarray(Image.open(io.BytesIO(png)))
    assert im.shape[:2] == eng.evaluation().height.shape and im[..., 3].any()
    # a markup edit changes no height: nothing is outlined
    _pen(eng, [m(0.3, 0.3), m(0.5, 0.3)])
    eng.evaluation()
    _pen(eng, [m(0.3, 0.35), m(0.5, 0.35)])
    png2, info2 = eng.change_outline()
    assert png2 is None and info2["area_km2"] == 0.0


def test_every_image_call_writes_its_own_file(tmp_path):
    from fastapi.testclient import TestClient

    from ridgelifter.server import create_app

    eng = mk(tmp_path)
    client = TestClient(create_app(eng, image_dir=tmp_path / "img"), base_url="http://127.0.0.1:8765")
    paths = []
    for _ in range(3):
        r = client.post("/api/tool/render", json={"args": {"size": 128}})
        assert r.status_code == 200, r.text
        paths.append(r.json()["path"])
    assert len(set(paths)) == 3 and all(Path(p).exists() for p in paths)
    assert (tmp_path / "img" / "latest_render.png").exists()
