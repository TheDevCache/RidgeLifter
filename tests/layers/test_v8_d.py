"""v8 phase D: markup on the 3D render (D1), fine detail up close in the agent's render (D2)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from tests.fixtures import C, mk


def small(tmp_path):
    return mk(tmp_path, res=65, mpp=8.0)  # a 512 m map: a close look at 1 m cells is a 513-cell grid, which fits the memory budget


def pic(r):
    return np.asarray(Image.open(io.BytesIO(r.png)).convert("RGB")).astype(int)


def changed(a, b):
    return int((np.abs(a - b).sum(axis=2) > 60).sum())


def test_a_3d_render_shows_the_markup_and_the_flag_turns_it_off(tmp_path):
    eng = small(tmp_path)
    off0 = pic(C(eng, "render", view="3d", args={"elevation_deg": 60}))
    C(eng, "markup", action="add", args={"kind": "polygon", "points": [[150, 150], [350, 150], [350, 350], [150, 350]], "space": "m", "purpose": "notes"})
    on = pic(C(eng, "render", view="3d", args={"elevation_deg": 60}))
    off = pic(C(eng, "render", view="3d", args={"elevation_deg": 60, "markup": False}))
    assert changed(on, off0) > 500 and changed(off, off0) == 0


def test_a_pin_is_drawn_on_the_3d_render_where_it_stands(tmp_path):
    eng = small(tmp_path)
    base = pic(C(eng, "render", view="3d", args={"elevation_deg": 70}))
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[250, 250]], "space": "m", "text": "look here", "purpose": "pins"})
    on = pic(C(eng, "render", view="3d", args={"elevation_deg": 70}))
    ys, xs = np.nonzero(np.abs(on - base).sum(axis=2) > 60)
    assert len(xs) > 20 and abs(np.median(xs) - on.shape[1] / 2) < on.shape[1] * 0.2


def test_a_close_3d_render_uses_a_window_on_a_fine_grid_and_says_the_cell_size(tmp_path):
    eng = small(tmp_path)
    r = C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.6})
    assert r.info["cell_m"] <= 1.0 and r.info["detail"]["window"] and r.info["window_m"][2] - r.info["window_m"][0] < 1024
    whole = C(eng, "render", view="3d")
    assert whole.info["cell_m"] >= 8.0 and "detail" not in whole.info


def test_a_cell_size_can_be_asked_for_and_a_coarser_one_than_the_grid_changes_nothing(tmp_path):
    eng = small(tmp_path)
    r = C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.6, "cell_m": 2.0})
    assert abs(r.info["cell_m"] - 2.0) < 0.01
    plain = C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.6, "cell_m": 20.0})
    assert "detail" not in plain.info


def test_the_fine_window_shows_more_detail_than_the_map_grid(tmp_path):
    eng = small(tmp_path)
    close = C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.2, "elevation_deg": 40})
    assert close.info["cell_m"] <= 1.0
    base = pic(close)
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[250, 250]], "space": "m", "purpose": "pins"})  # the markup of a window is where it should be
    on = pic(C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.2, "elevation_deg": 40}))
    ys, xs = np.nonzero(np.abs(on - base).sum(axis=2) > 60)
    assert len(xs) > 20 and abs(np.median(xs) - on.shape[1] / 2) < on.shape[1] * 0.15


def test_on_a_map_too_big_for_the_memory_budget_the_finest_grid_that_fits_is_used_and_said(tmp_path, monkeypatch):
    from ridgelifter import preview

    monkeypatch.setattr(preview, "FINE_BUDGET_GB", 0.2)  # about 200 cells a side
    eng = mk(tmp_path, res=65, mpp=8.0)
    r = C(eng, "render", view="3d", args={"target": [250, 250], "space": "m", "distance": 0.6})
    assert 2.0 < r.info["cell_m"] < 4.0 and "memory budget" in r.info["detail"]["note"]
