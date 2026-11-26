"""v7.3 phase D: replies that say what happened: the whole-map array as a file when asked, exact cell windows, grouped warnings on a render."""

from __future__ import annotations

import numpy as np
import pytest

from ridgelifter.kernel import ModelError
from tests.fixtures import C, mk


def test_sample_region_file_writes_an_npy_with_row_zero_north(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "sample", at="region", args={"file": True})
    arr = np.load(r["file"])
    assert arr.dtype == np.float32 and list(arr.shape) == r["shape"] == [513, 513]
    assert r["file"].startswith(str(tmp_path / "out" / "samples")) and r["file"].endswith(".npy")
    assert r["pixel_m"] == 24.0 and "heights_m" not in r and "sea level" in r["datum"]
    ev = eng.evaluation().height
    assert np.array_equal(arr, ev.astype(np.float32))  # row 0 is the north edge, as in the evaluation
    assert r["window_max_m"] == pytest.approx(float(arr.max()), abs=0.01)


def test_the_inline_array_stays_the_default(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "sample", at="region", args={"size": 16})
    assert "heights_m" in r and "file" not in r
    assert not (tmp_path / "out" / "samples").exists()


def test_a_window_gives_exact_cells_and_a_bad_window_is_a_clear_error(tmp_path):
    eng = mk(tmp_path)
    h = eng.evaluation().height
    r = C(eng, "sample", at="region", args={"rows": [10, 14], "cols": [20, 26]})
    assert np.allclose(np.array(r["heights_m"]), h[10:14, 20:26], atol=0.006)
    for bad in ({"rows": 5, "cols": [0, 20]}, {"rows": [None, 20]}, {"rows": [0], "cols": [0, 5]}, {"rows": "0,20"}):
        with pytest.raises(ModelError, match=r"\[from, to\)"):
            C(eng, "sample", at="region", args=bad)


def test_a_file_window_is_the_window_and_not_capped(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "sample", at="region", args={"file": True, "rows": [0, 300], "cols": [0, 300]})
    assert np.load(r["file"]).shape == (300, 300)


def test_a_render_groups_its_warnings_as_code_counts(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="Z", points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]], props={"op": "flatten", "height_m": 80.0})
    w = C(eng, "render", view="hillshade", size=64).info["warnings"]
    assert isinstance(w, dict) and w.get("W_FIELD_IGNORED") == 1
