"""v7.2 A5: a file outside the project that changes on disk is read again by the next evaluation; project(action="reload") reads them all again."""

from __future__ import annotations

import numpy as np

from tests.fixtures import C, EXT, mk

N = 65


def _write(tmp_path, level: float):
    np.save(tmp_path / "g.npy", np.full((N, N), level, dtype=np.float32))


def _setup(tmp_path):
    eng = mk(tmp_path)
    _write(tmp_path, 0.2)
    C(eng, "add_layer", type="mesh", name="Guide", props={"path": "g.npy"})
    C(eng, "align", layer="Guide", op="mesh", args={"z_scale": 100.0, "offset": [EXT / 2, EXT / 2], "space": "m", "sea_level_m": 0.0})
    C(eng, "add_layer", type="relief", name="Rel", points=[[-0.02, -0.02], [1.02, -0.02], [1.02, 1.02], [-0.02, 1.02]], space="norm", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0})
    return eng


def _mid(eng):
    return float(eng.evaluation().height[eng.project.world["resolution"] // 2, eng.project.world["resolution"] // 2])


def test_an_overwritten_heightmap_is_used_by_the_next_evaluation(tmp_path):
    eng = _setup(tmp_path)
    before = _mid(eng)
    _write(tmp_path, 0.6)  # the same path, different heights; the project did not change
    after = _mid(eng)
    assert after > before + 20.0, (before, after)


def test_reload_reads_the_files_again_and_names_them(tmp_path):
    eng = _setup(tmp_path)
    _mid(eng)
    out = C(eng, "project", action="reload")
    assert out["ok"] and "g.npy" in out["reloaded"]
    assert eng.version > 0
