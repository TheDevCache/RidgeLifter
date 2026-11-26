"""v8 A1: a dry run (and the lock / agent-limit guard that uses the same copy) measures the REAL map: the copy reads the real data folder, so a Relief layer on a
file-backed guide does not vanish from it (the design notes item 95). The copy writes nothing."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("shapely")

from tests.fixtures import C, m, mk  # noqa: E402
from tests.layers.test_relief import _bumps, _mask, _mesh  # noqa: E402

SMALL = [[0.78, 0.78], [0.84, 0.78], [0.84, 0.84], [0.78, 0.84]]  # a small zone far from the relief, inside the island's bounding box
ZONE = {"op": "extrude", "height_m": 30, "edges": {"default": {"type": "smooth", "width_m": 100}}}


def _map(tmp_path):
    eng = mk(tmp_path, base=60, rise=0)
    _mesh(eng, C, _bumps)
    C(eng, "add_layer", type="relief", name="Rel", points=_mask(m), space="m", props={"mesh": "Guide", "band": "full", "mode": "set", "feather_m": 0.0, "clip_to_island": False})
    return eng


def test_a_dry_run_of_a_small_zone_reports_only_its_own_footprint(tmp_path):
    eng = _map(tmp_path)
    before = eng.project.to_dict()
    r = C(eng, "add_layer", dry_run=True, type="zone", name="Small", points=SMALL, space="norm", props=ZONE)
    assert eng.project.to_dict() == before
    foot_km2 = (0.06 * eng.project.extent_m + 2 * 100.0) ** 2 / 1e6  # the zone plus its edge width on every side
    assert r["changed_area_km2"] <= foot_km2 * 1.5, r
    assert r["max_change_m"] <= 31.0, r  # not the hundred metres the relief's heights would show if they vanished from the copy


def test_the_guard_does_not_refuse_an_edit_away_from_a_locked_relief(tmp_path):
    eng = _map(tmp_path)
    C(eng, "lock", action="add", _who="user", points=[[0.35, 0.35], [0.65, 0.35], [0.65, 0.65], [0.35, 0.65]], space="norm", name="Relief")
    r = C(eng, "add_layer", type="zone", name="Small", points=SMALL, space="norm", props=ZONE, _who="agent")
    assert r.get("ok", True) is not False and "pending" not in r and eng.project.layer("Small")


def test_the_scratch_copy_reads_the_real_folder_and_writes_nothing(tmp_path):
    from ridgelifter.dispatch import _scratch_engine

    eng = _map(tmp_path)
    s = _scratch_engine(eng)
    assert s.root == eng.root and s.ephemeral
    before = sorted(p.name for p in tmp_path.rglob("*"))
    with s.batch("x"):
        C(s, "add_layer", type="zone", name="Small", points=SMALL, space="norm", props=ZONE)
    s.evaluation()
    assert sorted(p.name for p in tmp_path.rglob("*")) == before  # no autosave, history, session or snapshot file in the real folder
    assert not s.workdir.exists() or not any(s.workdir.iterdir())
    assert np.array_equal(s.evaluation().height[:5, :5], eng.evaluation().height[:5, :5])


def test_the_dry_run_says_what_it_compared_and_counts_only_real_changes(tmp_path):
    eng = _map(tmp_path)
    r = C(eng, "batch", dry_run=True, ops=[{"tool": "add_layer", "args": {"type": "zone", "name": "Small", "points": SMALL, "space": "norm", "props": ZONE}}])
    assert r["compared"] == "composition"
    assert r["threshold_m"] == 0.1
