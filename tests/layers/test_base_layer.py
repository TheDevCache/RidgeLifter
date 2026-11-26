"""v7 phase C: the Base layer (area operations on a coarse grid) and compensate."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402

SQ = [m(0.4, 0.4), m(0.6, 0.4), m(0.6, 0.6), m(0.4, 0.6)]


def _base(tmp_path, ground=300):
    eng = mk(tmp_path, base=ground, rise=0)
    C(eng, "add_layer", type="base", name="Base")
    return eng


def _change(eng, name="Base"):
    ev = eng.evaluation()
    k = eng.project.index_of(eng.project.layer(name)["id"])
    return ev.results[k].H_after - ev.results[k - 1].H_after, ev.results[k]


def _op(eng, op, **kw):
    return C(eng, "add_item", layer="Base", list_name="ops", item={"op": op, "points": SQ, "space": "m", "feather_m": 100.0, **kw})


def test_an_empty_base_changes_nothing_and_says_so(tmp_path):
    eng = _base(tmp_path)
    d, r = _change(eng)
    assert not d.any() and r.info["note"]


def test_raise_and_lower_shape_the_ground_over_a_feathered_area(tmp_path):
    eng = _base(tmp_path)
    _op(eng, "raise", value_m=20.0)
    d, r = _change(eng)
    c = int(EXT * 0.5 / MPP)
    assert d[c, c] == pytest.approx(20.0, abs=0.5) and d[:5, :5].max() == 0.0
    row = d[c, :]
    i0, i1 = int(EXT * 0.4 / MPP), c
    assert np.all(np.diff(row[i0 - 8:i1 + 1]) >= -1e-4)  # rises from the feathered edge to the middle
    assert row[i0 - 8] < 1.0 and r.info["max_raise_m"] == pytest.approx(20.0, abs=0.5)
    C(eng, "remove_item", layer="Base", path="ops[o1]")
    _op(eng, "lower", value_m=15.0)
    d, _ = _change(eng)
    assert d[c, c] == pytest.approx(-15.0, abs=0.5)


def test_flatten_moves_the_area_toward_a_height_and_smooth_evens_it(tmp_path):
    eng = mk(tmp_path, base=100, rise=60)  # a dome
    C(eng, "add_layer", type="base", name="Base")
    _op(eng, "flatten", height_m=120.0, feather_m=50.0)
    ev = eng.evaluation()
    k = eng.project.index_of(eng.project.layer("Base")["id"])
    sea = eng.project.world["sea_level_m"]
    c = int(EXT * 0.5 / MPP)
    assert float(ev.results[k].H_after[c, c]) == pytest.approx(sea + 120.0, abs=2.0)
    C(eng, "remove_item", layer="Base", path="ops[o1]")
    small = [m(0.47, 0.47), m(0.53, 0.47), m(0.53, 0.53), m(0.47, 0.53)]
    C(eng, "add_item", layer="Base", list_name="ops", item={"op": "raise", "points": small, "space": "m", "value_m": 40.0, "feather_m": 0.0})
    step = np.abs(np.gradient(_change(eng)[0])).max()
    C(eng, "add_item", layer="Base", list_name="ops", item={"op": "smooth", "points": SQ, "space": "m", "radius_m": 300.0, "feather_m": 100.0})
    d, _ = _change(eng)
    assert np.abs(np.gradient(d)).max() < 0.8 * step  # the sharp step is rounded off


def test_operations_replay_and_removing_one_restores_the_ground(tmp_path):
    eng = _base(tmp_path)
    before = eng.evaluation().height.copy()
    _op(eng, "raise", value_m=10.0)
    C(eng, "update_layer", layer="Base", changes={"ops": [dict(eng.project.layer("Base")["ops"][0], enabled=False)]})
    assert np.array_equal(eng.evaluation().height, before)
    C(eng, "remove_item", layer="Base", path="ops[o1]")
    assert np.array_equal(eng.evaluation().height, before)


def test_bad_operations_are_refused_and_keep_nothing(tmp_path):
    eng = _base(tmp_path)
    for bad in ({"op": "raise", "value_m": 5.0}, {"op": "dig", "points": SQ, "space": "m"}, {"op": "raise", "points": SQ[:2], "space": "m", "value_m": 5.0}, {"op": "raise", "points": SQ, "space": "m", "value_m": -4.0}):
        with pytest.raises(ModelError):
            C(eng, "add_item", layer="Base", list_name="ops", item=bad)
    assert eng.project.layer("Base")["ops"] == []


def test_an_operation_can_copy_the_outline_of_another_layer(tmp_path):
    eng = _base(tmp_path)
    C(eng, "add_layer", type="zone", name="Pad", points=SQ, space="m", props={"op": "mask_only"})
    r = C(eng, "add_item", layer="Base", list_name="ops", item={"op": "raise", "from_layer": "Pad", "value_m": 8.0})
    assert r["ok"] and len(eng.project.layer("Base")["ops"][0]["shape"]["points"]) == 4


def test_compensate_cancels_a_layers_local_mean_and_replaces_itself(tmp_path):
    eng = _base(tmp_path)
    C(eng, "add_layer", type="dunes", name="Dunes", points=[m(0.3, 0.3), m(0.7, 0.3), m(0.7, 0.7), m(0.3, 0.7)], space="m", props={"height_m": [8.0, 60.0], "grow_distance_m": 2500.0, "wind_from": 270.0})
    cx = EXT * 0.5
    C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[cx, EXT * 0.4], [cx, EXT * 0.6]], "heights": [40.0, 40.0], "space": "m"})
    ev = eng.evaluation()
    kd = eng.project.index_of(eng.project.layer("Dunes")["id"])
    own = ev.results[kd].H_after - ev.results[kd - 1].H_after
    sup = own > 1.0
    r = C(eng, "generate", kind="compensate", layer="Dunes", args={"smooth_m": 300.0, "taper_m": 150.0})
    assert r["ok"] and r["max_lowered_m"] > 5.0 and r["replaced"] == 0
    ev = eng.evaluation()
    net = ev.results[kd].H_after - ev.results[0].H_after
    assert abs(float(net[sup].mean())) < 0.25 * float(own[sup].mean())
    assert C(eng, "generate", kind="compensate", layer="Dunes", args={"smooth_m": 300.0})["replaced"] == 1
    assert sum(1 for o in eng.project.layer("Base")["ops"] if o["op"] == "field") == 1


def test_compensate_needs_a_base_layer_below(tmp_path):
    eng = mk(tmp_path, base=300, rise=0)
    C(eng, "add_layer", type="dunes", name="Dunes", points=SQ, space="m", props={"height_m": [8.0, 60.0], "grow_distance_m": 2500.0})
    with pytest.raises(ModelError):
        C(eng, "generate", kind="compensate", layer="Dunes", args={})
    C(eng, "add_layer", type="base", name="Base")  # on top: above the dunes
    with pytest.raises(ModelError):
        C(eng, "generate", kind="compensate", layer="Dunes", args={"base": "Base"})
