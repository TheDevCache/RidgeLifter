"""v7.2 B1: a local layer an edit does not reach is carried over from the previous evaluation. The result must equal a from-scratch evaluation after every edit, and verify mode must find no difference."""

from __future__ import annotations

import numpy as np
import pytest

from ridgelifter.compose import LayerCache, evaluate
from tests.fixtures import C, mk_core


def sq(x, y, s):
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


@pytest.fixture()
def eng(tmp_path):
    e = mk_core(tmp_path)
    C(e, "add_layer", type="zone", name="A", points=sq(0.2, 0.2, 0.08), space="norm", props={"op": "extrude", "height_m": 30, "edges": {"default": {"type": "smooth", "width_m": 120}}})
    C(e, "add_layer", type="zone", name="B", points=sq(0.6, 0.2, 0.08), space="norm", props={"op": "extrude", "height_m": 40, "edges": {"default": {"type": "cliff", "width_m": 100}}})
    C(e, "add_layer", type="hill", name="H", props={"center": [0.8, 0.3], "radius_m": 300, "height_m": 50}, space="norm")
    C(e, "add_layer", type="zone", name="Over", points=sq(0.19, 0.19, 0.12), space="norm", props={"op": "extrude", "height_m": 10, "combine": "max", "edges": {"default": {"type": "smooth", "width_m": 100}}})
    C(e, "add_layer", type="paint", name="P", points=sq(0.5, 0.5, 0.1), space="norm", props={"surface": "rock"})
    e.evaluation()
    return e


def same_as_fresh(e):
    ev = e.evaluation()
    fresh = evaluate(e.project, LayerCache(), verify=False)
    assert np.array_equal(ev.height, fresh.height)
    for a, b in zip(ev.results, fresh.results):
        assert np.array_equal(a.H_after, b.H_after), a.name
        if a.extras.get("weight") is not None:
            assert np.array_equal(a.extras["weight"], b.extras["weight"])
    return ev


def test_an_edit_to_one_zone_reuses_the_local_layers_it_does_not_reach(eng):
    C(eng, "update_layer", layer="A", changes={"height_m": 60})
    ev = same_as_fresh(eng)
    assert "B" in ev.reused and "H" in ev.reused and "P" in ev.reused
    assert "A" in ev.computed and "Over" in ev.computed and "Over" not in ev.reused  # it overlaps A


def test_a_series_of_edits_always_equals_a_fresh_evaluation(eng, monkeypatch):
    monkeypatch.setenv("RIDGELIFTER_VERIFY_CACHE", "1")
    steps = [
        lambda: C(eng, "update_layer", layer="B", changes={"height_m": 70}),
        lambda: C(eng, "update_layer", layer="A", changes={"shape_points": sq(0.25, 0.25, 0.1), "shape_space": "norm"}),
        lambda: C(eng, "update_layer", layer="H", changes={"visible": False}),
        lambda: C(eng, "update_layer", layer="H", changes={"visible": True}),
        lambda: C(eng, "update_layer", layer="Over", changes={"height_m": 25}),
        lambda: C(eng, "update_layer", layer="Mesa", changes={"height_m": 300}),
        lambda: C(eng, "update_layer", layer="Isle" if False else "Island", changes={"base_height_m": 40}),
        lambda: C(eng, "update_layer", layer="P", changes={"surface": "sand"}),
    ]
    for s in steps:
        s()
        ev = same_as_fresh(eng)
        assert ev.verify_failures == [], ev.verify_failures


def test_undo_and_redo_still_agree(eng):
    C(eng, "update_layer", layer="A", changes={"height_m": 90})
    same_as_fresh(eng)
    hid = C(eng, "history", action="list", limit=1)
    hid = (hid[0] if isinstance(hid, list) else hid["entries"][0])["id"]
    C(eng, "history", action="undo", id=hid)
    same_as_fresh(eng)
