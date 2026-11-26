"""v7.2 B2: what an edit does not reach is carried over, whatever the cache has room for and whatever the layer's type; dunes are carried over while the edit is
farther than they read. Every result must equal a from-scratch evaluation."""

from __future__ import annotations

import numpy as np

from ridgelifter.compose import LayerCache, evaluate
from tests.fixtures import C, EXT, m, mk


def sq(x, y, s):
    return [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]


def same_as_fresh(e):
    ev = e.evaluation()
    fresh = evaluate(e.project, LayerCache(), verify=False)
    assert np.array_equal(ev.height, fresh.height)
    for a, b in zip(ev.results, fresh.results):
        assert np.array_equal(a.H_after, b.H_after), a.name
        for k, v in a.extras.items():
            assert np.array_equal(v, b.extras[k], equal_nan=True), (a.name, k)
        if a.inside is not None:
            assert np.array_equal(a.inside, b.inside), a.name
        assert a.crop == b.crop, a.name
    return ev


def test_a_layer_nothing_below_has_changed_is_not_computed_again_even_when_the_cache_is_full(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="River", points=[m(0.5, 0.5), m(0.6, 0.62), m(0.62, 0.8)], space="m", props={"kind": "river", "defaults": {"channel_width_m": 40, "depth_m": 4}})
    C(eng, "add_layer", type="zone", name="Z", points=sq(0.2, 0.2, 0.08), space="norm", props={"op": "extrude", "height_m": 30})
    C(eng, "add_layer", type="hill", name="Top", points=[[0.8, 0.3]], space="norm", props={"radius_m": 300, "height_m": 50})
    eng.cache = LayerCache(budget_bytes=1)  # no room: only the most recent result is kept
    eng.evaluation()
    C(eng, "update_layer", layer="Top", changes={"height_m": 60})
    ev = same_as_fresh(eng)
    assert ev.computed == ["Top"], ev.computed  # the island and the river (not local layers) are not recomputed


def _dunes_map(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="zone", name="East", points=[m(0.7, 0.4), m(0.8, 0.4), m(0.8, 0.5), m(0.7, 0.5)], space="m", props={"op": "extrude", "height_m": 30})
    C(eng, "add_layer", type="zone", name="Under", points=[m(0.15, 0.4), m(0.25, 0.4), m(0.25, 0.5), m(0.15, 0.5)], space="m", props={"op": "extrude", "height_m": 20})
    C(eng, "add_layer", type="dunes", name="Dunes", points=[m(0.12, 0.35), m(0.28, 0.35), m(0.28, 0.55), m(0.12, 0.55)], space="m", props={"height_m": [8.0, 40.0], "grow_distance_m": 2500.0, "thin_radius_m": 300.0})
    eng.evaluation()
    return eng


def test_dunes_far_from_an_edit_are_carried_over_and_dunes_near_it_are_not(tmp_path, monkeypatch):
    monkeypatch.setenv("RIDGELIFTER_VERIFY_CACHE", "1")
    eng = _dunes_map(tmp_path)
    C(eng, "update_layer", layer="East", changes={"height_m": 55})
    ev = same_as_fresh(eng)
    assert "Dunes" in ev.reused and "Dunes" not in ev.computed and not ev.verify_failures
    C(eng, "update_layer", layer="Under", changes={"height_m": 35})
    ev = same_as_fresh(eng)
    assert "Dunes" in ev.computed and "Dunes" not in ev.reused and not ev.verify_failures


def test_dunes_follow_a_change_in_what_they_read_besides_the_height(tmp_path, monkeypatch):
    monkeypatch.setenv("RIDGELIFTER_VERIFY_CACHE", "1")
    eng = _dunes_map(tmp_path)
    eng.evaluation()
    isle = eng.project.layer("Isle")
    pts = [list(p) for p in isle["shape"]["points"]]
    pts[0][0] += 0.03 * EXT  # the coast moves a little; the running height right at the dunes may not change, the distance inland does
    C(eng, "update_layer", layer="Isle", changes={"shape_points": pts, "shape_space": "m"})
    ev = same_as_fresh(eng)
    assert not ev.verify_failures
    C(eng, "update_layer", layer="Dunes", changes={"wind_from": 200.0})
    same_as_fresh(eng)


def test_a_series_of_edits_on_a_map_with_dunes_always_equals_a_fresh_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("RIDGELIFTER_VERIFY_CACHE", "1")
    eng = _dunes_map(tmp_path)
    steps = [
        lambda: C(eng, "update_layer", layer="East", changes={"height_m": 70}),
        lambda: C(eng, "update_layer", layer="Under", changes={"height_m": 5}),
        lambda: C(eng, "update_layer", layer="Dunes", changes={"visible": False}),
        lambda: C(eng, "update_layer", layer="Dunes", changes={"visible": True}),
        lambda: C(eng, "add_layer", type="hill", name="Far", points=[[0.9, 0.9]], space="norm", props={"radius_m": 300, "height_m": 40}),
        lambda: C(eng, "update_layer", layer="Far", changes={"height_m": 10}),
        lambda: C(eng, "update_layer", layer="Dunes", changes={"slip_deg": 30.0}),
        lambda: C(eng, "update_layer", layer="East", changes={"height_m": 20}),
    ]
    for step in steps:
        step()
        ev = same_as_fresh(eng)
        assert not ev.verify_failures
