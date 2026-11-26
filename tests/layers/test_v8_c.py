"""v8 phase C: the deck layer (slab and mesh), its fit check, its warnings, and roads that meet it."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from PIL import Image

from ridgelifter import field_docs as FD
from ridgelifter.layers import deck as DK
from ridgelifter.kernel import ModelError
from tests.fixtures import C, mk


def ground(eng, x, y):
    mpp, ext = eng.project.world["metres_per_pixel"], eng.project.extent_m
    return float(eng.evaluation().height[int(round((ext - y) / mpp)), int(round(x / mpp))])


def box(cx, cy, hw=300.0, hh=60.0):
    return [[cx - hw, cy - hh], [cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh]]


def deck(eng, name="D", cx=6144.0, cy=6144.0, **props):
    C(eng, "add_layer", type="deck", name=name, space="m", points=box(cx, cy), props={"kind": "bridge", **props})


def codes(eng):
    return sorted({w["code"] for w in eng.warnings() if "DECK" in w["code"]})


def rec(eng, **a):
    return C(eng, "check", kinds=["decks"], args={"decks": a})["decks"][0]


def test_a_deck_clear_of_the_ground_is_quiet_and_reports_its_clearance(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 40, thickness_m=2)
    r = rec(eng)
    assert codes(eng) == [] and r["through"]["cells"] == 0 and r["low"]["cells"] == 0
    assert 30 < r["clearance_min_m"] < 40


def test_ground_through_the_deck_warns_and_names_the_worst_place(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 1, thickness_m=2)
    r = rec(eng)
    assert "W_DECK_GROUND_THROUGH" in codes(eng)
    assert r["through"]["cells"] > 0 and r["through"]["worst_m"] < 0


def test_too_little_room_under_the_deck_warns_low_clearance_only(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 4, thickness_m=1)
    assert codes(eng) == ["W_DECK_LOW_CLEARANCE"]
    C(eng, "update_layer", layer="D", changes={"clearance_min_m": 0.5})
    assert codes(eng) == []


def test_a_gap_where_the_ends_should_meet_the_ground_warns_contact(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 40, thickness_m=2, contact="ends")
    assert "W_DECK_CONTACT" in codes(eng)
    r = rec(eng)
    assert r["contact"]["cells"] > 0 and r["contact"]["state"] == "floating"


def test_a_sloped_top_reads_its_height_at_each_point(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="deck", name="S", space="m", points=[[5844, 6084, 100], [6444, 6084, 112], [6444, 6204, 112], [5844, 6204, 100]], props={"top": "vertices", "thickness_m": 1})
    t0, _ = DK.heights_at_point(eng.project, "S", 5900, 6144)[:2]
    t1, _ = DK.heights_at_point(eng.project, "S", 6400, 6144)[:2]
    assert t0 == pytest.approx(101.12, abs=0.05) and t1 == pytest.approx(111.12, abs=0.05)
    geo = C(eng, "get_layer", layer="S")
    assert geo


def test_a_tilted_flat_top_descends_toward_its_azimuth(tmp_path):
    eng = mk(tmp_path)
    deck(eng, top_m=200, tilt_deg=5, tilt_azimuth_deg=90)  # descends toward the east
    west, _ = DK.heights_at_point(eng.project, "D", 5900, 6144)[:2]
    east, _ = DK.heights_at_point(eng.project, "D", 6390, 6144)[:2]
    assert west > 200 > east and (west - east) == pytest.approx(490 * np.tan(np.radians(5)), rel=0.05)


def test_a_road_end_meets_the_deck_top_within_five_centimetres(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 6, thickness_m=2, clearance_min_m=0)
    C(eng, "add_layer", type="network", name="Rd", space="m", points=[[5900, 6144], [6388, 6144]], props={"kind": "path", "defaults": {"width_m": 60, "max_grade": 0.3}})
    C(eng, "update_item", layer="Rd", path="nodes[n1]", value={"props": {"meets": {"deck": "D"}}})
    C(eng, "update_item", layer="Rd", path="nodes[n2]", value={"props": {"meets": {"deck": "D"}}})
    nd = eng.evaluation().results[eng.project.index_of(eng.project.layer("Rd")["id"])].data["net"]
    assert abs(nd.bed[0] - (h + 6)) < 0.05 and abs(nd.bed[-1] - (h + 6)) < 0.05
    assert "W_PATH_PIN_UNREACHABLE" not in {w["code"] for w in eng.warnings()}


def test_a_road_that_meets_a_missing_deck_warns_and_a_node_off_the_deck_is_said(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="network", name="Rd", space="m", points=[[5844, 6144], [6444, 6144]], props={"kind": "path"})
    C(eng, "update_item", layer="Rd", path="nodes[n1]", value={"props": {"meets": {"deck": "Nope"}}})
    eng.evaluation()
    assert any("Nope" in w["message"] for w in eng.warnings())


def test_the_export_writes_nothing_of_a_deck(tmp_path):
    eng = mk(tmp_path)
    deck(eng, top_m=300, thickness_m=2)
    out = tmp_path / "out"
    C(eng, "export", out_dir=str(out), lines=True)
    names = [p.name for p in out.rglob("*") if p.is_file()]
    assert names and not any("deck" in n.lower() for n in names)
    assert "D" not in json.dumps(json.loads((out / "lines.json").read_text()))


def test_highlight_decks_paints_the_failing_cells(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 1, thickness_m=2)
    plain = C(eng, "render", view="hillshade", region=[5700, 5900, 6600, 6400], space="m", size=400, outlines=False, warnings=False)
    hot = C(eng, "render", view="hillshade", region=[5700, 5900, 6600, 6400], space="m", size=400, outlines=False, warnings=False, highlight="decks")
    a, b = (np.asarray(Image.open(io.BytesIO(r.png))) for r in (plain, hot))
    assert (a != b).any()


def test_a_model_deck_is_placed_and_checked_like_a_slab(tmp_path):
    eng = mk(tmp_path)
    (eng.root / "references").mkdir(exist_ok=True)
    v = [(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0), (-20, -20, 10), (20, -20, 10), (20, 20, 10), (-20, 20, 10)]
    f = [(1, 2, 3), (1, 3, 4), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7), (4, 1, 5), (4, 5, 8)]
    (eng.root / "references" / "box.obj").write_text("".join(f"v {a} {b} {c}\n" for a, b, c in v) + "".join(f"f {a} {b} {c}\n" for a, b, c in f))
    h = ground(eng, 6144, 6144)
    C(eng, "add_layer", type="deck", name="Hut", props={"form": "mesh", "kind": "building", "model": {"path": "references/box.obj"}, "position": [6144, 6144], "base_m": h + 30, "contact": "none"}, space="m")
    r = rec(eng, layer="Hut")
    assert "problem" not in r and r["through"]["cells"] == 0
    C(eng, "update_layer", layer="Hut", changes={"base_m": h - 5})
    assert "W_DECK_GROUND_THROUGH" in codes(eng)
    g = C(eng, "get_layer", layer="Hut")
    assert g


def test_a_model_deck_with_no_file_says_what_is_missing_instead_of_failing(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="deck", name="Hut", props={"form": "mesh", "model": {"path": "references/none.obj"}, "position": [6144, 6144]}, space="m")
    assert "W_DECK_INCOMPLETE" in codes(eng) or "problem" in rec(eng)


def test_the_worked_deck_example_runs(tmp_path):
    for ex in FD.EXAMPLES["deck"]:
        eng = mk(tmp_path)
        for call in ex["calls"]:
            assert C(eng, call["tool"], **call["args"])["ok"], ex["title"]
        eng.evaluation()
        assert rec(eng)["kind"] == "bridge"


def test_a_dry_run_reports_the_deck_warnings_it_would_cause(tmp_path):
    eng = mk(tmp_path)
    e = eng.project.extent_m
    C(eng, "add_layer", type="deck", name="slab", space="m", points=[[0.4 * e, 0.4 * e], [0.6 * e, 0.4 * e], [0.6 * e, 0.6 * e], [0.4 * e, 0.6 * e]], props={"form": "slab", "kind": "platform", "top": "flat", "top_m": 200, "thickness_m": 2})
    d = C(eng, "update_layer", layer="slab", changes={"top_m": 20}, dry_run=True)
    assert [w["code"] for w in d["new_warnings"]] == ["W_DECK_GROUND_THROUGH"]
    assert eng.project.layer("slab")["top_m"] == 200  # a dry run changes nothing


# --- 5.8a item 97: abutments, contact at the top for a road that meets the deck, and which ground a warning names --------------------------------


def synthetic(eng, fn):
    p = eng.project
    mpp, ext, res = p.world["metres_per_pixel"], p.extent_m, p.world["resolution"]
    xs = np.arange(res) * mpp
    ys = ext - np.arange(res) * mpp
    X, Y = np.meshgrid(xs, ys)
    return fn(X, Y)


def test_the_cells_just_past_a_contact_end_are_not_low_clearance(tmp_path):
    eng = mk(tmp_path)
    mpp = eng.project.world["metres_per_pixel"]
    cx, cy, hw = 6144.0, 6144.0, 300.0
    deck(eng, cx=cx, cy=cy, top_m=101.0, thickness_m=1.0, contact="ends", clearance_min_m=3.0)  # the underside is at 100
    ends = lambda X, Y: np.minimum(abs(X - (cx - hw)), abs(X - (cx + hw)))  # noqa: E731
    G = synthetic(eng, lambda X, Y: np.where(ends(X, Y) < 3 * mpp, 99.5, 80.0))  # 0.5 m of room near each end, 20 m under the middle
    r = DK.fit_report(eng.project, G)[0]
    assert r["low"]["cells"] == 0  # the ground climbs to meet the deck there: that is an abutment, not a low bridge
    G2 = synthetic(eng, lambda X, Y: np.where((abs(X - cx) < 3 * mpp) & (abs(Y - cy) < 20), 99.0, 80.0))  # a hump in the middle of the span
    assert DK.fit_report(eng.project, G2)[0]["low"]["cells"] > 0  # real low clearance still counts


def test_a_road_that_meets_the_deck_is_measured_at_the_deck_top(tmp_path):
    eng = mk(tmp_path)
    cx, cy, hw = 6144.0, 6144.0, 300.0
    deck(eng, cx=cx, cy=cy, top_m=100.0, thickness_m=2.0, contact="ends")  # top 100, underside 98
    C(eng, "add_layer", type="network", name="road", space="m", points=[[cx - hw - 200, cy], [cx - hw + 20, cy]], props={"kind": "path"})
    # the road (6 m wide, banks 10 m) is graded up to the TOP at the west end; the rest of both ends is natural ground at the underside
    road_strip = lambda X, Y: (abs(X - (cx - hw)) < 40) & (abs(Y - cy) < 3.0)  # noqa: E731
    near_end = lambda X, Y: np.where(road_strip(X, Y), 100.0, np.where((abs(X - (cx - hw)) < 40) | (abs(X - (cx + hw)) < 40), 98.0, 60.0))  # noqa: E731
    G = synthetic(eng, near_end)
    before = DK.fit_report(eng.project, G)[0]["contact"]
    assert before["cells"] > 0 and before["state"] == "buried"  # without a road, the road's strip reads as buried by the thickness
    C(eng, "update_item", layer="road", path="nodes[n2]", value={"props": {"meets": {"deck": "D"}}})
    assert DK.fit_report(eng.project, G)[0]["contact"]["cells"] == 0  # under the road it is measured at the top; beside it, at the underside
    G2 = synthetic(eng, lambda X, Y: np.where(abs(X - (cx - hw)) < 40, 100.0, np.where(abs(X - (cx + hw)) < 40, 98.0, 60.0)))  # the whole west end raised to the top
    wide = DK.fit_report(eng.project, G2)[0]["contact"]
    assert wide["cells"] > 0 and wide["state"] == "buried"  # well beside the road (past its banks) that is still buried


def test_the_edit_warnings_say_which_ground_they_measured(tmp_path):
    eng = mk(tmp_path)
    h = ground(eng, 6144, 6144)
    deck(eng, top_m=h + 1, thickness_m=2)
    msgs = [w["message"] for w in eng.warnings() if w["code"] == "W_DECK_GROUND_THROUGH"]
    assert msgs and "measured on the composition" in msgs[0] and "finished ground" in msgs[0]


def test_ground_beside_a_road_that_meets_the_deck_is_still_measured_at_the_underside(tmp_path):
    """The decks guide's bridge (2026-11-26): roads meeting both ends must not turn the deck corners beside the road into 'floating' contact."""
    from ridgelifter.engine import Engine
    from ridgelifter.model import new_project

    eng = Engine(tmp_path, new_project(129, 8.0))
    C(eng, "project", action="new", args={"resolution": 129, "metres_per_pixel": 8, "name": "t", "preset": "inland"})
    C(eng, "update_layer", layer="Land", changes={"base_m": 60, "amplitude_m": 2})
    C(eng, "add_layer", type="zone", name="Gully", space="m", points=[[452, -20], [572, -20], [572, 1044], [452, 1044]],
      props={"op": "inset", "height_m": 20, "edges": {"default": {"type": "smooth", "width_m": 40}}})
    C(eng, "add_layer", type="deck", name="Bridge", space="m", points=[[392, 500], [632, 500], [632, 520], [392, 520]],
      props={"form": "slab", "kind": "bridge", "top_m": 62.8, "thickness_m": 1, "clearance_min_m": 2, "contact": "ends"})
    before = C(eng, "check", kinds=["decks"])["decks"][0]["contact"]["cells"]
    C(eng, "add_layer", type="network", name="Roads", space="m", points=[[150, 510], [392, 510]], props={"kind": "path", "defaults": {"width_m": 6, "max_grade": 0.1}})
    C(eng, "add_item", layer="Roads", list_name="nodes", item={"x": 632, "y": 510, "space": "m"})
    C(eng, "add_item", layer="Roads", list_name="nodes", item={"x": 900, "y": 510, "space": "m", "flows_from": "n3"})
    for n in ("n2", "n3"):
        C(eng, "update_item", layer="Roads", path=f"nodes[{n}]", value={"props": {"meets": {"deck": "Bridge"}}})
    r = C(eng, "check", kinds=["decks"])["decks"][0]
    assert r["contact"]["cells"] <= before  # meeting roads never add contact faults at the corners beside them
    assert r["contact"]["cells"] == 0, r["contact"]
