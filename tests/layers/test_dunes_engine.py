"""v6.1 (5u) layer-level acceptance: the crest tools, ownership, regenerate, the crest profile, locality, determinism, resolution parity.
Needs shapely and the engine (the first run is the first run: written where neither could run)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")

from ridgelifter.compose import LayerCache, evaluate  # noqa: E402
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, MPP, m, mk  # noqa: E402

FOOT = [m(0.02, 0.02), m(0.98, 0.02), m(0.98, 0.98), m(0.02, 0.98)]


def _dunes(eng, name="Dunes", **props):
    base = {"height_m": [8.0, 80.0], "grow_distance_m": 2500.0, "wind_from": 270.0, "upslope_ramp": 0.0}  # the up-slope ramp has its own tests (test_dunes_polish.py); here a random sand body must not move the crest height  # wind from the west: blows east
    base.update(props)
    C(eng, "add_layer", type="dunes", name=name, points=FOOT, space="m", props=base)
    return eng.project.layer(name)


def _flat(tmp_path):
    return mk(tmp_path, base=40, rise=0)


def _field(eng, name="Dunes"):
    ev = eng.evaluation()
    k = eng.project.index_of(eng.project.layer(name)["id"])
    return ev, k, ev.results[k].H_after - ev.results[k - 1].H_after


def _mid(eng):
    """A point well inside the island, in metres."""
    return EXT * 0.5, EXT * 0.5


# --- the sand body alone -------------------------------------------------------------------------------------


def test_with_no_crests_the_layer_is_a_smooth_sand_body(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    assert info["crests"] == 0 and info.get("note")
    ev, k, T = _field(eng)
    assert T.min() >= -1e-4 and T.max() > 3.0
    S = ev.results[k].H_after.astype(np.float64)
    gy, gx = np.gradient(S, MPP)
    assert np.degrees(np.arctan(np.hypot(gx, gy))).max() < 20.0  # no crests: no steep faces


# --- drawing a crest ------------------------------------------------------------------------------------------


def _crest(eng, x=None, h=40.0, ymid=None):
    cx, cy = _mid(eng)
    x = cx if x is None else x
    r = C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[x, cy - 600.0], [x, cy], [x, cy + 600.0]], "heights": [h, h, h], "space": "m"})
    return r["nodes"]


def test_a_traced_crest_reaches_its_height_and_sheds_its_slip_face_downwind(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    ids = _crest(eng, h=45.0)
    prof = C(eng, "sample", at="crest_profile", args={"layer": "Dunes", "crest": ids[1]})["crests"][0]
    mid = len(prof["distance_m"]) // 2
    assert prof["height_above_sand_m"][mid] == pytest.approx(45.0, abs=0.5)
    assert prof["after_m"][mid] - prof["sand_surface_m"][mid] == pytest.approx(45.0, abs=4.0)
    ev, k, T = _field(eng)
    S = ev.results[k].H_after.astype(np.float64)
    cx, cy = _mid(eng)
    r = int(round((EXT - cy) / MPP))
    c = int(round(cx / MPP))
    off = 2  # two cells (48 m): inside the slip face, which is short (about height / tan(slip)), while the windward back is long
    east = S[r, c] - S[r, c + off]  # the lee side: steep
    west = S[r, c] - S[r, c - off]  # the windward back: gentle
    assert east > 2.0 * west > 0


def test_every_slope_stays_within_the_angle_of_repose(tmp_path):
    eng = _flat(tmp_path)
    lay = _dunes(eng)
    _crest(eng, h=60.0)
    ev, k, T = _field(eng)
    S = ev.results[k].H_after.astype(np.float64)
    gy, gx = np.gradient(S, MPP)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    assert slope[T > 0.5].max() <= lay["slip_deg"] + 1.0


def test_a_crest_along_the_wind_has_two_steep_sides(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    cx, cy = _mid(eng)
    C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[cx - 600.0, cy], [cx, cy], [cx + 600.0, cy]], "heights": [40.0, 40.0, 40.0], "space": "m"})  # runs east, with the wind
    ev, k, T = _field(eng)
    S = ev.results[k].H_after.astype(np.float64)
    r = int(round((EXT - cy) / MPP))
    c = int(round(cx / MPP))
    n, s_ = S[r, c] - S[r - 10, c], S[r, c] - S[r + 10, c]
    assert n > 8.0 and s_ > 8.0 and abs(n - s_) < 0.35 * max(n, s_)


def test_an_edit_hands_a_generated_crest_to_you_and_regenerate_keeps_it_byte_for_byte(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    C(eng, "generate", kind="dune_crests", layer="Dunes")
    lay = eng.project.layer("Dunes")
    assert lay["nodes"] and all(n.get("generated") for n in lay["nodes"])
    victim = lay["nodes"][len(lay["nodes"]) // 2]["id"]
    C(eng, "update_item", layer="Dunes", path=f"nodes[{victim}]", value={"height_m": 33.0})
    lay = eng.project.layer("Dunes")
    owned = [n for n in lay["nodes"] if not n.get("generated")]
    assert any(n["id"] == victim for n in owned) and len(owned) >= 2  # the whole crest, not only the node
    mine = {n["id"]: dict(n) for n in owned}
    mylinks = [lk for lk in lay["links"] if lk[0] in mine and lk[1] in mine]
    C(eng, "generate", kind="dune_crests", layer="Dunes", args={"settings": {"seed_offset": 3}})
    lay2 = eng.project.layer("Dunes")
    after = {n["id"]: n for n in lay2["nodes"]}
    assert all(after[i] == mine[i] for i in mine)  # byte-identical
    assert all(lk in lay2["links"] or lk[::-1] in lay2["links"] for lk in mylinks)
    assert sum(1 for n in lay2["nodes"] if n.get("generated")) > 5  # and the rest was replaced


def test_regenerate_without_keep_replaces_everything_and_is_repeatable(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _crest(eng)
    C(eng, "generate", kind="dune_crests", layer="Dunes", args={"keep_edited": False})
    a = eng.project.layer("Dunes")["nodes"]
    assert all(n.get("generated") for n in a)
    C(eng, "generate", kind="dune_crests", layer="Dunes", args={"keep_edited": False})
    b = eng.project.layer("Dunes")["nodes"]
    assert a == b  # deterministic: the same ground, settings and layer give the same crests


def test_generation_is_one_history_entry_and_undoes(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    r = C(eng, "generate", kind="dune_crests", layer="Dunes")
    assert r["changed"] and eng.project.layer("Dunes")["nodes"]
    C(eng, "history", action="undo", id=r["history_id"], force=True)
    assert eng.project.layer("Dunes")["nodes"] == []


def test_the_generator_makes_linked_networks_on_a_real_island(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, supply=0.8)
    C(eng, "generate", kind="dune_crests", layer="Dunes")
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    assert info["crests"] >= 5 and info["junctions"] >= 1
    assert info["linked_share"] is not None and info["linked_share"] >= 0.5
    assert info["generated_nodes"] == info["nodes"]


# --- node and link tools ---------------------------------------------------------------------------------------


def test_node_tools_edit_the_network(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    ids = _crest(eng)
    a, b, c = ids
    n = C(eng, "edit_graph", layer="Dunes", op="split", from_node=a, to_node=b)["node"]
    assert any(lk for lk in eng.project.layer("Dunes")["links"] if set(lk) == {a, n})
    C(eng, "remove_item", layer="Dunes", path=f"nodes[{n}]", bridge=True)  # bridged again
    assert any(set(lk) == {a, b} for lk in eng.project.layer("Dunes")["links"])
    other = C(eng, "add_item", layer="Dunes", list_name="nodes", item={"x": _mid(eng)[0] + 800.0, "y": _mid(eng)[1], "space": "m", "from_node": b, "height_m": 30.0})["node"]
    assert any(set(lk) == {b, other} for lk in eng.project.layer("Dunes")["links"])
    C(eng, "edit_graph", layer="Dunes", op="connect", from_node=other, to_node=c)
    assert any(set(lk) == {other, c} for lk in eng.project.layer("Dunes")["links"])
    C(eng, "edit_graph", layer="Dunes", op="disconnect", from_node=other, to_node=c)
    assert not any(set(lk) == {other, c} for lk in eng.project.layer("Dunes")["links"])
    C(eng, "update_item", layer="Dunes", path=f"nodes[{b}]", value={"slip_deg": 30.0, "brink_m": 6.0, "absolute_m": 140.0})
    nb = next(x for x in eng.project.layer("Dunes")["nodes"] if x["id"] == b)
    assert nb["slip_deg"] == 30.0 and nb["brink_m"] == 6.0 and nb["absolute_m"] == 140.0
    C(eng, "update_item", layer="Dunes", path=f"nodes[{b}]", value={"clear": ["absolute_m", "slip_deg"]})
    nb = next(x for x in eng.project.layer("Dunes")["nodes"] if x["id"] == b)
    assert "absolute_m" not in nb and "slip_deg" not in nb


def test_bad_node_edits_are_refused(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    ids = _crest(eng)
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Dunes", path="nodes[nope]", value={"height_m": 10.0})
    with pytest.raises(ModelError):
        C(eng, "update_item", layer="Dunes", path=f"nodes[{ids[0]}]", value={"slip_deg": 60.0})
    with pytest.raises(ModelError):
        C(eng, "edit_graph", layer="Dunes", op="connect", from_node=ids[0], to_node=ids[0])
    with pytest.raises(ModelError):
        C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[0.0, 0.0]], "space": "m"})


# --- a pinned crest -----------------------------------------------------------------------------------------------


def test_an_absolute_node_pins_the_crest_elevation(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    ids = _crest(eng, h=30.0)
    sea = eng.project.world["sea_level_m"]
    for i in ids:
        C(eng, "update_item", layer="Dunes", path=f"nodes[{i}]", value={"absolute_m": 150.0})
    prof = C(eng, "sample", at="crest_profile", args={"layer": "Dunes", "crest": ids[0]})["crests"][0]
    mid = len(prof["distance_m"]) // 2
    assert prof["crest_m"][mid] + 0.0 == pytest.approx(150.0, abs=1.0)
    assert sea is not None


# --- locality, determinism ---------------------------------------------------------------------------------------


def test_moving_one_crest_node_changes_only_the_ground_near_it(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    cx, cy = _mid(eng)
    ids = _crest(eng, x=cx - 1500.0)
    other = _crest(eng, x=cx + 1500.0)
    before = eng.evaluation().height.copy()
    C(eng, "update_item", layer="Dunes", path=f"nodes[{other[1]}]", value={"x": cx + 1500.0 + 150.0, "y": cy, "space": "m"})
    after = eng.evaluation().height
    diff = np.abs(after - before) > 1e-4
    assert diff.any()
    rr, cc = np.nonzero(diff)
    xs = cc * MPP
    assert xs.min() > cx  # the crest on the other side did not move
    assert ids


def test_the_same_project_gives_the_same_bytes(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    C(eng, "generate", kind="dune_crests", layer="Dunes")
    a = eng.evaluation().height.copy()
    b = evaluate(eng.project, LayerCache()).height
    assert np.array_equal(a, b)


def test_hiding_the_layer_removes_all_of_it(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng)
    _crest(eng)
    on = eng.evaluation().height.copy()
    C(eng, "update_layer", layer="Dunes", changes={"visible": False})
    off = eng.evaluation().height
    assert (on - off).max() > 5.0 and np.abs(off - on).max() > 5.0


# --- the finished surface -------------------------------------------------------------------------------------------


def test_the_finish_keeps_the_crests_crisp_and_painted_as_sand(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, height_m=[20.0, 60.0])
    C(eng, "generate", kind="dune_crests", layer="Dunes")
    fin = eng.finished()
    ev, k, T = _field(eng)
    surf = fin.masks["surface"]
    on = (T > 3.0) & ~fin.water_mask
    assert on.any() and float((surf[on] == 1).mean()) > 0.8
    # crisp: the finished ground along the crests matches the layer's result to within a few metres
    diff = np.abs(fin.height - ev.results[k].H_after)
    assert float(np.percentile(diff[T > 3.0], 95)) < 5.0


# --- warnings ------------------------------------------------------------------------------------------------------------


def test_a_crest_taller_than_its_spacing_allows_is_reported(tmp_path):
    eng = _flat(tmp_path)
    _dunes(eng, max_height_ratio=0.1)
    cx, cy = _mid(eng)
    for x in (cx - 100.0, cx + 100.0):
        C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[x, cy - 600.0], [x, cy], [x, cy + 600.0]], "heights": [60.0, 60.0, 60.0], "space": "m"})
    info = C(eng, "get_layer", layer="Dunes", detail="stats")
    assert info["warnings"] and info["warnings"][0]["code"] == "W_DUNE_TOO_TALL"
    assert C(eng, "check", kinds=["warnings"], args={"warnings": {"code": "W_DUNE_TOO_TALL", "include_info": True}})


# --- resolution parity ------------------------------------------------------------------------------------------------


def test_a_coarser_and_a_finer_resolution_agree_on_the_same_crests(tmp_path):
    (tmp_path / "lo").mkdir()
    (tmp_path / "hi").mkdir()
    from tests.fixtures import RES

    lo = mk(tmp_path / "lo", base=40, rise=0, res=RES, mpp=MPP)
    hi = mk(tmp_path / "hi", base=40, rise=0, res=2 * (RES - 1) + 1, mpp=MPP / 2.0)  # the same extent at twice the resolution
    for e in (lo, hi):
        lay = _dunes(e)
        lay["id"] = "parity"  # layer ids are random, and the sand noise is seeded from the id: two layers with different ids are different sand bodies (this was the whole 12 m difference)
        cx, cy = e.project.extent_m * 0.5, e.project.extent_m * 0.5
        C(e, "add_item", layer="Dunes", list_name="crests", item={"points": [[cx, cy - 800.0], [cx + 100.0, cy], [cx, cy + 800.0]], "heights": [40.0, 40.0, 40.0], "space": "m"})
    a, b = lo.evaluation().height, hi.evaluation().height
    k = (b.shape[0] - 1) // (a.shape[0] - 1)
    assert (b.shape[0] - 1) % (a.shape[0] - 1) == 0
    sub = b[::k, ::k]
    assert sub.shape == a.shape
    # Only the corridor around the crest is compared: the island's own coast is rasterised differently at the two resolutions (a 40 m cliff moves by a cell),
    # which has nothing to do with the dunes (measured 2026-10-05: over the whole map the 90th percentile was 5.8 m, from the coast).
    cx = lo.project.extent_m * 0.5
    cy = cx
    X = np.arange(a.shape[1]) * MPP
    Y = EXT - np.arange(a.shape[0]) * MPP
    corridor = (np.abs(X[None, :] - (cx + 50.0)) < 450.0) & (np.abs(Y[:, None] - cy) < 700.0)
    d = np.abs(sub - a)[corridor]
    assert d.size > 500
    assert float(np.percentile(d, 99)) < 8.0
    assert float(np.percentile(d, 90)) < 3.0
    assert float(d.mean()) < 1.0


def test_a_dune_warning_is_placed_on_the_dune_field_not_at_the_map_centre(tmp_path):  # 5.8a item 98
    eng = _flat(tmp_path)
    _dunes(eng, max_height_ratio=0.1)
    cx, cy = _mid(eng)
    ox = cx * 0.5  # the field sits well west of the middle of the map
    for x in (ox - 100.0, ox + 100.0):
        C(eng, "add_item", layer="Dunes", list_name="crests", item={"points": [[x, cy - 600.0], [x, cy], [x, cy + 600.0]], "heights": [60.0, 60.0, 60.0], "space": "m"})
    hit = next(w for w in eng.warnings() if w["code"] == "W_DUNE_TOO_TALL")
    assert abs(hit["x_m"] - ox) < 250.0 and abs(hit["x_m"] - cx) > 250.0, hit
