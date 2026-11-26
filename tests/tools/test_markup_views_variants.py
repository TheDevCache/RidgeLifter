"""v3 phase P4 engine tests: saved views, markup and the proposal round trip, pins (and the v2 import), variants sharing the cache,
compare, the heightfield endpoint. Headless; small grids."""

from __future__ import annotations

import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine, acting_as
from ridgelifter.model import ModelError, Project, new_project
from ridgelifter.tools import TOOLS, ImageResult, call_tool

ISLAND = [[0.1, 0.3], [0.3, 0.1], [0.7, 0.1], [0.92, 0.35], [0.85, 0.8], [0.5, 0.92], [0.15, 0.75]]
RES, MPP = 257, 48.0
EXT = (RES - 1) * MPP


def C(eng, _tool, **a):
    return call_tool(eng, _tool, a)


def mk(tmp_path) -> Engine:
    eng = Engine(tmp_path, new_project(RES, MPP))
    C(eng, "add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": 60, "fill": {"type": "dome", "rise_m": 100}})
    C(eng, "add_layer", type="zone", name="mesa", points=[[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]], props={"op": "extrude", "height_m": 120, "height_mode": "relative"})
    return eng


def png_ok(png: bytes, min_std=3.0):
    im = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(float)
    assert im.std() > min_std
    return im


# -- views -----------------------------------------------------------------------------------


def test_save_view_2d_and_3d_roundtrip_and_replace(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "views", action="save", name="north coast", args={"kind": "2d", "view": "height", "region": [0.3, 0.0, 0.7, 0.4], "overlays": {"grid": False}})
    assert r["ok"] and not r["replaced"]
    C(eng, "views", action="save", name="overview 3d", args={"kind": "3d", "azimuth_deg": 225, "elevation_deg": 40, "distance": 0.8, "vert_exag": 2.0, "colour": "height"})
    vs = C(eng, "views")
    assert [v["name"] for v in vs] == ["north coast", "overview 3d"]
    v2 = vs[0]
    assert v2["region_m"] == pytest.approx([0.3 * EXT, 0.0, 0.7 * EXT, 0.4 * EXT])  # norm and metres both have y north (v7.1 A4)
    assert vs[1]["camera"] == {"azimuth_deg": 225.0, "elevation_deg": 40.0, "distance": 0.8, "vert_exag": 2.0}
    r2 = C(eng, "views", action="save", name="north coast", args={"view": "surface"})
    assert r2["replaced"] and len(C(eng, "views")) == 2 and C(eng, "views")[0]["id"] == v2["id"]
    # persisted with the document
    p = tmp_path / "x.rl.json"
    eng.project.save(p)
    assert [v["name"] for v in Project.load(p).views] == ["north coast", "overview 3d"]


def test_view_validation(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="")
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="x", args={"kind": "4d"})
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="x", args={"kind": "3d", "elevation_deg": 2})
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="x", args={"overlays": {"bogus": True}})
    with pytest.raises(ModelError):
        C(eng, "views", action="save", name="x", args={"layers": ["nope"]})


def test_render_view_applies_visible_layers_and_overlays(tmp_path):
    eng = mk(tmp_path)
    C(eng, "views", action="save", name="all", args={"view": "height", "overlays": {"outlines": False, "grid": False}})
    ids = [lay["id"] for lay in eng.project.layers if lay["name"] == "Isle"]
    C(eng, "views", action="save", name="no mesa", args={"view": "height", "layers": ["Isle"], "overlays": {"outlines": False, "grid": False}})
    a = call_tool(eng, "render", {"view": "saved:all", "size": 400})
    b = call_tool(eng, "render", {"view": "saved:no mesa", "size": 400})
    assert isinstance(a, ImageResult) and isinstance(b, ImageResult)
    ia, ib = png_ok(a.png), png_ok(b.png)
    assert np.abs(ia - ib).max() > 20  # the mesa is missing in one
    # the document itself is untouched by rendering a view
    assert all(lay["visible"] for lay in eng.project.layers)
    assert eng.project.views[1]["layers"] == ids
    v = call_tool(eng, "render", {"view": "saved:all", "size": 400})
    assert v.png == a.png  # deterministic


def test_render_3d_view_matches_render_3d_tool(tmp_path):
    eng = mk(tmp_path)
    C(eng, "views", action="save", name="cam", args={"kind": "3d", "azimuth_deg": 200, "elevation_deg": 30, "distance": 0.9, "vert_exag": 2.0})
    a = call_tool(eng, "render", {"view": "saved:cam", "size": 320})
    b = call_tool(eng, "render", {"view": "3d", "size": 320, "args": {"azimuth_deg": 200, "elevation_deg": 30, "distance": 0.9, "vert_exag": 2.0}})
    assert a.png == b.png


def test_view_undo(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "views", action="save", name="v")
    C(eng, "history", action="undo", id=r["history_id"])
    assert C(eng, "views") == []
    r = C(eng, "views", action="save", name="v")
    C(eng, "views", action="delete", name="v")
    assert C(eng, "views") == []
    with pytest.raises(ModelError):
        C(eng, "views", action="delete", name="v")


# -- markup: the proposal round trip -------------------------------------------------------------


def test_person_markup_agent_reads_acts_and_closes(tmp_path):
    eng = mk(tmp_path)
    with acting_as("user"):
        r = C(eng, "markup", action="add", args={"kind": "polygon", "points": [[0.2, 0.55], [0.35, 0.55], [0.35, 0.7], [0.2, 0.7]], "text": "make this a plateau", "props": {"height_m": 90}})
        C(eng, "markup", action="add", args={"kind": "arrow", "points": [[0.6, 0.2], [0.7, 0.3]], "text": "river goes here"})
        C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.5, 0.5]], "text": "why so flat?", "purpose": "pins"})
    assert r["layer"] == "Notes"
    open_items = C(eng, "markup", action="list", args={"status": "open"})
    assert {i["kind"] for i in open_items} == {"polygon", "arrow", "pin"}
    assert all(i["author"] == "user" for i in open_items)
    poly = next(i for i in open_items if i["kind"] == "polygon")
    assert poly["points"][0] == pytest.approx([0.2, 0.55], abs=1e-6)  # round trips through world metres
    before = eng.evaluation().height.copy()
    # the agent turns the stroke into a real layer and closes it with a reply
    out = C(eng, "markup", action="build", item=poly["id"], args={"type": "zone", "name": "west plateau", "props": {"op": "extrude", "height_mode": "relative"}})
    assert out["layer"] == "west plateau"
    z = eng.project.layer("west plateau")
    assert z["type"] == "zone" and z["height_m"] == 90 and len(z["shape"]["points"]) == 4
    assert not np.array_equal(before, eng.evaluation().height)  # the terrain changed because of a layer, not the markup
    it = [i for i in C(eng, "markup", action="list", args={"compact": False}) if i["id"] == poly["id"]][0]
    assert it["status"] == "done" and "west plateau" in it["reply"] and it["thread"][-1]["who"] == "agent"
    # the others are still open; answer one
    arrow = next(i for i in open_items if i["kind"] == "arrow")
    C(eng, "markup", action="status", item=arrow["id"], args={"status": "acknowledged", "reply": "will route the river from the mesa"})
    assert [i["status"] for i in C(eng, "markup", action="list", args={"layer": "Notes"})] == ["done", "acknowledged"]
    assert len(C(eng, "markup", action="list", args={"status": "open"})) == 1


def test_markup_never_changes_the_terrain_and_is_cached_out(tmp_path):
    eng = mk(tmp_path)
    h = eng.evaluation().height.copy()
    k = list(eng.evaluation().keys)
    C(eng, "markup", action="add", args={"kind": "line", "points": [[0.1, 0.1], [0.9, 0.9]], "text": "x"})
    ev = eng.evaluation()
    assert np.array_equal(h, ev.height) and set(ev.computed) <= {"Proposals (agent)"}  # only the pass-through itself; no terrain layer recomputed
    assert ev.seconds < 0.05
    assert [lay["type"] for lay in eng.project.layers][-1] == "markup"


def test_agent_markup_defaults_to_proposal_layer(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "markup", action="add", args={"kind": "arrow", "points": [[0.5, 0.5], [0.6, 0.6]], "text": "a ridge could run here"})
    assert r["layer"] == "Proposals (agent)"
    lay = eng.project.layer("Proposals (agent)")
    assert lay["purpose"] == "proposal" and lay["author"] == "agent" and lay["items"][0]["author"] == "agent"
    # a second agent item reuses the layer
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.4, 0.4]], "text": "check"})
    assert len(eng.project.layer("Proposals (agent)")["items"]) == 2 and sum(1 for x in eng.project.layers if x["type"] == "markup") == 1


def test_markup_validation_and_update_remove(tmp_path):
    eng = mk(tmp_path)
    with pytest.raises(ModelError):
        C(eng, "markup", action="add", args={"kind": "polygon", "points": [[0.1, 0.1], [0.2, 0.2]]})
    with pytest.raises(ModelError):
        C(eng, "markup", action="add", args={"kind": "squiggle", "points": [[0.1, 0.1], [0.2, 0.2]]})
    with pytest.raises(ModelError):
        C(eng, "markup", action="status", item="nope", args={"status": "done"})
    r = C(eng, "markup", action="add", args={"kind": "text", "points": [[0.3, 0.3]], "text": "hello"})
    C(eng, "markup", action="update", item=r["item_id"], args={"changes": {"text": "bye", "points": [[0.31, 0.32]]}})
    it = C(eng, "markup", action="list")[0]
    assert it["text"] == "bye" and it["points"][0] == pytest.approx([0.31, 0.32], abs=1e-6)
    with pytest.raises(ModelError):
        C(eng, "markup", action="update", item=r["item_id"], args={"changes": {"author": "x"}})
    C(eng, "markup", action="status", item=r["item_id"], args={"status": "done"})
    C(eng, "markup", action="add", args={"kind": "text", "points": [[0.5, 0.5]], "text": "keep"})
    C(eng, "markup", action="remove", args={"layer": "Proposals (agent)", "status": "done"})
    assert [i["text"] for i in C(eng, "markup", action="list")] == ["keep"]
    C(eng, "markup", action="remove", item=C(eng, "markup", action="list")[0]["id"])
    assert C(eng, "markup", action="list") == []


def test_markup_to_layer_kinds(tmp_path):
    eng = mk(tmp_path)
    pen = [[0.2 + 0.001 * i, 0.5 + 0.1 * np.sin(i / 6)] for i in range(120)]
    r = C(eng, "markup", action="add", args={"kind": "pen", "points": pen, "text": "valley"})
    out = C(eng, "markup", action="build", item=r["item_id"], args={"type": "network", "props": {"kind": "canyon"}})
    net = eng.project.layer(out["layer"])
    assert net["type"] == "network" and net["kind"] == "canyon" and 2 <= len(net["nodes"]) < 400  # v7.2 E3: a traced line keeps its bends, with nodes a fixed spacing apart (not simplified away)
    r = C(eng, "markup", action="add", args={"kind": "polygon", "points": [[0.3, 0.3], [0.4, 0.3], [0.35, 0.4]], "text": "scree"})
    out = C(eng, "markup", action="build", item=r["item_id"], args={"type": "paint", "props": {"surface": "rock"}})
    assert eng.project.layer(out["layer"])["surface"] == "rock"
    r = C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.7, 0.4]], "text": "knoll"})
    out = C(eng, "markup", action="build", item=r["item_id"], args={"type": "hill", "props": {"height_m": 70, "radius_m": 500}})
    h = eng.project.layer(out["layer"])
    assert h["type"] == "hill" and h["center"] == pytest.approx([0.7 * EXT, 0.4 * EXT], abs=1e-3)
    with pytest.raises(ModelError):
        r = C(eng, "markup", action="add", args={"kind": "line", "points": [[0.1, 0.1], [0.2, 0.2]]})
        C(eng, "markup", action="build", item=r["item_id"], args={"type": "zone"})


def test_render_draws_markup_and_status(tmp_path):
    eng = mk(tmp_path)
    C(eng, "views", action="save", name="plain", args={"overlays": {"markup": False, "grid": False, "outlines": False}})
    C(eng, "views", action="save", name="marked", args={"overlays": {"markup": True, "grid": False, "outlines": False}})
    r = C(eng, "markup", action="add", args={"kind": "polygon", "points": [[0.2, 0.55], [0.5, 0.55], [0.5, 0.8], [0.2, 0.8]], "text": "note"})
    a = call_tool(eng, "render", {"view": "saved:plain", "size": 400})
    b = call_tool(eng, "render", {"view": "saved:marked", "size": 400})
    d_open = np.abs(png_ok(a.png) - png_ok(b.png)).sum()
    assert d_open > 5000
    C(eng, "markup", action="status", item=r["item_id"], args={"status": "done"})
    c = call_tool(eng, "render", {"view": "saved:marked", "size": 400})
    assert np.abs(png_ok(a.png) - png_ok(c.png)).sum() < d_open  # done items are faded


def test_add_layer_markup_and_geometry(tmp_path):
    eng = mk(tmp_path)
    C(eng, "add_layer", type="markup", name="My notes", props={"purpose": "notes"})
    with pytest.raises(ModelError):
        C(eng, "add_layer", type="markup", name="bad", points=[[0.1, 0.1]])
    C(eng, "markup", action="add", args={"kind": "text", "points": [[0.5, 0.5]], "text": "t", "layer": "My notes"})
    g = C(eng, "get_layer", layer="My notes", detail="geometry")
    assert g and g[0]["items"][0]["text"] == "t"
    assert [x for x in C(eng, "list_layers") if x["type"] == "markup"][0]["items"] == 1


def test_markup_undo_is_one_step(tmp_path):
    eng = mk(tmp_path)
    r = C(eng, "markup", action="add", args={"kind": "text", "points": [[0.5, 0.5]], "text": "t"})
    C(eng, "history", action="undo", id=r["history_id"])
    assert [x for x in eng.project.layers if x["type"] == "markup"] == []


# -- pins ------------------------------------------------------------------------------------------


def test_pins_flow(tmp_path):
    eng = mk(tmp_path)
    with acting_as("user"):
        a = C(eng, "markup", action="pins", args={"action": "add", "x": 0.5, "y": 0.5, "text": "why is this flat?"})
    assert a["layer"] == "Pins"
    C(eng, "markup", action="pins", args={"action": "add", "x": 0.2, "y": 0.2, "text": "agent note"})
    lst = C(eng, "markup", action="pins")["pins"]
    assert len(lst) == 2 and {p["author"] for p in lst} == {"user", "agent"}
    C(eng, "markup", action="pins", args={"action": "reply", "id": a["pin_id"], "reply": "it is the mesa interior"})
    C(eng, "markup", action="pins", args={"action": "resolve", "id": a["pin_id"], "reply": "raised it"})
    assert [p["id"] for p in C(eng, "markup", action="pins")["pins"]] != [a["pin_id"]] and len(C(eng, "markup", action="pins")["pins"]) == 1
    full = C(eng, "markup", action="pins", args={"include_done": True})["pins"]
    done = next(p for p in full if p["id"] == a["pin_id"])
    assert done["status"] == "done" and len(done["thread"]) == 2
    C(eng, "markup", action="pins", args={"action": "reopen", "id": a["pin_id"]})
    assert len(C(eng, "markup", action="pins")["pins"]) == 2
    C(eng, "markup", action="pins", args={"action": "remove", "id": a["pin_id"]})
    assert len(C(eng, "markup", action="pins", args={"include_done": True})["pins"]) == 1
    with pytest.raises(ModelError):
        C(eng, "markup", action="pins", args={"action": "add", "x": 0.1, "y": 0.1})


# -- variants ----------------------------------------------------------------------------------------


def top_edit(h):
    return [{"tool": "update_layer", "args": {"layer": "mesa", "changes": {"height_m": h}}}]


def test_variants_do_not_touch_the_document_and_share_the_cache(tmp_path):
    eng = mk(tmp_path)
    eng.evaluation()
    ver, state = eng.version, eng.project.to_dict()
    hits0, miss0 = eng.cache.hits, eng.cache.misses
    r = call_tool(eng, "variants", {"variants": [{"name": "low", "ops": top_edit(40)}, {"name": "high", "ops": top_edit(300)}], "size": 256})
    assert isinstance(r, ImageResult)
    assert eng.version == ver and eng.project.to_dict() == state  # nothing changed
    sheet = Image.open(io.BytesIO(r.png))
    assert sheet.size[0] > 256 * 3  # current + two variants side by side
    vs = r.info["variants"]
    assert [v["name"] for v in vs] == ["low", "high"] and vs[1]["peak_m"] > vs[0]["peak_m"]
    # only the mesa layer was re-evaluated per variant: the island below came from the shared cache
    assert eng.cache.misses - miss0 <= 4
    assert eng.cache.hits - hits0 >= 2


def test_variants_failure_is_reported_not_fatal_and_apply(tmp_path):
    eng = mk(tmp_path)
    r = call_tool(eng, "variants", {"variants": [{"name": "good", "ops": top_edit(200)}, {"name": "bad", "ops": [{"tool": "update_layer", "args": {"layer": "missing", "changes": {}}}]}, {"name": "sneaky", "ops": [{"tool": "render", "args": {}}]}], "size": 200, "include_current": False})
    vs = r.info["variants"]
    assert "error" not in vs[0] and "error" in vs[1] and "error" in vs[2]
    with pytest.raises(ModelError):
        C(eng, "variants", action="apply", id=vs[1]["id"])
    n_hist = len(eng.history)
    out = C(eng, "variants", action="apply", id=vs[0]["id"])
    assert out["ok"] and eng.project.layer("mesa")["height_m"] == 200
    assert len(eng.history) == n_hist + 1  # one undoable step
    C(eng, "history", action="undo", id=out["history_id"])
    assert eng.project.layer("mesa")["height_m"] == 120
    assert C(eng, "variants", action="list")["variants"][-1]["variants"][0]["name"] == "good"
    # by name works too
    C(eng, "variants", action="apply", id="good")
    assert eng.project.layer("mesa")["height_m"] == 200


def test_variants_3d_and_event(tmp_path):
    eng = mk(tmp_path)
    events = []
    eng.subscribe(events.append)
    r = call_tool(eng, "variants", {"variants": [{"name": "a", "ops": top_edit(50)}], "size": 256, "camera": {"azimuth_deg": 220, "elevation_deg": 35}})
    png_ok(r.png)
    assert any(e["type"] == "variants" and e["set"] == r.info["set"] for e in events)


# -- compare -----------------------------------------------------------------------------------------------


def test_compare_history_and_variant(tmp_path):
    eng = mk(tmp_path)
    C(eng, "update_layer", layer="mesa", changes={"height_m": 260})
    r = call_tool(eng, "render", {"view": "compare", "size": 640})
    assert isinstance(r, ImageResult)
    assert r.info["max_rise_m"] > 100 and r.info["changed_km2"] > 0 and r.info["peak_m"][1] > r.info["peak_m"][0]
    v = call_tool(eng, "variants", {"variants": [{"name": "lower", "ops": top_edit(50)}], "size": 128, "include_current": False})
    r2 = call_tool(eng, "render", {"view": "compare", "size": 300, "args": {"a": "current", "b": "variant:" + v.info["variants"][0]["id"]}})
    assert r2.info["max_drop_m"] > 100 and r2.info["max_rise_m"] < 1
    png_ok(r2.png)
    r3 = call_tool(eng, "render", {"view": "compare", "size": 200, "args": {"a": "current", "b": "current"}})
    assert r3.info["changed_km2"] == 0


# -- heightfield endpoint ------------------------------------------------------------------------------------


@pytest.fixture()
def client(tmp_path):
    from fastapi.testclient import TestClient

    from ridgelifter.server import create_app

    eng = mk(tmp_path)
    return eng, TestClient(create_app(eng), base_url="http://localhost")


def parse_hf(resp):
    assert resp.status_code == 200, resp.text
    meta = json.loads(resp.headers["x-heightfield"])
    n = meta["n"]
    body = resp.content
    assert len(body) == 8 * n * n
    g = np.frombuffer(body[: 4 * n * n], dtype="<f4").reshape(n, n)
    w = np.frombuffer(body[4 * n * n:], dtype="<f4").reshape(n, n)
    return meta, g, w


def test_heightfield_matches_the_engine_grid(client):
    eng, c = client
    meta, g, w = parse_hf(c.get("/api/heightfield?size=129"))
    ev = eng.evaluation()
    assert meta["n"] == 129 and meta["extent_m"] == pytest.approx(EXT) and meta["sea_level_m"] == eng.project.world["sea_level_m"]
    # corners and centre agree with the grid (row 0 = north)
    assert g[0, 0] == pytest.approx(ev.height[0, 0], abs=0.5)
    assert g[64, 64] == pytest.approx(ev.height[RES // 2, RES // 2], abs=0.5)
    assert g[-1, -1] == pytest.approx(ev.height[-1, -1], abs=0.5)
    assert meta["min_m"] == pytest.approx(float(g.min())) and meta["max_m"] == pytest.approx(float(g.max()))
    # sea is wet (water surface = sea level), the mesa is dry (NaN)
    assert np.isnan(w[64, 64]) and w[0, 0] == pytest.approx(eng.project.world["sea_level_m"])
    # full resolution when asked
    meta2, g2, _ = parse_hf(c.get(f"/api/heightfield?size={RES}"))
    assert meta2["n"] == RES and np.array_equal(g2, ev.height.astype("<f4"))
    assert meta["version"] == eng.version


def test_heightfield_size_limits_and_final(client):
    eng, c = client
    assert c.get("/api/heightfield?size=8").status_code == 400
    meta, g, w = parse_hf(c.get("/api/heightfield?size=9999"))
    assert meta["n"] == RES  # never more than the grid has
    metaf, gf, wf = parse_hf(c.get("/api/heightfield?size=129&final=1"))
    assert metaf["final"] is True and np.isfinite(gf).all()


def test_view_and_variant_image_endpoints(client):
    eng, c = client
    C(eng, "views", action="save", name="v1", args={"overlays": {"grid": False}})
    r = c.get("/api/view/v1.png?size=300")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    png_ok(r.content)
    assert c.get("/api/view/nope.png").status_code == 400
    call_tool(eng, "variants", {"variants": [{"name": "a", "ops": top_edit(70)}], "size": 128})
    sid = C(eng, "variants", action="list")["variants"][-1]["id"]
    r = c.get(f"/api/variants/{sid}.png")
    assert r.status_code == 200
    png_ok(r.content)
    assert c.get("/api/variants/zzz.png").status_code == 404
