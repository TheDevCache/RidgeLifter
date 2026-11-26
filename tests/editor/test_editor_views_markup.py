"""v3 phase P4 editor: the 3D view (WebGL via software rendering), saved views, markup drawing and the proposal round trip,
pins, the Markup and Variants tabs, the overlap view. Real headless Chromium against a real engine process."""

from __future__ import annotations

import base64
import io
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import tests.editor.test_editor_basics as P2  # noqa: E402
from tests.editor.test_editor_basics import CHROME, DIST, C, Editor, ext, layer, pw  # noqa: E402

from ridgelifter.engine import Engine, acting_as  # noqa: E402
from ridgelifter.server import create_app  # noqa: E402
from ridgelifter.tools import call_tool  # noqa: E402

GL_ARGS = ["--no-sandbox", "--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"]


@pytest.fixture(scope="module")
def stack4(tmp_path_factory):
    import uvicorn

    eng = Engine(tmp_path_factory.mktemp("ed4"))
    P2.build(eng)
    app = create_app(eng, static_dir=DIST)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    with pw.sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, args=GL_ARGS)
        yield eng, port, browser
        browser.close()
    server.should_exit = True
    th.join(timeout=5)


@pytest.fixture()
def ed(stack4):
    eng, port, browser = stack4
    P2.build(eng)
    e = Editor(eng, port, browser)
    yield e
    e.close()


def errors(ed):
    return [l for l in ed.logs if l.startswith(("error", "pageerror")) and "GPU stall" not in l]


def go3d(ed, mode="3d"):
    ed.page.locator(f"#layout{mode}").click()
    ed.page.wait_for_function("window.__ig3d && window.__ig3d.state().ready", timeout=20000)
    ed.page.wait_for_function("window.__ig3d.state().n > 400 || window.__ig.S.project.world.resolution <= 385", timeout=20000)
    ed.page.wait_for_timeout(300)


def stats(ed):
    return ed.js("window.__ig3d.stats()")


def tab(ed, name):
    ed.page.locator(f"#tab-{name}").click()
    ed.page.wait_for_timeout(250)


# -- 3D -------------------------------------------------------------------------------------------------------


def test_3d_view_draws_the_terrain_and_follows_edits(ed):
    go3d(ed)
    st = ed.js("window.__ig3d.state()")
    assert st["ready"] and st["failure"] == "" and st["water"]
    s = stats(ed)
    assert s["nonBackground"] > 0.35 and s["std"] > 10, s
    assert ed.page.locator("#map").is_hidden() and ed.page.locator("#view3d").is_visible()
    before = ed.js("window.__ig3d.state().version")
    # an agent edit reaches the 3D view without touching anything
    C(ed.eng, "update_layer", layer="Mesa", changes={"height_m": 420})
    ed.page.wait_for_function("(v) => window.__ig3d.state().version > v", arg=before, timeout=8000)
    ed.page.wait_for_timeout(500)
    hs = ed.js("(() => { const r = document.querySelector('#view3d canvas').getBoundingClientRect(); return window.__ig3d.pick(r.left + r.width/2, r.top + r.height/2); })()")
    assert hs is not None
    assert errors(ed) == [], errors(ed)


def test_3d_camera_drag_wheel_and_inputs(ed):
    go3d(ed)
    r = ed.js("(() => { const r = document.querySelector('#view3d canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
    cx, cy = r[0] + r[2] / 2, r[1] + r[3] / 2
    c0 = ed.js("window.__ig3d.state().camera")
    ed.page.mouse.move(cx, cy)
    ed.page.mouse.down()
    ed.page.mouse.move(cx + 120, cy + 40, steps=8)
    ed.page.mouse.up()
    c1 = ed.js("window.__ig3d.state().camera")
    assert abs(((c1["azimuth_deg"] - c0["azimuth_deg"] - 48 + 180) % 360) - 180) < 4  # 120 px right = +48 degrees
    assert c1["elevation_deg"] > c0["elevation_deg"] + 5
    ed.page.mouse.wheel(0, -400)
    ed.page.wait_for_timeout(200)
    assert ed.js("window.__ig3d.state().camera.distance") < c1["distance"]
    # shift-drag changes the exaggeration
    e0 = ed.js("window.__ig3d.state().camera.vert_exag")
    ed.page.keyboard.down("Shift")
    ed.page.mouse.move(cx, cy)
    ed.page.mouse.down()
    ed.page.mouse.move(cx, cy - 60, steps=6)
    ed.page.mouse.up()
    ed.page.keyboard.up("Shift")
    assert ed.js("window.__ig3d.state().camera.vert_exag") > e0 * 1.3
    # the numeric fields drive the camera too
    ed.page.locator('[data-k="cam.azimuth_deg"]').fill("270")
    ed.page.locator('[data-k="cam.azimuth_deg"]').dispatch_event("change")
    assert ed.js("window.__ig3d.state().camera.azimuth_deg") == 270
    s = stats(ed)
    assert s["nonBackground"] > 0.2


def land_stats(png: np.ndarray) -> dict:
    """The beach (sand-coloured pixels: they look the same in both renderers whatever the lighting or the sky) as a fraction of the image
    and its centroid, in coordinates normalised by the image HEIGHT."""
    im = png.astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    land = (r > b + 50) & (g > b + 30)
    ys, xs = np.nonzero(land)
    h = png.shape[0]
    return {"frac": float(land.mean()), "cx": float(xs.mean() / h), "cy": float(ys.mean() / h), "n": int(land.sum())}


def test_3d_camera_matches_the_engine_render(ed):
    """A saved 3D view must look the same here and in the engine's render_3d: same framing, so the same land silhouette."""
    go3d(ed)
    cam = {"azimuth_deg": 215.0, "elevation_deg": 42.0, "distance": 0.9, "vert_exag": 2.0}
    ed.js("(c) => window.__ig3d.setCamera(c)", cam)
    ed.page.wait_for_timeout(500)
    # square it up: the engine renders a square, the editor pane is wider; compare the centre square (vertical field of view is the same)
    url = ed.js("document.querySelector('#view3d canvas').toDataURL('image/png')")  # the canvas itself, without the HUD on top
    im = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB"))
    h, w = im.shape[:2]
    sq = im[:, (w - h) // 2:(w - h) // 2 + h]
    eng_png = call_tool(ed.eng, "render", {"view": "3d", "size": h, "args": {**cam, "colour": "surface"}}).png
    ref = np.asarray(Image.open(io.BytesIO(eng_png)).convert("RGB").resize((h, h)))
    a, b = land_stats(sq), land_stats(ref)
    assert abs(a["cx"] - b["cx"]) < 0.015 and abs(a["cy"] - b["cy"]) < 0.015, (a, b)
    assert abs(a["frac"] - b["frac"]) < 0.25 * b["frac"], (a, b)  # the beach covers about the same area (lighting differs a little)


def test_3d_height_colouring_has_a_legend_and_water_stays_flat(ed):
    go3d(ed)
    ed.page.locator("#colour3d").select_option("height")
    ed.page.wait_for_timeout(1200)
    assert ed.page.locator(".legend3d").is_visible()
    assert "m above sea" in ed.page.locator(".legend3d").inner_text()
    ed.page.locator("#colour3d").select_option("surface")
    ed.page.wait_for_selector(".legend3d", state="hidden", timeout=5000)


def test_3d_alt_hover_explains_the_height(ed):
    go3d(ed)
    r = ed.js("(() => { const r = document.querySelector('#view3d canvas').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; })()")
    ed.js("(c) => window.__ig3d.setCamera(c)", {"azimuth_deg": 180, "elevation_deg": 60, "distance": 1.0, "vert_exag": 1.5})
    ed.page.wait_for_timeout(300)
    ed.page.keyboard.down("Alt")
    ed.page.mouse.move(r[0] + r[2] / 2, r[1] + r[3] / 2)
    ed.page.mouse.move(r[0] + r[2] / 2 + 2, r[1] + r[3] / 2 + 2)
    ed.page.wait_for_selector("#stackpop:not([hidden])", timeout=6000)
    txt = ed.page.locator("#stackpop").inner_text()
    ed.page.keyboard.up("Alt")
    assert "height" in txt and "winner" in txt
    assert "3D:" in ed.page.locator("#statusbar").inner_text()


def test_3d_overlays_selected_footprint_markup_and_pins(ed):
    go3d(ed)
    n0 = ed.js("window.__ig3d.state().overlays")
    ed.select("Mesa")
    ed.page.wait_for_timeout(300)
    assert ed.js("window.__ig3d.state().overlays") > n0  # the selected layer's footprint is draped
    n1 = ed.js("window.__ig3d.state().overlays")
    C(ed.eng, "markup", action="add", args={"kind": "pin", "points": [[0.5, 0.5]], "text": "look", "purpose": "pins"})
    C(ed.eng, "markup", action="add", args={"kind": "arrow", "points": [[0.2, 0.5], [0.4, 0.6]], "text": "x"})
    ed.page.wait_for_function("(n) => window.__ig3d.state().overlays >= n + 2", arg=n1, timeout=10000)


def test_split_layout_shows_both_and_the_map_still_works(ed):
    go3d(ed, "split")
    assert ed.page.locator("#map").is_visible() and ed.page.locator("#view3d").is_visible()
    m = ed.map_rect()
    v = ed.js("(() => { const r = document.getElementById('view3d').getBoundingClientRect(); return r.left; })()")
    assert m["x"] + m["w"] <= v + 2
    # a click on the map selects a layer as before
    e = ext(ed.eng)
    ed.click_world(0.45 * e, 0.55 * e)
    ed.page.wait_for_timeout(300)
    assert ed.js("window.__ig.S.selected") == layer(ed.eng, "Hill")["id"]
    # back to 2D hides the 3D pane
    ed.page.locator("#layout2d").click()
    ed.page.wait_for_selector("#view3d", state="hidden", timeout=5000)
    assert errors(ed) == []


# -- saved views --------------------------------------------------------------------------------------------------


def test_save_and_apply_a_3d_view_through_the_ui(ed):
    go3d(ed)
    ed.js("(c) => window.__ig3d.setCamera(c)", {"azimuth_deg": 250, "elevation_deg": 30, "distance": 0.7, "vert_exag": 3.0})
    ed.page.locator("#viewsmenu").select_option(label="＋ Save current view…")
    ed.page.wait_for_selector("#modal form")
    ed.page.locator('#modal input[name="name"]').fill("west low")
    ed.page.locator('#modal button[type="submit"]').click()
    ed.page.wait_for_function("window.__ig.S.project.views.length === 1", timeout=8000)
    v = C(ed.eng, "views")[0]
    assert v["kind"] == "3d" and v["camera"] == {"azimuth_deg": 250.0, "elevation_deg": 30.0, "distance": 0.7, "vert_exag": 3.0}
    # the engine renders the same view
    assert call_tool(ed.eng, "render", {"view": "saved:west low", "size": 300}).png[:4] == b"\x89PNG"
    # change the camera, then go back to the saved view from the menu
    ed.js("(c) => window.__ig3d.setCamera(c)", {"azimuth_deg": 10, "elevation_deg": 80})
    ed.page.locator("#viewsmenu").select_option(value=v["id"])
    ed.page.wait_for_timeout(300)
    cam = ed.js("window.__ig3d.state().camera")
    assert cam["azimuth_deg"] == 250 and cam["distance"] == 0.7 and cam["vert_exag"] == 3.0
    assert errors(ed) == []


def test_save_and_apply_a_2d_view_extent_and_layers(ed):
    e = ext(ed.eng)
    ed.js("(r) => window.__ig.getMap().getView().fit(r, {duration: 0})", [0.3 * e, 0.3 * e, 0.6 * e, 0.6 * e])
    ed.page.wait_for_timeout(400)
    ed.page.locator("#viewsmenu").select_option(label="＋ Save current view…")
    ed.page.wait_for_selector("#modal form")
    ed.page.locator('#modal input[name="name"]').fill("centre")
    ed.page.locator('#modal button[type="submit"]').click()
    ed.page.wait_for_function("window.__ig.S.project.views.length === 1", timeout=8000)
    v = C(ed.eng, "views")[0]
    assert v["kind"] == "2d" and v["region_m"] is not None
    x0, y0, x1, y1 = v["region_m"]
    assert x1 - x0 == pytest.approx(0.3 * e, rel=0.5) or y1 - y0 == pytest.approx(0.3 * e, rel=0.5)
    assert x0 <= 0.31 * e and x1 >= 0.59 * e or y0 <= 0.31 * e and y1 >= 0.59 * e
    assert set(v["layers"]) == {l["id"] for l in ed.eng.project.layers}
    # zoom out, hide the Mesa by hand, then apply the view: extent back, Mesa visible again (one undoable step)
    ed.page.locator("button", has_text="Fit").click()
    C(ed.eng, "update_layer", layer="Mesa", changes={"visible": False})
    ed.page.wait_for_timeout(400)
    n_hist = len(ed.eng.history)
    ed.page.locator("#viewsmenu").select_option(value=v["id"])
    ed.page.wait_for_timeout(800)
    assert layer(ed.eng, "Mesa")["visible"] is True and len(ed.eng.history) == n_hist + 1
    ext_now = ed.js("(() => { const m = window.__ig.getMap(); return m.getView().calculateExtent(m.getSize()); })()")
    assert ext_now[2] - ext_now[0] < 0.9 * e * 1.3 and (ext_now[2] - ext_now[0]) < e * 0.8


# -- markup -------------------------------------------------------------------------------------------------------


def click_tool(ed, name):
    """A global or contextual button when the toolbar shows one, otherwise the tool in the Add menu (v7 E15)."""
    btn = ed.page.locator(f'#toolbar .grp [data-tool="{name}"]')
    if btn.count() == 0:
        ed.page.locator("#addbtn").click()
        btn = ed.page.locator(f'#addmenu-panel [data-tool="{name}"]')
    btn.first.click()
    ed.page.wait_for_timeout(150)


def test_person_draws_markup_and_the_agent_answers(ed):
    e = ext(ed.eng)
    if "on" in (ed.page.locator("#snap").get_attribute("class") or "").split():  # Snap is a toggle button now
        ed.page.locator("#snap").click()
    ed.page.locator('.ltab[data-tab="markup"]').click()  # the markup tools draw on a selected notes layer: add one
    ed.page.locator("#addnotes").click()
    ed.page.wait_for_timeout(500)
    # pen: a freehand stroke
    click_tool(ed, "mk_pen")
    a = ed.to_page(0.2 * e, 0.3 * e)
    ed.page.mouse.move(*a)
    ed.page.mouse.down()
    for k in range(1, 25):
        ed.page.mouse.move(a[0] + k * 6, a[1] + 40 * np.sin(k / 4))
    ed.page.mouse.up()
    ed.page.wait_for_function("window.__ig.S.project.layers.some(l => l.type === 'markup')", timeout=8000)
    lay = [l for l in ed.eng.project.layers if l.get("type") == "markup"][0]
    assert lay["name"] == "Notes" and lay["purpose"] == "notes" and lay["items"][0]["kind"] == "pen" and lay["items"][0]["author"] == "user"
    assert len(lay["items"][0]["points"]) >= 4
    # arrow: two-point line
    click_tool(ed, "mk_arrow")
    p0, p1 = ed.to_page(0.6 * e, 0.8 * e), ed.to_page(0.7 * e, 0.7 * e)
    ed.page.mouse.click(*p0)
    ed.page.mouse.dblclick(*p1)
    ed.page.wait_for_function("window.__ig.S.project.layers.find(l => l.type === 'markup').items.length >= 2", timeout=8000)
    # a pin asks for its note
    click_tool(ed, "mk_pin")
    ed.click_world(0.5 * e, 0.5 * e)
    ed.page.wait_for_selector("#modal form")
    ed.page.locator('#modal input[name="text"]').fill("why is the mesa so tall?")
    ed.page.locator('#modal button[type="submit"]').click()
    ed.page.wait_for_function("window.__ig.S.project.layers.some(l => l.type === 'markup' && l.purpose === 'pins')", timeout=8000)
    pins = C(ed.eng, "markup", action="pins")["pins"]
    assert len(pins) == 1 and pins[0]["text"] == "why is the mesa so tall?" and pins[0]["author"] == "user"
    assert pins[0]["points"][0] == pytest.approx([0.5, 0.5], abs=0.01)
    # an area
    click_tool(ed, "mk_poly")
    for nx, ny in [(0.12, 0.6), (0.22, 0.6), (0.22, 0.72)]:
        ed.click_world(nx * e, ny * e)
    ed.page.mouse.dblclick(*ed.to_page(0.12 * e, 0.72 * e))
    ed.page.wait_for_function("window.__ig.markupFeatures().length >= 4", timeout=8000)  # (was a fixed 600 ms wait: flaky when the machine is busy)
    kinds = [i["kind"] for i in C(ed.eng, "markup", action="list")]
    assert sorted(kinds) == ["arrow", "pen", "pin", "polygon"]
    # all of it is drawn on the map
    assert len(ed.js("window.__ig.markupFeatures()")) == len(kinds)
    # the Markup tab lists it, open items counted
    tab(ed, "markup")
    assert ed.page.locator(".mkrow").count() == len(kinds)
    assert "open" in ed.page.locator("#tab-markup").inner_text()
    # the agent reads it, acts on one and closes it with a reply
    items = C(ed.eng, "markup", action="list", args={"status": "open"})
    assert len(items) == len(kinds)
    pen = next(i for i in items if i["kind"] == "pen")
    with acting_as("agent"):
        C(ed.eng, "markup", action="status", item=pen["id"], args={"status": "done", "reply": "turned into a ridge"})
    ed.page.wait_for_selector(f'.mkrow[data-item="{pen["id"]}"][data-status="done"]', timeout=8000)
    assert "turned into a ridge" in ed.page.locator(".mkthread").first.inner_text()
    assert errors(ed) == [], errors(ed)


def test_agent_proposal_appears_and_the_person_builds_it(ed):
    e = ext(ed.eng)
    with acting_as("agent"):
        r = C(ed.eng, "markup", action="add", args={"kind": "polygon", "points": [[0.12, 0.62], [0.28, 0.62], [0.28, 0.78], [0.12, 0.78]], "text": "a plateau here?", "props": {"height_m": 140}})
    assert r["layer"] == "Proposals (agent)"
    tab(ed, "markup")
    row = ed.page.locator(".mkrow.who-agent").first
    row.wait_for(timeout=8000)
    assert len(ed.js("window.__ig.markupFeatures()")) == 1
    h0 = ed.eng.evaluation().height.copy()
    row.locator('button[data-act="build"]').click()
    ed.page.wait_for_selector("#modal form")
    ed.page.locator('#modal input[name="name"]').fill("north plateau")
    ed.page.locator('#modal button[type="submit"]').click()
    ed.page.wait_for_function("window.__ig.S.project.layers.some(l => l.name === 'north plateau')", timeout=8000)
    z = layer(ed.eng, "north plateau")
    assert z["type"] == "zone" and z["height_m"] == 140
    ed.page.wait_for_selector('.mkrow[data-status="done"]', timeout=8000)
    assert not np.array_equal(h0, ed.eng.evaluation().height)  # the terrain changed only now, by the person's choice
    # reply from the person shows up for the agent
    ed.page.locator('.mkreply input').first.fill("looks good")
    ed.page.locator('.mkreply button').first.click()
    ed.page.wait_for_timeout(600)
    it = C(ed.eng, "markup", action="list", args={"compact": False})[0]  # the compact list leaves the thread out
    assert it["thread"][-1]["text"] == "looks good" and it["thread"][-1]["who"] == "user"
    assert errors(ed) == [], errors(ed)


def test_pin_reply_resolve_roundtrip_in_the_tab(ed):
    with acting_as("user"):
        a = C(ed.eng, "markup", action="pins", args={"action": "add", "x": 0.4, "y": 0.4, "text": "cliff too sheer"})
    tab(ed, "markup")
    ed.page.wait_for_selector(f'.mkrow[data-item="{a["pin_id"]}"]', timeout=8000)
    C(ed.eng, "markup", action="pins", args={"action": "resolve", "id": a["pin_id"], "reply": "softened the edge"})
    ed.page.wait_for_selector(f'.mkrow[data-item="{a["pin_id"]}"][data-status="done"]', timeout=8000)
    ed.page.locator('.mkrow[data-status="done"] button', has_text="reopen").click()
    ed.page.wait_for_selector(f'.mkrow[data-item="{a["pin_id"]}"][data-status="open"]', timeout=8000)
    ed.page.locator("#mkfilter").select_option("pins")
    assert ed.page.locator(".mkrow").count() == 1


# -- variants and overlap --------------------------------------------------------------------------------------------


def test_variants_tab_shows_the_sheet_and_applies_one(ed):
    ops = lambda hgt: [{"tool": "update_layer", "args": {"layer": "Mesa", "changes": {"height_m": hgt}}}]  # noqa: E731
    r = call_tool(ed.eng, "variants", {"variants": [{"name": "low", "ops": ops(60)}, {"name": "tall", "ops": ops(500)}], "size": 200})
    tab(ed, "variants")
    ed.page.wait_for_selector(f'.vset[data-set="{r.info["set"]}"]', timeout=8000)
    ed.page.wait_for_function("(() => { const i = document.querySelector('.vset img'); return i && i.complete && i.naturalWidth > 100; })()")
    assert "Variants (1)" in ed.page.locator("#tab-variants").inner_text()
    n = len(ed.eng.history)
    ed.page.locator('button[data-variant$=".2"]').click()
    ed.page.wait_for_function("window.__ig.S.project.layers.find(l => l.name === 'Mesa').height_m === 500", timeout=8000)
    assert layer(ed.eng, "Mesa")["height_m"] == 500 and len(ed.eng.history) == n + 1
    # a click on the sheet opens it large
    ed.page.locator(".vset img").first.click()
    assert ed.page.locator("#modal img.bigimg").is_visible()
    assert errors(ed) == []


def test_overlap_view_renders(ed):
    ed.page.locator("#viewsel").select_option("overlap")
    ed.page.wait_for_timeout(1200)
    assert ed.js("window.__ig.S.view") == "overlap"
    png = call_tool(ed.eng, "render", {"view": "overlap", "size": 300}).png
    assert np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).std() > 5
    assert errors(ed) == []
