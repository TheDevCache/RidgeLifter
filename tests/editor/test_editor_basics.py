"""v3 phase P2: the browser editor, driven by a real headless Chromium against a real engine process
(the design notes and §13: the coordinate round trip < 1 px, an agent edit appears in the editor within 0.5 s and flashes,
edits made by hand in the editor are ordinary history entries). Skipped when Chromium or editor/dist is missing."""

from __future__ import annotations

import json
import os
import random
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

DIST = REPO / "editor" / "dist"
CHROME = os.environ.get("RIDGELIFTER_CHROMIUM") or "/opt/pw-browsers/chromium"

pw = pytest.importorskip("playwright.sync_api")
if not (DIST / "index.html").exists():
    pytest.skip("editor/dist is not built", allow_module_level=True)

from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.server import create_app  # noqa: E402
from ridgelifter.tools import call_tool  # noqa: E402
from tests.fixtures import ISLAND_PTS, CORE_MPP as MPP, CORE_RES as RES  # noqa: E402


def C(eng, _tool, **a):
    return call_tool(eng, _tool, a)


def build(eng: Engine) -> None:
    C(eng, "project", action="new", args={"resolution": RES, "metres_per_pixel": MPP, "name": "t"})
    C(eng, "add_layer", type="island", name="Island", points=ISLAND_PTS, shape_kind="spline")
    C(eng, "add_layer", type="zone", name="Hill", points=[[0.35, 0.35], [0.55, 0.35], [0.55, 0.55], [0.35, 0.55]],
      props={"op": "extrude", "height_m": 120, "edges": {"default": {"type": "smooth", "width_m": 400}}})
    C(eng, "add_layer", type="zone", name="Mesa", points=[[0.62, 0.52], [0.76, 0.52], [0.76, 0.66], [0.62, 0.66]],
      props={"op": "extrude", "height_m": 200, "edges": {"default": {"type": "cliff", "width_m": 300}}})


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    import uvicorn

    eng = Engine(tmp_path_factory.mktemp("ed"))
    build(eng)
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
        browser = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        yield eng, port, browser
        browser.close()
    server.should_exit = True
    th.join(timeout=5)


class Editor:
    def __init__(self, eng, port, browser):
        self.eng = eng
        self.logs: list[str] = []
        self.page = browser.new_page(viewport={"width": 1500, "height": 900})
        self.page.on("console", lambda m: self.logs.append(f"{m.type}: {m.text}"))
        self.page.on("pageerror", lambda e: self.logs.append(f"pageerror: {e}"))
        self.page.on("response", lambda r: self.logs.append(f"error: {r.status} {r.url}") if r.status >= 400 else None)
        self.page.goto(f"http://127.0.0.1:{port}/")
        self.page.wait_for_selector("body[data-ready='1']", timeout=20000)
        self.settle()

    def settle(self, ms=700):
        """Wait for the document to arrive and the picture to load."""
        self.page.wait_for_function("window.__ig && window.__ig.S.project && window.__ig.S.geometry.length > 0", timeout=15000)
        self.page.wait_for_timeout(ms)

    def js(self, expr, arg=None):
        return self.page.evaluate(expr, arg)

    def map_rect(self):
        return self.js("(() => { const r = document.getElementById('map').getBoundingClientRect(); return {x: r.left, y: r.top, w: r.width, h: r.height}; })()")

    def to_page(self, x, y):
        """world metres -> page pixels, through OpenLayers' own function."""
        px = self.js("([x, y]) => window.__ig.coords.worldToPixel([x, y])", [x, y])
        r = self.map_rect()
        return r["x"] + px[0], r["y"] + px[1]

    def click_world(self, x, y, **kw):
        a, b = self.to_page(x, y)
        self.page.mouse.click(a, b, **kw)

    def drag_world(self, x0, y0, x1, y1, steps=12):
        a, b = self.to_page(x0, y0)
        c, d = self.to_page(x1, y1)
        self.page.mouse.move(a, b)
        self.page.mouse.down()
        self.page.mouse.move((a + c) / 2, (b + d) / 2, steps=steps)
        self.page.mouse.move(c, d, steps=steps)
        self.page.mouse.up()

    def wait_version(self, v, timeout=8000):
        self.page.wait_for_function("(v) => window.__ig.S.version >= v", arg=v, timeout=timeout)
        self.page.wait_for_timeout(250)

    def select(self, name):
        row = self.page.locator(".lrow", has_text=name)
        if row.count() == 0:  # the layer is on the other tab (terrain / markup,)
            self.page.locator(".ltab:not(.on)").first.click()
            self.page.wait_for_timeout(100)
        self.page.locator(".lrow", has_text=name).first.click()
        self.page.wait_for_timeout(250)

    def close(self):
        self.page.close()


@pytest.fixture()
def ed(stack):
    eng, port, browser = stack
    build(eng)
    e = Editor(eng, port, browser)
    yield e
    e.close()


def layer(eng, name):
    return C(eng, "get_layer", layer=name)["layer"]


def ext(eng):
    return eng.project.extent_m


# ---------------------------------------------------------------------------------------------


def test_editor_loads_without_errors_and_lists_layers(ed):
    names = ed.page.locator(".lrow .lname").all_inner_texts()
    assert names == ["Mesa", "Hill", "Island"]  # the top of the stack first
    errors = [l for l in ed.logs if l.startswith(("error", "pageerror"))]
    assert errors == [], errors
    assert ed.page.locator(".conn.up").count() == 1  # the live link is up


def test_coordinate_round_trip_under_one_pixel(ed):
    """: random clicks through the UI's coordinate functions come back to < 1 px."""
    rng = random.Random(5)
    r = ed.map_rect()
    worst = 0.0
    for _ in range(60):
        px = [rng.uniform(5, r["w"] - 5), rng.uniform(5, r["h"] - 5)]
        w = ed.js("(p) => window.__ig.coords.pixelToWorld(p)", px)
        back = ed.js("(c) => window.__ig.coords.worldToPixel(c)", w)
        worst = max(worst, abs(back[0] - px[0]), abs(back[1] - px[1]))
    assert worst < 1e-3, worst
    # and with REAL mouse clicks: the click handler's pixel is where the mouse was, and its world coordinate maps back to it
    for _ in range(15):
        x, y = r["x"] + rng.uniform(20, r["w"] - 20), r["y"] + rng.uniform(20, r["h"] - 20)
        ed.page.mouse.click(x, y)
        got = ed.js("window.__ig.hooks.lastClick")
        assert abs(got["pixel"][0] - (x - r["x"])) < 1.0 and abs(got["pixel"][1] - (y - r["y"])) < 1.0
        back = ed.js("(c) => window.__ig.coords.worldToPixel(c)", got["coordinate"])
        assert abs(back[0] - got["pixel"][0]) < 1.0 and abs(back[1] - got["pixel"][1]) < 1.0


def _yellow_centroid(img, cx, cy, half=9):
    """centroid of the engine's vertex-dot colour (255, 235, 120) near a point, or None."""
    sx = sy = n = 0
    for yy in range(max(0, int(cy) - half), min(img.height, int(cy) + half + 1)):
        for xx in range(max(0, int(cx) - half), min(img.width, int(cx) + half + 1)):
            r, g, b = img.getpixel((xx, yy))[:3]
            if r > 235 and 215 < g < 250 and 90 < b < 150:
                sx += xx
                sy += yy
                n += 1
    return (sx / n, sy / n, n) if n else None


@pytest.mark.parametrize("zoom", [False, True])
def test_overlay_and_picture_agree(ed, zoom):
    """The bug class from the v2 screenshot (overlay drawn offset from the map): the engine's own picture carries vertex
    dots (debug mode); where OpenLayers says a vertex is must be where the dot is, in the full view and zoomed in."""
    from io import BytesIO

    from PIL import Image

    ed.js("window.__ig.getMap().getLayers().forEach(l => { if (l.getSource && l.getSource().getFeatures) l.setVisible(false); })")
    ed.js("window.__ig.setDebugRaster(true)")
    if zoom:
        e = ext(ed.eng)
        ed.js("([x, y, r]) => { const v = window.__ig.getMap().getView(); v.setCenter([x, y]); v.setResolution(r); }", [0.69 * e, 0.41 * e, e / 2300])  # about 3.6 m per pixel: the finest zoom the view allowed before v8 D3 let it go closer
    ed.page.wait_for_timeout(2500)
    shot = Image.open(BytesIO(ed.page.locator("#map").screenshot()))
    verts = [p for lname in ("Mesa", "Hill") for p in layer(ed.eng, lname)["shape"]["points"]]
    checked = 0
    worst = 0.0
    r = ed.map_rect()
    for x, y in verts:
        px = ed.js("([x, y]) => window.__ig.coords.worldToPixel([x, y])", [x, y])
        if not (12 < px[0] < r["w"] - 12 and 12 < px[1] < r["h"] - 12):
            continue
        c = _yellow_centroid(shot, px[0], px[1])
        assert c is not None, f"no engine vertex dot near ({x:.0f}, {y:.0f}) m at pixel {px}"
        worst = max(worst, abs(c[0] - px[0]), abs(c[1] - px[1]))
        checked += 1
    assert checked >= (3 if zoom else 6), checked
    assert worst < 1.5, worst


def test_selecting_by_clicking_the_map_and_the_properties_panel(ed):
    e = ext(ed.eng)
    ed.click_world(0.45 * e, 0.55 * e)  # inside Hill (norm 0.45, 0.45)
    ed.page.wait_for_timeout(300)
    assert ed.js("window.__ig.S.selected") == layer(ed.eng, "Hill")["id"]
    assert ed.page.locator(".lrow.sel .lname").inner_text() == "Hill"
    assert ed.page.locator('[data-k="height_m"]').input_value() == "120"
    ed.click_world(0.9 * e, 0.1 * e)  # sea: deselects
    ed.page.wait_for_timeout(300)
    assert ed.js("window.__ig.S.selected") is None
    assert ed.page.locator("#props .ptitle").inner_text() == "Project"


def test_dragging_a_vertex_is_one_move_vertex_history_entry(ed):
    e = ext(ed.eng)
    ed.select("Hill")
    v0 = ed.eng.version
    p = layer(ed.eng, "Hill")["shape"]["points"]
    x, y = p[2]  # the NE corner
    tx, ty = x + 400, y + 300
    ed.drag_world(x, y, tx, ty)
    ed.wait_version(v0 + 1)
    q = layer(ed.eng, "Hill")["shape"]["points"]
    assert len(q) == 4 and q[2] == pytest.approx([tx, ty], abs=MPP * 0.6)  # dropped within ~half a grid cell of the cursor
    last = ed.eng.history[-1]
    assert last["who"] == "user" and "moved point" in last["summary"]
    # it shows in the activity feed, flagged as mine
    ed.page.get_by_role("button", name="Activity").click()
    assert "moved point" in ed.page.locator(".fline.who-user").first.inner_text()


def test_dragging_a_midpoint_inserts_and_alt_click_deletes(ed):
    ed.select("Hill")
    p = layer(ed.eng, "Hill")["shape"]["points"]
    v0 = ed.eng.version
    mx, my = (p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2
    ed.drag_world(mx, my, mx, my + 500)
    ed.wait_version(v0 + 1)
    q = layer(ed.eng, "Hill")["shape"]["points"]
    assert len(q) == 5 and q[1] == pytest.approx([mx, my + 500], abs=MPP)
    assert "points 4 -> 5" in ed.eng.history[-1]["summary"]
    v1 = ed.eng.version
    ed.page.keyboard.down("Alt")
    ed.click_world(q[1][0], q[1][1])
    ed.page.keyboard.up("Alt")
    ed.wait_version(v1 + 1)
    assert len(layer(ed.eng, "Hill")["shape"]["points"]) == 4
    assert "points 5 -> 4" in ed.eng.history[-1]["summary"]


def test_dragging_the_whole_shape_keeps_its_edge_profiles(ed):
    ed.select("Mesa")
    C(ed.eng, "update_layer", layer="Mesa", changes={"edge_profile": {"edges": "1", "profile": {"type": "linear", "width_m": 500}}})
    ed.page.wait_for_timeout(500)
    p0 = layer(ed.eng, "Mesa")["shape"]["points"]
    cx = sum(p[0] for p in p0) / 4
    cy = sum(p[1] for p in p0) / 4
    v0 = ed.eng.version
    ed.drag_world(cx, cy, cx - 700, cy + 400)
    ed.wait_version(v0 + 1)
    p1 = layer(ed.eng, "Mesa")["shape"]["points"]
    assert p1[0][0] - p0[0][0] == pytest.approx(-700, abs=MPP) and p1[0][1] - p0[0][1] == pytest.approx(400, abs=MPP)
    assert layer(ed.eng, "Mesa")["edges"]["overrides"][0]["edges"] == [1]  # the override survived the move


def test_snap_pulls_a_vertex_onto_another_zones_vertex(ed):
    ed.select("Mesa")
    hill = layer(ed.eng, "Hill")["shape"]["points"][2]  # Hill's NE vertex
    mesa = layer(ed.eng, "Mesa")["shape"]["points"][0]
    v0 = ed.eng.version
    # drop the Mesa corner 40 m away from the Hill corner: inside the 60 m snap tolerance
    ed.drag_world(mesa[0], mesa[1], hill[0] + 40, hill[1] + 15)
    ed.wait_version(v0 + 1)
    got = layer(ed.eng, "Mesa")["shape"]["points"][0]
    assert got == pytest.approx(hill, abs=1.0), (got, hill)


def test_drawing_a_new_zone(ed):
    e = ext(ed.eng)
    ed.page.locator("#addbtn").click()  # the zone tool lives in the Add menu
    ed.page.locator('#addmenu-panel [data-tool="zone"]').click()
    pts = [(0.30, 0.72), (0.40, 0.72), (0.40, 0.80), (0.30, 0.80)]
    v0 = ed.eng.version
    for i, (nx, ny) in enumerate(pts):
        ed.click_world(nx * e, (1 - ny) * e) if i < 3 else ed.page.mouse.dblclick(*ed.to_page(nx * e, (1 - ny) * e))
        ed.page.wait_for_timeout(120)
    ed.wait_version(v0 + 1)
    names = [l["name"] for l in C(ed.eng, "list_layers")]
    assert "Zone 3" in names
    z = layer(ed.eng, "Zone 3")["shape"]["points"]
    assert len(z) in (4, 5)
    assert ed.js("window.__ig.S.selected") == layer(ed.eng, "Zone 3")["id"]
    assert ed.js("window.__ig.S.tool") == "select"  # back to select after drawing


def test_clicking_an_edge_and_applying_a_profile_to_it(ed):
    ed.select("Hill")
    p = layer(ed.eng, "Hill")["shape"]["points"]
    # a point ON edge e1 (vertex 1 -> 2), 30 % of the way along: clicking an edge selects it, it must NOT insert a vertex
    mx, my = p[1][0] + 0.3 * (p[2][0] - p[1][0]), p[1][1] + 0.3 * (p[2][1] - p[1][1])
    v_before = ed.eng.version
    ed.click_world(mx, my)
    ed.page.wait_for_timeout(500)
    assert ed.eng.version == v_before and len(layer(ed.eng, "Hill")["shape"]["points"]) == 4
    assert ed.js("window.__ig.S.selectedEdges") == [1]
    assert "Selected edges: e1" in ed.page.locator("#props").inner_text()
    sel = ed.page.locator('[data-k$=".sel.type"]')
    sel.select_option("cliff")
    ed.page.wait_for_timeout(400)
    v0 = ed.eng.version
    ed.page.locator("#props .profile").nth(1).get_by_role("button", name="Apply").click()
    ed.wait_version(v0 + 1)
    ov = layer(ed.eng, "Hill")["edges"]["overrides"]
    assert ov and ov[0]["edges"] == [1] and ov[0]["profile"]["type"] == "cliff"
    assert "e1" in ed.page.locator("#props .ovr").first.inner_text()


def test_clicking_a_midpoint_handle_inserts_a_vertex(ed):
    ed.select("Hill")
    p = layer(ed.eng, "Hill")["shape"]["points"]
    v0 = ed.eng.version
    ed.click_world((p[1][0] + p[2][0]) / 2, (p[1][1] + p[2][1]) / 2)  # the midpoint handle of e1
    ed.wait_version(v0 + 1)
    q = layer(ed.eng, "Hill")["shape"]["points"]
    assert len(q) == 5 and q[2] == pytest.approx([(p[1][0] + p[2][0]) / 2, (p[1][1] + p[2][1]) / 2], abs=1.0)
    assert "points 4 -> 5" in ed.eng.history[-1]["summary"]


def test_editing_a_number_in_the_properties_panel(ed):
    ed.select("Hill")
    v0 = ed.eng.version
    f = ed.page.locator('[data-k="height_m"]')
    f.fill("175")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    assert layer(ed.eng, "Hill")["height_m"] == 175.0
    assert "height_m 120 -> 175" in ed.eng.history[-1]["summary"]
    # a refused value is reported and the form goes back to the document's value
    ed.page.locator('[data-k="tilt_deg"]').fill("500")
    ed.page.locator('[data-k="tilt_deg"]').press("Enter")
    ed.page.wait_for_timeout(600)
    assert layer(ed.eng, "Hill")["tilt_deg"] != 500


def test_undo_and_redo_with_the_keyboard(ed):
    ed.select("Hill")
    v0 = ed.eng.version
    f = ed.page.locator('[data-k="height_m"]')
    f.fill("160")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    ed.page.locator("#map").click(position={"x": 5, "y": 5})  # focus out of the form
    ed.page.keyboard.press("Control+z")
    ed.wait_version(v0 + 2)
    assert layer(ed.eng, "Hill")["height_m"] == 120.0
    ed.page.keyboard.press("Control+y")
    ed.wait_version(v0 + 3)
    assert layer(ed.eng, "Hill")["height_m"] == 160.0
    ed.page.keyboard.press("Control+z")  # and undo again after a redo
    ed.wait_version(v0 + 4)
    assert layer(ed.eng, "Hill")["height_m"] == 120.0


def test_an_agent_edit_appears_within_half_a_second_and_flashes(ed):
    ed.page.get_by_role("button", name="Activity").click()
    t0 = time.time()
    C(ed.eng, "update_layer", layer="Mesa", changes={"height_m": 260}, reason="the reference shows it higher", _who="agent") if False else __import__("ridgelifter.tools", fromlist=["x"]).call_tool(
        ed.eng, "update_layer", {"layer": "Mesa", "changes": {"height_m": 260}, "reason": "the reference shows it higher", "_who": "agent"}
    )
    ed.page.wait_for_selector(".fline.who-agent", timeout=3000)
    dt = time.time() - t0
    assert dt < 0.5, dt
    line = ed.page.locator(".fline.who-agent").first.inner_text()
    assert "height_m 200 -> 260" in line and "the reference shows it higher" in line
    assert ed.js("window.__ig.S.flash.size") >= 1  # the changed layer flashes
    # a status line the agent posts while it thinks
    __import__("ridgelifter.tools", fromlist=["x"]).call_tool(ed.eng, "status", {"text": "southern coast cliffs", "_who": "agent"})
    ed.page.wait_for_selector(".fline.status", timeout=3000)
    assert "southern coast cliffs" in ed.page.locator(".fline.status").first.inner_text()
    # clicking an entry selects the layer it changed
    ed.page.locator(".fline.who-agent").nth(1).click()
    ed.page.wait_for_timeout(300)
    assert ed.page.locator(".lrow.sel .lname").inner_text() == "Mesa"


def test_the_view_follows_an_edit_from_elsewhere(ed):
    """An edit made through the engine API (the agent's path) moves the outline on the map and refreshes the picture."""
    p = layer(ed.eng, "Hill")["shape"]["points"]
    C(ed.eng, "update_item", layer="Hill", path="vertices[0].position", value=[p[0][0] - 600, p[0][1]], space="m")
    ed.page.wait_for_timeout(900)
    geom = ed.js("window.__ig.S.geometry.find(g => g.name === 'Hill').control[0]")
    assert geom[0] == pytest.approx(p[0][0] - 600, abs=0.01)


def test_warnings_tab_lists_and_focuses(ed):
    C(ed.eng, "update_layer", layer="Mesa", changes={"edge_profile": {"edges": "0", "profile": {"type": "smooth", "width_m": 300}}})
    ed.page.wait_for_timeout(700)
    ed.page.get_by_role("button", name="Warnings").click()
    txt = ed.page.locator("#tabbody").inner_text()
    assert "EDGE_SEAM" in txt
    assert ed.page.locator(".lrow .badge").count() >= 1


def test_reordering_layers_with_the_buttons_changes_composition(ed):
    C(ed.eng, "update_layer", layer="Mesa", changes={"height_mode": "absolute", "height_m": 300, "op": "set"})
    C(ed.eng, "update_layer", layer="Hill", changes={"height_mode": "absolute", "height_m": 100, "op": "set"})
    ed.settle()
    ed.select("Hill")
    v0 = ed.eng.version
    ed.page.get_by_role("button", name="▲").click()
    ed.wait_version(v0 + 1)
    assert [l["name"] for l in C(ed.eng, "list_layers")] == ["Island", "Mesa", "Hill"]


def test_alt_hover_shows_the_layer_stack(ed):
    e = ext(ed.eng)
    a, b = ed.to_page(0.45 * e, 0.55 * e)
    ed.page.keyboard.down("Alt")
    ed.page.mouse.move(a, b)
    ed.page.mouse.move(a + 2, b + 2)
    ed.page.wait_for_selector("#stackpop:not([hidden])", timeout=4000)
    txt = ed.page.locator("#stackpop").inner_text()
    ed.page.keyboard.up("Alt")
    assert "Hill" in txt and "Island" in txt and "height" in txt


def test_world_settings_and_save_as_roundtrip(ed, tmp_path):
    ed.click_world(0.95 * ext(ed.eng), 0.05 * ext(ed.eng))  # nothing selected: the project panel
    ed.page.wait_for_timeout(300)
    f = ed.page.locator('[data-k="w.sea"]')
    f.fill("12")
    f.press("Enter")
    ed.page.wait_for_timeout(800)
    assert ed.eng.project.world["sea_level_m"] == 12.0
    ed.page.locator("#filebtn").click()  # File menu (v7 E14)
    target = str(ed.eng.root / "projects" / "pw_test_island.rl.json")
    # Save as asks the server for the Windows Save dialog (/api/pick); the test answers in the dialog's place
    ed.page.route("**/api/pick", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps({"path": target})))
    ed.page.get_by_role("button", name="Save as…").click()
    ed.page.wait_for_timeout(800)
    assert ed.eng.path is not None and ed.eng.path.name == "pw_test_island.rl.json" and ed.eng.path.exists()
    ed.eng.path.unlink()
    ed.eng.path.with_name("pw_test_island.history.jsonl").unlink(missing_ok=True)
