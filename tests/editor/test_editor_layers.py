"""v3 phase P3 editor: the new tools driven by a real headless Chromium against a real engine process: place a hill and drag its
handles, draw a river / path, edit nodes, paint a polygon and a brush stroke, the Finished view, the export button, generic fill fields."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import tests.editor.test_editor_basics as P2  # noqa: E402
from tests.editor.test_editor_basics import C, Editor, ext, layer, stack  # noqa: E402,F401  (stack is the module-scoped server+browser fixture)

from ridgelifter.tools import call_tool  # noqa: E402


@pytest.fixture()
def ed(stack):
    eng, port, browser = stack
    P2.build(eng)
    e = Editor(eng, port, browser)
    yield e
    e.close()


def snap_off(ed):
    if "on" in (ed.page.locator("#snap").get_attribute("class") or "").split():  # Snap is a toggle button now
        ed.page.locator("#snap").click()
    ed.page.wait_for_timeout(100)


def click_tool(ed, name):
    """A global or contextual button when the toolbar shows one, otherwise the tool in the Add menu (v7 E15)."""
    btn = ed.page.locator(f'#toolbar .grp [data-tool="{name}"]')
    if btn.count() == 0:
        ed.page.locator("#addbtn").click()
        btn = ed.page.locator(f'#addmenu-panel [data-tool="{name}"]')
    btn.first.click()
    ed.page.wait_for_timeout(150)


def draw_line(ed, pts, finish_dbl=True):
    e = ext(ed.eng)
    for i, (nx, ny) in enumerate(pts):
        x, y = nx * e, (1 - ny) * e
        if i == len(pts) - 1 and finish_dbl:
            ed.page.mouse.dblclick(*ed.to_page(x, y))
        else:
            ed.click_world(x, y)
        ed.page.wait_for_timeout(120)


def errors(ed):
    return [l for l in ed.logs if l.startswith(("error", "pageerror"))]


def test_place_a_hill_and_drag_its_handles(ed):
    e = ext(ed.eng)
    snap_off(ed)
    click_tool(ed, "hill")
    v0 = ed.eng.version
    ed.click_world(0.2 * e, 0.3 * e)
    ed.wait_version(v0 + 1)
    names = [l["name"] for l in C(ed.eng, "list_layers")]
    assert "Hill 1" in names
    h = layer(ed.eng, "Hill 1")
    assert h["type"] == "hill" and h["center"] == pytest.approx([0.2 * e, 0.3 * e], abs=e / 700)
    assert ed.js("window.__ig.S.selected") == h["id"] and ed.js("window.__ig.S.tool") == "select"
    # the properties panel is the hill's
    assert ed.page.locator('[data-k="radius_m"]').input_value() == str(int(h["radius_m"]))
    # drag the centre (the diamond)
    v1 = ed.eng.version
    cx, cy = h["center"]
    ed.drag_world(cx, cy, cx + 600, cy + 300)
    ed.wait_version(v1 + 1)
    h2 = layer(ed.eng, "Hill 1")
    assert h2["center"] == pytest.approx([cx + 600, cy + 300], abs=MPP_TOL())
    assert "moved the hill" in (ed.eng.history[-1]["reason"] or "")
    # drag the radius handle (the orange square, on the long axis: north for rotation 0) outward
    geom = C(ed.eng, "get_layer", layer="Hill 1", detail="geometry")[0]
    ax, ay = geom["axis"]
    a = geom["semi_major_m"]
    hx, hy = geom["center"][0] + ax * a, geom["center"][1] + ay * a
    v2 = ed.eng.version
    ed.drag_world(hx, hy, hx + ax * 400, hy + ay * 400)
    ed.wait_version(v2 + 1)
    assert layer(ed.eng, "Hill 1")["radius_m"] == pytest.approx(h["radius_m"] + 400, abs=2 * MPP_TOL())
    assert errors(ed) == []


def MPP_TOL():
    return P2.MPP


def test_clicking_a_hill_selects_it_and_the_profile_can_change(ed):
    e = ext(ed.eng)
    C(ed.eng, "add_layer", type="hill", name="Knoll", points=[[0.25 * e, 0.7 * e]], space="m", props={"radius_m": 500, "height_m": 90})
    ed.page.wait_for_timeout(800)
    ed.click_world(0.25 * e, 0.7 * e)
    ed.page.wait_for_timeout(300)
    assert ed.js("window.__ig.S.selected") == layer(ed.eng, "Knoll")["id"]
    v0 = ed.eng.version
    ed.page.locator('[data-k="profile.type"]').select_option("mesa")
    ed.wait_version(v0 + 1)
    assert layer(ed.eng, "Knoll")["profile"]["type"] == "mesa"
    assert ed.page.locator('[data-k="profile.flat_fraction"]').count() == 1  # the preset's own parameter appears
    assert errors(ed) == []


def test_draw_a_river_with_the_river_tool(ed):
    click_tool(ed, "river")
    v0 = ed.eng.version
    draw_line(ed, [(0.45, 0.45), (0.47, 0.6), (0.44, 0.75), (0.46, 0.93)])
    ed.wait_version(v0 + 1)
    r = layer(ed.eng, "River 1")
    assert r["type"] == "network" and r["kind"] == "river" and len(r["nodes"]) == 4 and len(r["links"]) == 3
    assert [l for l in r["links"]][0] == ["n1", "n2"]  # direction = the order drawn (source first)
    # a longitudinal profile is drawn and the water only falls
    ed.page.wait_for_selector('canvas[data-k="riverprofile"]')
    ed.page.wait_for_timeout(600)
    assert "the water only falls" in ed.page.locator("#props").inner_text()
    assert errors(ed) == []


def test_draw_a_path_and_a_canyon(ed):
    click_tool(ed, "path")
    draw_line(ed, [(0.3, 0.6), (0.4, 0.62), (0.5, 0.7)])
    ed.page.wait_for_timeout(600)
    click_tool(ed, "canyon")
    draw_line(ed, [(0.66, 0.3), (0.72, 0.4), (0.7, 0.5)])
    ed.page.wait_for_timeout(600)
    kinds = {l["name"]: l for l in C(ed.eng, "list_layers")}
    assert "Path 1" in kinds and "Canyon 1" in kinds
    assert layer(ed.eng, "Path 1")["kind"] == "path" and layer(ed.eng, "Canyon 1")["kind"] == "canyon"
    assert errors(ed) == []


def _river(ed):
    e = ext(ed.eng)
    nodes = [{"id": "n1", "x": 0.45 * e, "y": 0.6 * e}, {"id": "n2", "x": 0.47 * e, "y": 0.45 * e}, {"id": "n3", "x": 0.45 * e, "y": 0.25 * e}, {"id": "n4", "x": 0.46 * e, "y": 0.05 * e}]
    C(ed.eng, "add_layer", type="network", name="Rv", props={"kind": "river", "nodes": nodes, "links": [["n1", "n2"], ["n2", "n3"], ["n3", "n4"]], "defaults": {"channel_width_m": 40, "depth_m": 8}})
    ed.page.wait_for_timeout(800)
    ed.select("Rv")


def test_node_drag_midpoint_insert_and_alt_delete(ed):
    snap_off(ed)
    _river(ed)
    nodes = {n["id"]: n for n in layer(ed.eng, "Rv")["nodes"]}
    v0 = ed.eng.version
    n2 = nodes["n2"]
    ed.drag_world(n2["x"], n2["y"], n2["x"] + 500, n2["y"] - 100)
    ed.wait_version(v0 + 1)
    moved = {n["id"]: n for n in layer(ed.eng, "Rv")["nodes"]}["n2"]
    assert moved["x"] == pytest.approx(n2["x"] + 500, abs=P2.MPP) and moved["y"] == pytest.approx(n2["y"] - 100, abs=P2.MPP)
    # click a link's midpoint: a node is inserted there
    geom = C(ed.eng, "get_layer", layer="Rv", detail="geometry")[0]
    pl = geom["polylines"][2]["points"]
    mid = pl[len(pl) // 2]
    mids = ed.js("() => window.__ig.S.geometry.length")  # (touch the state so the page is settled)
    v1 = ed.eng.version
    # the handle sits at half the polyline's LENGTH; ask the page where it is
    pos = ed.js("() => { const f = window.__ig.getMap().getLayers().getArray().filter(l => l.getSource && l.getSource().getFeatures).flatMap(l => l.getSource().getFeatures()).filter(f => f.get('role') === 'mid' && f.get('link')[0] === 'n3'); return f[0].getGeometry().getCoordinates(); }")
    ed.click_world(pos[0], pos[1])
    ed.wait_version(v1 + 1)
    assert len(layer(ed.eng, "Rv")["nodes"]) == 5
    assert "split" in ed.eng.history[-1]["summary"].lower() or "nodes" in ed.eng.history[-1]["summary"]
    # alt-click deletes a node
    new = [n for n in layer(ed.eng, "Rv")["nodes"] if n["id"] not in ("n1", "n2", "n3", "n4")][0]
    v2 = ed.eng.version
    ed.page.keyboard.down("Alt")
    ed.click_world(new["x"], new["y"])
    ed.page.keyboard.up("Alt")
    ed.wait_version(v2 + 1)
    assert len(layer(ed.eng, "Rv")["nodes"]) == 4
    assert errors(ed) == []


def test_select_a_node_edit_its_width_and_snap_tools(ed):
    _river(ed)
    e = ext(ed.eng)
    n2 = [n for n in layer(ed.eng, "Rv")["nodes"] if n["id"] == "n2"][0]
    ed.click_world(n2["x"], n2["y"])
    ed.page.wait_for_timeout(400)
    assert ed.js("window.__ig.S.selectedNode") == "n2"
    f = ed.page.locator('[data-k="node.channel_width_m"]')
    v0 = ed.eng.version
    f.fill("75")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    assert [n for n in layer(ed.eng, "Rv")["nodes"] if n["id"] == "n2"][0]["channel_width_m"] == 75
    # emptying the field goes back to inheriting
    v1 = ed.eng.version
    ed.page.locator('[data-k="node.channel_width_m"]').fill("")
    ed.page.locator('[data-k="node.channel_width_m"]').press("Enter")
    ed.wait_version(v1 + 1)
    assert "channel_width_m" not in [n for n in layer(ed.eng, "Rv")["nodes"] if n["id"] == "n2"][0] or [n for n in layer(ed.eng, "Rv")["nodes"] if n["id"] == "n2"][0]["channel_width_m"] is None
    # Extend to sea is offered for rivers
    assert ed.page.get_by_role("button", name="Extend to sea").count() == 1


def test_network_default_fields_edit_the_layer_defaults(ed):
    _river(ed)
    v0 = ed.eng.version
    f = ed.page.locator('[data-k="defaults.channel_width_m"]')
    f.fill("55")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    assert layer(ed.eng, "Rv")["defaults"]["channel_width_m"] == 55.0


def test_paint_polygon_and_brush(ed):
    e = ext(ed.eng)
    click_tool(ed, "paint")
    ed.page.locator("#psurface").select_option("rock")
    v0 = ed.eng.version
    pts = [(0.4, 0.4), (0.5, 0.4), (0.5, 0.5), (0.4, 0.5)]
    for i, (nx, ny) in enumerate(pts):
        (ed.click_world if i < 3 else (lambda x, y: ed.page.mouse.dblclick(*ed.to_page(x, y))))(nx * e, (1 - ny) * e)
        ed.page.wait_for_timeout(120)
    ed.wait_version(v0 + 1)
    p = layer(ed.eng, "Paint rock 1")
    assert p["type"] == "paint" and p["surface"] == "rock" and len(p["shape"]["points"]) >= 3
    assert ed.js("window.__ig.S.selected") == p["id"]
    # brush strokes go onto the selected paint layer
    click_tool(ed, "brush")
    v1 = ed.eng.version
    a, b = ed.to_page(0.6 * e, 0.4 * e)
    c, d = ed.to_page(0.7 * e, 0.45 * e)
    ed.page.mouse.move(a, b)
    ed.page.mouse.down()
    ed.page.mouse.move((a + c) / 2, (b + d) / 2, steps=8)
    ed.page.mouse.move(c, d, steps=8)
    ed.page.mouse.up()
    ed.wait_version(v1 + 1)
    assert len(layer(ed.eng, "Paint rock 1")["strokes"]) == 1
    assert ed.js("window.__ig.S.tool") == "brush"  # stays on the brush
    assert errors(ed) == []


def test_add_a_rule_from_the_layers_panel_and_edit_it(ed):
    ed.page.locator("#addrule").click()
    ed.page.wait_for_selector("#modal form")
    ed.page.locator("#modal input").nth(0).fill("Peaks")
    ed.page.locator("#modal select").first.select_option("snow")
    ed.page.locator("#modal input").nth(1).fill("90")
    ed.page.locator("#modal button[type=submit]").click()
    ed.page.wait_for_timeout(800)
    p = layer(ed.eng, "Peaks")
    assert p["rule"]["above_m"] == 90
    ed.select("Peaks")
    v0 = ed.eng.version
    f = ed.page.locator('[data-k="rule.above_m"]')
    f.fill("140")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    assert layer(ed.eng, "Peaks")["rule"]["above_m"] == 140


def test_finished_view_requests_the_finished_raster(ed):
    reqs = []
    ed.page.on("request", lambda r: reqs.append(r.url) if "/api/raster" in r.url else None)
    ed.page.locator("#finalbtn").click()
    ed.page.wait_for_timeout(5000)
    assert any("final=1" in u for u in reqs), reqs[-3:]
    assert ed.page.locator("#finalbtn.on").count() == 1
    ed.page.locator("#finalbtn").click()
    ed.page.wait_for_timeout(500)
    assert errors(ed) == []


def test_finishing_settings_and_export_button(ed, stack):
    eng, port, browser = stack
    ed.page.locator('details[data-sec="noise"] summary').click()
    f = ed.page.locator('[data-k="detail.noise.base_amplitude"]')
    v0 = ed.eng.version
    f.fill("9")
    f.press("Enter")
    ed.wait_version(v0 + 1)
    assert eng.project.world["detail"]["noise"]["base_amplitude"] == 9.0
    f = ed.page.locator('[data-k="detail.noise.base_amplitude"]')
    f.fill("")
    f.press("Enter")
    ed.page.wait_for_timeout(800)
    assert "noise" not in eng.project.world["detail"] or "base_amplitude" not in eng.project.world["detail"]["noise"]
    ed.page.locator("#exportbtn").click()
    ed.page.wait_for_function("document.querySelector('#toasts') && document.querySelector('#toasts').innerText.includes('exported')", timeout=60000)
    out = Path(eng.workdir) / "export"
    assert (out / "heightmap.png").exists() and (out / "metadata.json").exists()


def test_a_mountain_zone_fill_is_editable_from_the_panel(ed):
    ed.select("Mesa")
    v0 = ed.eng.version
    ed.page.locator('[data-k="fill.type"]').select_option("mountain")
    ed.wait_version(v0 + 1)
    assert layer(ed.eng, "Mesa")["fill"]["type"] == "mountain"
    v1 = ed.eng.version
    f = ed.page.locator('[data-k="fill.rise_m"]')
    f.fill("420")
    f.press("Enter")
    ed.wait_version(v1 + 1)
    assert layer(ed.eng, "Mesa")["fill"]["rise_m"] == 420
    # a nested object is edited as JSON
    v2 = ed.eng.version
    ta = ed.page.locator('[data-k="fill.side_ridges"]')
    ta.fill('{"density": 0.9, "length_m": 800, "angle_spread_deg": 30}')
    ta.press("Tab")
    ed.wait_version(v2 + 1)
    assert layer(ed.eng, "Mesa")["fill"]["side_ridges"]["density"] == 0.9
    assert errors(ed) == []


def test_layers_list_icons_and_delete_a_hill(ed):
    e = ext(ed.eng)
    C(ed.eng, "add_layer", type="hill", name="Knoll", points=[[0.25 * e, 0.7 * e]], space="m")
    ed.page.wait_for_timeout(800)
    assert ed.page.locator(".lrow", has_text="Knoll").locator(".licon").inner_text() == "▲"
    ed.select("Knoll")
    ed.page.get_by_role("button", name="Delete").click()
    ed.page.wait_for_timeout(600)
    assert "Knoll" not in [l["name"] for l in C(ed.eng, "list_layers")]
