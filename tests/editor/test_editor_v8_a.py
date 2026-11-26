"""v8 phase A in a real browser: the pictures are asked for again and say so (A2), right-drag pans while left-drag works the tools (A3), a heavy map stays fast and readable (A4)."""

from __future__ import annotations

import threading
import time

import pytest

from tests.editor.test_editor_basics import C, DIST, Editor, build, ed, layer, stack  # noqa: F401  (the fixtures are used by name)


def _center(e):
    return e.js("window.__ig.getMap().getView().getCenter()")


# --- A3 --------------------------------------------------------------------------------------------------------------------------


def _zoom_in(e, notches=3):
    """At the full view OpenLayers keeps the map centred, so a pan only sticks once the map is zoomed in."""
    r = e.map_rect()
    e.page.mouse.move(r["x"] + r["w"] / 2, r["y"] + r["h"] / 2)
    for _ in range(notches):
        e.page.mouse.wheel(0, -300)
        e.page.wait_for_timeout(150)
    e.page.wait_for_timeout(400)


def test_right_drag_pans_and_left_drag_still_moves_a_vertex(ed):
    e = ed
    e.select("Hill")
    _zoom_in(e)
    start = _center(e)
    r = e.map_rect()
    x0, y0 = r["x"] + 120, r["y"] + 120  # empty map, away from the layers
    e.page.mouse.move(x0, y0)
    e.page.mouse.down(button="right")
    e.page.mouse.move(x0 + 80, y0 + 40, steps=8)
    e.page.mouse.up(button="right")
    after = _center(e)
    assert abs(after[0] - start[0]) > 1 and abs(after[1] - start[1]) > 1, "the right button must pan the map"
    # the same session: a left-drag on a vertex of the selected layer moves THAT vertex and does not pan
    g = next(g for g in e.js("window.__ig.S.geometry") if g["name"] == "Hill")
    vx, vy = g["control"][0]
    e.js("([x, y]) => window.__ig.getMap().getView().setCenter([x, y])", [vx, vy])  # the vertex must be on screen
    e.page.wait_for_timeout(300)
    before_shape = layer(e.eng, "Hill")["shape"]
    centre_before = _center(e)
    e.drag_world(vx, vy, vx + 300, vy + 300)
    e.page.wait_for_timeout(600)
    assert layer(e.eng, "Hill")["shape"] != before_shape, "the left button drags the vertex"
    c2 = _center(e)
    assert abs(c2[0] - centre_before[0]) < 1 and abs(c2[1] - centre_before[1]) < 1, "a left-drag on a vertex must not pan"


def test_a_left_drag_on_empty_map_draws_a_selection_box_and_does_not_pan(ed):
    e = ed
    e.select("Hill")
    centre = _center(e)
    g = next(g for g in e.js("window.__ig.S.geometry") if g["name"] == "Hill")
    xs = [p[0] for p in g["control"]]
    ys = [p[1] for p in g["control"]]
    # a box around the whole Hill, started and ended on empty ground
    e.drag_world(min(xs) - 500, max(ys) + 500, max(xs) + 500, min(ys) - 500)
    e.page.wait_for_timeout(300)
    sel = e.js("window.__ig.S.selVerts.length")
    assert sel >= 3, f"the box should select the vertices inside it, got {sel}"
    c2 = _center(e)
    assert abs(c2[0] - centre[0]) < 1 and abs(c2[1] - centre[1]) < 1


def test_the_keys_pan_zoom_and_fit(ed):
    e = ed
    _zoom_in(e)
    c0 = _center(e)
    e.page.mouse.move(400, 400)
    e.page.keyboard.press("ArrowRight")
    c1 = _center(e)
    assert c1[0] > c0[0]
    res0 = e.js("window.__ig.getMap().getView().getResolution()")
    e.page.keyboard.press("-")
    res1 = e.js("window.__ig.getMap().getView().getResolution()")
    assert res1 > res0
    e.page.keyboard.press("+")
    assert e.js("window.__ig.getMap().getView().getResolution()") < res1
    e.page.keyboard.press("f")
    ext = e.eng.project.extent_m
    assert abs(_center(e)[0] - ext / 2) < 0.02 * ext and e.js("window.__ig.getMap().getView().getResolution()") > res0, "F fits the whole map"
    assert e.js("window.__ig.S.tool") == "select", "plain F is not the freehand tool any more"


# --- A2 --------------------------------------------------------------------------------------------------------------------------


def test_a_failed_picture_request_is_asked_for_again_and_a_badge_says_so(stack):
    eng, port, browser = stack
    build(eng)
    fails = {"n": 0}
    page = browser.new_page(viewport={"width": 1500, "height": 900})

    def flaky(route):
        if fails["n"] < 3:
            fails["n"] += 1
            route.fulfill(status=503, body="busy")
        else:
            route.continue_()

    page.route("**/api/raster*", flaky)
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("body[data-ready='1']", timeout=20000)
    page.wait_for_function("window.__ig.badges()['2d'].kind === 'retry'", timeout=15000)
    assert "retrying" in page.evaluate("window.__ig.badges()['2d'].text")
    page.wait_for_function("window.__ig.rasterReady()", timeout=40000)  # no page reload: it simply arrives
    assert page.evaluate("window.__ig.badges()['2d'].kind") == ""
    assert fails["n"] == 3
    page.close()


def test_the_editor_loads_while_a_tool_call_holds_the_engine(stack):
    eng, port, browser = stack
    build(eng)
    held = threading.Event()

    def hold():
        with eng.lock:
            held.set()
            time.sleep(8)

    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    page = browser.new_page(viewport={"width": 1500, "height": 900})
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("body[data-ready='1']", timeout=60000)
    page.locator("#layoutsplit").click()
    page.wait_for_function("window.__ig.rasterReady() && window.__ig3d.state().ready", timeout=60000)
    assert page.evaluate("window.__ig.badges()['2d'].kind") == "" and page.evaluate("window.__ig.badges()['3d'].kind") == ""
    t.join()
    page.close()


def test_a_burst_of_agent_edits_refreshes_a_few_times_and_re_reads_only_the_touched_layers(ed):
    e = ed
    e.page.evaluate("window.__reqs = []; const f = window.fetch; window.fetch = (u, o) => { window.__reqs.push([String(u), o && o.body ? String(o.body).slice(0, 80) : '']); return f(u, o); }")
    for i in range(12):
        C(e.eng, "update_layer", layer="Hill", changes={"height_m": 100 + i}, _who="agent")
    e.page.wait_for_timeout(2500)
    reqs = e.js("window.__reqs")
    projects = [r for r in reqs if r[0].endswith("/api/project")]
    assert 1 <= len(projects) <= 6, f"12 edits in a burst should make a handful of refreshes, not {len(projects)}"
    geo = [r for r in reqs if "layer_geometry" in r[0]]
    assert geo, "the geometry of the touched layer is read again"
    assert all('"layer"' in r[1] for r in geo), f"only the layer that changed: {geo[:3]}"


# --- A4 --------------------------------------------------------------------------------------------------------------------------


def _heavy(eng):
    """About the size of the map that drew the screen full: 995 markup items and a network of 2,209 nodes."""
    ext = eng.project.extent_m
    n = 47
    nodes, links = [], []
    for i in range(n):
        for j in range(n):
            nodes.append({"id": f"n{i}_{j}", "x": 0.1 * ext + i * 0.8 * ext / (n - 1), "y": 0.1 * ext + j * 0.8 * ext / (n - 1)})
            if i:
                links.append([f"n{i - 1}_{j}", f"n{i}_{j}"])
            if j and i % 6 == 0:
                links.append([f"n{i}_{j - 1}", f"n{i}_{j}"])
    C(eng, "add_layer", type="network", name="Roads", props={"kind": "path", "nodes": nodes, "links": links, "defaults": {"width_m": 6}})
    items = [{"kind": "line" if k % 3 == 0 else "pin", "points": [[0.1 + (k % 31) * 0.026, 0.1 + (k // 31) * 0.026]] + ([[0.12 + (k % 31) * 0.026, 0.11 + (k // 31) * 0.026]] if k % 3 == 0 else []), "space": "norm", "text": f"road {k}: a name", "purpose": "notes"} for k in range(995)]
    for it in items:
        C(eng, "markup", action="add", args=it, _who="user")


def test_a_heavy_map_pans_and_zooms_smoothly_and_labels_can_be_turned_off(stack):
    eng, port, browser = stack
    build(eng)
    _heavy(eng)
    e = Editor(eng, port, browser)
    e.page.wait_for_timeout(2500)
    assert len(e.js("window.__ig.markupFeatures()")) >= 900
    e.js("""() => { window.__frames = []; let last = performance.now(); const tick = (t) => { window.__frames.push(t - last); last = t; window.__raf = requestAnimationFrame(tick); }; window.__raf = requestAnimationFrame(tick); }""")
    r = e.map_rect()
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    for _ in range(3):
        e.page.mouse.move(cx, cy)
        e.page.mouse.down(button="right")
        e.page.mouse.move(cx + 150, cy + 60, steps=15)
        e.page.mouse.move(cx - 100, cy - 40, steps=15)
        e.page.mouse.up(button="right")
        for _ in range(4):
            e.page.mouse.wheel(0, -240)
            e.page.wait_for_timeout(40)
        for _ in range(4):
            e.page.mouse.wheel(0, 240)
            e.page.wait_for_timeout(40)
    frames = e.js("() => { cancelAnimationFrame(window.__raf); return window.__frames.slice(3); }")
    ordered = sorted(frames)
    p95 = ordered[int(len(ordered) * 0.95)]
    spikes = sum(1 for x in frames if x > 100)
    worst = ordered[-1]
    print(f"[v8 A4] {len(frames)} frames, p95 {p95:.1f} ms, worst {worst:.1f} ms, {spikes} over 100 ms")
    # Software-rendered headless Chromium has no GPU: a picture swap can cost one long frame. The smoothness gate is the p95, with a few such spikes allowed.
    limit = float(__import__("os").environ.get("RIDGELIFTER_MAX_FRAME_MS", "50"))
    assert p95 <= limit, f"95% of frames should be within {limit:.0f} ms; p95 was {p95:.0f} ms"
    # software-rendered headless Chromium on a shared machine shows a handful of long frames (the phase A tree gives 5 too); the p95 gate above is what guards smoothness
    assert spikes <= 8, f"{spikes} frames took over 100 ms"
    # the toggle: no labels at all, then all again
    e.page.select_option("#labelsel", "none")
    assert e.js("window.__ig.S.labels") == "none"
    e.page.select_option("#labelsel", "all")
    e.close()
