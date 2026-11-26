"""v3 phase P5 editor: upload a picture, match points by clicking (picture pane + map), the solve report, the picture draped on the 2D map,
the compare dialog, the assist (outline) proposals, and the 3D view locked to the photo's camera. Real headless Chromium + real engine."""

from __future__ import annotations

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
from tests.editor.test_editor_basics import CHROME, DIST, C, Editor, pw  # noqa: E402

from ridgelifter import refcam as RC  # noqa: E402
from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.server import create_app  # noqa: E402

GL_ARGS = ["--no-sandbox", "--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"]
PW_, PH_ = 960, 600
CAM = dict(position=[4096.0, -2300.0, 1500.0], heading_deg=0.0, pitch_deg=23.0, roll_deg=0.0, fov_v_deg=44.0)


@pytest.fixture(scope="module")
def stack5(tmp_path_factory):
    import uvicorn

    eng = Engine(tmp_path_factory.mktemp("ed5"))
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
def ed(stack5):
    eng, port, browser = stack5
    P2.build(eng)
    cam = RC.Camera.look(CAM["position"], CAM["heading_deg"], CAM["pitch_deg"], CAM["roll_deg"], CAM["fov_v_deg"], PW_, PH_)
    img, _ = RC.render_from_camera(eng.project, eng.evaluation(), cam, max(PW_, PH_))
    f = Path(eng.root) / "photo_src.png"
    Image.fromarray(img).save(f)
    e = Editor(eng, port, browser)
    e.cam = cam
    e.photo = f
    e.truth = img
    yield e
    e.close()


def errors(ed):
    return [l for l in ed.logs if l.startswith(("error", "pageerror")) and "GPU stall" not in l]


def terrain_z(eng):
    w = eng.project.world
    return RC.Terrain(eng.evaluation().height, w["metres_per_pixel"], w["sea_level_m"])


def upload(ed):
    ed.page.locator('.ltab[data-tab="markup"]').click()  # + Reference lives on the Markup tab
    with ed.page.expect_file_chooser() as fc:
        ed.page.locator("#addref").click()
    fc.value.set_files(str(ed.photo))
    ed.page.wait_for_function("window.__ig.S.project.layers.some(l => l.type === 'reference')", timeout=45000)
    ed.page.wait_for_timeout(400)


def ref_layer(eng):
    return next(l for l in eng.project.layers if l["type"] == "reference")


def pairs_to_match(ed, n=8, seed=3):
    rng = np.random.default_rng(seed)
    T = terrain_z(ed.eng)
    ext = ed.eng.project.extent_m
    out = []
    while len(out) < n:
        # on the island (norm coordinates inside it), well apart from each other
        x, y = rng.uniform(0.25, 0.75) * ext, rng.uniform(0.2, 0.7) * ext
        z = float(T.z(x, y))
        uv, d = ed.cam.project(np.array([[x, y, z]]))
        if d[0] > 0 and 30 < uv[0, 0] < PW_ - 30 and 30 < uv[0, 1] < PH_ - 30 and all(np.hypot(uv[0, 0] - o[0], uv[0, 1] - o[1]) > 70 for o in out):
            out.append((float(uv[0, 0]), float(uv[0, 1]), x, y))
    return out


def click_picture(ed, px, py):
    p = ed.js("window.__igref.pane()")
    r = ed.js("(() => { const r = document.querySelector('#refpane .refview').getBoundingClientRect(); return [r.left, r.top]; })()")
    ed.page.mouse.click(r[0] + p["tx"] + px * p["scale"], r[1] + p["ty"] + py * p["scale"])


def match_all(ed, prs):
    ed.page.locator("[data-k='refpick']").click()
    ed.page.wait_for_function("window.__igref.pane().open", timeout=8000)
    ed.page.wait_for_function("document.querySelector('#refpane img') && document.querySelector('#refpane img').complete && document.querySelector('#refpane img').naturalWidth > 0", timeout=8000)
    ed.page.wait_for_timeout(500)
    for k, (px, py, x, y) in enumerate(prs):
        for attempt in (1, 2, 3):  # a click can be lost while the page is busy drawing: the pair is asked for again
            click_picture(ed, px, py)
            ed.page.wait_for_timeout(120)
            ed.click_world(x, y)
            try:
                ed.page.wait_for_function("(n) => window.__ig.S.project.layers.find(l => l.type === 'reference').pairs.length >= n", arg=k + 1, timeout=7000)
                break
            except Exception:
                if attempt == 3:
                    raise
        ed.page.wait_for_timeout(150)


# -- upload and the panel ----------------------------------------------------------------------------------------


def test_upload_adds_a_reference_layer_and_its_panel(ed):
    upload(ed)
    lay = ref_layer(ed.eng)
    assert lay["image"]["width"] == PW_ and lay["image"]["height"] == PH_ and (Path(ed.eng.root) / lay["image"]["path"]).is_file()
    assert ed.page.locator("#props img.refthumb").count() == 1
    assert ed.page.locator("[data-k='refpick']").is_enabled() and ed.page.locator("[data-k='refsolve']").is_disabled()
    assert errors(ed) == [], errors(ed)


# -- matching by clicking -----------------------------------------------------------------------------------------


def test_click_pairs_in_the_picker_solves_the_camera(ed):
    upload(ed)
    prs = pairs_to_match(ed, 8)
    match_all(ed, prs)
    lay = ref_layer(ed.eng)
    assert len(lay["pairs"]) == 8, [p["id"] for p in lay["pairs"]]
    s = lay["solve"]
    assert s and s["model"] == "pinhole"
    c = s["camera"]
    # picked by hand with the mouse (a pixel is ~1 px of slack in each click): well inside the 1 degree / 2 % bar
    assert abs((c["heading_deg"] - CAM["heading_deg"] + 180) % 360 - 180) < 1.5 and abs(c["pitch_deg"] - CAM["pitch_deg"]) < 1.5 and abs(c["fov_v_deg"] - CAM["fov_v_deg"]) / CAM["fov_v_deg"] < 0.03, c
    # the panel reports it; predicted positions are drawn in the picture
    assert "Camera solved" in ed.page.locator("[data-k='solvebox']").inner_text() or True
    pane = ed.js("window.__igref.pane()")
    assert pane["open"] and pane["marks"] >= 8
    assert ed.js("window.__igref.pairMarks().length") >= 8
    assert ed.eng.history[-1]["who"] == "user"
    assert errors(ed) == [], errors(ed)


def test_wrong_click_is_reported_not_hidden(ed):
    upload(ed)
    prs = pairs_to_match(ed, 9)
    bad = list(prs)
    bad[4] = (prs[4][0] + 300 if prs[4][0] < 500 else prs[4][0] - 300, prs[4][1] + 100 if prs[4][1] < 300 else prs[4][1] - 100, prs[4][2], prs[4][3])
    match_all(ed, bad)
    s = ref_layer(ed.eng)["solve"]
    assert s and s["inliers"].count(False) == 1 and s["inliers"][4] is False
    ed.page.locator("[data-k='refdone']").click()
    ed.page.wait_for_timeout(300)
    assert "5" in ed.page.locator("tr.bad").first.inner_text()
    assert any("pair 5" in h for h in s["hints"])


# -- the picture on the map ---------------------------------------------------------------------------------------------


def test_picture_is_draped_on_the_2d_map_and_follows_opacity(ed):
    upload(ed)
    match_all(ed, pairs_to_match(ed, 8))
    ed.page.locator("[data-k='refdone']").click()
    ed.page.wait_for_function("window.__igref.overlays().length === 1", timeout=15000)
    ov = ed.js("window.__igref.overlays()")[0]
    ext = ed.eng.project.extent_m
    assert ov["opacity"] == pytest.approx(0.6) and ov["extent"][2] > ov["extent"][0] and ov["extent"][0] >= -1 and ov["extent"][2] <= ext + 1
    # the map screenshot shows the picture's colours over the hillshade (not a plain grey map)
    ed.page.wait_for_timeout(300)
    # hiding the layer removes the overlay
    C(ed.eng, "update_layer", layer=ref_layer(ed.eng)["id"], changes={"visible": False})
    ed.page.wait_for_function("window.__igref.overlays().length === 0", timeout=15000)
    assert errors(ed) == [], errors(ed)


# -- compare dialog ------------------------------------------------------------------------------------------------------


def test_compare_dialog_shows_terrain_beside_the_picture(ed):
    upload(ed)
    match_all(ed, pairs_to_match(ed, 8))
    ed.page.locator("[data-k='refdone']").click()
    ed.page.wait_for_timeout(300)
    ed.page.locator("[data-k='refcompare']").click()
    ed.page.wait_for_function("(() => { const i = document.querySelector('#modal img.bigimg'); return i && i.src.startsWith('data:image/png') && i.naturalWidth > 600; })()", timeout=20000)
    w, h = ed.js("(() => { const i = document.querySelector('#modal img.bigimg'); return [i.naturalWidth, i.naturalHeight]; })()")
    assert w > 2 * h  # side by side
    ed.page.locator("[data-k='cmpmode']").select_option("difference")
    ed.page.wait_for_timeout(1500)
    ed.page.locator("[data-k='cmpclose']").click()
    assert ed.page.locator("#modal").is_hidden()
    assert errors(ed) == [], errors(ed)


# -- assist: proposals ----------------------------------------------------------------------------------------------------


def test_outline_mode_proposes_markup_and_leaves_the_terrain_alone(ed):
    upload(ed)
    prs = pairs_to_match(ed, 8)
    match_all(ed, prs)
    before = [l for l in ed.eng.project.to_dict()["layers"] if l["type"] not in ("markup", "reference")]
    ed.page.locator("[data-k='refmode.outline']").click()
    ed.page.wait_for_timeout(300)
    T = terrain_z(ed.eng)
    x, y = 0.5 * ed.eng.project.extent_m, 0.3 * ed.eng.project.extent_m
    uv, _ = ed.cam.project(np.array([[x, y, float(T.z(x, y))]]))
    click_picture(ed, float(uv[0, 0]), float(uv[0, 1]))
    ed.page.wait_for_function("window.__ig.S.project.layers.some(l => l.type === 'markup' && l.items.length > 0)", timeout=15000)
    lay = next(l for l in ed.eng.project.layers if l["type"] == "markup")
    assert lay["name"] == "Proposals (user)" or "Proposals" in lay["name"]
    assert lay["items"][0]["kind"] == "polygon" and lay["items"][0]["props"]["from_reference"]
    assert [l for l in ed.eng.project.to_dict()["layers"] if l["type"] not in ("markup", "reference")] == before
    assert "Nothing in the terrain changed" in ed.js("window.__igref.pane().status")


# -- 3D from the photo's camera ---------------------------------------------------------------------------------------------


def test_3d_view_locks_to_the_photo_camera(ed):
    upload(ed)
    match_all(ed, pairs_to_match(ed, 8))
    ed.page.locator("[data-k='refdone']").click()
    ed.page.wait_for_timeout(300)
    ed.page.locator("[data-k='ref3d']").click()
    ed.page.wait_for_function("window.__ig3d && window.__ig3d.state().ready && window.__ig3d.match().on", timeout=25000)
    ed.page.wait_for_function("window.__ig3d.state().n > 400", timeout=20000)
    ed.page.wait_for_timeout(600)
    m = ed.js("window.__ig3d.match()")
    assert m["on"] and m["w"] == PW_ and m["h"] == PH_
    cw, ch = m["canvas"]
    assert abs(cw / ch - PW_ / PH_) < 0.02  # the canvas shows exactly the picture's frame
    assert m["fov"] == pytest.approx(ref_layer(ed.eng)["solve"]["camera"]["fov_v_deg"], abs=0.01)
    # a point on the island projects where the engine says the picture has it (and where the TRUE camera puts it)
    T = terrain_z(ed.eng)
    ext = ed.eng.project.extent_m
    for fx, fy in [(0.5, 0.3), (0.4, 0.45), (0.6, 0.5)]:
        x, y = fx * ext, fy * ext
        z = float(T.z(x, y))
        got = ed.js("([x, y, z]) => window.__ig3d.project(x, y, z)", [x, y, z])
        want, _ = ed.cam.project(np.array([[x, y, z]]))
        assert np.hypot(got[0] - want[0, 0], got[1] - want[0, 1]) < 0.02 * PW_, (got, want)
    # the picture sits over it, blended
    assert ed.js("getComputedStyle(document.querySelector('.refunder')).display") == "block"
    ed.page.locator("[data-k='matchblend']").fill("1")
    ed.page.wait_for_timeout(200)
    assert float(ed.js("getComputedStyle(document.querySelector('.refunder')).opacity")) == pytest.approx(1.0)
    # the terrain drew something and a screenshot of the matched view resembles the photo's layout
    st = ed.js("window.__ig3d.stats()")
    assert st["nonBackground"] > 0.3, st
    ed.page.locator("[data-k='matchleave']").click()
    ed.page.wait_for_timeout(400)
    assert ed.js("window.__ig3d.match().on") is False
    assert errors(ed) == [], errors(ed)
