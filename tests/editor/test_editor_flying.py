"""v3 phase P6 editor: the Flying tab (8-direction table, thresholds, warning toggle, overlay on the map). Real headless Chromium + real engine."""

from __future__ import annotations

import socket
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.editor.test_editor_basics import CHROME, DIST, Editor, pw  # noqa: E402
from tests.fixtures import C
from tests.tools.test_flying_check import ridge_island  # noqa: E402

from ridgelifter.server import create_app  # noqa: E402

GL_ARGS = ["--no-sandbox", "--use-angle=swiftshader", "--use-gl=angle", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"]


@pytest.fixture()
def ed6(tmp_path):
    import uvicorn

    eng = ridge_island(tmp_path)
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
        e = Editor(eng, port, browser)
        yield e
        e.close()
        browser.close()
    server.should_exit = True
    th.join(timeout=5)


def errors(ed):
    return [l for l in ed.logs if l.startswith(("error", "pageerror")) and "GPU stall" not in l]


def test_overlay_endpoint(ed6):
    import io

    import numpy as np
    from PIL import Image

    r = ed6.page.request.get(ed6.page.url + "api/soaring/overlay.png?dir=W&size=512")
    assert r.status == 200 and r.headers["x-image-extent"]
    a = np.asarray(Image.open(io.BytesIO(r.body())).convert("RGBA"))
    assert a.shape[:2] == (512, 512) and (a[..., 3] > 0).mean() > 0.05
    bad = ed6.page.request.get(ed6.page.url + "api/soaring/overlay.png?dir=up")
    assert bad.status == 400


def test_flying_tab_shows_eight_directions_and_overlay(ed6):
    ed6.page.locator("#tab-flying").click()
    ed6.page.wait_for_selector("#fly-table tr[data-dir='W']", timeout=20000)
    rows = ed6.page.locator("#fly-table tr[data-dir]")
    assert rows.count() == 8
    assert "✗" in ed6.page.locator("#fly-table tr[data-dir='W'] .mark").inner_text()
    # tag a launch facing west: W turns green after the debounced re-check
    C(ed6.eng, "markup", action="add", args={"kind": "pin", "points": [[0.40, 0.5]], "space": "norm", "text": "west launch", "props": {"tag": "launch", "facing_deg": 270}, "purpose": "pins"})
    ed6.page.wait_for_function("document.querySelector(\"#fly-table tr[data-dir='W'] .mark\")?.textContent === '✓'", timeout=20000)
    # overlay on the map
    ed6.page.locator("button[data-overlay='W']").click()
    ed6.page.wait_for_function("window.__ig.getMap().getLayers().getArray().some(l => l.getZIndex() === 3 && l.getOpacity() > 0)", timeout=15000)
    ed6.page.locator("button[data-overlay='W']").click()
    ed6.page.wait_for_function("!window.__ig.getMap().getLayers().getArray().some(l => l.getZIndex() === 3)", timeout=10000)
    assert not errors(ed6), errors(ed6)


def test_thresholds_and_warning_toggle(ed6):
    ed6.page.locator("#tab-flying").click()
    ed6.page.wait_for_selector("#fly-config", timeout=20000)
    inp = ed6.page.locator("input[data-cfg='min_rise_m']")
    inp.fill("500")
    inp.dispatch_event("change")
    ed6.page.wait_for_function("(window.__ig.S.project.meta?.soaring?.min_rise_m) === 500", timeout=10000)
    assert ed6.eng.project.meta["soaring"]["min_rise_m"] == 500
    ed6.page.wait_for_function("document.querySelector(\"#fly-table tr[data-dir='W'] td:nth-child(7)\")?.textContent.includes('soarable face')", timeout=20000)
    ed6.page.locator("#fly-enabled").check()
    ed6.page.wait_for_function("window.__ig.S.warnings.some(w => w.code === 'W_SOARING')", timeout=20000)
    assert not errors(ed6), errors(ed6)
