"""v8 phase D3 in a real browser: zooming in asks for a finer window and the cell-size badge says so; zooming out drops back; the 2D view's Detail toggle does the same."""

from __future__ import annotations

import socket
import threading
import time

import pytest

from tests.editor.test_editor_basics import CHROME, DIST, Editor, pw
from tests.editor.test_editor_views_markup import GL_ARGS, errors, go3d
from tests.fixtures import mk

from ridgelifter.server import create_app


@pytest.fixture(scope="module")
def small_stack(tmp_path_factory):
    import uvicorn

    eng = mk(tmp_path_factory.mktemp("edd"), res=65, mpp=8.0)  # a 512 m map: a close look is a 1 m grid of about 260,000 cells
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
def ed(small_stack):
    eng, port, browser = small_stack
    e = Editor(eng, port, browser)
    yield e
    e.close()


def badge3d(e):
    return e.js("(() => { const b = document.querySelector('[data-k=cellbadge]'); return b ? { text: b.textContent, cell: Number(b.dataset.cell), state: b.dataset.state } : null; })()")


def test_zooming_in_3d_swaps_in_a_finer_window_and_the_badge_says_the_cell_size(ed):
    go3d(ed)
    ed.page.wait_for_function("document.querySelector('[data-k=cellbadge]')", timeout=10000)
    far = badge3d(ed)
    assert far["state"] == "map" and far["cell"] >= 2, far
    ed.js("window.__ig3d.setCamera({ distance: 0.6 })")  # about 300 m of ground in view
    ed.page.wait_for_function("document.querySelector('[data-k=cellbadge]').dataset.state === 'fine'", timeout=180000)
    near = badge3d(ed)
    assert near["cell"] <= 1.5 and "detail" in near["text"], near
    ed.js("window.__ig3d.setCamera({ distance: 1 })")
    ed.page.wait_for_function("document.querySelector('[data-k=cellbadge]').dataset.state === 'map'", timeout=15000)
    assert badge3d(ed)["cell"] >= 2
    assert not errors(ed)


def test_the_fine_detail_switch_turns_the_window_off(ed):
    go3d(ed)
    ed.page.locator("[data-k=detail3d]").uncheck()
    ed.js("window.__ig3d.setCamera({ distance: 0.6 })")
    ed.page.wait_for_timeout(1500)
    assert badge3d(ed)["state"] == "map"


def test_the_2d_detail_toggle_shows_the_window_at_a_finer_grid(ed):
    ed.page.wait_for_function("window.__ig.rasterReady()", timeout=15000)
    ed.js("(() => { const v = window.__ig.getMap().getView(); v.setCenter([250, 250]); v.setResolution(0.15); })()")  # about 200 m of ground across
    ed.page.wait_for_timeout(800)
    ed.page.wait_for_function("(() => { const b = document.getElementById('cell2d'); return b && Number(b.dataset.cell) >= 2; })()", timeout=20000)  # the map's own grid until Detail is on
    ed.page.locator("#detail2d").click()
    ed.page.wait_for_function("(() => { const b = document.getElementById('cell2d'); return b && b.dataset.text.startsWith('detail') && Number(b.dataset.cell) <= 1.5; })()", timeout=180000)
    ed.page.locator("#detail2d").click()
    ed.page.wait_for_function("(() => { const b = document.getElementById('cell2d'); return b && Number(b.dataset.cell) >= 2; })()", timeout=20000)
    assert not errors(ed)
