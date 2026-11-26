"""v4 phase V1 editor side: the layers panel (tabs, groups), the eye button's fixed box, colour per stroke, the eraser,
the lag indicator. Headless Chromium against a real engine; needs editor/dist rebuilt (npm run build)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tests.editor.test_editor_basics import C, ed, stack  # noqa: E402,F401  (fixtures)


def _errors(ed):
    return [l for l in ed.logs if l.startswith(("error", "pageerror"))]


def test_eye_button_has_the_same_box_in_both_states(ed):  #.1
    btn = ed.page.locator(".lrow", has_text="Hill").locator(".eye")
    a = btn.bounding_box()
    btn.click()
    ed.page.wait_for_timeout(600)
    b = ed.page.locator(".lrow", has_text="Hill").locator(".eye").bounding_box()
    assert (round(a["width"]), round(a["height"])) == (round(b["width"]), round(b["height"]))
    assert _errors(ed) == []


def test_layers_panel_is_above_properties_on_the_right_with_two_tabs(ed):
    lay, props = ed.page.locator("#layers").bounding_box(), ed.page.locator("#props").bounding_box()
    assert lay["y"] < props["y"] and abs(lay["x"] - props["x"]) < 2  # one column, layers above properties
    assert ed.page.locator("#layers .ltab").count() == 2
    C(ed.eng, "markup", action="add", args={"kind": "pin", "points": [[1000.0, 1000.0]], "space": "m", "text": "n"})
    ed.page.wait_for_timeout(700)
    names = ed.page.locator(".lrow .lname").all_inner_texts()
    assert not any(n.startswith(("Notes", "Pins", "Proposals")) for n in names)  # markup is on the other tab
    ed.page.locator('.ltab[data-tab="markup"]').click()
    names = ed.page.locator(".lrow .lname").all_inner_texts()
    assert any(n.startswith(("Notes", "Pins", "Proposals")) for n in names) and "Hill" not in names  # the agent's marks go to the Proposals layer


def test_groups_fold_and_hide_together(ed):
    C(ed.eng, "update_layer", layer="Hill", changes={"group": "Hills"})
    C(ed.eng, "update_layer", layer="Mesa", changes={"group": "Hills"})
    ed.page.wait_for_timeout(700)
    assert ed.page.locator(".lgroup").count() == 1
    assert ed.page.locator(".lrow", has_text="Hill").count() == 1
    ed.page.locator(".lgroup .caret").click()  # fold
    assert ed.page.locator(".lrow", has_text="Hill").count() == 0
    ed.page.locator(".lgroup .caret").click()  # unfold
    ed.page.locator(".lgroup .eye").click()  # hide both, one history entry
    ed.page.wait_for_timeout(700)
    assert not ed.eng.project.layer("Hill")["visible"] and not ed.eng.project.layer("Mesa")["visible"]
    assert _errors(ed) == []


def test_stroke_colour_survives_reload_and_the_status_bar_shows_versions(ed):
    r = C(ed.eng, "markup", action="add", args={"kind": "pen", "points": [[1000.0, 1000.0], [2000.0, 1500.0]], "space": "m", "colour": "#12ab34"})
    ed.page.wait_for_timeout(700)
    before = ed.eng.project.layer(r["layer"])["items"][0]["colour"]  # the agent's marks take the agent's own colour, whatever was asked
    ed.page.reload()
    ed.page.wait_for_selector("body[data-ready='1']", timeout=20000)
    ed.settle()
    assert ed.eng.project.layer(r["layer"])["items"][0]["colour"] == before
    txt = ed.page.locator("#lagind").inner_text()
    assert txt.startswith("drawn: v") and "live: v" in txt


def test_lag_indicator_turns_amber_when_the_map_cannot_keep_up(ed):
    # pretend the engine announced a newer version than the map has drawn, and stop the map from catching up
    ed.js("() => { window.__ig.refresh = async () => {}; window.__ig.S.liveVersion = window.__ig.S.version + 2; }")
    ed.page.wait_for_timeout(2600)
    assert "amber" in (ed.page.locator("#lagind").get_attribute("class") or "")
    ed.js("() => { window.__ig.S.liveVersion = 0; }")
    ed.page.wait_for_timeout(600)
    assert "amber" not in (ed.page.locator("#lagind").get_attribute("class") or "")
