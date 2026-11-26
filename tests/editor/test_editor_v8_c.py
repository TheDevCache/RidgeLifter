"""v8 phase C in a real browser: a road pinned to a deck is joined to it by a dashed line on the 2D map, and a missing deck is marked."""

from __future__ import annotations

from tests.editor.test_editor_basics import C, ed, stack  # noqa: F401  (the fixtures are used by name)


def test_a_road_that_meets_a_deck_is_joined_to_it_on_the_map(ed):
    e = ed.eng.project.extent_m
    C(ed.eng, "add_layer", type="deck", name="bridge", space="m", points=[[0.3 * e, 0.48 * e, 40], [0.7 * e, 0.48 * e, 46], [0.7 * e, 0.52 * e, 46], [0.3 * e, 0.52 * e, 40]],
      props={"form": "slab", "kind": "bridge", "top": "vertices", "thickness_m": 3, "contact": "ends"})
    C(ed.eng, "add_layer", type="network", name="road", space="m", points=[[0.1 * e, 0.5 * e], [0.3 * e, 0.5 * e]], props={"kind": "path"})
    C(ed.eng, "update_item", layer="road", path="nodes[n2]", value={"props": {"meets": {"deck": "bridge"}}})
    ed.settle()
    ed.page.wait_for_function("window.__ig.deckJoins().length >= 1", timeout=8000)
    assert ed.js("window.__ig.deckJoins()") == ["meets"]
    C(ed.eng, "update_item", layer="road", path="nodes[n2]", value={"props": {"meets": {"deck": "nowhere"}}})
    ed.settle()
    ed.page.wait_for_function("window.__ig.deckJoins().includes('missing')", timeout=8000)
