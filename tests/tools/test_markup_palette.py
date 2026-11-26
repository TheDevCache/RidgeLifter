"""The markup colour palette, colour names, and compact markup listing."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import MARKUP_PALETTE, ModelError, resolve_colour  # noqa: E402
from tests.fixtures import C, mk  # noqa: E402


def test_palette_has_16_unique_presets():
    assert len(MARKUP_PALETTE) == 16
    assert len({c["hex"] for c in MARKUP_PALETTE}) == 16 and len({c["name"] for c in MARKUP_PALETTE}) == 16


def test_colour_names_hex_and_nearest():
    assert resolve_colour("red") == "#ff3b6b"
    assert resolve_colour("#ff3b6b") == "#ff3b6b"
    assert resolve_colour("#fe3a6a") == "#ff3b6b"  # not a preset: the nearest one
    assert resolve_colour("#123456", exact=True) == "#123456"
    assert resolve_colour(None) == "" and resolve_colour("") == ""
    with pytest.raises(ModelError):
        resolve_colour("mauve-ish")


def test_add_markup_colour_goes_to_nearest_preset_unless_exact(tmp_path):
    eng = mk(tmp_path)
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.5, 0.5]], "text": "a", "colour": "#fe3a6a"})
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.4, 0.5]], "text": "b", "colour": "#fe3a6a", "exact_colour": True})
    C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.3, 0.5]], "text": "c", "colour": "blue"})
    items = C(eng, "markup", action="list", args={"compact": False})
    cols = {i["text"]: i["colour"] for i in items}
    assert cols["a"] == "#ff3b6b" and cols["b"] == "#fe3a6a" and cols["c"] == "#35a7ff"


def test_schema_serves_the_palette_and_the_anchor_help(tmp_path):
    s = C(mk(tmp_path), "schema")
    assert len(s["markup_palette"]) == 16
    assert "bottom" in s["anchors_help"]


def test_list_markup_is_compact_and_filters(tmp_path):
    eng = mk(tmp_path)
    for k in range(5):
        C(eng, "markup", action="add", args={"kind": "pin", "points": [[0.1 * (k + 1), 0.5]], "text": f"n{k}"})
    full = C(eng, "markup", action="list", args={"compact": False})
    slim = C(eng, "markup", action="list")
    assert len(full) == len(slim) == 5
    assert "thread" in full[0] and "thread" not in slim[0]
    assert len(C(eng, "markup", action="list", args={"limit": 2})) == 3  # two items and the 'more' note
    who = full[0]["author"]
    assert len(C(eng, "markup", action="list", args={"author": who})) == 5 and C(eng, "markup", action="list", args={"author": "nobody"}) == []
