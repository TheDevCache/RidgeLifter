"""v8 A4: markup is for notes: more than 200 items in one layer gets W_MARKUP_HEAVY in the reply of the add that crosses the line."""

from __future__ import annotations

from tests.fixtures import C, mk


def _add(eng, i):
    return C(eng, "markup", action="add", _who="user", args={"kind": "pin", "points": [[0.3 + (i % 20) * 0.01, 0.3 + (i // 20) * 0.01]], "space": "norm", "text": f"note {i}", "purpose": "notes"})


def test_the_201st_item_in_a_markup_layer_warns(tmp_path):
    eng = mk(tmp_path)
    codes = []
    for i in range(205):
        r = _add(eng, i)
        codes.append([w["code"] for w in r.get("warnings", [])] if isinstance(r.get("warnings"), list) else list(r.get("warnings") or {}))
    assert all("W_MARKUP_HEAVY" not in c for c in codes[:200])
    assert "W_MARKUP_HEAVY" in codes[200]
    assert "W_MARKUP_HEAVY" in codes[204]


def test_the_agent_guidance_says_it():
    from ridgelifter.agent_guidance import METHOD

    assert "Markup is for notes" in METHOD
