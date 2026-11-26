"""Layer type `markup` (v6.2 R2): its defaults, validation and how it is stored/evaluated."""

from __future__ import annotations

from ridgelifter.registry import ItemCtx, ItemList, LayerType, fld, pick, register


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError, new_id
from ridgelifter.model import MARKUP_PURPOSES, _fnum, normalise_markup_item


def _normalise_markup(d: dict) -> None:
    if d["purpose"] not in MARKUP_PURPOSES:
        raise ModelError(f"purpose must be one of {list(MARKUP_PURPOSES)}, got {d['purpose']!r}")
    if not isinstance(d["author"], str) or not d["author"]:
        raise ModelError("author must be text ('user' or 'agent')")
    if not isinstance(d["colour"], str) or not d["colour"].startswith("#") or len(d["colour"]) not in (4, 7):
        raise ModelError("colour must be a hex colour like '#ff3b6b'")
    d["opacity"] = _fnum(d, "opacity", 1.0, 0.0, 1.0, "markup layer ")
    d["hide_done"] = bool(d.get("hide_done", False))
    d["in_renders"] = bool(d.get("in_renders", True))
    if not isinstance(d["items"], list):
        raise ModelError("items must be a list of markup items")
    seen = set()
    items = []
    for i, it in enumerate(d["items"]):
        n = normalise_markup_item(it, f"items[{i}]")
        if n["id"] in seen:
            raise ModelError(f"duplicate markup item id {n['id']!r}")
        seen.add(n["id"])
        items.append(n)
    d["items"] = items


def _defaults() -> dict:
    return {
                "purpose": "notes",
                "author": "user",
                "colour": "#ff3b6b",
                "opacity": 1.0,
                "hide_done": False,
                "in_renders": True,
                "items": [],
            }


FIELDS = {
    "purpose": fld("what the layer is for", values={"notes": "the person's notes", "proposal": "the agent's interpretation, to be corrected", "pins": "pins on the map"}),
    "author": fld("who made the layer: user or agent"),
    "colour": fld("the default colour of NEW strokes; each item may carry its own"),
    "opacity": fld("display opacity of the layer"),
    "hide_done": fld("hide items whose status is done"),
    "in_renders": fld("include this layer in render images"),
    "items": fld("[{id, kind, points (world metres), text, label, status, author, reply, thread, props}]"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_markup(d)


# --- the item list: items (5.3d section 13) ---


def _add_item(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """A full markup item (kind, points in world metres, text, label, status...); the engine completes the rest. Returns its id."""
    if not isinstance(item, dict):
        raise ModelError("a markup item is an object {kind, points, text...}")
    new = {**item, "id": item.get("id") or new_id()}
    lay["items"].append(new)
    return {"id": new["id"]}


def _update_item(lay: dict, item: str, changes: dict, ctx: ItemCtx) -> dict:
    it = pick(lay["items"], item, "items")
    changes = {k: v for k, v in changes.items() if k != "space"}  # update_item passes its `space` along; a markup item's points are world metres
    bad = [k for k in changes if k not in it]
    if bad:
        raise ModelError(f"no field {bad} on a markup item to set; its fields: {sorted(it)}")
    it.update(changes)
    return {}


def _remove_item(lay: dict, item: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["items"].remove(pick(lay["items"], item, "items"))
    return {}


ITEMS = {"items": ItemList("", {"kind": "pen | line | arrow | polygon | text | pin", "points": "world metres", "text": "text", "label": "label", "status": "open | done"}, _add_item, _update_item, _remove_item)}

register(LayerType("markup", None, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=ITEMS, tools=('mk_pen', 'mk_line', 'mk_arrow', 'mk_poly', 'mk_text', 'mk_erase', 'ui:palette'), creates=('act:notes_layer', 'mk_pin'), group='Notes'))
