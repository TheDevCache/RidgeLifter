"""Drawings and notes on the map: `markup`."""

from __future__ import annotations

from ridgelifter.toolkit import _one_of, invoke

from ridgelifter.engine import Engine
from ridgelifter.toolkit import tool
import ridgelifter.line_ops as LN
import ridgelifter.markup_ops as MK


@tool("edit", kinds={"list": "read"}, arg="action", default="list")
def markup(eng: Engine, action: str = "list", item: str | None = None, args: dict | None = None, reason: str | None = None):
    """Drawings and notes on the map (pins are markup). action: list (args: layer, status, purpose, author), add (args: kind, points, text, ...), update (item + args: changes), status (item + args: status, reply), erase (args: points, radius_m), remove (item or args), build (item + args: type|kind, name... turns a drawing into a layer), pins (args: action list|add|reply|done, x, y, text)."""
    _one_of(action, ("list", "add", "update", "status", "erase", "remove", "build", "pins"), "action")
    a = dict(args or {})
    if action == "list":
        return invoke(MK.list_markup, eng, **a)
    if action == "add":
        return invoke(MK.add_markup, eng, reason=reason, **a)
    if action == "update":
        return invoke(MK.update_markup, eng, item=item, changes=a.pop("changes", a), reason=reason)
    if action == "status":
        return invoke(MK.set_markup_status, eng, item=item, reason=reason, **a)
    if action == "erase":
        return invoke(MK.erase_markup, eng, reason=reason, **a)
    if action == "remove":
        return invoke(MK.remove_markup, eng, item=item, reason=reason, **a)
    if action == "pins":
        return invoke(MK.pins, eng, reason=reason, **a)
    if "type" in a:
        return invoke(MK.markup_to_layer, eng, item=item, reason=reason, **a)
    return invoke(LN.line_from_markup, eng, item=item, reason=reason, **a)
