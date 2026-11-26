"""The item lists of a partition layer: border lines and cell labels (5.3d section 13). The bodies of the old tools add_partition_line, set_partition_line, remove_partition_line, set_cell_label
and remove_cell_label. Positions default to world metres here (space "m"), as those tools did."""

from __future__ import annotations

from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, take


def _line(lay: dict, ref: str) -> dict:
    for ln in lay["lines"]:
        if ln["id"] == ref:
            return ln
    raise ModelError(f"no line {ref!r} in {lay['name']!r}; lines: {[x['id'] for x in lay['lines']]}")


def _next_line_id(lay: dict) -> str:
    used = {x["id"] for x in lay["lines"]}
    i = 1
    while f"l{i}" in used:
        i += 1
    return f"l{i}"


def add_line(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a partition line", ("points",), ("space",))
    lid = _next_line_id(lay)
    lay["lines"].append({"id": lid, "points": ctx.pts(a["points"], a.get("space", "m"))})
    ctx.renormalise(lay)
    return {"line": lid}


def update_line(lay: dict, line: str, changes: dict, ctx: ItemCtx) -> dict:
    """Replace the line's points (moving or adding a vertex is an update with the new list). Both cells beside the line follow, because they share it."""
    a = take(changes, "a partition line", ("points",), ("space",))
    _line(lay, line)["points"] = ctx.pts(a["points"], a.get("space", "m"))
    ctx.renormalise(lay)
    return {}


def remove_line(lay: dict, line: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    _line(lay, line)
    lay["lines"] = [x for x in lay["lines"] if x["id"] != line]
    ctx.renormalise(lay)
    return {}


def set_label(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """Move a cell's stored label point (the point that identifies the cell through edits): label, x, y."""
    a = take(item, "a cell label", ("label", "x", "y"), ("space",))
    return _move_label(lay, a["label"], a, ctx)


def update_label(lay: dict, label: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a cell label", ("x", "y"), ("space",))
    return _move_label(lay, label, a, ctx)


def _move_label(lay: dict, label: str, a: dict, ctx: ItemCtx) -> dict:
    c = next((c for c in lay["cells"] if c["label"] == label), None)
    if c is None:
        raise ModelError(f"no cell {label!r} in {lay['name']!r}; cells: {[c['label'] for c in lay['cells']]}")
    (xm, ym), = ctx.pts([[a["x"], a["y"]]], a.get("space", "m"))
    c["x"], c["y"] = xm, ym
    ctx.renormalise(lay)
    return {}


def remove_label(lay: dict, label: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    """Forget a cell label (an orphan, say). If a region still exists there it gets a fresh label."""
    lay["cells"] = [c for c in lay["cells"] if c["label"] != label]
    ctx.renormalise(lay)
    return {}


ITEMS = {
    "lines": ItemList("l", {"points": "[[x, y], ...], at least 2; the ends snap onto other lines or the coast within the layer's snap_m", "space": "m (default) or norm"}, add_line, update_line, remove_line),
    "cell_labels": ItemList("", {"label": "the cell's label (c1, c2, ...); it must exist", "x": "the label point, in `space`", "y": "the label point", "space": "m (default) or norm"}, set_label, update_label, remove_label),
}
