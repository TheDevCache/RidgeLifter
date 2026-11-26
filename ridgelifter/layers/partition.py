"""Layer type `partition` (v6.2 R2): its defaults, validation and how it is stored/evaluated."""

from __future__ import annotations

from ridgelifter.registry import LayerType, fld, register


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.model import normalise_points


def _normalise_partition(d: dict) -> None:
    """: border lines (world metres) and the stored label point of each cell."""
    d["snap_m"] = _num(d, "snap_m", 0.0, 5000.0)
    lines, ids = [], set()
    if not isinstance(d["lines"], list):
        raise ModelError("lines must be a list of {id, points}")
    n = 0
    for i, ln in enumerate(d["lines"]):
        if not isinstance(ln, dict) or "points" not in ln:
            raise ModelError(f"lines[{i}] needs points: [[x, y], ...] in world metres")
        extra = set(ln) - {"id", "points", "name"}
        if extra:
            raise ModelError(f"lines[{i}] has unknown field(s) {sorted(extra)}")
        pts = normalise_points(ln["points"], f"lines[{i}].points")
        if len(pts) < 2:
            raise ModelError(f"lines[{i}] needs at least 2 points")
        lid = ln.get("id")
        if not lid:
            while f"l{n + 1}" in ids or any(f"l{n + 1}" == (x.get("id") if isinstance(x, dict) else None) for x in d["lines"]):
                n += 1
            n += 1
            lid = f"l{n}"
        if not isinstance(lid, str) or lid in ids:
            raise ModelError(f"lines[{i}]: line ids must be unique strings (got {lid!r})")
        ids.add(lid)
        lines.append({"id": lid, "points": pts, "name": str(ln.get("name") or "")})
    d["lines"] = lines
    cells, labels = [], set()
    if not isinstance(d["cells"], list):
        raise ModelError("cells must be a list of {label, x, y}")
    for i, c in enumerate(d["cells"]):
        if not isinstance(c, dict) or "label" not in c or "x" not in c or "y" not in c:
            raise ModelError(f"cells[{i}] needs label, x and y (world metres)")
        lab = c["label"]
        if not isinstance(lab, str) or not lab or lab in labels:
            raise ModelError(f"cells[{i}]: labels must be unique non-empty strings (got {lab!r})")
        labels.add(lab)
        cells.append({"label": lab, "x": _num(c, "x", where=f"cells[{i}]."), "y": _num(c, "y", where=f"cells[{i}].")})
    d["cells"] = cells


def _defaults() -> dict:
    return {
                "lines": [],
                "snap_m": 150.0,
                "cells": [],
            }


FIELDS = {
    "lines": fld("[{'id': 'l1', 'points': [[x, y], ...]}] border lines in world metres; ends snap to other lines / the coast"),
    "snap_m": fld("line ends within this distance snap to other lines or the coast, metres", units='m', range=(0.0, 5000.0)),
    "cells": fld("[{'label': 'c1', 'x': m, 'y': m}]: a stored point inside each cell, so a cell keeps its identity while lines move"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_partition(d)


from ridgelifter.layers.partition_items import ITEMS as _ITEMS  # noqa: E402

register(LayerType("partition", None, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS, tools=('partition',), creates=('partition',), group='Structure'))
