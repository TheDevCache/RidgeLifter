""".1 / 2.3: vertex addressing by stable id, and welds (merged vertices).

A drawn shape (island, zone, paint, dunes, relief, land) keeps `shape["vids"]`, one id per point, parallel to `shape["points"]` (model._fix_ids). A zone with
top 'vertices' also keeps `shape["vtops"]`, one height per point (or None). Welds live in project.meta["welds"]:
{weld_id: [[layer_id, vertex_id], ...]}; the members of a weld share one position (and one height when both layers use vertex heights).
"""
from __future__ import annotations

from typing import Callable

from ridgelifter.model import ModelError, Project


def _edges_cfg(layer: dict) -> dict:
    if layer["type"] == "island":
        return layer["coast"]
    if layer["type"] == "zone":
        return layer["edges"]
    raise ModelError(f"{layer['name']!r} is a {layer['type']} layer: it has no edge profiles")


def _remap_edge_ids(layer: dict, fn: Callable[[int], list[int]]) -> None:
    """After a vertex insert/delete: rewrite every stored edge number (profile overrides and the ramp)."""
    cfg = _edges_cfg(layer) if layer["type"] in ("island", "zone") else None
    if cfg is None:
        return
    keep = []
    for ov in cfg["overrides"]:
        ids = sorted({j for i in ov["edges"] for j in fn(i)})
        if ids or not ov["edges"]:
            keep.append({"edges": ids if ov["edges"] else [], "profile": ov["profile"]})
    cfg["overrides"] = keep
    if layer["type"] == "zone" and layer["ramp"]:
        ids = sorted({j for i in layer["ramp"]["edges"] for j in fn(i)})
        layer["ramp"]["edges"] = ids if layer["ramp"]["edges"] else []


OUTLINE_TYPES = ("island", "zone", "paint", "dunes", "relief", "land", "deck")  # v7.2 A2: every layer type with a drawn outline takes the same shape input (points + space, holes, derived shapes) and the same `vertices` items


def has_vertices(lay: dict) -> bool:
    return lay.get("type") in OUTLINE_TYPES and lay.get("shape", {}).get("kind") in ("polygon", "spline")


def index_of(lay: dict, ref) -> int:
    """A vertex reference (an int index, a digit string, or a vertex id such as 'v7') -> its index in the point list."""
    sh = lay["shape"]
    n = len(sh["points"])
    if isinstance(ref, bool):
        raise ModelError("a vertex is an index or an id like 'v7'")
    if isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        i = int(ref)
        if not 0 <= i < n:
            raise ModelError(f"vertex {i} does not exist: {lay['name']!r} has vertices 0..{n - 1}")
        return i
    vids = sh.get("vids") or []
    if ref in vids:
        return vids.index(ref)
    raise ModelError(f"{lay['name']!r} has no vertex {ref!r}; its vertex ids are {vids}")


def insert_raw(lay: dict, after: int, pt: list[float]) -> str:
    """Insert a vertex after index `after`; returns its new id. Edge numbers, ids and heights are kept consistent."""
    sh = lay["shape"]
    n = len(sh["points"])
    vids = sh.setdefault("vids", [f"v{i + 1}" for i in range(n)])
    top = max([int(v[1:]) for v in vids if isinstance(v, str) and v[1:].isdigit()] or [0])
    new_id = f"v{top + 1}"
    sh["points"].insert(after + 1, [float(pt[0]), float(pt[1])])
    vids.insert(after + 1, new_id)
    if sh.get("vtops") is not None:
        a, b = sh["vtops"][after], sh["vtops"][(after + 1) % n]
        sh["vtops"].insert(after + 1, None if a is None or b is None else 0.5 * (a + b))
    _remap_edge_ids(lay, lambda i: [i] if i < after else ([i, i + 1] if i == after else [i + 1]))
    return new_id


def delete_raw(lay: dict, index: int) -> str:
    sh = lay["shape"]
    n = len(sh["points"])
    gone = (sh.get("vids") or [None] * n)[index]
    sh["points"].pop(index)
    if sh.get("vids"):
        sh["vids"].pop(index)
    if sh.get("vtops") is not None:
        sh["vtops"].pop(index)
    prev = (index - 1) % n
    _remap_edge_ids(lay, lambda i: [i if i < index else i - 1] if i != index else [prev if prev < index else prev - 1])
    return gone


# --- welds --------------------------------------------------------------------------------------------------


def welds(p: Project) -> dict[str, list[list[str]]]:
    return p.meta.setdefault("welds", {})


def weld_of(p: Project, layer_id: str, vid: str) -> str | None:
    for wid, members in p.meta.get("welds", {}).items():
        if [layer_id, vid] in members:
            return wid
    return None


def members(p: Project, wid: str) -> list[tuple[dict, int]]:
    out = []
    for lid, vid in p.meta.get("welds", {}).get(wid, []):
        try:
            lay = p.layer(lid)
        except ValueError:
            continue
        if has_vertices(lay) and vid in (lay["shape"].get("vids") or []):
            out.append((lay, lay["shape"]["vids"].index(vid)))
    return out


def new_weld_id(p: Project) -> str:
    ws = p.meta.get("welds", {})
    n = max([int(k[1:]) for k in ws if k[1:].isdigit()] or [0])
    return f"w{n + 1}"


def drop_member(p: Project, layer_id: str, vid: str) -> None:
    """A vertex was deleted: take it out of its weld; a weld left with fewer than two members dissolves."""
    ws = p.meta.get("welds")
    if not ws:
        return
    for wid in list(ws):
        ws[wid] = [m for m in ws[wid] if m != [layer_id, vid]]
        if len(ws[wid]) < 2:
            del ws[wid]
    if not ws:
        p.meta.pop("welds", None)


def propagate(p: Project, lay: dict, before_points: list[list[float]] | None = None, before_tops: list | None = None) -> int:
    """After a shape edit: every vertex of `lay` that moved (or changed height) and belongs to a weld moves its partners too. Returns how many
    partner vertices moved. `before_points` is the point list before the edit (same length); without it every welded vertex counts as moved."""
    if not has_vertices(lay) or not p.meta.get("welds"):
        return 0
    sh = lay["shape"]
    moved = 0
    for i, vid in enumerate(sh.get("vids") or []):
        wid = weld_of(p, lay["id"], vid)
        if wid is None:
            continue
        pos_changed = before_points is None or len(before_points) != len(sh["points"]) or before_points[i] != sh["points"][i]
        tops = sh.get("vtops")
        top_changed = tops is not None and (before_tops is None or len(before_tops) != len(tops) or before_tops[i] != tops[i])
        if not (pos_changed or top_changed):
            continue
        for other, j in members(p, wid):
            if other is lay and j == i:
                continue
            if other["locked"] and ((pos_changed and other["shape"]["points"][j] != sh["points"][i]) or top_changed):
                raise ModelError(f"vertex {vid!r} is merged with a vertex of the locked layer {other['name']!r}; unlock it or unmerge first")
            if pos_changed and other["shape"]["points"][j] != sh["points"][i]:
                other["shape"]["points"][j] = list(sh["points"][i])
                moved += 1
            if top_changed and other["shape"].get("vtops") is not None:
                other["shape"]["vtops"][j] = tops[i]
                moved += 1
    return moved
