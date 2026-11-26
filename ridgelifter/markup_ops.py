"""Markup on the map: the person's notes and the agent's proposals, pins, erasing, and turning a drawing into a layer."""

from __future__ import annotations

import time
import numpy as np
from ridgelifter.curves import resample, smooth_keep_bends
from ridgelifter.engine import Engine, current_who
from ridgelifter.model import (
    MARKUP_PURPOSES,
    MARKUP_STATUS,
    NET_KINDS,
    ModelError,
    resolve_colour,
    Project,
    default_layer,
    normalise_layer,
    normalise_markup_item,
)
from ridgelifter.toolkit import _ok, _pts, call_note
from ridgelifter.model import from_world_points
from ridgelifter.layers.network import network_defaults
from ridgelifter.toolkit import _deep_merge


def _markup_layers(p: Project) -> list[dict]:
    return [x for x in p.layers if x["type"] == "markup"]


def _get_markup_layer(p: Project, layer: str | None, purpose: str, who: str, create: bool) -> dict:
    if layer is not None:
        lay = p.layer(layer)
        if lay["type"] != "markup":
            raise ModelError(f"layer {lay['name']!r} is a {lay['type']} layer, not a markup layer")
        return lay
    for lay in _markup_layers(p):
        if lay["purpose"] == purpose and lay["author"] == who:
            return lay
    if not create:
        raise ModelError(f"no markup layer for purpose {purpose!r} by {who!r} yet")
    names = {x["name"] for x in p.layers}
    base = {"notes": "Notes", "proposal": "Proposals", "pins": "Pins"}[purpose] + ("" if who == "user" else f" ({who})")
    nm, k = base, 2
    while nm in names:
        nm, k = f"{base} {k}", k + 1
    d = default_layer("markup")
    d.update({"name": nm, "purpose": purpose, "author": who, "colour": {"notes": "#ff3b6b", "proposal": "#ffb020", "pins": "#35a7ff"}[purpose] if who == "user" else "#ffb020" if purpose != "pins" else "#35c47a"})
    lay = normalise_layer(d)
    p.layers.append(lay)
    return lay


def _find_item(p: Project, item: str, layer: str | None = None) -> tuple[dict, dict]:
    for lay in _markup_layers(p):
        if layer is not None and lay is not p.layer(layer):
            continue
        for it in lay["items"]:
            if it["id"] == item:
                return lay, it
    raise ModelError(f"no markup item {item!r}" + (f" in layer {layer!r}" if layer else "") + "; list_markup shows them")


def _item_out(p: Project, lay: dict, i: int, it: dict, space: str) -> dict:
    return {"id": it["id"], "n": i + 1, "layer": lay["name"], "purpose": lay["purpose"], "kind": it["kind"], "points": from_world_points(it["points"], space, p.extent_m), "space": space, "text": it["text"] or it["label"], "status": it["status"], "author": it["author"], "reply": it["reply"], "thread": it["thread"], "props": it["props"], "colour": it.get("colour") or lay["colour"], "drawn_on": it.get("drawn_on")}


MARKUP_HEAVY = 200  # v8 A4: items in one markup layer beyond which the reply says that markup is for notes


def add_markup(
    eng: Engine,
    kind: str,
    points: list[list[float]],
    space: str = "norm",
    text: str = "",
    layer: str | None = None,
    purpose: str | None = None,
    props: dict | None = None,
    status: str = "open",
    colour: str | None = None,
    drawn_on: dict | None = None,
    reason: str | None = None,
    exact_colour: bool = False,
) -> dict:
    """Draw on the map. kind: pen (freehand path), line, arrow, polygon, text (a label at points[0]), pin (a note at points[0]). points: [[x, y], ...] in `space`. text: the note or label. layer: a markup layer (name or id); omitted, the caller's own layer for `purpose` is used and created on first use ('Proposals (agent)' for the agent, 'Notes' for the person). purpose: 'notes' (default for the person), 'proposal' (the default for the agent: what you suggest the person look at, which they can accept or dismiss), or 'pins'. props: what the stroke means, e.g. {"height_m": 220, "surface": "rock"}, used by markup_to_layer. colour: a preset name (red, orange, yellow, lime, green, teal, cyan, blue, indigo, purple, magenta, pink, brown, white, grey, black) or a hex colour; a hex that is not a preset is moved to the nearest preset unless exact_colour=true; omitted, the layer's default colour is used. drawn_on: {"reference": layer id, "basis": the overlay basis id} when the stroke was drawn over a reference overlay: read the stroke AS DRAWN, do not re-project it for height. The agent's markup never changes the terrain: it is a suggestion on the map."""
    who = current_who()
    pur = purpose or ("proposal" if who != "user" else "notes")
    if pur not in MARKUP_PURPOSES:
        raise ModelError(f"purpose must be one of {list(MARKUP_PURPOSES)}")

    def fn(p: Project) -> dict:
        lay = _get_markup_layer(p, layer, pur, who, True)
        it = normalise_markup_item({"kind": kind, "points": _pts(p, points, space), "text": text, "status": status, "author": who, "props": props or {}, "colour": resolve_colour(colour, exact_colour), "drawn_on": drawn_on})
        lay["items"].append(it)
        if len(lay["items"]) > MARKUP_HEAVY:
            call_note({"code": "W_MARKUP_HEAVY", "severity": "warning", "layer": lay["name"], "message": f"markup layer {lay['name']!r} now holds {len(lay['items'])} items: markup is for notes to the person, a handful of items, not a copy of the data. Names belong on routes, structures on decks."})
        return {"layer": lay["name"], "item_id": it["id"], "n": len(lay["items"])}

    return _ok(eng.edit("add_markup", reason, fn))


def list_markup(eng: Engine, layer: str | None = None, status: str | None = None, purpose: str | None = None, space: str = "norm", author: str | None = None, compact: bool = True, limit: int = 100) -> list[dict]:
    """The person's markup (and the agent's own): items with id, kind, points in `space`, text, status (open / acknowledged / done), author and reply. Filter by layer (name or id), status ('open' = what still needs an answer), purpose ('notes', 'proposal', 'pins') and author ('user' / 'agent'). compact (the default) leaves out the empty fields, the thread and the colour and rounds the points, so a long list stays small; compact=false gives every field. limit: at most this many items (the reply says when more were left out). Read this first when the person says they have marked something up, then act, then close each item with set_markup_status."""
    p = eng.project
    out = []
    for lay in _markup_layers(p):
        if layer is not None and lay is not p.layer(layer):
            continue
        if purpose is not None and lay["purpose"] != purpose:
            continue
        for i, it in enumerate(lay["items"]):
            if (status is None or it["status"] == status) and (author is None or it["author"] == author):
                out.append(_item_out(p, lay, i, it, space))
    more = max(len(out) - limit, 0) if limit and limit > 0 else 0
    if more:
        out = out[:limit]
    if compact:
        slim = []
        for o in out:
            d = {k: v for k, v in o.items() if k not in ("thread", "colour", "drawn_on", "space", "n", "purpose") and v not in ("", None, [], {})}
            d["points"] = [[round(float(a), 4), round(float(b), 4)] for a, b in o["points"]]
            slim.append(d)
        out = slim
    if more:
        out.append({"note": f"{more} more item(s) not shown: raise limit or filter by layer / status / author"})
    return out


def update_markup(eng: Engine, item: str, changes: dict, space: str = "norm", reason: str | None = None, exact_colour: bool = False) -> dict:
    """Change a markup item (by id): any of points (in `space`), text, label, kind, props, status, colour (a preset name: red, orange, yellow, lime, green, teal, cyan, blue, indigo, purple, magenta, pink, brown, white, grey, black; or a hex, moved to the nearest preset unless exact_colour=true)."""

    def fn(p: Project) -> dict:
        lay, it = _find_item(p, item)
        ch = dict(changes)
        if "points" in ch:
            ch["points"] = _pts(p, ch["points"], space)
        if "colour" in ch:
            ch["colour"] = resolve_colour(ch["colour"], exact_colour)
        bad = set(ch) - {"points", "text", "label", "kind", "props", "status", "colour"}
        if bad:
            raise ModelError(f"cannot change {sorted(bad)}; allowed: points, text, label, kind, props, status, colour (use set_markup_status to answer an item)")
        new = normalise_markup_item({**it, **ch})
        lay["items"][lay["items"].index(it)] = new
        return {"item_id": item, "layer": lay["name"]}

    return _ok(eng.edit("update_markup", reason, fn))


def set_markup_status(eng: Engine, item: str, status: str, reply: str | None = None, reason: str | None = None) -> dict:
    """Answer a markup item: status 'acknowledged' (seen, will do), 'done' (handled) or 'open' (reopen), with an optional reply the person sees next to it (it is appended to the item's thread). Always close the items you acted on, so the person can see what was handled."""
    if status not in MARKUP_STATUS:
        raise ModelError(f"status must be one of {list(MARKUP_STATUS)}")
    who = current_who()

    def fn(p: Project) -> dict:
        lay, it = _find_item(p, item)
        it["status"] = status
        if reply:
            it["reply"] = reply
            it["thread"] = [*it["thread"], {"who": who, "text": reply, "time": time.time()}]
        return {"item_id": item, "layer": lay["name"], "status": status}

    return _ok(eng.edit("set_markup_status", reason or f"{status}: {reply[:60]}" if reply else reason, fn))


def erase_markup(eng: Engine, points: list[list[float]], radius_m: float = 40.0, space: str = "m", layer: str | None = None, reason: str | None = None, any_markup: bool = False) -> dict:
    """Eraser: rub out markup along a path. `points` is the path the eraser followed (a single point is a click), `radius_m` its radius, in `space` (default metres). Works only on the user's NOTES layer (or the notes layer named by `layer`): never on proposals, pins, references or terrain, unless any_markup=true (the editor sets it when the selected layer is one of the agent's markup layers). Pen and line strokes lose the part the eraser passed over (a stroke it crosses is split into two items); polygons, arrows, text and pins are removed whole only by a click (a path no longer than the radius), never by a rub. layer: only this markup layer. One history entry per call, so one eraser drag undoes in one step."""
    import numpy as np

    if not points:
        raise ModelError("give the eraser path (at least one point)")

    def fn(p: Project) -> dict:
        path = np.asarray(_pts(p, points, space), dtype=float)
        r = float(radius_m)
        if r <= 0:
            raise ModelError("radius_m must be positive")
        step = max(r * 0.5, 1e-6)
        # densify the eraser path so a fast drag leaves no gaps
        dense = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
            dense.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
        dense = np.asarray(dense)

        def hit(xy: np.ndarray) -> np.ndarray:  # per point: within the eraser's reach
            d = np.hypot(xy[:, None, 0] - dense[None, :, 0], xy[:, None, 1] - dense[None, :, 1])
            return d.min(axis=1) <= r

        removed = split = 0
        #.4 / B8: the eraser acts only on a NOTES layer, and only the active one: the named layer, else the user's notes layer (the one new
        # pen strokes go to). Proposals, pins, references and terrain are never touched. Polygons, arrows, text and pins go only on a click.
        if layer is not None:
            target = p.layer(layer)
            if target["type"] != "markup" or target["purpose"] == "pins" or (target["purpose"] != "notes" and not any_markup):
                raise ModelError(f"the eraser only works on a notes layer (any_markup=true: or an agent markup layer, as the editor sends when one is selected); {target['name']!r} is not one (purpose {target.get('purpose')!r})")  # v6: the editor's eraser follows the selected markup layer
        else:
            notes = [x for x in _markup_layers(p) if x["purpose"] == "notes"]
            target = next((x for x in notes if x["author"] == "user"), notes[0] if notes else None)
        if target is None:
            return {"removed": 0, "split": 0, "note": "there is no notes layer to erase on"}
        click = float(np.hypot(*(path.max(axis=0) - path.min(axis=0)))) <= r
        for lay in [target]:
            keep = []
            for it in lay["items"]:
                pts = np.asarray(it["points"], dtype=float)
                kind = it["kind"]
                if kind in ("pen", "line"):
                    # densify the stroke too, then cut out the touched part
                    dp = [pts[0]]
                    for a, b in zip(pts[:-1], pts[1:]):
                        n = max(int(np.ceil(np.hypot(*(b - a)) / step)), 1)
                        dp.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
                    dp = np.asarray(dp)
                    bad = hit(dp)
                    if not bad.any():
                        keep.append(it)
                        continue
                    pieces, cur = [], []
                    for q, b in zip(dp, bad):
                        if b:
                            if len(cur) >= 2:
                                pieces.append(cur)
                            cur = []
                        else:
                            cur.append([float(q[0]), float(q[1])])
                    if len(cur) >= 2:
                        pieces.append(cur)
                    if not pieces:
                        removed += 1
                        continue
                    for k, pc in enumerate(pieces):
                        keep.append(normalise_markup_item({**it, "id": it["id"] if k == 0 else None, "points": pc, "created": it["created"]}))
                    split += len(pieces) - 1 if len(pieces) > 1 else 0
                elif kind == "polygon":
                    from shapely.geometry import LineString, Point, Polygon

                    reach = (LineString(dense) if len(dense) > 1 else Point(*dense[0])).buffer(r)
                    poly = Polygon(pts)
                    touched = click and reach.intersects(poly if poly.is_valid else poly.buffer(0))
                    if touched:
                        removed += 1
                    else:
                        keep.append(it)
                else:  # arrow, text, pin: removed whole when touched
                    if click and hit(pts).any():
                        removed += 1
                    else:
                        keep.append(it)
            lay["items"] = keep
        return {"removed": removed, "split": split}

    return _ok(eng.edit("erase_markup", reason, fn))


def remove_markup(eng: Engine, item: str | None = None, layer: str | None = None, status: str | None = None, reason: str | None = None) -> dict:
    """Delete markup: one item (by id), or every item of a layer (layer=...) optionally only those with a status (e.g. status='done' clears the finished ones)."""
    if item is None and layer is None:
        raise ModelError("give an item id, or a layer (and optionally a status)")

    def fn(p: Project) -> dict:
        n = 0
        if item is not None:
            lay, it = _find_item(p, item, layer)
            lay["items"].remove(it)
            return {"removed": 1}
        lay = p.layer(layer)
        if lay["type"] != "markup":
            raise ModelError(f"{lay['name']!r} is not a markup layer")
        keep = [it for it in lay["items"] if status is not None and it["status"] != status]
        n = len(lay["items"]) - len(keep)
        lay["items"] = keep
        return {"removed": n}

    return _ok(eng.edit("remove_markup", reason, fn))


def markup_to_layer(eng: Engine, item: str, type: str, name: str | None = None, props: dict | None = None, reply: str | None = None, node_m: float | None = None, smooth: bool = True, reason: str | None = None) -> dict:
    """Turn a markup item into a real layer in one step and mark the item done. type: 'zone' (polygon / closed pen stroke becomes its outline; props e.g. {"op": "extrude", "height_m": 120, "height_mode": "relative"}; the item's own props are used as defaults), 'paint' (polygon of a surface, props {"surface": "rock"}), 'network' (a line / pen / arrow becomes a chain of nodes; props {"kind": "river"|"canyon"|"path"}; 'river', 'canyon' and 'path' are accepted as the type too), or 'hill' (a point or the stroke's centre becomes a hill; props {"height_m": 80, "radius_m": 600}). Freehand strokes are simplified before use. A traced line for a network (a pen stroke, more than 40 points, or whenever node_m is given) keeps its bends: it becomes nodes no further apart than node_m metres (default 3 map cells, at least 30 m) and, with smooth true (default), its small kinks are taken out without flattening the bends (a bend wavelength of ten node spacings keeps its size to within a few per cent)."""
    from shapely.geometry import Polygon

    who = current_who()
    if type in NET_KINDS:  # 'river' / 'canyon' / 'path' as the type
        props = {"kind": type, **(props or {})}
        type = "network"

    def fn(p: Project) -> dict:
        lay, it = _find_item(p, item)
        pts = [list(q) for q in it["points"]]
        merged = {**it["props"], **(props or {})}
        nm = name or (it["text"] or it["label"] or f"{type}_{it['id'][:4]}")[:40]
        existing = {x["name"] for x in p.layers}
        base, k = nm, 2
        while nm in existing:
            nm, k = f"{base} {k}", k + 1
        traced = len(pts) > 40 or it["kind"] == "pen"
        if type == "network" and (traced or node_m is not None):
            step = float(node_m) if node_m is not None else max(3.0 * p.world["metres_per_pixel"], 30.0)
            if step <= 0:
                raise ModelError("node_m must be a distance in metres above 0")
            # a little under `step`, so smoothing (which can stretch a gap) still leaves every gap within node_m
            pts = (smooth_keep_bends(pts, 0.9 * step) if smooth else resample(pts, step)).tolist()
        elif traced:
            tol = max(p.extent_m / 400.0, 5.0)
            if len(pts) >= 3:
                pg = Polygon(pts).buffer(0)
                if not pg.is_empty and pg.geom_type == "Polygon":
                    pts = [list(q) for q in pg.simplify(tol).exterior.coords][:-1]
        d = default_layer(type)
        d["name"] = nm
        if type in ("zone", "paint"):
            if len(pts) < 3:
                raise ModelError(f"a {type} needs an outline of at least 3 points; item {item!r} has {len(pts)}")
            d["shape"] = {"kind": "polygon", "points": pts, "holes": []}
        elif type == "network":
            if len(pts) < 2:
                raise ModelError("a network needs a line of at least 2 points")

            d["defaults"] = network_defaults(merged.get("kind", "river"))
            d["nodes"] = [{"id": f"n{i + 1}", "x": q[0], "y": q[1]} for i, q in enumerate(pts)]
            d["links"] = [[f"n{i + 1}", f"n{i + 2}"] for i in range(len(pts) - 1)]
            merged.pop("kind", None) if "kind" in d and merged.get("kind") == d.get("kind") else None
        elif type == "hill":
            arr = np.asarray(pts, dtype=float)
            d["center"] = [float(arr[:, 0].mean()), float(arr[:, 1].mean())]
            if len(pts) >= 3 and "radius_m" not in merged:
                merged["radius_m"] = float(max(Polygon(pts).buffer(0).area, 1.0) ** 0.5 / 1.77) or 300.0
        else:
            raise ModelError("type must be zone, paint, network or hill")

        d = _deep_merge(d, merged)
        newl = normalise_layer(d)
        p.layers.append(newl)
        it["status"] = "done"
        msg = reply or f"built as {type} layer {nm!r}"
        it["reply"] = msg
        it["thread"] = [*it["thread"], {"who": who, "text": msg, "time": time.time()}]
        return {"layer_id": newl["id"], "layer": nm, "item_id": item}

    return _ok(eng.edit("markup_to_layer", reason, fn))


def pins(eng: Engine, action: str = "list", x: float | None = None, y: float | None = None, text: str | None = None, id: str | None = None, reply: str | None = None, space: str = "norm", include_done: bool = False, reason: str | None = None) -> dict:
    """Notes pinned to a spot on the map (a pins markup layer; the shared channel between the person and the agent). action: 'list' (open pins; include_done=true adds finished ones), 'add' (x, y in `space`, text), 'reply' (id, reply: answers and keeps it open), 'resolve' (id, optional reply: marks it done), 'reopen' (id), 'remove' (id). The person drops pins in the editor with the pin tool; list them, deal with them, resolve them with a reply."""
    who = current_who()
    if action == "list":
        out = []
        for lay in _markup_layers(eng.project):
            if lay["purpose"] != "pins":
                continue
            for i, it in enumerate(lay["items"]):
                if include_done or it["status"] != "done":
                    out.append(_item_out(eng.project, lay, i, it, space))
        return {"ok": True, "pins": out}
    if action == "add":
        if x is None or y is None or not text or not text.strip():
            raise ModelError("add needs x, y and text")
        r = add_markup(eng, "pin", [[x, y]], space, text, None, "pins", None, "open", reason)
        return {"ok": True, "pin_id": r["item_id"], "layer": r["layer"]}
    if id is None:
        raise ModelError(f"{action} needs the pin id")
    if action == "remove":
        remove_markup(eng, id, None, None, reason)
        return {"ok": True, "removed": id}
    if action in ("reply", "resolve", "reopen"):
        st = {"reply": None, "resolve": "done", "reopen": "open"}[action]
        if action == "reply" and not reply:
            raise ModelError("reply needs text")

        def fn(p: Project) -> dict:
            lay, it = _find_item(p, id)
            if st:
                it["status"] = st
            if reply:
                it["reply"] = reply
                it["thread"] = [*it["thread"], {"who": who, "text": reply, "time": time.time()}]
            return {"pin_id": id, "status": it["status"]}

        return _ok(eng.edit("pins", reason or f"{action} pin {id}", fn))
    raise ModelError("action must be list, add, reply, resolve, reopen or remove")
