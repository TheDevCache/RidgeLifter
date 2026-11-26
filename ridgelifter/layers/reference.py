"""Layer type `reference` (v6.2 R2): its defaults, validation and how it is stored/evaluated."""

from __future__ import annotations

from ridgelifter.registry import ItemCtx, ItemList, LayerType, fld, register, take


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.kernel import new_id
from ridgelifter.validate import _num
from typing import Any
from ridgelifter.model import normalise_points


REFERENCE_MODELS = ("auto", "homography", "pinhole")


def normalise_pair(p: Any, where: str = "pair") -> dict:
    if not isinstance(p, dict):
        raise ModelError(f"{where} must be an object {{img: [px, py], map: [x, y], height_m: number | null, label: ''}}")
    extra = set(p) - {"id", "img", "map", "height_m", "label", "enabled"}
    if extra:
        raise ModelError(f"{where} has unknown field(s) {sorted(extra)}")
    img = normalise_points([p.get("img")], f"{where}.img")[0]
    mp = normalise_points([p.get("map")], f"{where}.map")[0]
    h = p.get("height_m")
    if h is not None and (isinstance(h, bool) or not isinstance(h, (int, float)) or h != h or abs(h) == float("inf")):
        raise ModelError(f"{where}.height_m must be a number (metres above sea level) or null (the ground there)")
    return {"id": p.get("id") or new_id(), "img": img, "map": mp, "height_m": None if h is None else float(h), "label": str(p.get("label", "")), "enabled": bool(p.get("enabled", True))}


def _normalise_reference(d: dict) -> None:
    img = d["image"]
    if img is not None:
        if not isinstance(img, dict) or not isinstance(img.get("path"), str) or not all(isinstance(img.get(k), int) and img[k] > 0 for k in ("width", "height")):
            raise ModelError("image must be null or {path, width, height, sha1}")
        d["image"] = {"path": img["path"], "width": int(img["width"]), "height": int(img["height"]), "sha1": str(img.get("sha1", ""))}
    if not isinstance(d["pairs"], list):
        raise ModelError("pairs must be a list")
    seen: set = set()
    pairs = []
    for i, p in enumerate(d["pairs"]):
        n = normalise_pair(p, f"pairs[{i}]")
        if n["id"] in seen:
            raise ModelError(f"duplicate pair id {n['id']!r}")
        seen.add(n["id"])
        pairs.append(n)
    d["pairs"] = pairs
    if d["model"] not in REFERENCE_MODELS:
        raise ModelError(f"model must be one of {list(REFERENCE_MODELS)}, got {d['model']!r}")
    d["opacity"] = _num(d, "opacity", 0.0, 1.0)
    if d["solve"] is not None and not isinstance(d["solve"], dict):
        raise ModelError("solve must be null or the solve_camera result")
    rc = d["rectified"]
    if rc is not None:
        if not isinstance(rc, dict) or not all(k in rc for k in ("file", "heights_file", "region_m", "width", "height", "m_per_px")):
            raise ModelError("rectified must be null or the generate(kind='rectify') result {file, heights_file, region_m, width, height, m_per_px, ...}")
        d["rectified"] = dict(rc)
    ob = d["overlay_basis"]
    if ob is not None:
        if not isinstance(ob, dict) or ob.get("mode") not in ("live", "frozen"):
            raise ModelError("overlay_basis must be null or {mode: 'live'} or {mode: 'frozen', terrain_hash, file, serial}")
        if ob["mode"] == "frozen" and not (isinstance(ob.get("file"), str) and isinstance(ob.get("terrain_hash"), str)):
            raise ModelError("a frozen overlay_basis needs terrain_hash and file")
        d["overlay_basis"] = {"mode": ob["mode"], **({"terrain_hash": ob["terrain_hash"], "file": ob["file"], "serial": int(ob.get("serial", 1))} if ob["mode"] == "frozen" else {})}
    if not isinstance(d["props"], dict):
        raise ModelError("props must be an object")


def _defaults() -> dict:
    return {
                "image": None,
                "pairs": [],
                "model": "auto",
                "opacity": 0.6,
                "solve": None,
                "overlay_basis": None,
                "rectified": None,
                "props": {},
            }


FIELDS = {
    "image": fld("{'path': 'references/ab12cd34_name.png' (under the generator folder), 'width', 'height', 'sha1'}"),
    "pairs": fld("[{'id', 'img': [px, py], 'map': [x, y] world metres, 'height_m': number | None, 'label', 'enabled'}]"),
    "model": fld("how the picture's camera is solved", values={"auto": "the solver picks homography or pinhole from the pairs", "homography": "picture pixels to the ground plane (4 or more pairs); exact for a top-down picture", "pinhole": "a full camera: position, orientation, field of view (6 or more pairs with heights)"}),
    "opacity": fld("of the overlay on the map", range=(0.0, 1.0)),
    "solve": fld("the last solve_camera result (derived: written by the solve tools)"),
    "overlay_basis": fld("null (live, as before) | {'mode': 'live'} | {'mode': 'frozen', 'terrain_hash', 'file', 'serial'}: the terrain the 2D overlay was warped on"),
    "rectified": fld("null | the picture warped into map metres (derived: written by generate kind=rectify): {file: 'references/<id>_rect_<hash>.png' (RGBA, the whole map, alpha 0 where the picture does not cover), heights_file, region_m, width, height, m_per_px, error {n, mean_m, max_m, at}, terrain_hash, mesh, matches, serial}"),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_reference(d)


# --- the item list: pairs (5.3d section 13; the bodies of the old tools add_pair, update_pair and remove_pair) ---


def _in_picture(lay: dict, pt: list, what: str = "point") -> None:
    im = lay["image"]
    if not im:
        raise ModelError(f"reference {lay['name']!r} has no picture yet: set_reference(path, layer='{lay['name']}')")
    if not (-1 <= pt[0] <= im["width"] + 1 and -1 <= pt[1] <= im["height"] + 1):
        raise ModelError(f"{what} {pt} is outside the picture ({im['width']} x {im['height']} px; x right, y down from the top-left corner)")


def _find_pair(lay: dict, pair: str) -> dict:
    for q in lay["pairs"]:
        if q["id"] == pair or q["label"] == pair:
            return q
    try:
        i = int(pair) - 1
        if 0 <= i < len(lay["pairs"]):
            return lay["pairs"][i]
    except (TypeError, ValueError):
        pass
    raise ModelError(f"no pair {pair!r} in reference {lay['name']!r}; its pairs are {[q['id'] for q in lay['pairs']]} (or the number 1..{len(lay['pairs'])})")


def _map_pt(ctx: ItemCtx, at: Any, space: str) -> list[float]:
    if space.startswith("img"):
        raise ModelError("a pair's map point must be in 'norm' or 'm' (the picture side is `img`)")
    return ctx.pts([at], space)[0]


def _solved(lay: dict, ctx: ItemCtx) -> str | None:
    """Re-solve after a pair edit when there are enough pairs; returns why it could not (or None). Without a solver the solve is only cleared."""
    if ctx.solve is None:
        lay["solve"] = None
        return "no solver here"
    return ctx.solve(lay)


def add_pair(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a pair", ("img", "at"), ("space", "height_m", "label"))
    _in_picture(lay, a["img"], "img")
    q = normalise_pair({"img": a["img"], "map": _map_pt(ctx, a["at"], a.get("space", "norm")), "height_m": a.get("height_m"), "label": a.get("label", "")})
    lay["pairs"].append(q)
    why = _solved(lay, ctx)
    out = {"layer": lay["name"], "pair": q["id"], "n": len(lay["pairs"]), "solved": lay["solve"] is not None}
    if why:
        out["not_solved_because"] = why
    else:
        s = lay["solve"]
        out.update({"model": s["model"], "mean_error_px": s["mean_error_px"], "max_error_px": s["max_error_px"], "hints": s["hints"]})
    return out


def update_pair(lay: dict, pair: str, changes: dict, ctx: ItemCtx) -> dict:
    """img [px, py], at [x, y] (in `space`), height_m (null = the ground there), label, enabled (false leaves it out of the solve). Re-solves."""
    q = _find_pair(lay, pair)
    ch = dict(changes)
    space = ch.pop("space", None) or "norm"
    if "at" in ch:
        ch["map"] = _map_pt(ctx, ch.pop("at"), space)
    if "img" in ch:
        _in_picture(lay, ch["img"], "img")
    bad = set(ch) - {"img", "map", "height_m", "label", "enabled"}
    if bad:
        raise ModelError(f"unknown pair field(s) {sorted(bad)}; use img, at, height_m, label, enabled")
    q.update(normalise_pair({**q, **ch}))
    why = _solved(lay, ctx)
    out = {"layer": lay["name"], "pair": q["id"], "solved": lay["solve"] is not None}
    if why:
        out["not_solved_because"] = why
    elif lay["solve"]:
        out.update({"model": lay["solve"]["model"], "mean_error_px": lay["solve"]["mean_error_px"], "hints": lay["solve"]["hints"]})
    return out


def remove_pair(lay: dict, pair: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    """Delete one pair (id, label or number). Re-solves when 4 or more remain."""
    q = _find_pair(lay, pair)
    lay["pairs"].remove(q)
    why = _solved(lay, ctx)
    return {"layer": lay["name"], "removed": q["id"], "n": len(lay["pairs"]), "solved": lay["solve"] is not None, **({"not_solved_because": why} if why else {})}


ITEMS = {
    "pairs": ItemList("", {
        "img": "[px, py] pixels in the picture (x right, y down from the top-left)", "at": "[x, y] on the map, in `space`", "space": "norm or m (required)", "height_m": "real height of the spot above sea level; null = the ground there",
        "label": "text", "enabled": "(update) false leaves the pair out of the solve",
    }, add_pair, update_pair, remove_pair),
}


register(LayerType("reference", None, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=ITEMS, tools=(), creates=('act:reference_image',), group='Notes'))
