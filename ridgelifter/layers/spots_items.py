"""The item list of a spot-heights layer: points that pin the ground to a height (5.3d section 13). The bodies of the old tools add_spot, set_spot and remove_spot."""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.kernel import ModelError
from ridgelifter.registry import ItemCtx, ItemList, pick, take


def add_spot(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    a = take(item, "a spot height", ("x", "y", "height_m"), ("radius_m", "mode", "space"))
    (px, py), = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))
    sid = G.next_id(lay["points"], "s")
    lay["points"].append({"id": sid, "x": px, "y": py, "height_m": float(a["height_m"]), "radius_m": float(a.get("radius_m", 150.0)), "mode": a.get("mode", "hard")})
    return {"spot": sid, "layer": lay["name"]}


def update_spot(lay: dict, spot: str, changes: dict, ctx: ItemCtx) -> dict:
    a = take(changes, "a spot height", (), ("x", "y", "space", "height_m", "radius_m", "mode"))
    s = pick(lay["points"], spot, "spot")
    if ("x" in a) != ("y" in a):
        raise ModelError("give both x and y, or neither")
    if "x" in a:
        s["x"], s["y"] = ctx.pts([[a["x"], a["y"]]], a.get("space", "norm"))[0]
    for k in ("height_m", "radius_m"):
        if k in a:
            s[k] = float(a[k])
    if "mode" in a:
        s["mode"] = a["mode"]
    return {}


def remove_spot(lay: dict, spot: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["points"].remove(pick(lay["points"], spot, "spot"))
    return {}


ITEMS = {
    "spots": ItemList("s", {
        "x": "position in `space` (norm or m)", "y": "position in `space`", "space": "norm or m (required)", "height_m": "height above sea level, -10000..20000",
        "radius_m": "1..100000 (default 150)", "mode": "hard (passes through height_m) | soft (moves halfway toward it)",
    }, add_spot, update_spot, remove_spot),
}
