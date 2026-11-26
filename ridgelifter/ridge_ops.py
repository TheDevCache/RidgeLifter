"""v5 W2 tools: ridges, spot heights. Registered into TOOLS when imported (tools.py imports it)."""
from __future__ import annotations

import numpy as np

from ridgelifter import graph as G
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project, default_layer, normalise_layer
from ridgelifter.toolkit import _locked, _ok, _pts
import ridgelifter.layers.ridge as RG


def _unique_name(p: Project, name: str) -> str:
    names = {x["name"] for x in p.layers}
    if name not in names:
        return name
    k = 2
    while f"{name} {k}" in names:
        k += 1
    return f"{name} {k}"


_next_id = G.next_id  # a new id for a list of {id: ...} dicts: the prefix plus one more than the highest


def add_ridge(eng: Engine, name: str, points: list[list[float]], space: str = "norm", defaults: dict | None = None, props: dict | None = None, reason: str | None = None) -> dict:
    """Draw a RIDGE: a chain of nodes, each with a TOP (x, y, elevation_m above sea level) and a foot (width_m across it, centred under the top unless you move it with update_item on the node (bx, by): a foot off to one side makes the ridge lean, steeper and shorter on the side the top leans toward). points: [[x, y], ...] or [[x, y, elevation_m], ...] or [[x, y, elevation_m, width_m], ...] in `space`; elevation and width are always in metres. defaults: {width_m, flank (knife | rounded | convex | concave), sharpness, elevation_m} for nodes that give none. The flanks descend to whatever ground is beneath, across zone borders, so a ridge needs no zone. Fork it later with add_item list_name 'nodes' (from_node=...). props: flank_relief (default true for a new ridge: spurs and hollows across the flanks, nothing at the crest or foot), relief_spacing_m, relief_depth_m, relief_irregularity 0..1, flank_curve -1 concave .. +1 convex, gullies {density, depth_m} (gullies cut into the finished ground inside this ridge's flanks; the world default, world.detail.gullies, is off). Returns the node ids."""

    def fn(p: Project) -> dict:
        if len(points) < 1:
            raise ModelError("a ridge needs at least one point")
        xy = _pts(p, [[q[0], q[1]] for q in points], space)
        d = default_layer("ridge")
        d["name"] = name
        if defaults:
            d["defaults"].update(defaults)
        nodes = []
        for i, (q, raw) in enumerate(zip(xy, points)):
            n = {"id": f"n{i + 1}", "x": q[0], "y": q[1]}
            if len(raw) > 2 and raw[2] is not None:
                n["elevation_m"] = float(raw[2])
            if len(raw) > 3 and raw[3] is not None:
                n["width_m"] = float(raw[3])
            nodes.append(n)
        d["nodes"] = nodes
        d["links"] = [[f"n{i + 1}", f"n{i + 2}"] for i in range(len(nodes) - 1)]
        d.update(props or {})
        lay = normalise_layer(d)
        if any(x["name"] == lay["name"] for x in p.layers):
            raise ModelError(f"a layer named {name!r} already exists")
        p.layers.append(lay)
        return {"layer_id": lay["id"], "nodes": [n["id"] for n in lay["nodes"]]}

    return _ok(eng.edit("add_ridge", reason, fn))


def set_ridge_spurs(eng: Engine, layer: str, link: list[str], count: int = 3, length_m: float | None = None, elevation_frac: float = 0.55, width_frac: float = 0.6, angle_deg: float = 55.0, side: str = "both", seed: int = 0, remove: bool = False, reason: str | None = None) -> dict:
    """W3: automatic spurs along one ridge link [from_id, to_id] (off unless you set them). `count` spurs are spread along the link with world-seeded jitter (the same seed gives the same spurs wherever else you edit); each leaves the crest `angle_deg` from its direction, on `side` (both alternates), is `elevation_frac` of the crest height there and `width_frac` of its width, and is length_m long (default 1.5 x the foot width). remove=true clears the link's spurs. Spurs are not nodes: to shape one by hand, draw it as a branch with add_item list_name 'nodes'."""

    def fn(p: Project) -> dict:
        lay = p.layer(layer)
        _locked(lay)
        if lay["type"] != "ridge":
            raise ModelError(f"{lay['name']!r} is not a ridge layer")
        keep = [s for s in lay.get("spurs", []) if sorted(s["link"]) != sorted(link)]
        if not remove:
            keep.append({"link": list(link), "count": count, "length_m": length_m, "elevation_frac": elevation_frac, "width_frac": width_frac, "angle_deg": angle_deg, "side": side, "seed": seed})
        lay["spurs"] = keep
        normalise_layer(lay)
        return {"spurs": len(keep)}

    return _ok(eng.edit("set_ridge_spurs", reason, fn))


def ridge_profile(eng: Engine, layer: str, samples: int = 200) -> dict:
    """The profile strip: along each chain of the ridge (a run between forks and ends), the distance, the crest elevation the nodes ask for, the ground BENEATH the ridge (what the layers below give) and the height after the ridge. Heights in metres above sea level."""

    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "ridge":
        raise ModelError(f"{lay['name']!r} is not a ridge layer")
    ev = eng.evaluation()
    k = p.index_of(lay["id"])
    below = ev.results[k - 1].H_after if k > 0 else np.full_like(ev.height, p.world["sea_level_m"])
    after = ev.results[k].H_after
    mpp, res, sea = p.world["metres_per_pixel"], p.world["resolution"], p.world["sea_level_m"]
    nodes = {n["id"]: n for n in lay["nodes"]}
    out = []
    for ch in G.chains(lay):
        if len(ch) < 2:
            continue
        pts = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in ch], dtype=float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] <= 0:
            continue
        s = np.linspace(0.0, cum[-1], max(int(samples), 2))
        x, y = np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])
        e = np.interp(s, cum, [RG._node_params(lay, nodes[i])["e"] for i in ch])
        cc = np.clip(np.rint(x / mpp).astype(int), 0, res - 1)
        rr = np.clip(np.rint((p.extent_m - y) / mpp).astype(int), 0, res - 1)
        out.append({"nodes": ch, "distance_m": [round(float(v), 1) for v in s], "crest_m": [round(float(v), 1) for v in e], "ground_m": [round(float(v - sea), 1) for v in below[rr, cc]], "after_m": [round(float(v - sea), 1) for v in after[rr, cc]]})
    return {"chains": out}

