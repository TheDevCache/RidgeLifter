"""v6 phase X4: the Line layer. A cross-section swept along a line, for the kinds that LOWER or STEP the ground (the ridge kind is the v5 Ridge layer).

  valley  the ground is cut to a floor `height_m` below it along the line (or, with `follow`, down to the bed of a river that lies below this layer in the
          stack), rising to the local ground at `width_l_m` / `width_r_m` either side with a V, U or box section.
  cliff   one-sided: the line is the cliff TOP; on the `face` side the ground falls at `face_deg` down to `height_m` below the top (or to the ground already
          lower), the foot rounded by a scree apron `scree_m` wide, and the lowered ground merges back to the local ground over `reach_m` (the face-side
          width of the node, when it has one). Nothing changes on the other side.

Every kind ends on the local ground: the cut is taken to zero over the outer part of its reach, so no line stops in a wall. Everything is metres; the cut at a
cell depends on the line and the ground, not on the window or the resolution.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from scipy import ndimage
from core.blur import blur

from ridgelifter import sections as PF
from ridgelifter.kernel import LayerResult
from ridgelifter.geom import Grid
from ridgelifter.graph import chains
from ridgelifter.layers.ridge import _smax, land_mask
from ridgelifter.compose import layer_signature
from ridgelifter.sections import SIDE_SHAPES
import ridgelifter.layers.network as NET

KINDS = ("valley", "cliff")


def node_params(layer: dict, n: dict) -> dict:
    df = layer["defaults"]
    w = n.get("width_m", df["width_m"])
    return {
        "h": n.get("height_m", df["height_m"]),
        "wl": n.get("width_l_m", w),
        "wr": n.get("width_r_m", w),
        "pl": PF.SHAPE_ID[n.get("profile_l", df["profile"])],
        "pr": PF.SHAPE_ID[n.get("profile_r", df["profile"])],
    }


def _own_chains(layer: dict) -> list[dict]:
    nodes = {n["id"]: n for n in layer["nodes"]}
    out = []
    for ch in chains(layer):
        if len(ch) < 2:
            continue
        pts = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in ch], dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        if cum[-1] <= 0:
            continue
        P = [node_params(layer, nodes[i]) for i in ch]
        out.append({"pts": pts, "cum": cum, "arr": {k: np.array([q[k] for q in P], dtype=float) for k in P[0]}})
    return out


def _followed_chains(project, layer: dict, step: float) -> tuple[list[dict], str | None]:
    """The river's own lines, with the layer's defaults as the section (a valley that follows a river has one cross-section along it)."""

    net = next((x for x in project.layers if x["type"] == "network" and layer["follow"] in (x["id"], x["name"])), None)
    if net is None:
        return [], f"there is no river / canyon / path layer named {layer['follow']!r} to follow"
    tang = NET._tangents(net)
    df = layer["defaults"]
    base = node_params(layer, {})
    out = []
    for a, b in net["links"]:
        pts = np.asarray(NET.link_polyline(net, a, b, step, tang), dtype=float)
        if len(pts) < 2:
            continue
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        if cum[-1] <= 0:
            continue
        out.append({"pts": pts, "cum": cum, "arr": {k: np.full(len(pts), v, dtype=float) for k, v in base.items()}})
    return out, None


def _frame(pts: np.ndarray, X: np.ndarray, Y: np.ndarray, mpp: float):
    """For every cell: s (distance along the line), q (the nearest point on it), dist, side (+1 left of the direction of travel), the left normal at q."""
    line = shapely.LineString(pts)
    gp = shapely.points(X.ravel(), Y.ravel())
    s = shapely.line_locate_point(line, gp)
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
    eps = max(mpp, 1.0)
    qa = shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(s - eps, 0.0, line.length)))
    qb = shapely.get_coordinates(shapely.line_interpolate_point(line, np.clip(s + eps, 0.0, line.length)))
    t = qb - qa
    tl = np.hypot(t[:, 0], t[:, 1])
    tl[tl == 0] = 1.0
    t = t / tl[:, None]
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
    dx, dy = X.ravel() - q[:, 0], Y.ravel() - q[:, 1]
    dist = np.hypot(dx, dy)
    side = np.where(dx * nrm[:, 0] + dy * nrm[:, 1] >= 0, 1.0, -1.0)
    return s, q, dist, side, nrm


def river_water(results: list, shape: tuple) -> tuple[np.ndarray, list[str]]:
    """Where a river or canyon below holds water (a mask over the whole map, grown by a pixel) and the names of the layers that do. A line must not cut the ground out from under that water."""
    wet = np.zeros(shape, dtype=bool)
    names: list[str] = []
    for r in results:
        lv = r.extras.get("level") if r.kind == "network" and r.crop is not None else None
        if lv is None:
            continue
        r0, r1, c0, c1 = r.crop
        w = np.isfinite(lv) & (lv > -1e8)
        if w.any():
            wet[r0:r1, c0:c1] |= w
            names.append(r.name)
    return ndimage.binary_dilation(wet, iterations=1) if wet.any() else wet, names


def eval_line(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results: list) -> LayerResult:
    res, mpp = grid.resolution, grid.mpp
    kind = layer["kind"]
    info: dict = {"rule": kind}
    if layer["follow"] and kind == "valley":
        chs, problem = _followed_chains(project, layer, max(mpp * 2.0, 20.0))
        if problem:
            return LayerResult(layer["id"], layer["name"], "line", H_before, None, info={"rule": kind, "problem": problem})
        idx = project.index_of(next(x for x in project.layers if x["type"] == "network" and layer["follow"] in (x["id"], x["name"]))["id"])
        if idx > project.index_of(layer["id"]):
            info["note"] = "the river lies ABOVE this valley in the stack, so its bed is not in the ground this layer sees: move the valley above the river"
    else:
        chs = _own_chains(layer)
    if not chs:
        return LayerResult(layer["id"], layer["name"], "line", H_before, None, info={"rule": kind, "problem": "no line yet: a line layer needs at least two nodes joined by a link"})
    D_total = np.zeros(H_before.shape, dtype=np.float32)
    k_blend = float(layer["junction_blend_m"])
    tanf = math.tan(math.radians(layer["face_deg"]))
    sf = 1.0 if layer["face"] == "left" else -1.0
    peak = 0.0
    for ch in chs:
        pts, cum, arr = ch["pts"], ch["cum"], ch["arr"]
        wmax = float(max(arr["wl"].max(), arr["wr"].max()))
        if kind == "cliff":
            wface = arr["wl"] if sf > 0 else arr["wr"]
            ext = float(arr["h"].max() / tanf + max(layer["reach_m"], wface.max()) + layer["scree_m"])
        else:
            ext = wmax
        reach = ext + 3 * mpp
        sigma = max((wmax if kind == "valley" else max(layer["scree_m"], 4 * mpp)) / 4.0 / mpp, 1.0)
        mrg = int(math.ceil(3.0 * sigma)) + 3
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        c0, c1 = max(int(math.floor((x0 - reach) / mpp)), 0), min(int(math.ceil((x1 + reach) / mpp)) + 1, res)
        r0, r1 = max(int(math.floor((grid.extent - (y1 + reach)) / mpp)), 0), min(int(math.ceil((grid.extent - (y0 - reach)) / mpp)) + 1, res)
        if r1 <= r0 or c1 <= c0:
            continue
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        shape = Xg.shape
        s, q, dist, side, nrm = _frame(pts, Xg, Yg, mpp)
        at = {k: np.interp(s, cum, v) for k, v in arr.items()}
        near = np.clip(np.searchsorted(cum, s), 0, len(cum) - 1)
        prev = np.clip(near - 1, 0, len(cum) - 1)
        pick = np.where(np.abs(s - cum[prev]) <= np.abs(cum[near] - s), prev, near)
        Hb = H_before[r0:r1, c0:c1].ravel().astype(np.float64)
        # the ground, smoothed, on a window with room for the filter, sampled at the line and (valleys) at the edge of the reach
        R0, R1, C0, C1 = max(r0 - mrg, 0), min(r1 + mrg, res), max(c0 - mrg, 0), min(c1 + mrg, res)
        Gs = blur(H_before[R0:R1, C0:C1].astype(np.float64), sigma, mode="nearest", truncate=3.0)

        def samp(P: np.ndarray, src: np.ndarray, _R0=R0, _C0=C0) -> np.ndarray:
            col = P[:, 0] / mpp - _C0
            row = (grid.extent - P[:, 1]) / mpp - _R0
            return ndimage.map_coordinates(src, [row, col], order=1, mode="nearest")

        if kind == "valley":
            W = np.where(side > 0, at["wl"], at["wr"])
            x = dist / np.maximum(W, 1e-6)
            pid = np.where(side > 0, arr["pl"][pick], arr["pr"][pick]).astype(int)
            if layer["follow"]:
                F = samp(q, H_before[R0:R1, C0:C1].astype(np.float64))  # the bed itself
            else:
                F = samp(q, Gs) - at["h"]
            Gref = samp(q + (side * W)[:, None] * nrm, Gs)
            Tgt = F + (Gref - F) * PF.rise(pid, x)
            cut = np.maximum(Hb - Tgt, 0.0) * PF.edge_fade(x)
            cut = np.where(x >= 1.0, 0.0, cut)
        else:
            face = side == sf
            Hc = np.maximum(at["h"], 0.0)
            wface = at["wl"] if sf > 0 else at["wr"]
            rch = np.maximum(np.where(wface > 0, np.maximum(wface, 1.0), layer["reach_m"]), 1.0)
            Htop = samp(q, Gs)
            t = dist
            Dfull = PF.smooth_min(t * tanf, Hc, layer["scree_m"] * tanf)
            cut0 = np.maximum(Hb - (Htop - Dfull), 0.0)
            t_b = Hc / tanf
            g = 1.0 - PF.smoothstep((t - t_b) / rch)
            cut = np.where(face, cut0 * g, 0.0)
        D = cut.reshape(shape).astype(np.float32)
        sub = D_total[r0:r1, c0:c1]
        D_total[r0:r1, c0:c1] = _smax(sub, D, k_blend).astype(np.float32) if k_blend > 0 else np.maximum(sub, D)
        peak = max(peak, float(np.max(arr["h"])))
    if layer["clip_to_island"]:
        D_total = D_total * land_mask(results, grid)
    wet, wet_names = river_water(results, D_total.shape)  # v7.2 A9: the ground under a river's water is left as the river made it, so the water never floats
    under = wet & (D_total > 0.5)
    if under.any():
        rr, cc = np.nonzero(under)
        k = int(np.argmax(D_total[rr, cc]))
        info["kept_off_water"] = {"rivers": wet_names, "cells": int(under.sum()), "would_cut_m": round(float(D_total[rr[k], cc[k]]), 2), "x": round(float(cc[k] * mpp), 1), "y": round(float(grid.extent - rr[k] * mpp), 1)}
        D_total = np.where(wet, 0.0, D_total).astype(np.float32)
    H = (H_before - D_total).astype(np.float32)
    info.update({"chains": len(chs), "max_cut_m": round(float(D_total.max()), 2), "nominal_depth_m": round(peak, 1)})
    extras: dict = {}
    crop = None
    if layer["crisp"]:
        crop = (0, res, 0, res)
        extras["protect"] = np.clip(D_total / 2.0, 0.0, 1.0).astype(np.float32)
    return LayerResult(layer["id"], layer["name"], "line", H, None, crop, None, None, None, info, extras=extras)


# --- registration (v6.2 R2) ---

from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_line(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


def _reads(project, layer):  # v6 X4: the river a valley follows (its lines; the bed itself is in the ground below)

    if not layer.get("follow"):
        return None
    return [layer_signature(project, x) for x in project.layers if x["type"] == "network" and layer["follow"] in (x["id"], x["name"])]


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num


_LINE_NODE_NUM = {"height_m": (0.0, 5000.0), "width_m": (1.0, 100000.0), "width_l_m": (1.0, 100000.0), "width_r_m": (1.0, 100000.0)}


def _normalise_line(d: dict) -> None:
    if d["kind"] not in ("valley", "cliff"):
        raise ModelError("kind must be 'valley' or 'cliff' (a ridge is a Ridge layer: add_line(kind='ridge') or add_ridge)")
    df = d.get("defaults") or {}
    unknown = set(df) - {"height_m", "width_m", "profile"}
    if unknown:
        raise ModelError(f"line defaults has unknown field(s) {sorted(unknown)}; it has height_m, width_m, profile")
    base = {"height_m": 20.0, "width_m": 200.0, "profile": "v"}
    base.update(df)
    base["height_m"] = _num(base, "height_m", 0.0, 5000.0, "defaults.")
    base["width_m"] = _num(base, "width_m", 1.0, 100000.0, "defaults.")
    if base["profile"] not in SIDE_SHAPES:
        raise ModelError(f"defaults.profile must be one of {list(SIDE_SHAPES)}")
    d["defaults"] = base
    if d["follow"] is not None and (not isinstance(d["follow"], str) or not d["follow"].strip()):
        raise ModelError("follow must be null or the name of a river / canyon / path layer")
    if d["follow"] is not None and d["kind"] != "valley":
        raise ModelError("only a valley can follow a river")
    if d["face"] not in ("left", "right"):
        raise ModelError("face must be 'left' or 'right' (the side of the line, looking from its first node to its last, that the cliff drops toward)")
    d["face_deg"] = _num(d, "face_deg", 20.0, 89.0)
    d["scree_m"] = _num(d, "scree_m", 0.0, 5000.0)
    d["reach_m"] = _num(d, "reach_m", 1.0, 100000.0)
    d["junction_blend_m"] = _num(d, "junction_blend_m", 0.0, 2000.0)
    for k in ("clip_to_island", "crisp"):
        if not isinstance(d[k], bool):
            raise ModelError(f"{k} must be true or false")
    nodes, ids = [], set()
    if not isinstance(d["nodes"], list):
        raise ModelError("nodes must be a list of {id, x, y, height_m, width_m, ...}")
    for i, n in enumerate(d["nodes"]):
        if not isinstance(n, dict) or "x" not in n or "y" not in n:
            raise ModelError(f"nodes[{i}] needs x and y (world metres)")
        extra = set(n) - {"id", "x", "y", "profile_l", "profile_r", *_LINE_NODE_NUM}
        if extra:
            raise ModelError(f"nodes[{i}] has unknown field(s) {sorted(extra)}; a line node has id, x, y, height_m, width_m (or width_l_m and width_r_m), profile_l, profile_r")
        nid = n.get("id") or f"n{i + 1}"
        if not isinstance(nid, str) or nid in ids:
            raise ModelError(f"nodes[{i}]: node ids must be unique strings (got {nid!r})")
        ids.add(nid)
        out = {"id": nid, "x": _num(n, "x", where=f"nodes[{i}]."), "y": _num(n, "y", where=f"nodes[{i}].")}
        for k, (lo, hi) in _LINE_NODE_NUM.items():
            if n.get(k) is None:
                continue
            _num(n, k, lo, hi, f"nodes[{i}].")
            out[k] = float(n[k])
        for k in ("profile_l", "profile_r"):
            if n.get(k) is not None:
                if n[k] not in SIDE_SHAPES:
                    raise ModelError(f"nodes[{i}].{k} must be one of {list(SIDE_SHAPES)}")
                out[k] = n[k]
        nodes.append(out)
    links, seen = [], set()
    for i, lk in enumerate(d["links"]):
        if not (isinstance(lk, (list, tuple)) and len(lk) == 2 and all(isinstance(x, str) for x in lk)):
            raise ModelError(f"links[{i}] must be [from_id, to_id]")
        a, b = lk
        if a not in ids or b not in ids:
            raise ModelError(f"links[{i}] = {[a, b]} names a node that does not exist; nodes: {sorted(ids)}")
        if a == b:
            raise ModelError(f"links[{i}] joins node {a!r} to itself")
        if (a, b) in seen or (b, a) in seen:
            continue
        seen.add((a, b))
        links.append([a, b])
    d["nodes"], d["links"] = nodes, links


def _defaults() -> dict:
    return {
                "kind": "valley",
                "nodes": [],
                "links": [],
                "defaults": {"height_m": 20.0, "width_m": 200.0, "profile": "v"},
                "follow": None,
                "face": "right",
                "face_deg": 70.0,
                "scree_m": 40.0,
                "reach_m": 300.0,
                "junction_blend_m": 25.0,
                "clip_to_island": True,
                "crisp": False,
                "props": {},
            }


FIELDS = {
    "kind": fld("what the line draws (a ridge is the Ridge layer: add_layer type ridge)", values={"valley": "a trough: the floor is height_m below the ground", "cliff": "a step: a face height_m high on one side (face), with a scree apron"}),
    "nodes": fld("[{'id', 'x', 'y', 'height_m' (valley: depth of the floor below the ground; cliff: height of the face), 'width_l_m', 'width_r_m' (reach each side; or width_m for both), 'profile_l', 'profile_r' (v | u | box)}]"),
    "links": fld("[[from_id, to_id]]: a network, so a line can fork (undirected)"),
    "defaults": fld("for nodes that give none"),
    "follow": fld("valley: the name of a river / canyon / path layer BELOW this one: the floor tracks its bed (the nodes are not used)"),
    "face": fld("cliff only: which side the face drops toward, looking from the first node to the last", values={"left": "the face drops toward the left of the line (first to last node)", "right": "the face drops toward the right"}),
    "face_deg": fld("cliff: the face's angle", units='degrees', range=(20.0, 89.0)),
    "scree_m": fld("cliff: width of the apron that rounds the foot of the face", units='m', range=(0.0, 5000.0)),
    "reach_m": fld("cliff: the lowered ground merges back to the local ground over this beyond the foot (a node's width on the face side replaces it)", units='m', range=(1.0, 100000.0)),
    "junction_blend_m": fld("where branches meet they merge over this distance, metres", units='m', range=(0.0, 2000.0)),
    "clip_to_island": fld("true: nothing is built over the sea"),
    "crisp": fld("protect the result from detail noise and droplet erosion"),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_line(d)


from ridgelifter.layers.line_items import GRAPH as _GRAPH, ITEMS as _ITEMS  # noqa: E402

register(LayerType("line", _evaluate, _reads, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS, graph=_GRAPH, tools=('valley', 'cliff'), creates=('valley', 'cliff'), group='Terrain'))
