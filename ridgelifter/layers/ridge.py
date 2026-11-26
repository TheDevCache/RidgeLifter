""": the ridge layer. A network of nodes (like rivers, it can fork); each node has a TOP (x, y, elevation_m) and a BOTTOM (the foot centre bx, by and a
width across the foot). Along a link everything interpolates, so the crest height is exactly what the nodes say. The foot may sit off the top: the ridge
leans, the side the top leans toward is steeper and shorter. Flanks descend to the ground beneath, per side by shape (knife / rounded / convex /
concave) and sharpness. Chains (runs between forks and ends) are evaluated as one polyline each, so a degree-2 node is not a seam; chains are joined by
a smooth maximum, so branches meet in a saddle, not a crease."""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy import ndimage

from ridgelifter.geom import Grid
from ridgelifter.graph import chains
from ridgelifter.layers.ridge_items import FLANKS, GRAPH as _GRAPH, ITEMS as _ITEMS  # noqa: E402,F401  (FLANKS: re-exported for the tools)
from ridgelifter.compose import _noise as _noise2, _noise, layer_signature
from ridgelifter.kernel import LayerResult
import ridgelifter.layers.network as NET

_KIND_ID = {k: i for i, k in enumerate(FLANKS)}


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def flank_profile(x: np.ndarray, kind_id: np.ndarray, sharp: np.ndarray) -> np.ndarray:
    """Fraction of the crest's height above the ground that remains at x = distance / run (0 crest, 1 foot)."""
    x = np.clip(x, 0.0, 1.0)
    p = np.maximum(sharp, 0.2)
    out = np.empty_like(x)
    knife, rounded, convex, concave = (kind_id == _KIND_ID[k] for k in ("knife", "rounded", "convex", "concave"))
    out[knife] = (1.0 - x[knife])
    out[rounded] = 1.0 - smoothstep(x[rounded])
    out[convex] = 1.0 - x[convex] ** p[convex]
    out[concave] = (1.0 - x[concave]) ** p[concave]
    return out


def _node_params(layer: dict, n: dict) -> dict:
    df = layer["defaults"]
    return {
        "e": n.get("elevation_m", df["elevation_m"]),
        "w": n.get("width_m", df["width_m"]),
        "bdx": n.get("bx", n["x"]) - n["x"],
        "bdy": n.get("by", n["y"]) - n["y"],
        "kl": _KIND_ID[n.get("flank_l", df["flank"])],
        "kr": _KIND_ID[n.get("flank_r", df["flank"])],
        "sl": n.get("sharp_l", df["sharpness"]),
        "sr": n.get("sharp_r", df["sharpness"]),
        "m": n.get("massif_m", 0.0),
    }


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    if k <= 0:
        return np.maximum(a, b)
    bump = k * np.log1p(np.exp(-np.abs(a - b) / k)) * np.clip(np.minimum(a, b) / k, 0.0, 1.0)
    return np.maximum(a, b) + bump


def with_spurs(layer: dict, seed: int) -> dict:
    """W3: a copy of the ridge with its automatic spurs added as extra nodes and links. Spur positions are world-seeded: the same layer and seed give the same
    spurs wherever the rest of the stack is edited. Each spur leaves the crest at a spread of positions along the link, at `angle_deg` from the crest direction
    (toward the downstream end), alternating sides for 'both'; it is lower (elevation_frac of the crest there) and narrower, ending at the ground."""
    nodes = {n["id"]: n for n in layer["nodes"]}
    out = {**layer, "nodes": [dict(n) for n in layer["nodes"]], "links": [list(l) for l in layer["links"]]}
    nid = 0
    for si, sp in enumerate(layer["spurs"]):
        a, b = sp["link"]
        if a not in nodes or b not in nodes:
            continue
        pa, pb = _node_params(layer, nodes[a]), _node_params(layer, nodes[b])
        A, B = np.array([nodes[a]["x"], nodes[a]["y"]]), np.array([nodes[b]["x"], nodes[b]["y"]])
        d = B - A
        L = float(np.hypot(*d))
        if L <= 0:
            continue
        t_hat = d / L
        left = np.array([-t_hat[1], t_hat[0]])
        rng = np.random.default_rng((int(seed) * 1000003 + sp["seed"] * 7919 + si * 104729 + sum(map(ord, a + b))) & 0xFFFFFFFF)
        n = sp["count"]
        for i in range(n):
            u = (i + 0.5 + rng.uniform(-0.25, 0.25)) / n
            e = pa["e"] * (1 - u) + pb["e"] * u
            w = pa["w"] * (1 - u) + pb["w"] * u
            sides = {"left": [1], "right": [-1], "both": [1 if (i % 2 == 0) else -1]}[sp["side"]]
            for sd in sides:
                ang = np.radians(sp["angle_deg"] * (1.0 + rng.uniform(-0.2, 0.2)))
                dirv = np.cos(ang) * t_hat + np.sin(ang) * sd * left
                ln = (sp["length_m"] if sp["length_m"] is not None else 1.5 * w) * (1.0 + rng.uniform(-0.25, 0.25))
                base = A + d * u
                tip = base + dirv * ln
                k0, k1 = f"_sp{nid}", f"_sp{nid + 1}"
                nid += 2
                out["nodes"].append({"id": k0, "x": float(base[0]), "y": float(base[1]), "elevation_m": float(e * (0.5 + 0.5 * sp["elevation_frac"])), "width_m": float(w * sp["width_frac"])})
                out["nodes"].append({"id": k1, "x": float(tip[0]), "y": float(tip[1]), "elevation_m": float(e * sp["elevation_frac"] * 0.6), "width_m": float(w * sp["width_frac"] * 0.5)})
                out["links"].append([k0, k1])
    # a spur starts ON the crest: join its base to the crest by splitting the link at the base is not needed, because the spur's base lies on the line and the
    # smooth maximum of the two chains merges them there
    return out


def land_mask(results, grid: Grid) -> np.ndarray:
    """1.0 inside the island outline, 0.0 outside (float32, the whole map); all ones when there is no island to clip to."""
    out = np.ones((grid.resolution, grid.resolution), dtype=np.float32)
    if not results:
        return out
    r = results[0]
    if r.kind != "island" or r.crop is None or r.inside is None:
        return out
    out[:] = 0.0
    r0, r1, c0, c1 = r.crop
    out[r0:r1, c0:c1] = r.inside.astype(np.float32)
    return out


def coast_fade(land: np.ndarray, mpp: float, fade_m: float, active: np.ndarray) -> np.ndarray:
    """v7 D2: `land` (1 inside the island) turned into a ramp that is 0 at the coast and 1 `fade_m` inland, so a ridge clipped to the island meets the coast
    profile over a few cells instead of ending in a one-cell wall. Only the box around `active` (where the ridge is nonzero) is measured."""
    if fade_m <= 0.0 or not active.any():
        return land
    rows, cols = np.where(active.any(axis=1))[0], np.where(active.any(axis=0))[0]
    pad = int(math.ceil(fade_m / mpp)) + 3
    r0, r1 = max(int(rows[0]) - pad, 0), min(int(rows[-1]) + pad + 1, land.shape[0])
    c0, c1 = max(int(cols[0]) - pad, 0), min(int(cols[-1]) + pad + 1, land.shape[1])
    d = ndimage.distance_transform_edt(land[r0:r1, c0:c1] > 0.5) * mpp
    t = np.clip(d / fade_m, 0.0, 1.0)
    out = np.zeros_like(land)
    out[r0:r1, c0:c1] = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return out


def keep_out_factor(project, X: np.ndarray, Y: np.ndarray) -> np.ndarray | None:
    """1 where ridge flanks may rise, falling to 0 inside a river / canyon / path's keep_out_m corridor."""

    fac = None
    for lay in project.layers:
        if lay["type"] != "network" or not lay["visible"] or (lay.get("keep_out_m") or 0.0) <= 0 or not lay["links"]:
            continue
        tang = NET._tangents(lay)
        step = max(project.extent_m / 300.0, 20.0)
        lines = [shapely.LineString(NET.link_polyline(lay, a, b, step, tang)) for a, b in lay["links"]]
        lines = [g for g in lines if g.length > 0]
        if not lines:
            continue
        d = shapely.distance(shapely.union_all(lines), shapely.points(X, Y))
        f = smoothstep(d / lay["keep_out_m"]).astype(np.float32)
        fac = f if fac is None else np.minimum(fac, f)
    return fac


def _flank_relief(layer: dict, q: np.ndarray, x: np.ndarray, dist: np.ndarray, rise: np.ndarray, seed: int) -> np.ndarray:
    """v6 X2: spurs and hollows across the fall line. A world-anchored noise along the crest (sampled at the crest point q the cell hangs
    from, bent a little with distance so the spurs curve) is multiplied by 4x(1-x): zero at the crest and at the foot, strongest mid-flank.
    The peak-to-peak depth is relief_depth_m, never more than 0.6 of the rise there; the mean ground does not move."""

    def _noise(X, Y, wl, sd):  # fbm wants 2-D arrays
        return _noise2(X[:, None], Y[:, None], wl, sd)[:, 0].astype(np.float64)

    spacing = float(layer["relief_spacing_m"])
    irr = float(layer["relief_irregularity"])
    wx = _noise(q[:, 0], q[:, 1], spacing * 2.3, seed + 5101)
    wy = _noise(q[:, 0], q[:, 1], spacing * 2.3, seed + 5102)
    px = q[:, 0] + (0.25 + 0.5 * irr) * dist * wx
    py = q[:, 1] + (0.25 + 0.5 * irr) * dist * wy
    n1 = _noise(px, py, spacing, seed + 5103)
    n2 = _noise(px, py, spacing * 0.37, seed + 5104)
    n = np.clip((1.0 - 0.5 * irr) * n1 + 0.5 * irr * n2, -1.0, 1.0)
    # an irregular depth: the hollows differ in how deep they go
    amp_n = 1.0 + irr * 0.6 * _noise(q[:, 0], q[:, 1], spacing * 4.0, seed + 5105)
    xc = np.clip(x, 0.0, 1.0)
    bump = 4.0 * xc * (1.0 - xc)
    amp = np.minimum(0.5 * float(layer["relief_depth_m"]) * np.maximum(amp_n, 0.2), 0.3 * rise)
    return (amp * bump * n).astype(np.float64)


BAND_CELLS = 400_000


def _ridge_cells(project, layer: dict, line, cum, arr: dict, grid: Grid, win: tuple, H_before: np.ndarray, seed: int):
    """The ridge's rise (D, float32) and its fade away from the crest (`away`) over rows r0:r1, cols c0:c1 of the grid. Each cell is worked out from its own position and ground only,
    so the window can be taken in bands without changing a value (v7.3 A2)."""
    r0, r1, c0, c1 = win
    mpp = grid.mpp
    X = grid.xs(c0, c1)[None, :]
    Y = grid.ys(r0, r1)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    shape = Xg.shape
    gp = shapely.points(Xg.ravel(), Yg.ravel())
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
    dx, dy = Xg.ravel() - q[:, 0], Yg.ravel() - q[:, 1]
    dist = np.hypot(dx, dy)
    side = np.where(dx * nrm[:, 0] + dy * nrm[:, 1] >= 0, 1.0, -1.0)  # +1: the left of the crest's direction
    at = {k: np.interp(s, cum, v) for k, v in arr.items()}
    # the node nearest along the crest decides the flank shapes
    near = np.clip(np.searchsorted(cum, s), 0, len(cum) - 1)
    prev = np.clip(near - 1, 0, len(cum) - 1)
    pick = np.where(np.abs(s - cum[prev]) <= np.abs(cum[near] - s), prev, near)
    o = at["bdx"] * nrm[:, 0] + at["bdy"] * nrm[:, 1]  # where the foot centre lies across the crest (+ = left)
    run = np.maximum(np.where(side > 0, at["w"] / 2.0 + o, at["w"] / 2.0 - o), 1.0)
    kind = np.where(side > 0, arr["kl"][pick], arr["kr"][pick]).astype(int)
    sharp = np.where(side > 0, arr["sl"][pick], arr["sr"][pick])
    G = H_before[r0:r1, c0:c1].ravel().astype(np.float64)
    x = dist / run
    rise = np.maximum(at["e"] + project.world["sea_level_m"] - G, 0.0)
    cv = float(layer.get("flank_curve", 0.0))
    if cv != 0.0:  # v6 X2: bend every flank toward convex (+) or concave (-); the crest and the foot do not move
        xe = np.clip(x, 0.0, 1.0)
        xe = xe ** (1.0 + 0.8 * cv) if cv > 0 else xe ** (1.0 / (1.0 - 0.8 * cv))
    else:
        xe = x
    Df = rise * flank_profile(xe, kind, sharp)
    Df = np.where(x >= 1.0, 0.0, Df)
    if layer.get("flank_relief"):
        Df = Df + _flank_relief(layer, q, x, dist, rise, seed)
        Df = np.clip(Df, 0.0, rise)
        Df = np.where(x >= 1.0, 0.0, Df)
    if np.any(at["m"] > 0):
        Df = np.maximum(Df, at["m"] * (1.0 - smoothstep(x)))
    D = Df.reshape(shape).astype(np.float32)
    if layer["jaggedness"] > 0:
        n = _noise(Xg, Yg, 180.0, seed + 11)
        D = D * (1.0 + 0.35 * layer["jaggedness"] * n).astype(np.float32)
    ko = keep_out_factor(project, Xg, Yg)
    if ko is not None:
        D = D * ko
    away = smoothstep(np.clip((x - 0.03) / 0.12, 0.0, 1.0)).reshape(shape).astype(np.float32)
    return D, away


def eval_ridge(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results=None):
    if layer.get("spurs"):
        layer = with_spurs(layer, seed)

    info: dict = {"rule": "max"}
    nodes = {n["id"]: n for n in layer["nodes"]}
    chs = chains(layer)
    D_total = np.zeros(H_before.shape, dtype=np.float32)
    crest_off = np.zeros(H_before.shape, dtype=np.float32)  # v6 X2: 0 on the crest, rising to 1 a little way down the flank (gullies start below it)
    res = grid.resolution
    mpp = grid.mpp
    k_blend = float(layer["junction_blend_m"])
    peak = None
    for ch in chs:
        pts = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in ch], dtype=float)
        if len(ch) < 2:
            continue
        line = shapely.LineString(pts)
        if line.length <= 0:
            continue
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
        P = [_node_params(layer, nodes[i]) for i in ch]
        arr = {k: np.array([q[k] for q in P], dtype=float) for k in P[0]}
        reach = float(np.max(arr["w"]) / 2.0 + np.max(np.hypot(arr["bdx"], arr["bdy"])) + np.max(arr["w"]) * 0.02 + 2 * mpp)
        x0, y0, x1, y1 = line.bounds
        c0, c1 = max(int(np.floor((x0 - reach) / mpp)), 0), min(int(np.ceil((x1 + reach) / mpp)) + 1, res)
        r0, r1 = max(int(np.floor((grid.extent - (y1 + reach)) / mpp)), 0), min(int(np.ceil((grid.extent - (y0 - reach)) / mpp)) + 1, res)
        if r1 <= r0 or c1 <= c0:
            continue
        D = np.empty((r1 - r0, c1 - c0), dtype=np.float32)
        away = np.empty((r1 - r0, c1 - c0), dtype=np.float32)
        band = max(1, BAND_CELLS // (c1 - c0))  # v7.3 A2: every cell is worked out on its own, so the window goes through in bands (a 4 km ridge at 1 m cells held several GB at once)
        for b0 in range(0, r1 - r0, band):
            b1 = min(b0 + band, r1 - r0)
            D[b0:b1], away[b0:b1] = _ridge_cells(project, layer, line, cum, arr, grid, (r0 + b0, r0 + b1, c0, c1), H_before, seed)
        sub = D_total[r0:r1, c0:c1]
        D_total[r0:r1, c0:c1] = _smax(sub, D, k_blend).astype(np.float32)
        crest_off[r0:r1, c0:c1] = np.maximum(crest_off[r0:r1, c0:c1], away)
        top = float(np.max(arr["e"]))
        peak = top if peak is None else max(peak, top)
    if layer.get("clip_to_island"):
        D_total = D_total * coast_fade(land_mask(results, grid), mpp, float(layer.get("coast_fade_m", 0.0)), D_total > 0.0)
    info["chains"] = len(chs)
    info["peak_m"] = peak
    info["max_rise_m"] = round(float(D_total.max()), 1)
    H = (H_before + D_total).astype(np.float32)
    extras: dict = {}
    if layer.get("gullies"):  # v6 X2: where this ridge's own gully settings apply (the whole map; the finishing pass reads it)
        extras["gully_w"] = (np.clip(D_total / 10.0, 0.0, 1.0) * crest_off).astype(np.float32)
    return LayerResult(layer["id"], layer["name"], "ridge", H, None, None, None, None, None, info, extras=extras)


def eval_spots(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int, results=None):
    """: spot heights. Within radius_m of each point the ground is corrected smoothly so that it passes through the height (hard) or moves halfway
    toward it (soft). The correction is the height difference at the point itself, spread by a smooth kernel of the distance."""

    H = H_before.copy()
    mpp, res = grid.mpp, grid.resolution
    sea = project.world["sea_level_m"]
    rows = []
    land = land_mask(results, grid) if layer.get("clip_to_island") else None
    for p in layer["points"]:
        r = float(p["radius_m"])
        c0, c1 = max(int(np.floor((p["x"] - r) / mpp)), 0), min(int(np.ceil((p["x"] + r) / mpp)) + 1, res)
        r0, r1 = max(int(np.floor((grid.extent - (p["y"] + r)) / mpp)), 0), min(int(np.ceil((grid.extent - (p["y"] - r)) / mpp)) + 1, res)
        if r1 <= r0 or c1 <= c0:
            rows.append({"id": p["id"], "target_m": p["height_m"], "actual_m": None})
            continue
        ci = int(np.clip(round(p["x"] / mpp), 0, res - 1))
        ri = int(np.clip(round((grid.extent - p["y"]) / mpp), 0, res - 1))
        here = float(H[ri, ci])
        off = p["height_m"] + sea - here
        if p["mode"] == "soft":
            off *= 0.5
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        d = np.hypot(X - p["x"], Y - p["y"])
        k = 1.0 - smoothstep(d / r)
        if land is not None:
            k = k * land[r0:r1, c0:c1]
        H[r0:r1, c0:c1] += (off * k).astype(np.float32)
        rows.append({"id": p["id"], "target_m": p["height_m"], "actual_m": round(float(H[ri, ci]) - sea, 2)})
    return LayerResult(layer["id"], layer["name"], "spots", H, None, None, None, None, None, {"rule": "correct", "points": rows})


# --- registration (v6.2 R2) ---

from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_ridge(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


def _reads(project, layer):  # the lines and keep_out_m of every visible river, canyon and path (the keep-out corridors that lower the flanks)

    return [layer_signature(project, x) for x in project.layers if x["type"] == "network" and x["visible"]]


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from typing import Any
import ridgelifter.gullies as _gullies
from ridgelifter.model import COMBINES




_RIDGE_NODE_NUM = {"elevation_m": (-10000.0, 20000.0), "bx": (-1e9, 1e9), "by": (-1e9, 1e9), "width_m": (1.0, 200000.0), "sharp_l": (0.2, 10.0), "sharp_r": (0.2, 10.0), "massif_m": (0.0, 10000.0)}


def _normalise_spurs(spurs: Any, links: list) -> list:
    if not isinstance(spurs, list):
        raise ModelError("spurs must be a list of {link: [a, b], count, length_m, elevation_frac, width_frac, angle_deg, side, seed}")
    out = []
    keys = {"link", "count", "length_m", "elevation_frac", "width_frac", "angle_deg", "side", "seed"}
    have = {tuple(l) for l in links} | {(b, a) for a, b in links}
    for i, s in enumerate(spurs):
        if not isinstance(s, dict) or "link" not in s:
            raise ModelError(f"spurs[{i}] needs link: [from_id, to_id]")
        extra = set(s) - keys
        if extra:
            raise ModelError(f"spurs[{i}] has unknown field(s) {sorted(extra)}; it has {sorted(keys)}")
        lk = s["link"]
        if not (isinstance(lk, (list, tuple)) and len(lk) == 2) or tuple(lk) not in have:
            raise ModelError(f"spurs[{i}].link {lk!r} is not a link of this ridge")
        side = s.get("side", "both")
        if side not in ("both", "left", "right"):
            raise ModelError(f"spurs[{i}].side must be 'both', 'left' or 'right'")
        ln = s.get("length_m")
        out.append({
            "link": [str(lk[0]), str(lk[1])],
            "count": int(_num({"count": s.get("count", 3)}, "count", 1, 40, f"spurs[{i}].")),
            "length_m": None if ln is None else _num({"length_m": ln}, "length_m", 10.0, 200000.0, f"spurs[{i}]."),
            "elevation_frac": _num({"elevation_frac": s.get("elevation_frac", 0.55)}, "elevation_frac", 0.0, 1.0, f"spurs[{i}]."),
            "width_frac": _num({"width_frac": s.get("width_frac", 0.6)}, "width_frac", 0.05, 2.0, f"spurs[{i}]."),
            "angle_deg": _num({"angle_deg": s.get("angle_deg", 55.0)}, "angle_deg", 10.0, 170.0, f"spurs[{i}]."),
            "side": side,
            "seed": int(s.get("seed", 0)),
        })
    return out


def _normalise_clip(d: dict, layer: dict) -> None:
    if not isinstance(d["clip_to_island"], bool):
        raise ModelError("clip_to_island must be true or false")


def _normalise_ridge(d: dict, layer: dict) -> None:
    df = d.get("defaults") or {}
    unknown = set(df) - {"width_m", "flank", "sharpness", "elevation_m"}
    if unknown:
        raise ModelError(f"ridge defaults has unknown field(s) {sorted(unknown)}")
    base = {"width_m": 900.0, "flank": "rounded", "sharpness": 2.0, "elevation_m": 400.0}
    base.update(df)
    if base["flank"] not in FLANKS:
        raise ModelError(f"defaults.flank must be one of {list(FLANKS)}")
    base["width_m"] = _num(base, "width_m", 1.0, 200000.0, "defaults.")
    base["sharpness"] = _num(base, "sharpness", 0.2, 10.0, "defaults.")
    base["elevation_m"] = _num(base, "elevation_m", -10000.0, 20000.0, "defaults.")
    d["defaults"] = base
    nodes, ids = [], set()
    if not isinstance(d["nodes"], list):
        raise ModelError("nodes must be a list of {id, x, y, elevation_m, ...}")
    for i, n in enumerate(d["nodes"]):
        if not isinstance(n, dict) or "x" not in n or "y" not in n:
            raise ModelError(f"nodes[{i}] needs x and y (world metres: the TOP of the ridge)")
        extra = set(n) - {"id", "x", "y", "flank_l", "flank_r", *_RIDGE_NODE_NUM}
        if extra:
            raise ModelError(f"nodes[{i}] has unknown field(s) {sorted(extra)}; a ridge node has id, x, y, elevation_m, bx, by, width_m and optionally flank_l, flank_r, sharp_l, sharp_r, massif_m")
        nid = n.get("id") or f"n{i + 1}"
        if not isinstance(nid, str) or nid in ids:
            raise ModelError(f"nodes[{i}]: node ids must be unique strings (got {nid!r})")
        ids.add(nid)
        out = {"id": nid, "x": _num(n, "x", where=f"nodes[{i}]."), "y": _num(n, "y", where=f"nodes[{i}].")}
        for k, (lo, hi) in _RIDGE_NODE_NUM.items():
            v = n.get(k)
            if v is None:
                continue
            _num(n, k, lo, hi, f"nodes[{i}].")
            out[k] = float(v)
        if ("bx" in out) != ("by" in out):
            raise ModelError(f"nodes[{i}]: give both bx and by (the foot centre) or neither (the foot sits under the top)")
        for k in ("flank_l", "flank_r"):
            if n.get(k) is not None:
                if n[k] not in FLANKS:
                    raise ModelError(f"nodes[{i}].{k} must be one of {list(FLANKS)}")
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
    d["spurs"] = _normalise_spurs(d.get("spurs", []), links)
    d["jaggedness"] = _num(d, "jaggedness", 0.0, 1.0)
    d["junction_blend_m"] = _num(d, "junction_blend_m", 0.0, 2000.0)
    if not isinstance(d["flank_relief"], bool):
        raise ModelError("flank_relief must be true or false")
    d["relief_spacing_m"] = _num(d, "relief_spacing_m", 20.0, 5000.0)
    d["relief_depth_m"] = _num(d, "relief_depth_m", 0.0, 500.0)
    d["relief_irregularity"] = _num(d, "relief_irregularity", 0.0, 1.0)
    d["flank_curve"] = _num(d, "flank_curve", -1.0, 1.0)
    d["coast_fade_m"] = _num(d, "coast_fade_m", 0.0, 100000.0)
    if d["combine"] is not None and d["combine"] not in COMBINES:
        raise ModelError(f"combine must be null or one of {list(COMBINES)}")


def _defaults() -> dict:
    return {
                "nodes": [],
                "links": [],
                "defaults": {"width_m": 900.0, "flank": "rounded", "sharpness": 2.0, "elevation_m": 400.0},
                "coast_fade_m": 45.0,
                "clip_to_island": True,
                "jaggedness": 0.0,
                "junction_blend_m": 25.0,
                "flank_relief": True,
                "relief_spacing_m": 220.0,
                "relief_depth_m": 25.0,
                "relief_irregularity": 0.5,
                "flank_curve": 0.0,
                "gullies": {},
                "spurs": [],
                "combine": None,
                "props": {},
            }


FIELDS = {
    "nodes": fld("[{'id', 'x', 'y' (the TOP, world m), 'elevation_m' (above sea level), 'bx', 'by' (the centre of the FOOT; null = under the top), 'width_m' (across the foot), optional flank_l / flank_r, sharp_l / sharp_r, massif_m}]"),
    "links": fld("[[from_id, to_id]]: a network, so a ridge can fork (undirected)"),
    "defaults": fld("width_m, flank, sharpness, elevation_m for nodes that give none"),
    "coast_fade_m": fld("with clip_to_island: the ridge fades to nothing at the coast over this distance inland (0 = cut off at the outline)", units='m', range=(0.0, 100000.0)),
    "clip_to_island": fld("no ridge built over the sea (a layer saved before v6 keeps its old behaviour)"),
    "jaggedness": fld("0..1: ridged noise along the crest, scaled by the flank height so the foot stays smooth", range=(0.0, 1.0)),
    "junction_blend_m": fld("smooth maximum where branches meet", units='m', range=(0.0, 2000.0)),
    "flank_relief": fld("spurs and hollows across the flanks (false = smooth flat flanks)"),
    "relief_spacing_m": fld("distance between spurs along the crest", units='m', range=(20.0, 5000.0)),
    "relief_depth_m": fld("how far a hollow cuts below a spur, at the deepest (across the fall line, mid-flank)", units='m', range=(0.0, 500.0)),
    "relief_irregularity": fld("0..1: how much spacing and depth vary", range=(0.0, 1.0)),
    "flank_curve": fld("-1..1: concave (-) to convex (+) flank, on top of each node's flank shape", range=(-1.0, 1.0)),
    "gullies": fld("{density, depth_m}: overrides of world.detail.gullies inside this ridge's flanks; {} = the world default"),
    "spurs": fld("automatic spurs, per link, off by default: [{'link': [a, b], 'count', 'length_m', 'elevation_frac', 'width_frac', 'angle_deg', 'side': both|left|right, 'seed'}]"),
    "combine": fld("how the ridge meets the ground: null = the higher of the two (max); also over, min, add"),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    d["gullies"] = _gullies.normalise_layer(d.get("gullies"))
    _normalise_ridge(d, layer)
    _normalise_clip(d, layer)


register(LayerType("ridge", _evaluate, _reads, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS, graph=_GRAPH, tools=('ridge',), creates=('ridge',), group='Terrain'))
