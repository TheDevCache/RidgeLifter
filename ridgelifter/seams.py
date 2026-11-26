"""v5 W0: shared-border blending between cell zones, and the seam checks.

A cell zone with edges.blend_m > 0 has no slope of its own on a border it shares with another blending cell zone (compose._edge_anchors
makes those edges 'none'). After the LAST cell zone of a partition is evaluated, `apply` joins each pair of neighbours: over blend_m on
either side of the shared border the ground becomes a symmetric mix of the two zones' own targets (their `top`, which every zone defines on
both sides of its border), weighted by a smoothstep of the signed distance to the border. Swapping the two zones gives exactly the same
result, so the layer order does not matter. A border whose profile is a cliff is never blended (steep only when marked).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge

from ridgelifter import partition as PART
from ridgelifter.edgeprofile import _is_cliff_edge


def _smooth(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def cell_zone_layers(project, partition_id: str) -> dict[str, tuple[int, dict]]:
    """label -> (layer index, zone layer) for the visible zones bound to the partition's cells (the topmost one wins, as in compose)."""
    out: dict[str, tuple[int, dict]] = {}
    for k, lay in enumerate(project.layers):
        if lay["type"] == "zone" and lay["visible"] and lay["shape"]["kind"] == "cell" and lay["shape"]["partition"] == partition_id:
            out[lay["shape"]["label"]] = (k, lay)
    return out


def last_cell_zone_index(project) -> dict[str, int]:
    """partition id -> index of its last visible cell zone."""
    out: dict[str, int] = {}
    for k, lay in enumerate(project.layers):
        if lay["type"] == "zone" and lay["visible"] and lay["shape"]["kind"] == "cell":
            out[lay["shape"]["partition"]] = k
    return out


def shared_border(pa, pb):
    """The border two cell polygons share, as a list of LineStrings (empty when they only touch at a point)."""
    inter = pa.boundary.intersection(pb.boundary)
    lines = [g for g in getattr(inter, "geoms", [inter]) if isinstance(g, (LineString, MultiLineString)) and g.length > 0]
    out = []
    for g in lines:
        if isinstance(g, MultiLineString):
            out.extend(list(g.geoms))
        else:
            out.append(g)
    return out


def _border_is_steep(project, zone: dict, res, other_label: str) -> bool:
    """True when every edge of `res` (a zone's ResolvedShape) that faces `other_label` has a cliff profile."""

    if res is None or not res.edge_info:
        return False
    n = max(res.n_edges, 1)
    ids = [i for i, inf in enumerate(res.edge_info) if inf.get("neighbour") == other_label]
    return bool(ids) and all(_is_cliff_edge(zone["edges"], i, n) for i in ids)


def _target_window(r, r0, r1, c0, c1) -> np.ndarray | None:
    """A zone result's `target` over the world window r0:r1, c0:c1, NaN where the zone's own window does not reach."""
    if r is None or r.target is None or r.crop is None:
        return None
    a0, a1, b0, b1 = r.crop
    out = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
    x0, x1, y0, y1 = max(r0, a0), min(r1, a1), max(c0, b0), min(c1, b1)
    if x1 <= x0 or y1 <= y0:
        return None
    out[x0 - r0 : x1 - r0, y0 - c0 : y1 - c0] = r.target[x0 - a0 : x1 - a0, y0 - b0 : y1 - b0]
    return out


def pair_blends(project, partition_id: str, results: list, grid) -> list[dict]:
    """The borders that will be blended: [{a, b, lines, blend_m, k_a, k_b}] in a fixed order (by label)."""
    pl = project.layer(partition_id)
    pres = PART.compute(project, pl)
    zs = cell_zone_layers(project, partition_id)
    labels = sorted(l for l in zs if (zs[l][1]["edges"].get("blend_m") or 0.0) > 0 and pres.by_label(l) is not None)
    pairs = []
    for i, a in enumerate(labels):
        for b in labels[i + 1 :]:
            ka, za = zs[a]
            kb, zb = zs[b]
            lines = shared_border(pres.by_label(a)["poly"], pres.by_label(b)["poly"])
            if not lines or sum(g.length for g in lines) < 2.0 * grid.mpp:
                continue
            ra = results[ka].shape if ka < len(results) else None
            rb = results[kb].shape if kb < len(results) else None
            if _border_is_steep(project, za, ra, b) or _border_is_steep(project, zb, rb, a):
                continue
            pairs.append({"a": a, "b": b, "lines": lines, "blend_m": 0.5 * (za["edges"]["blend_m"] + zb["edges"]["blend_m"]), "k_a": ka, "k_b": kb})
    return pairs


def apply(project, partition_id: str, results: list, last, grid):
    """Blend every pair of neighbouring cell zones of the partition. `results` holds the results of every layer up to and including `last`
    (the last cell zone's own result). Returns `last` with its running height replaced by the blended one."""
    pairs = pair_blends(project, partition_id, results, grid)
    if not pairs:
        return last
    pres = PART.compute(project, project.layer(partition_id))
    H = last.H_after.copy()
    notes = []
    res_n = grid.resolution
    for pr in pairs:
        pa, pb = pres.by_label(pr["a"])["poly"], pres.by_label(pr["b"])["poly"]
        bw = float(pr["blend_m"])
        line = shapely.union_all(pr["lines"])
        x0, y0, x1, y1 = line.bounds
        c0 = max(int(np.floor((x0 - bw) / grid.mpp)) - 1, 0)
        c1 = min(int(np.ceil((x1 + bw) / grid.mpp)) + 2, res_n)
        r0 = max(int(np.floor((grid.extent - (y1 + bw)) / grid.mpp)) - 1, 0)
        r1 = min(int(np.ceil((grid.extent - (y0 - bw)) / grid.mpp)) + 2, res_n)
        if r1 <= r0 or c1 <= c0:
            continue
        X = grid.xs(c0, c1)[None, :]
        Y = grid.ys(r0, r1)[:, None]
        Xg, Yg = np.broadcast_arrays(X, Y)
        d = shapely.distance(line, shapely.points(Xg, Yg))
        in_a = shapely.contains_xy(pa, Xg, Yg)
        in_b = shapely.contains_xy(pb, Xg, Yg)
        m = (in_a | in_b) & (d < bw)
        if not m.any():
            continue
        s = np.where(in_a, d, -d)
        w = _smooth(0.5 + 0.5 * s / bw).astype(np.float32)
        Ta = _target_window(results[pr["k_a"]], r0, r1, c0, c1)
        Tb = _target_window(results[pr["k_b"]], r0, r1, c0, c1)
        if Ta is None and Tb is None:
            continue
        cur = H[r0:r1, c0:c1]
        Ta = cur if Ta is None else np.where(np.isnan(Ta), np.nan, Ta)
        Tb = cur if Tb is None else np.where(np.isnan(Tb), np.nan, Tb)
        mix = w * Ta + (1.0 - w) * Tb
        mix = np.where(np.isnan(Ta), Tb, np.where(np.isnan(Tb), Ta, mix))
        mix = np.where(np.isnan(mix), cur, mix)
        H[r0:r1, c0:c1] = np.where(m, mix, cur).astype(np.float32)
        notes.append({"a": pr["a"], "b": pr["b"], "blend_m": round(bw, 1), "pixels": int(m.sum())})
    info = {**last.info, "border_blend": notes}
    return dataclasses.replace(last, H_after=H, info=info)


def _heights(H: np.ndarray, grid, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    c = np.clip(np.rint(xs / grid.mpp).astype(int), 0, grid.resolution - 1)
    r = np.clip(np.rint((grid.extent - ys) / grid.mpp).astype(int), 0, grid.resolution - 1)
    return H[r, c]


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def check(project, ev, grid, max_slope_deg: float = 35.0, slot_depth_m: float = 15.0, limit: int = 40) -> dict:
    """check_seams: walks every border shared by two cell zones and reports W_WALL (steeper than max_slope_deg across the border although
    the border is not a cliff) and W_SLOT (a narrow pit along the border, B12: the ground at the border lower than BOTH sides by slot_depth_m).
    W_SHELF (a flat shelf at a cliff foot, G11) is not checked in this version."""
    H = ev.height
    walls, slots, n_b = [], [], 0
    tan_max = float(np.tan(np.radians(max_slope_deg)))
    step = grid.mpp
    for pl in project.layers:
        if pl["type"] != "partition" or not pl["visible"]:
            continue
        pres = PART.compute(project, pl)
        zs = cell_zone_layers(project, pl["id"])
        labels = sorted(zs)
        for i, a in enumerate(labels):
            for b in labels[i + 1 :]:
                ca, cb = pres.by_label(a), pres.by_label(b)
                if ca is None or cb is None:
                    continue
                ka, za = zs[a]
                kb, zb = zs[b]
                steep = _border_is_steep(project, za, ev.results[ka].shape, b) or _border_is_steep(project, zb, ev.results[kb].shape, a)
                for line in shared_border(ca["poly"], cb["poly"]):
                    n_b += 1
                    n = max(int(line.length / step), 2)
                    ds = np.linspace(0.0, line.length, n)
                    pts = np.array([line.interpolate(float(d)).coords[0] for d in ds])
                    t = np.gradient(pts, axis=0)
                    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
                    nl = np.linalg.norm(nrm, axis=1)
                    nl[nl == 0] = 1.0
                    nrm = nrm / nl[:, None]
                    # which side is `a`: probe one point off the first sample
                    probe = shapely.points(pts[:, 0] + nrm[:, 0] * 2 * step, pts[:, 1] + nrm[:, 1] * 2 * step)
                    sign = np.where(shapely.contains(ca["poly"], probe), 1.0, np.where(shapely.contains(cb["poly"], probe), -1.0, 0.0))
                    ok = sign != 0
                    nrm = nrm * np.where(ok, sign, 1.0)[:, None]  # now points into `a`
                    h0 = _heights(H, grid, pts[:, 0], pts[:, 1])
                    ha = _heights(H, grid, pts[:, 0] + nrm[:, 0] * 3 * step, pts[:, 1] + nrm[:, 1] * 3 * step)
                    hb = _heights(H, grid, pts[:, 0] - nrm[:, 0] * 3 * step, pts[:, 1] - nrm[:, 1] * 3 * step)
                    if not steep:
                        slope = np.abs(ha - hb) / (6 * step)
                        for s0, s1 in _runs(ok & (slope > tan_max)):
                            k = s0 + int(np.argmax(slope[s0 : s1 + 1]))
                            walls.append({"code": "W_WALL", "between": [a, b], "x_m": round(float(pts[k, 0]), 1), "y_m": round(float(pts[k, 1]), 1), "slope_deg": round(float(np.degrees(np.arctan(slope[k]))), 1), "drop_m": round(float(abs(ha[k] - hb[k])), 1), "length_m": round(float((s1 - s0 + 1) * step), 1)})
                    pit = np.minimum(ha, hb) - h0
                    for s0, s1 in _runs(ok & (pit > slot_depth_m)):
                        k = s0 + int(np.argmax(pit[s0 : s1 + 1]))
                        slots.append({"code": "W_SLOT", "between": [a, b], "x_m": round(float(pts[k, 0]), 1), "y_m": round(float(pts[k, 1]), 1), "depth_m": round(float(pit[k]), 1), "length_m": round(float((s1 - s0 + 1) * step), 1)})
    walls.sort(key=lambda w: -w["slope_deg"])
    slots.sort(key=lambda w: -w["depth_m"])
    return {"borders_checked": n_b, "max_slope_deg": max_slope_deg, "slot_depth_m": slot_depth_m, "walls": walls[:limit], "slots": slots[:limit], "n_walls": len(walls), "n_slots": len(slots), "shelf": "W_SHELF is not checked in this version"}
