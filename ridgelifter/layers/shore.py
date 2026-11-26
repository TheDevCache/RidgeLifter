""": the shore field. ONE field by distance inland from the island's coast, set per coast segment (a stretch of the outline, as a fraction of its
length): a beach (width, height), a dune belt (width, rise) or a cliff (height, face angle). Every zone near the coast reads the same field, so neighbouring
beaches and dunes meet at the same height (G13). The layer acts on the ground below it: put it after the zones whose coast it should rule."""
from __future__ import annotations

import numpy as np
import shapely
from scipy import ndimage

from ridgelifter.geom import Grid, resolve_shape
from ridgelifter.kernel import LayerResult

KINDS = ("beach", "dunes", "cliff", "none")


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def eval_shore(project, layer: dict, H_before: np.ndarray, grid: Grid, seed: int):
    sea = project.world["sea_level_m"]
    mpp = grid.mpp
    info: dict = {"rule": "shore"}
    isl = project.island()
    land = H_before > sea
    if isl is None or not land.any() or not layer["segments"]:
        info["problem"] = "no island or no land yet" if isl is None or not land.any() else "no segments"
        return LayerResult(layer["id"], layer["name"], "shore", H_before, None, info=info)
    rs = resolve_shape(project, isl)
    if rs.empty or not rs.rings:
        info["problem"] = "the island has no outline"
        return LayerResult(layer["id"], layer["name"], "shore", H_before, None, info=info)
    ring = np.asarray(rs.rings[0][0], dtype=float)
    line = shapely.LineString(ring if np.allclose(ring[0], ring[-1]) else np.vstack([ring, ring[:1]]))
    total = float(line.length)
    reach = float(layer["reach_m"])
    dist, (ir, ic) = ndimage.distance_transform_edt(land, sampling=mpp, return_indices=True)  # metres inland from the nearest sea cell
    near = dist <= reach
    near &= land
    if not near.any():
        return LayerResult(layer["id"], layer["name"], "shore", H_before, None, info=info)
    rr, cc = np.nonzero(near)
    # the coast point each cell belongs to -> its position along the outline (0..1)
    ur, uc = ir[rr, cc], ic[rr, cc]
    key = ur.astype(np.int64) * grid.resolution + uc
    uniq, inv = np.unique(key, return_inverse=True)
    px = (uniq % grid.resolution) * mpp
    py = grid.extent - (uniq // grid.resolution) * mpp
    t_u = shapely.line_locate_point(line, shapely.points(px, py)) / max(total, 1e-9)
    t = t_u[inv]
    H = H_before.copy()
    d = dist[rr, cc]
    g = H_before[rr, cc].astype(np.float64)
    new = g.copy()
    used = []
    b = float(layer.get("blend_t", 0.01))
    acc = np.zeros_like(g)  # sum of weighted corrections
    wsum = np.zeros_like(g)
    for sg in layer["segments"]:
        lo, hi = sg["from_t"], sg["to_t"]
        if sg["kind"] == "none":
            continue
        if lo <= 0.0 and hi >= 1.0:
            w = np.ones_like(g)
        else:
            L = (hi - lo) % 1.0
            if L <= 0.0:
                continue
            u = (t - lo) % 1.0
            d_in = np.where(u <= L, np.minimum(u, L - u), -np.minimum(u - L, 1.0 - u))
            w = _smooth((d_in + b) / (2.0 * b)) if b > 0 else (d_in >= 0).astype(float)
        m = w > 1e-4
        if not m.any():
            continue
        dm = d[m]
        gm = g[m]
        if sg["kind"] in ("beach", "dunes"):
            bw, bh = max(sg["beach_width_m"], 1.0), sg["beach_height_m"]
            cap = sea + bh * _smooth(dm / bw)  # the ground may not stand above the beach ramp
            out = np.minimum(gm, cap)
            if sg["kind"] == "dunes":
                dw = max(sg["dune_width_m"], 1.0)
                u2 = (dm - bw) / dw
                bell = np.where((u2 > 0) & (u2 < 1), np.sin(np.pi * np.clip(u2, 0, 1)) ** 2, 0.0)
                out = out + sg["dune_rise_m"] * bell * _smooth((dm - bw * 0.5) / (bw * 0.5 + 1.0))
        else:  # cliff
            ch = sg["cliff_height_m"]
            tan = np.tan(np.radians(np.clip(sg["face_deg"], 5.0, 89.0)))
            run = max(ch / tan, mpp)
            face = sea + np.minimum(dm * tan, ch)
            wt = _smooth((dm - run) / max(run * 0.5, mpp))
            out = (1.0 - wt) * face + wt * np.maximum(gm, face)
            out = np.where(dm < run, face, out)
        acc[m] += w[m] * (out - gm)
        wsum[m] += w[m]
        used.append(sg["id"])
    new = g + acc / np.maximum(wsum, 1.0)
    H[rr, cc] = new.astype(np.float32)
    info["segments_used"] = used
    info["max_change_m"] = round(float(np.abs(new - g).max()), 1)
    return LayerResult(layer["id"], layer["name"], "shore", H, None, info=info)


# --- registration (v6.2 R2) ---

from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_shore(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num


def _normalise_shore(d: dict) -> None:
    d["reach_m"] = _num(d, "reach_m", 10.0, 100000.0)
    d["blend_t"] = _num(d, "blend_t", 0.0, 0.25)
    base = {"kind": "beach", "beach_width_m": 120.0, "beach_height_m": 6.0, "dune_width_m": 200.0, "dune_rise_m": 8.0, "cliff_height_m": 60.0, "face_deg": 70.0}
    if not isinstance(d["segments"], list):
        raise ModelError("segments must be a list of {id, from_t, to_t, kind, ...}")
    out, ids = [], set()
    for i, s in enumerate(d["segments"]):
        if not isinstance(s, dict):
            raise ModelError(f"segments[{i}] must be an object")
        extra = set(s) - {"id", "from_t", "to_t", *base}
        if extra:
            raise ModelError(f"segments[{i}] has unknown field(s) {sorted(extra)}")
        sid = s.get("id") or f"s{i + 1}"
        if sid in ids:
            raise ModelError(f"segments[{i}]: duplicate id {sid!r}")
        ids.add(sid)
        v = {**base, **{k: s[k] for k in s if k in base}}
        if v["kind"] not in ("beach", "dunes", "cliff", "none"):
            raise ModelError(f"segments[{i}].kind must be beach, dunes, cliff or none")
        rec = {"id": sid, "from_t": _num({"v": s.get("from_t", 0.0)}, "v", 0.0, 1.0, f"segments[{i}].from_t "), "to_t": _num({"v": s.get("to_t", 1.0)}, "v", 0.0, 1.0, f"segments[{i}].to_t "), "kind": v["kind"]}
        for k, lo, hi in (("beach_width_m", 1.0, 100000.0), ("beach_height_m", 0.0, 1000.0), ("dune_width_m", 1.0, 100000.0), ("dune_rise_m", 0.0, 1000.0), ("cliff_height_m", 1.0, 5000.0), ("face_deg", 5.0, 89.0)):
            rec[k] = _num(v, k, lo, hi, f"segments[{i}].")
        out.append(rec)
    d["segments"] = out


def _defaults() -> dict:
    return {
                "reach_m": 600.0,
                "blend_t": 0.01,

                "segments": [{"id": "s1", "from_t": 0.0, "to_t": 1.0, "kind": "beach", "beach_width_m": 120.0, "beach_height_m": 6.0, "dune_width_m": 200.0, "dune_rise_m": 8.0, "cliff_height_m": 60.0, "face_deg": 70.0}],
                "props": {},
            }


FIELDS = {
    "reach_m": fld("how far inland the field acts", units='m', range=(10.0, 100000.0)),
    "blend_t": fld("cross-fade at the ends of a stretch, as a fraction of the outline (each end fades over twice this)", range=(0.0, 0.25)),
    "segments": fld("[{'id', 'from_t', 'to_t' (0..1 along the island outline, may wrap), 'kind': beach | dunes | cliff | none, beach_width_m, beach_height_m, dune_width_m, dune_rise_m, cliff_height_m, face_deg}]"),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_shore(d)


from ridgelifter.layers.shore_items import ITEMS as _ITEMS  # noqa: E402

register(LayerType("shore", _evaluate, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS, tools=('partition',), creates=(), group=''))
