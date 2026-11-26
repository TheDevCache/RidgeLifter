"""Layer type `spots` (v6.2 R2.2): how it is evaluated."""

from __future__ import annotations

from ridgelifter.registry import LayerType, fld, register
from ridgelifter.layers.ridge import eval_spots


def _evaluate(ctx, layer):
    return eval_spots(ctx.project, layer, ctx.H_before, ctx.grid, ctx.seed, ctx.results)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.layers.ridge import _normalise_clip


def _normalise_spots(d: dict) -> None:
    pts, ids = [], set()
    if not isinstance(d["points"], list):
        raise ModelError("points must be a list of {id, x, y, height_m, radius_m, mode}")
    for i, p in enumerate(d["points"]):
        if not isinstance(p, dict) or "x" not in p or "y" not in p or "height_m" not in p:
            raise ModelError(f"points[{i}] needs x, y and height_m")
        extra = set(p) - {"id", "x", "y", "height_m", "radius_m", "mode"}
        if extra:
            raise ModelError(f"points[{i}] has unknown field(s) {sorted(extra)}")
        pid = p.get("id") or f"s{i + 1}"
        if not isinstance(pid, str) or pid in ids:
            raise ModelError(f"points[{i}]: ids must be unique strings (got {pid!r})")
        ids.add(pid)
        mode = p.get("mode", "hard")
        if mode not in ("hard", "soft"):
            raise ModelError(f"points[{i}].mode must be 'hard' or 'soft'")
        pts.append({"id": pid, "x": _num(p, "x", where=f"points[{i}]."), "y": _num(p, "y", where=f"points[{i}]."), "height_m": _num(p, "height_m", -10000.0, 20000.0, f"points[{i}]."), "radius_m": _num({"radius_m": p.get("radius_m", 150.0)}, "radius_m", 1.0, 100000.0, f"points[{i}]."), "mode": mode})
    d["points"] = pts


def _defaults() -> dict:
    return {
                "points": [],
                "clip_to_island": True,
                "props": {},
            }


FIELDS = {
    "points": fld("[{'id', 'x', 'y', 'height_m' (above sea level), 'radius_m', 'mode': 'hard' | 'soft'}]"),
    "clip_to_island": fld("corrections act on land only (a layer saved before v6 keeps its old behaviour)"),
    "props": fld("free-form extras; unused by the engine"),
}



def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_spots(d)
    _normalise_clip(d, layer)


from ridgelifter.layers.spots_items import ITEMS as _ITEMS  # noqa: E402

register(LayerType("spots", _evaluate, defaults=_defaults, fields=FIELDS, normalise=_normalise, items=_ITEMS, tools=('spot',), creates=('spot',), group='Terrain'))
