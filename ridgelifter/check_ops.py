"""Checks: the warnings list, the layer-order checker and the cache check."""

from __future__ import annotations

import numpy as np
from ridgelifter.stack_hints import stack_warnings
from ridgelifter.engine import Engine
import time
from ridgelifter.compose import LayerCache, evaluate, undeclared_reads
from ridgelifter.finish import finish


_SEV_ORDER = {"error": 0, "warning": 1, "info": 2}


def list_warnings(eng: Engine, layer: str | None = None, severity: str | None = None, code: str | None = None, codes: list[str] | None = None, include_info: bool = True, compact: bool = True) -> list[dict]:
    """Every current warning, the same list the render overlays draw, grouped by code (errors first, then warnings, then info): each entry has the code, severity, the first warning's layer, place (x_m, y_m metres; x, y normalised) and message, plus `count`, `layers`, `places` (the first ten) and, when there are several, `messages` (up to twenty different ones). Codes: W_ZONE_SELF_INTERSECT, W_EDGE_SEAM, W_RELATIVE_INVERSION, W_ORPHAN_DERIVED, W_ZONE_NO_SHAPE, W_NO_ISLAND, W_ELEVATION, W_STACK_* (check_stack), W_RIVER_NO_WATER (error: a river that cannot reach water), W_RIVER_UPHILL_FORCED, W_WATERFALL, W_DUNE_*, W_LAKE_* (W_LAKE_OUTLETS_DIFFER), W_FIELD_IGNORED (a setting nothing reads has a non-default value), W_ZONE_NO_VERTEX_TOPS, W_SOARING... Filters: layer (name or id), severity ('error' | 'warning' | 'info'), code or codes (any code, info-level ones included). include_info=false leaves the info level out; compact=false lists every warning on its own."""
    out = list(eng.warnings())
    if layer is not None:
        lay = eng.project.layer(layer)
        out = [w for w in out if w.get("layer") == lay["name"]]
    want = set(codes or []) | ({code} if code is not None else set())
    if want:
        out = [w for w in out if w["code"] in want]
    if severity is not None:
        out = [w for w in out if w["severity"] == severity]
    elif not include_info and not want:
        out = [w for w in out if w["severity"] != "info"]
    out.sort(key=lambda w: _SEV_ORDER.get(w["severity"], 3))
    if not compact:
        return out
    grouped: dict[str, dict] = {}
    for w in out:
        g = grouped.get(w["code"])
        if g is None:
            grouped[w["code"]] = {**w, "count": 1, "layers": [w.get("layer")] if w.get("layer") else [], "places": [[w.get("x_m"), w.get("y_m")]], "_messages": [w["message"]]}
            continue
        g["count"] += 1
        if w.get("layer") and w["layer"] not in g["layers"]:
            g["layers"].append(w["layer"])
        if len(g["places"]) < 10:
            g["places"].append([w.get("x_m"), w.get("y_m")])
        if w["message"] not in g["_messages"] and len(g["_messages"]) < 20:
            g["_messages"].append(w["message"])
    res = []
    for g in grouped.values():
        msgs = g.pop("_messages")
        if g["count"] > 1:
            g["messages"] = msgs
            g["message"] = f"{g['code']}: {g['count']} places ({', '.join(str(x) for x in g['layers'][:6])}{', ...' if len(g['layers']) > 6 else ''}); first: {g['message']}"
        res.append(g)
    return res


def check_stack(eng: Engine) -> list[dict]:
    """Layer-order problems that make a layer do nothing: W_STACK_COVERED (a layer whose every changed cell is overwritten by a layer above it with an 'over' rule), W_STACK_LAKE_RAISED (a lake under a layer that raises it) and W_STACK_KEEPOUT (a keep-out corridor with no ridge to keep clear, or below no ridge). The same warnings appear in warnings() and on the Warnings tab under 'Stack'."""
    return stack_warnings(eng.project, eng.evaluation())


def check_cache(eng: Engine, finished: bool = False) -> dict:
    """Prove the caches are not stale: evaluate the whole stack again from scratch and compare it layer by layer with what the cache holds (finished=true also recomputes the finished result and compares it). Returns the layers whose cached result differed (an empty list means the cache is trustworthy) and, with record, what each layer type reads from elsewhere that its cache key does not contain. Slow (a full evaluation); for diagnosing 'the picture did not change after my edit'."""

    proj = eng.project
    t0 = time.perf_counter()
    ev_cached = eng.evaluation()
    ev_new = evaluate(proj, LayerCache(), verify=False, record_reads=True)
    stale = [{"layer": proj.layers[k]["name"], "max_abs_diff_m": round(float(np.abs(a.H_after.astype(np.float64) - b.H_after).max()), 4)}
             for k, (a, b) in enumerate(zip(ev_cached.results, ev_new.results)) if not np.array_equal(a.H_after, b.H_after)]
    out = {"ok": True, "stale_layers": stale, "undeclared_reads": undeclared_reads(proj, ev_new.reads), "seconds": round(time.perf_counter() - t0, 2)}
    if finished:
        fresh = finish(proj, ev_new)
        out["finished_stale"] = not np.array_equal(eng.finished().height, fresh.height)
    return out
