"""Normalisation of the dune crests and the dunes layer (the design notes: split out of dunes.py)."""

from __future__ import annotations

from ridgelifter.kernel import ModelError
from ridgelifter.validate import _num
from ridgelifter.model import normalise_points


_DUNE_NODE_NUM = {"height_m": (0.5, 1000.0), "windward_deg": (2.0, 30.0), "slip_deg": (15.0, 45.0), "brink_m": (0.5, 50.0), "absolute_m": (-10000.0, 20000.0)}


_DUNE_GEN_NUM = {"spacing_start_m": (20.0, 20000.0), "spacing_full_m": (20.0, 20000.0), "sinuosity": (0.0, 1.0), "horn": (0.0, 1.0), "link_ratio": (0.0, 2.0), "foredune_m": (0.0, 2000.0), "seed_offset": (0, 1000000), "max_crest_length_m": (0.0, 100000.0), "variety": (0.0, 1.0)}


def _normalise_dune_crests(d: dict) -> None:
    """v6.1: the crest nodes / links and the other new fields of a Dunes layer."""
    for k, lo, hi in (("depth_start_m", 0.0, 500.0), ("depth_full_m", 0.0, 2000.0), ("thin_over_m", 1.0, 5000.0), ("drape_m", 0.0, 2000.0), ("shelter_factor", 0.0, 1.0), ("brink_m", 0.5, 50.0), ("max_height_ratio", 0.02, 1.0),
                      ("junction_blend_m", 0.0, 2000.0), ("bowl_round_m", 0.0, 50.0), ("smooth_m", 0.0, 500.0)):
        d[k] = _num(d, k, lo, hi)
    if not isinstance(d["nodes"], list):
        raise ModelError("nodes must be a list of {id, x, y, height_m, ...}")
    nodes, ids = [], set()
    for i, n in enumerate(d["nodes"]):
        if not isinstance(n, dict) or "x" not in n or "y" not in n:
            raise ModelError(f"nodes[{i}] needs x and y (world metres: a point on the crest)")
        extra = set(n) - {"id", "x", "y", "generated", *_DUNE_NODE_NUM}
        if extra:
            raise ModelError(f"nodes[{i}] has unknown field(s) {sorted(extra)}; a dune crest node has id, x, y and optionally height_m, windward_deg, slip_deg, brink_m, absolute_m")
        nid = n.get("id") or f"c{i + 1}"
        if not isinstance(nid, str) or nid in ids:
            raise ModelError(f"nodes[{i}]: node ids must be unique strings (got {nid!r})")
        ids.add(nid)
        out = {"id": nid, "x": _num(n, "x", where=f"nodes[{i}]."), "y": _num(n, "y", where=f"nodes[{i}].")}
        for k, (lo, hi) in _DUNE_NODE_NUM.items():
            if n.get(k) is None:
                continue
            _num(n, k, lo, hi, f"nodes[{i}].")
            out[k] = float(n[k])
        if n.get("generated"):
            out["generated"] = True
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
    g = d["generator"]
    if not isinstance(g, dict):
        raise ModelError("generator must be an object of settings")
    base = {"spacing_start_m": 200.0, "spacing_full_m": 700.0, "sinuosity": 0.25, "horn": 0.45, "link_ratio": 0.4, "foredune": True, "foredune_m": 150.0, "seed_offset": 0, "max_crest_length_m": 1500.0, "variety": 0.5}
    unknown = set(g) - set(base)
    if unknown:
        raise ModelError(f"generator has unknown field(s) {sorted(unknown)}; it has {sorted(base)}")
    base.update(g)
    for k, (lo, hi) in _DUNE_GEN_NUM.items():
        base[k] = int(_num(base, k, lo, hi, "generator.")) if k == "seed_offset" else _num(base, k, lo, hi, "generator.")
    if not isinstance(base["foredune"], bool):
        raise ModelError("generator.foredune must be true or false")
    d["generator"] = base


def _normalise_dunes(d: dict, raw: dict | None = None) -> None:
    raw = raw if raw is not None else d
    wf = d["wind_from"]
    if wf != "onshore":
        if isinstance(wf, bool) or not isinstance(wf, (int, float)) or wf != wf:
            raise ModelError("wind_from must be 'onshore' or a compass bearing in degrees (the direction the wind comes FROM)")
        d["wind_from"] = float(wf) % 360.0
    d["wind_spread_deg"] = _num(d, "wind_spread_deg", 0.0, 90.0)
    d["wind_smooth_m"] = _num(d, "wind_smooth_m", 10.0, 100000.0)
    if d["form"] not in ("crescent", "linear", "mixed"):
        raise ModelError("form must be 'crescent', 'linear' or 'mixed'")
    d["supply"] = _num(d, "supply", 0.0, 1.0)
    if d["grow_from"] not in ("shore", "line", "paint"):
        raise ModelError("grow_from must be 'shore', 'line' or 'paint'")
    d["grow_distance_m"] = _num(d, "grow_distance_m", 1.0, 1000000.0)
    cv = d["grow_curve"]
    if not (isinstance(cv, list) and len(cv) >= 2 and all(isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in q) for q in cv)):
        raise ModelError("grow_curve must be a list of [distance fraction, size] points, from 0 to 1")
    cv = sorted([[float(a), min(max(float(b), 0.0), 1.0)] for a, b in cv])
    if cv[0][0] > 1e-9 or cv[-1][0] < 1.0 - 1e-9:
        raise ModelError("grow_curve must run from distance fraction 0 to 1")
    d["grow_curve"] = cv
    d["grow_line"] = normalise_points(d["grow_line"], "grow_line") if d["grow_line"] else []
    if d["grow_from"] == "line" and len(d["grow_line"]) < 2:
        pass  # allowed while the line is being drawn: the field then reads as full size everywhere
    if d["grow_paint"] is not None and not isinstance(d["grow_paint"], str):
        raise ModelError("grow_paint must be a paint layer id or null")
    h = d["height_m"]
    if not (isinstance(h, (list, tuple)) and len(h) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == v for v in h)):
        raise ModelError("height_m must be [height where the dunes start, height at full size] in metres")
    if min(h) < 0.5 or max(h) > 1000.0:
        raise ModelError("height_m values must be between 0.5 and 1000 m")
    d["height_m"] = [float(h[0]), float(h[1])]
    d["windward_deg"] = _num(d, "windward_deg", 2.0, 30.0)
    d["slip_deg"] = _num(d, "slip_deg", 15.0, 45.0)
    if d["windward_deg"] >= d["slip_deg"]:
        raise ModelError("windward_deg must be gentler than slip_deg")
    d["sheet_m"] = _num(d, "sheet_m", 0.0, 500.0)
    _normalise_dune_crests(d)
    if d["datum"] not in ("ground", "centred"):
        raise ModelError("datum must be 'ground' (dunes only add sand) or 'centred' (the field's local mean is taken out)")
    d["thin_radius_m"] = _num(d, "thin_radius_m", 50.0, 100000.0)
    d["centre_strength"] = _num(d, "centre_strength", 0.0, 1.0)
    d["upslope_ramp"] = _num(d, "upslope_ramp", 0.0, 1.0)
    d["ramp_slope_deg"] = _num(d, "ramp_slope_deg", 2.0, 60.0)
    d["pile_distance_m"] = _num(d, "pile_distance_m", 0.0, 20000.0)
    d["pile_fraction"] = _num(d, "pile_fraction", 0.0, 1.0)
    d["pile_min_slope_deg"] = _num(d, "pile_min_slope_deg", 5.0, 80.0)
    d["edge_fade_m"] = _num(d, "edge_fade_m", 0.0, 100000.0)
    for k in ("clip_to_island", "paint_sand", "crisp"):
        if not isinstance(d[k], bool):
            raise ModelError(f"{k} must be true or false")
    d["noise_scale"] = _num(d, "noise_scale", 0.0, 20.0)
    d["erosion_scale"] = _num(d, "erosion_scale", 0.0, 20.0)
