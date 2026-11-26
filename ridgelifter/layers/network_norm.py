"""Defaults and normalisation of a network layer (the design notes: split out of network.py)."""

from __future__ import annotations

from ridgelifter.kernel import ModelError
from ridgelifter.layers.network_routes import normalise_routes
from ridgelifter.curves import normalise_meander
from ridgelifter.validate import _num
from typing import Any
import ridgelifter.layers.section as SEC
from ridgelifter.model import NET_KINDS, PATH_MODES, _check_acyclic, normalise_profile, normalise_surface


_VALLEY = ("valley_depth_m", "valley_width_m", "valley_wall_m", "valley_profile")
_STEP_KEYS = ("drop_m", "run_m", "pool_radius_m", "pool_depth_m", "lip_pool_radius_m", "lip_pool_depth_m")
PATH_KEYS = ("width_m", "bank_width_m")
PIN_KEYS = ("surface_m", "min_m", "max_m", "under", "meets")  # v8 B2: a path node's pinned or capped surface height; under / meets read a deck (layer type deck)


def network_defaults(kind: str) -> dict:
    """The layer's `defaults`: what a node inherits. A river / canyon has the cross-section of the design notes (channel, bank, approach, each side optionally apart as <name>_l / <name>_r); a path has its own road section."""
    if kind == "path":
        return {"width_m": 6.0, "bank_width_m": 10.0, "max_grade": 0.12, "mode": "cut_fill", "meander": None}
    return {**SEC.section_defaults(), "valley_depth_m": 60.0, "valley_width_m": 80.0, "valley_wall_m": None,
            "valley_profile": {"type": "cliff", "face_fraction": 0.7, "face_slope_deg": 80.0, "apron_slope_deg": 35.0}, "meander": None}


def node_keys(kind: str) -> tuple:
    """The fields a node may set (None = inherit the layer default)."""
    if kind == "path":
        return (*PATH_KEYS, "meander", *PIN_KEYS)
    return (*SEC.SHARED, *SEC.SIDE_KEYS, "water_m", "valley_depth_m", *_STEP_KEYS, "meander")  # water_m: the water surface pinned at this height above sea (5.3.1f 3.2)


_NODE_KEYS = node_keys("river")  # kept for callers that list the river fields


def _normalise_net_defaults(df: Any, kind: str, where: str) -> dict:
    base = network_defaults(kind)
    if not isinstance(df, dict):
        raise ModelError(f"{where[:-1]} must be an object")
    allowed = set(base) | (set(SEC.SIDE_KEYS) if kind != "path" else set())
    extra = set(df) - allowed
    if extra:
        raise ModelError(f"{where}{sorted(extra)} {'is' if len(extra) == 1 else 'are'} not a default of a {kind}; it has {sorted(base)}" + ("" if kind == "path" else f" and {list(SEC.SIDE_KEYS)}"))
    out = {**base, **df}
    out["meander"] = normalise_meander(out.get("meander"), where + "meander")
    if kind == "path":
        out["width_m"] = _num(out, "width_m", 0.1, 100000.0, where)
        out["bank_width_m"] = _num(out, "bank_width_m", 0.0, 100000.0, where)
        out["max_grade"] = _num(out, "max_grade", 0.005, 2.0, where)
        if out["mode"] not in PATH_MODES:
            raise ModelError(f"{where}mode must be one of {list(PATH_MODES)}, got {out['mode']!r}")
        return out
    for k in list(out):
        if k in SEC.SHARED or k in SEC.SIDE_KEYS:
            if out[k] is None and (k in SEC.SIDE_KEYS or k == "approach_deg"):
                continue  # no value of its own: the shared one applies (a side), or the width rules (approach_deg)
            out[k] = SEC.check_field(k, out[k], where)
    out["valley_depth_m"] = _num(out, "valley_depth_m", 0.0, 5000.0, where)
    out["valley_width_m"] = _num(out, "valley_width_m", 0.0, 100000.0, where)
    if out["valley_wall_m"] is not None:
        out["valley_wall_m"] = _num(out, "valley_wall_m", 1.0, 100000.0, where)
    out["valley_profile"] = normalise_profile(out["valley_profile"], where + "valley_profile.")
    return out


def _normalise_deck_ref(key: str, v: Any, where: str) -> dict:
    """`under`: {deck, clearance_m}; `meets`: {deck}. The deck is a deck layer's name or id; it is looked up when the road is graded (a deck that does not exist yet is a warning, not an error)."""
    allowed = {"deck", "clearance_m"} if key == "under" else {"deck"}
    if not isinstance(v, dict) or not isinstance(v.get("deck"), str) or not v["deck"]:
        raise ModelError(f"{where}{key} must be {{deck: <deck layer name>" + (", clearance_m: <metres>}" if key == "under" else "}"))
    extra = set(v) - allowed
    if extra:
        raise ModelError(f"{where}{key} has unknown field(s) {sorted(extra)}; it takes {sorted(allowed)}")
    out = {"deck": v["deck"]}
    if key == "under":
        out["clearance_m"] = _num(v, "clearance_m", 0.0, 1000.0, f"{where}under.") if v.get("clearance_m") is not None else 4.5
    return out


def _normalise_node(n: Any, i: int, kind: str) -> dict:
    if not isinstance(n, dict) or "x" not in n or "y" not in n:
        raise ModelError(f"nodes[{i}] needs x and y (world metres)")
    keys = node_keys(kind)
    extra = set(n) - {"id", "x", "y", *keys}
    if extra:
        raise ModelError(f"nodes[{i}] has unknown field(s) {sorted(extra)}; a {kind} node has id, x, y and optionally {list(keys)}")
    nid = n.get("id") or f"n{i + 1}"
    if not isinstance(nid, str):
        raise ModelError(f"nodes[{i}]: node ids must be strings (got {nid!r})")
    out = {"id": nid, "x": _num(n, "x", where=f"nodes[{i}]."), "y": _num(n, "y", where=f"nodes[{i}].")}
    for k in keys:
        v = n.get(k)
        if v is None:
            continue
        if k == "meander":
            out[k] = normalise_meander(v, f"nodes[{i}].meander")
        elif k in ("surface_m", "min_m", "max_m"):
            out[k] = _num(n, k, -10000.0, 10000.0, f"nodes[{i}].")
        elif k in ("under", "meets"):
            out[k] = _normalise_deck_ref(k, v, f"nodes[{i}].")
        elif kind == "path":
            out[k] = _num(n, k, 0.0, 100000.0, f"nodes[{i}].")
        elif k == "water_m":
            out[k] = _num(n, k, -10000.0, 10000.0, f"nodes[{i}].")
        elif k in SEC.SHARED or k in SEC.SIDE_KEYS:
            out[k] = SEC.check_field(k, v, f"nodes[{i}].")
        else:
            out[k] = _num(n, k, 0.0, 100000.0, f"nodes[{i}].")
    return out


def _normalise_network(d: dict) -> None:
    if d["kind"] not in NET_KINDS:
        raise ModelError(f"kind must be one of {list(NET_KINDS)}, got {d['kind']!r}")
    d["defaults"] = _normalise_net_defaults(d["defaults"], d["kind"], "defaults.")
    nodes, ids = [], set()
    if not isinstance(d["nodes"], list):
        raise ModelError("nodes must be a list of {id, x, y, ...}")
    for i, n in enumerate(d["nodes"]):
        out = _normalise_node(n, i, d["kind"])
        if out["id"] in ids:
            raise ModelError(f"nodes[{i}]: node ids must be unique (got {out['id']!r})")
        ids.add(out["id"])
        nodes.append(out)
    links, seen = [], set()
    if not isinstance(d["links"], list):
        raise ModelError("links must be a list of [from_id, to_id]")
    for i, lk in enumerate(d["links"]):
        if not (isinstance(lk, (list, tuple)) and len(lk) == 2 and all(isinstance(x, str) for x in lk)):
            raise ModelError(f"links[{i}] must be [from_id, to_id]")
        a, b = lk
        if a not in ids or b not in ids:
            raise ModelError(f"links[{i}] = {[a, b]} names a node that does not exist; nodes: {sorted(ids)}")
        if a == b:
            raise ModelError(f"links[{i}] joins node {a!r} to itself")
        if (a, b) in seen:
            continue
        if (b, a) in seen and d["kind"] != "path":
            raise ModelError(f"links[{i}] = {[a, b]} runs against the existing link {[b, a]}: a river has one flow direction")
        seen.add((a, b))
        links.append([a, b])
    if d["kind"] != "path":
        _check_acyclic(ids, links)
    d["nodes"], d["links"] = nodes, links
    normalise_routes(d)
    d["smooth"] = bool(d["smooth"])
    d["partition_boundary"] = bool(d["partition_boundary"])
    d["keep_out_m"] = _num({"keep_out_m": d.get("keep_out_m", 0.0)}, "keep_out_m", 0.0, 100000.0)
    d["min_fall"] = _num(d, "min_fall", 0.0, 0.5)
    d["max_cut_m"] = _num(d, "max_cut_m", 0.0, 5000.0)
    if d.get("grade", "natural") not in ("natural", "even"):
        raise ModelError("grade must be 'natural' (the bed follows the ground less the channel) or 'even' (it falls evenly between pinned nodes)")
    d["grade"] = d.get("grade", "natural")
    d["snap_tolerance_m"] = _num(d, "snap_tolerance_m", 0.0, 100000.0)
    if d["surface"] is not None:
        d["surface"] = normalise_surface(d["surface"], "surface")
