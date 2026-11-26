"""The item list of a shore layer: the coast segments (5.3d section 13). The body of the old tool set_shore_segment (the layer is no longer created here: add_layer makes it)."""

from __future__ import annotations

from ridgelifter import graph as G
from ridgelifter.registry import ItemCtx, ItemList, pick, take

_PROPS = ("beach_width_m", "beach_height_m", "dune_width_m", "dune_rise_m", "cliff_height_m", "face_deg")


def _carve(lay: dict, a: float, b: float) -> None:
    """Remove the stretch [a, b] from every segment of a shore layer (trimming and splitting; whole segments inside it vanish)."""
    out = []
    for s in lay["segments"]:
        lo, hi = s["from_t"], s["to_t"]
        if hi < a or lo > b:
            out.append(s)
            continue
        if lo < a:
            out.append({**s, "to_t": a})
        if hi > b:
            out.append({**s, "id": G.next_id(out + lay["segments"], "s") if lo < a else s["id"], "from_t": b})
    lay["segments"] = out


def add_segment(lay: dict, item: dict, ctx: ItemCtx) -> dict:
    """from_t, to_t: fractions of the outline's length (0..1; from_t > to_t wraps past the start); kind: beach | dunes | cliff | none and its numbers. The stretch replaces what the field said there."""
    a = take(item, "a shore segment", ("from_t", "to_t", "kind"), _PROPS)
    from_t, to_t = a["from_t"], a["to_t"]
    if from_t > to_t:  # a wrap: two stretches
        for lo, hi in ((from_t, 1.0), (0.0, to_t)):
            _carve(lay, lo, hi)
        new = [(from_t, 1.0), (0.0, to_t)]
    else:
        _carve(lay, from_t, to_t)
        new = [(from_t, to_t)]
    props = {"kind": a["kind"], **{k: float(a[k]) for k in _PROPS if k in a}}
    ids = []
    for lo, hi in new:
        sid = G.next_id(lay["segments"], "s")
        lay["segments"].append({"id": sid, "from_t": lo, "to_t": hi, **props})
        ids.append(sid)
    lay["segments"].sort(key=lambda s: s["from_t"])
    return {"segments": ids, "layer": lay["name"]}


def update_segment(lay: dict, seg: str, changes: dict, ctx: ItemCtx) -> dict:
    """Change one segment's fields in place (no carving of its neighbours)."""
    a = take(changes, "a shore segment", (), ("from_t", "to_t", "kind", *_PROPS, "space"))
    s = pick(lay["segments"], seg, "segments")
    s.update({k: (v if k == "kind" else float(v)) for k, v in a.items() if k != "space"})
    return {}


def remove_segment(lay: dict, seg: str, ctx: ItemCtx, bridge: bool = False) -> dict:
    lay["segments"].remove(pick(lay["segments"], seg, "segments"))
    return {}


ITEMS = {
    "segments": ItemList("s", {
        "from_t": "start along the outline, 0..1 (from_t > to_t wraps)", "to_t": "end along the outline, 0..1", "kind": "beach | dunes | cliff | none",
        "beach_width_m": "1..100000", "beach_height_m": "0..1000", "dune_width_m": "1..100000", "dune_rise_m": "0..1000", "cliff_height_m": "1..5000", "face_deg": "5..89",
    }, add_segment, update_segment, remove_segment),
}
