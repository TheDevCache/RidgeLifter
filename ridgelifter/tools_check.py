"""Checks: `check`."""

from __future__ import annotations

from ridgelifter.toolkit import _one_of, invoke
import ridgelifter.check_ops as CO
import ridgelifter.export_ops as EX
import ridgelifter.partition_ops as PT
import ridgelifter.soaring_ops as SR

from ridgelifter.engine import Engine
from ridgelifter.toolkit import tool
from ridgelifter import heightfix as HF
import ridgelifter.layers.deck as DK


_CHECK = {"warnings": CO.list_warnings, "seams": PT.check_seams, "stack": CO.check_stack, "cache": CO.check_cache, "soaring": SR.soaring_check, "parity": EX.parity_check, "heightfield": None, "decks": None}


def _heightfield(eng: Engine, worst: int = 5, spike_m: list | None = None, steep_deg: list | None = None) -> dict:
    """v7 D3: measure the finished ground (what the export writes) and say what the finishing pass already did to it."""

    fin, w = eng.finished(), eng.project.world
    kw = {}
    if spike_m:
        kw["spike_m"] = tuple(float(v) for v in spike_m)
    if steep_deg:
        kw["steep_deg"] = tuple(float(v) for v in steep_deg)
    out = HF.measure(fin.height, w["metres_per_pixel"], eng.project.extent_m, int(worst), **kw)
    out["finish_pass"] = fin.meta.get("heightfix", {})
    return out


def _decks(eng: Engine, layer: str | None = None) -> dict:
    """v8 C: how the finished ground fits every deck (or the one named): through (ground above the underside), low (less room than clearance_min_m), contact (a gap where the deck should meet the ground), and the clearance and contact error statistics."""

    recs = DK.fit_report(eng.project, eng.finished().height, [layer] if layer else None)
    for r in recs:
        r.pop("_cells", None)
    return {"decks": recs, "count": len(recs), "ground": "the finished ground"}


@tool("read")
def check(eng: Engine, kinds: list[str] | None = None, args: dict | None = None):
    """Checks, grouped by kind: warnings (args: layer, severity, code), seams (max_slope_deg, slot_depth_m), stack, cache (finished), soaring (direction, config), parity (export_resolution), decks (the finished ground against every deck: ground through it, too little room under it, a gap where it should meet the ground; args: layer), heightfield (the finished ground as the game engine draws it: largest step, cells steeper than 80/85 degrees, one-pixel spikes and notches, the worst places; args: worst, spike_m [a, b, c], steep_deg [a, b]). Default: warnings. args is keyed by kind: {"seams": {...}}."""
    ks = kinds or ["warnings"]
    a = dict(args or {})
    out = {}
    for k in ks:
        _one_of(k, tuple(_CHECK), "kind")
        if k == "heightfield":
            out[k] = _heightfield(eng, **dict(a.get(k) or {}))
            continue
        if k == "decks":
            out[k] = _decks(eng, **dict(a.get(k) or {}))
            continue
        out[k] = invoke(_CHECK[k], eng, **dict(a.get(k) or {}))
    return out[ks[0]] if len(ks) == 1 else out
