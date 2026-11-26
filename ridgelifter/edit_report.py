"""v7.2 C1-C3: what an edit did to the rest of the map, in the edit's own reply.

`before(eng)` is taken ahead of an edit (the evaluation and the warning list as they stand); `after(eng, snap, edited)` compares the new state with it and returns
`new_warnings`, `resolved_warnings` (keyed by code, layer and place rounded to 10 m) and `reached`: every other layer whose area the change met, with the largest
height change inside it. The same report is made for a dry run, on the scratch copy."""

from __future__ import annotations

import numpy as np

from ridgelifter.log import swallowed

MAX_LISTED = 10
REACH_MIN_M = 0.1
BIG_LAYER_SHARE = 0.4  # a layer whose area is more than this share of the map (the island, a land layer) is the ground itself, not something an edit "reached"


def _key(w: dict) -> tuple:
    return (w.get("code"), w.get("layer"), round(float(w.get("x_m", 0.0)) / 10.0), round(float(w.get("y_m", 0.0)) / 10.0), w.get("field"))


def _short(w: dict) -> dict:
    return {k: w[k] for k in ("code", "severity", "layer", "message", "x_m", "y_m") if k in w}


def _capped(items: list[dict]) -> dict:
    out: dict = {"items": items[:MAX_LISTED]}
    if len(items) > MAX_LISTED:
        out["more"] = len(items) - MAX_LISTED
    return out


def before(eng) -> dict:
    ev = eng.evaluation()
    return {"ev": ev, "height": ev.height, "warnings": list(eng.warnings()), "index": {lay["id"]: i for i, lay in enumerate(eng.project.layers)}}


def after(eng, snap: dict, edited: set[str]) -> dict:
    """The report for the state `eng` is in now, against `snap`. Never raises: a report must not break an edit."""
    try:
        ev = eng.evaluation()
        old = {_key(w): w for w in snap["warnings"]}
        new = {_key(w): w for w in eng.warnings()}
        appeared = [_short(new[k]) for k in new if k not in old]
        gone = [_short(old[k]) for k in old if k not in new]
        out: dict = {}
        for name, lst in (("new_warnings", appeared), ("resolved_warnings", gone)):
            c = _capped(lst)
            out[name] = c["items"]
            if "more" in c:
                out[name + "_more"] = c["more"]
        out["reached"] = _reached(eng, ev, snap, edited)
        return out
    except Exception:  # noqa: BLE001
        swallowed("edit_report.after", "the edit report could not be made")
        return {}


def _own(ev, i: int, crop: tuple) -> np.ndarray:
    """What layer i itself did to the ground inside `crop`: the height after it less the height after the layer below it."""
    r0, r1, c0, c1 = crop
    below = ev.results[i - 1].H_after if i else None
    after = ev.results[i].H_after[r0:r1, c0:c1].astype(np.float64)
    return after - (below[r0:r1, c0:c1] if below is not None else 0.0)


def _reached(eng, ev, snap: dict, edited: set[str]) -> list[dict]:
    """The other layers whose OWN contribution (their height less the one below them, over their footprint) changed by more than REACH_MIN_M, then one line for how many more
    cover the changed area without changing (v7.3 D1). A layer that merely sits on ground that moved is not 'reached': what it adds is what it adds."""
    a, b = snap["height"], ev.height
    old = snap.get("ev")
    if a.shape != b.shape or old is None:
        return []
    mpp = eng.project.world["metres_per_pixel"]
    res = b.shape[0]
    old_at = snap.get("index", {})
    moved = np.abs(b.astype(np.float64) - a) > REACH_MIN_M
    found, quiet = [], 0
    for i, (layer, r) in enumerate(zip(eng.project.layers, ev.results)):
        if layer["name"] in edited or not layer["visible"] or r.crop is None or r.inside is None or layer["type"] in ("island", "land", "markup", "reference", "mesh"):
            continue
        r0, r1, c0, c1 = r.crop
        if (r1 - r0) * (c1 - c0) > BIG_LAYER_SHARE * res * res:
            continue
        j = old_at.get(layer["id"])
        if j is None or old.results[j].crop != r.crop:
            continue
        inside = r.inside.astype(bool)
        d = np.abs(_own(ev, i, r.crop) - _own(old, j, r.crop)) * inside
        m = float(d.max()) if d.size else 0.0
        if m <= REACH_MIN_M:
            if (moved[r0:r1, c0:c1] & inside).any():
                quiet += 1
            continue
        yy, xx = np.unravel_index(int(np.argmax(d)), d.shape)
        found.append({"layer": layer["name"], "type": layer["type"], "max_change_m": round(m, 1), "at": [round((c0 + xx) * mpp, 1), round((res - 1 - (r0 + yy)) * mpp, 1)],
                      "note": f"{layer['type']} '{layer['name']}': what it adds to the ground changed by up to {m:.1f} m"})
    found.sort(key=lambda x: -x["max_change_m"])
    if len(found) > MAX_LISTED:
        found = found[:MAX_LISTED] + [{"more": len(found) - MAX_LISTED}]
    if quiet:
        found.append({"note": f"{quiet} other layer{' covers' if quiet == 1 else 's cover'} the changed area but didn't change", "unchanged_layers": quiet})
    return found
