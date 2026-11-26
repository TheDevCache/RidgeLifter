"""The layer-order hints (v6 X0): which layers hide or undo one another in the stack. A pure function of the project and its evaluation, so the engine can add them to its warnings."""

from __future__ import annotations

import numpy as np
from ridgelifter.compose import ground_floor
from ridgelifter.diagnostics import _w


def _footprint(res, r):
    """(rows, cols, bool array) of the cells a result's footprint covers, or None."""
    if r.crop is None or r.inside is None:
        return None
    r0, r1, c0, c1 = r.crop
    return r0, r1, c0, c1


def stack_warnings(project, ev) -> list[dict]:
    """Layers that have no effect because of where they sit: completely overwritten by a layer above ('over' rule), a lake under a layer that raises it,
    a keep-out corridor with no ridge to keep clear. (The corridor works wherever the river sits in the stack: a ridge reads it, so the order does not matter; ridge nodes inside one are W_RIDGE_KEEPOUT.) Warnings with group 'Stack' (codes W_STACK_*)."""

    out: list[dict] = []
    res = project.world["resolution"]
    layers = project.layers
    n = len(layers)
    prev_H = [None] * n
    base = np.full((res, res), ground_floor(project.world), dtype=np.float32)
    for k in range(n):
        prev_H[k] = ev.results[k - 1].H_after if k else base

    def changed_cells(k: int):
        """Cells layer k changed, as (r0, r1, c0, c1, mask) over the smallest box, or None."""
        r = ev.results[k]
        if r.H_after is prev_H[k]:
            return None
        if r.crop is not None:
            r0, r1, c0, c1 = r.crop
        else:
            r0, r1, c0, c1 = 0, res, 0, res
        m = np.abs(r.H_after[r0:r1, c0:c1] - prev_H[k][r0:r1, c0:c1]) > 1e-3
        return (r0, r1, c0, c1, m) if m.any() else None

    # 1. a layer completely overwritten by a layer above it
    covered_by: dict[int, np.ndarray] = {}
    for k in range(n - 1, -1, -1):
        lay, r = layers[k], ev.results[k]
        if not lay["visible"] or lay["type"] not in ("zone", "hill", "network", "ridge", "spots", "shore", "dunes", "relief", "base", "land"):
            continue
        ch = changed_cells(k)
        if ch is None:
            continue
        r0, r1, c0, c1, m = ch
        full = np.zeros((res, res), dtype=bool)
        full[r0:r1, c0:c1] = m
        # the cells a later layer replaces outright (rule 'over', alpha 1)
        best = (0, None)
        remaining = full.copy()
        for j in range(k + 1, n):
            lj, rj = layers[j], ev.results[j]
            if not lj["visible"] or lj["type"] != "zone" or rj.info.get("rule") != "over" or rj.crop is None or rj.alpha is None or rj.inside is None:
                continue
            a0, a1, b0, b1 = rj.crop
            sets = np.zeros((res, res), dtype=bool)
            sets[a0:a1, b0:b1] = (rj.alpha >= 0.999) & rj.inside
            hit = remaining & sets
            cnt = int(hit.sum())
            if cnt > best[0]:
                best = (cnt, lj["name"])
            remaining &= ~sets
        if not remaining.any() and best[1] is not None:
            out.append({**_w(project, "W_STACK_COVERED", f"{lay['name']} has no effect: every cell it changes is overwritten by a layer above it (mostly '{best[1]}'). Move it above that layer, or remove it", lay, None, "warning"), "group": "Stack"})

    # 2. a lake under a layer that raises it
    for k, lay in enumerate(layers):
        if lay["type"] != "zone" or not lay["visible"] or not lay.get("water"):
            continue
        r = ev.results[k]
        if r.crop is None or r.inside is None or not r.inside.any():
            continue
        r0, r1, c0, c1 = r.crop
        for j in range(k + 1, n):
            lj, rj = layers[j], ev.results[j]
            if not lj["visible"] or lj["type"] not in ("zone", "hill", "ridge", "spots", "shore", "dunes", "relief", "base", "land") or rj.H_after is ev.results[j - 1].H_after:
                continue
            d = rj.H_after[r0:r1, c0:c1] - ev.results[j - 1].H_after[r0:r1, c0:c1]
            frac = float(((d > 1.0) & r.inside).sum()) / max(int(r.inside.sum()), 1)
            if frac > 0.05:
                out.append({**_w(project, "W_STACK_LAKE_RAISED", f"{lay['name']} (a lake) sits under '{lj['name']}', which raises {frac * 100:.0f}% of its footprint: the basin it digs is partly filled again. Check whether that is meant before changing the order (render view='winner' shows which layer ends up on top)", lay, None), "group": "Stack"})
                break

    # 3. keep-out corridors that cannot work
    ridges = [i for i, x in enumerate(layers) if x["type"] == "ridge" and x["visible"]]
    for k, lay in enumerate(layers):
        if lay["type"] != "network" or not lay["visible"] or (lay.get("keep_out_m") or 0.0) <= 0:
            continue
        if not ridges:
            out.append({**_w(project, "W_STACK_KEEPOUT", f"{lay['name']}: keep_out_m {lay['keep_out_m']:g} m has no effect, there is no ridge layer for it to keep clear", lay, None, "info"), "group": "Stack"})
    return out
