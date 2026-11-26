"""v7 phase D3: the heightmap as the game engine reads it.

A heightfield draws a vertical face as triangles stretched between neighbouring pixels, so a wall that drops in one pixel, or a one-pixel spike or slot, renders
as a comb of fins. Three pieces, all pure functions of the ground:

  despike       one-pixel spikes and notches (taller than `spike_m` above/below BOTH neighbours along one axis) are pulled back to the higher/lower neighbour
  limit_slope   no step between neighbouring pixels steeper than `cap_deg`: only cells that break the cap move (a half of the excess each, high cell down, low
                cell up), so the rest of the terrain is not softened. Cells that were under water never rise above the sea.
  measure       the numbers of the design notes, with world positions for the worst few: the `check(kinds=["heightfield"])` kind and the export summary
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))  # (drow, dcol); the last two are diagonal (their step is sqrt(2) cells long)


def _shift_pair(h: np.ndarray, dr: int, dc: int):
    """Views (a, b) of the cells and their (dr, dc) neighbours."""
    R, C = h.shape
    r0, r1 = max(0, -dr), R - max(0, dr)
    c0, c1 = max(0, -dc), C - max(0, dc)
    a = (slice(r0, r1), slice(c0, c1))
    b = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
    return a, b


def despike(h: np.ndarray, spike_m: float, freeze: np.ndarray | None = None, passes: int = 3) -> tuple[np.ndarray, int]:
    """Pull one-pixel spikes and notches back to the higher / lower neighbour of the axis they stand out on. Returns (new, number of cells changed)."""
    if spike_m <= 0:
        return h, 0
    out = h.astype(np.float32).copy()
    changed = np.zeros(h.shape, dtype=bool)
    for _ in range(passes):
        n = 0
        for axis in (0, 1):
            p = np.pad(out, ((1, 1), (0, 0)) if axis == 0 else ((0, 0), (1, 1)), mode="edge")
            lo, hi = (p[:-2], p[2:]) if axis == 0 else (p[:, :-2], p[:, 2:])
            top, bot = np.maximum(lo, hi), np.minimum(lo, hi)
            spike = out > top + spike_m
            notch = out < bot - spike_m
            if freeze is not None:
                spike &= ~freeze
                notch &= ~freeze
            if spike.any() or notch.any():
                out = np.where(spike, top, np.where(notch, bot, out)).astype(np.float32)
                changed |= spike | notch
                n += int(spike.sum() + notch.sum())
        if n == 0:
            break
    return out, int(changed.sum())


def _relax(h: np.ndarray, limits: list[float], cap_cells: np.ndarray, iters: int) -> bool:
    """Jacobi-style passes over one crop (in place). Returns True when no step is over its limit any more."""
    for _ in range(iters):
        worst = 0.0
        for (dr, dc), lim in zip(DIRS, limits):
            a, b = _shift_pair(h, dr, dc)
            d = h[a] - h[b]
            ex = np.abs(d) - lim
            bad = ex > 1e-3
            if not bad.any():
                continue
            worst = max(worst, float(ex.max()))
            corr = np.where(bad, 0.5 * np.sign(d) * ex, 0.0).astype(np.float32) * 0.5  # damped: a cell has up to 8 partners
            h[a] -= corr
            h[b] += corr
        if worst <= 1e-3:
            return True
        np.minimum(h, cap_cells, out=h)
    return False


def _envelope_down(h: np.ndarray, L: float, Ld: float) -> np.ndarray:
    """The largest function below `h` whose steps are at most L along an axis and Ld on a diagonal: min over y of h(y) + (path length from x to y), by a
    forward and a backward chamfer sweep (rows with a running minimum, so no Python loop over columns)."""
    R, C = h.shape
    out = h.astype(np.float64).copy()
    cl = L * np.arange(C)
    for rows in (range(R), range(R - 1, -1, -1)):
        prev = None
        for r in rows:
            row = out[r]
            if prev is not None:
                row = np.minimum(row, prev + L)
                row[1:] = np.minimum(row[1:], prev[:-1] + Ld)
                row[:-1] = np.minimum(row[:-1], prev[1:] + Ld)
            if rows.step > 0:  # forward sweep: the left neighbour feeds this cell
                row = np.minimum.accumulate(row - cl) + cl
            else:  # backward sweep: the right neighbour
                row = (np.minimum.accumulate((row + cl)[::-1])[::-1]) - cl
            out[r] = row
            prev = row
    return out.astype(np.float32)


def lipschitz(h: np.ndarray, L: float, Ld: float) -> np.ndarray:
    """The ground with every step capped: the mean of the largest function below (peaks and rims cut back) and the smallest above (feet filled in)."""
    return (0.5 * (_envelope_down(h, L, Ld) - _envelope_down(-h, L, Ld))).astype(np.float32)


def limit_slope(h: np.ndarray, mpp: float, cap_deg: float, sea: float, freeze: np.ndarray | None = None, iters: int = 400, pad: int = 6) -> tuple[np.ndarray, np.ndarray, dict]:
    """Make every step between neighbouring pixels at most tan(cap_deg) x mpp (x sqrt 2 on a diagonal). Returns (new ground, capped: a bool array of the cells
    that moved or lie on a face now at the cap, report). Each connected trouble spot is relaxed on its own crop, so a 4033 x 4033 map costs only the spots."""
    rep = {"cap_deg": cap_deg, "spots": 0, "cells_moved": 0, "max_change_m": 0.0, "unconverged": 0}
    capped = np.zeros(h.shape, dtype=bool)
    if cap_deg <= 0 or cap_deg >= 89.9:
        return h, capped, rep
    lim = float(np.tan(np.radians(cap_deg)) * mpp)
    limits = [lim * (np.sqrt(2.0) if dr and dc else 1.0) for dr, dc in DIRS]
    out = h.astype(np.float32).copy()
    over = np.zeros(h.shape, dtype=bool)
    for (dr, dc), L in zip(DIRS, limits):
        a, b = _shift_pair(out, dr, dc)
        bad = np.abs(out[a] - out[b]) > L + 1e-3
        over[a] |= bad
        over[b] |= bad
    if freeze is not None:
        over &= ~freeze
    if not over.any():
        return out, capped, rep
    # trouble spots: the cells over the cap, joined when within ~pad cells of each other; each is relaxed on a crop that leaves room for the ramp to grow
    grown = ndimage.binary_dilation(over, iterations=pad)
    lab, n = ndimage.label(grown)
    rep["spots"] = int(n)
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        height = float(out[r0:r1, c0:c1].max() - out[r0:r1, c0:c1].min())
        room = int(height / max(lim, 1e-6)) + pad  # the ramp needs about drop / step cells to spread
        R0, R1, C0, C1 = max(r0 - room, 0), min(r1 + room, h.shape[0]), max(c0 - room, 0), min(c1 + room, h.shape[1])
        orig = out[R0:R1, C0:C1].copy()
        Ld = lim * np.sqrt(2.0)
        # beside the sea only the high side moves (the coast stays where it is); elsewhere the rim comes down and the foot comes up by the same rule
        crop = _envelope_down(orig, lim, Ld) if (orig <= sea).any() else lipschitz(orig, lim, Ld)
        fz = None if freeze is None else freeze[R0:R1, C0:C1]
        done = True
        if fz is not None and fz.any():  # locked cells keep their height (the ramp then forms around them)
            crop = np.where(fz, orig, crop)
            done = _relax(crop, limits, np.full(crop.shape, np.inf, np.float32), 200)
        if not done:
            rep["unconverged"] += 1
        moved = np.abs(crop - orig) > 0.02
        out[R0:R1, C0:C1] = crop
        capped[R0:R1, C0:C1] |= ndimage.binary_dilation(moved, iterations=1)
        rep["cells_moved"] += int(moved.sum())
        rep["max_change_m"] = max(rep["max_change_m"], float(np.abs(crop - orig).max()))
    rep["max_change_m"] = round(rep["max_change_m"], 2)
    return out, capped, rep


def measure(h: np.ndarray, mpp: float, extent_m: float, worst: int = 5, spike_m: tuple = (10.0, 20.0, 40.0), steep_deg: tuple = (80.0, 85.0)) -> dict:
    """The numbers of the design notes for a ground: the largest neighbour step (degrees), cells with a step steeper than each angle, one-pixel spikes and notches
    over each size, and the worst few places in world metres (x east, y north)."""
    h = h.astype(np.float32)
    R, C = h.shape
    steps = [np.zeros(h.shape, np.float32)]
    for (dr, dc) in DIRS[:2]:
        a, b = _shift_pair(h, dr, dc)
        s = np.zeros(h.shape, np.float32)
        d = np.abs(h[a] - h[b])
        s[a] = np.maximum(s[a], d)
        s[b] = np.maximum(s[b], d)
        steps.append(s)
    step = np.maximum.reduce(steps)
    deg = np.degrees(np.arctan2(step, mpp))
    out: dict = {"max_step_m": round(float(step.max()), 2), "max_step_deg": round(float(deg.max()), 1),
                 "steeper_than": {f"{int(a)}": int((deg > a).sum()) for a in steep_deg}}
    spk = np.zeros(h.shape, np.float32)
    ntc = np.zeros(h.shape, np.float32)
    for axis in (0, 1):
        p = np.pad(h, ((1, 1), (0, 0)) if axis == 0 else ((0, 0), (1, 1)), mode="edge")
        lo, hi = (p[:-2], p[2:]) if axis == 0 else (p[:, :-2], p[:, 2:])
        spk = np.maximum(spk, h - np.maximum(lo, hi))
        ntc = np.maximum(ntc, np.minimum(lo, hi) - h)
    out["spikes"] = {f"{int(m)}": int((spk > m).sum()) for m in spike_m}
    out["notches"] = {f"{int(m)}": int((ntc > m).sum()) for m in spike_m}

    def where(a: np.ndarray, n: int) -> list[dict]:
        if n <= 0 or not a.any():
            return []
        idx = np.argpartition(a.ravel(), -min(n, a.size))[-min(n, a.size):]
        idx = idx[np.argsort(-a.ravel()[idx])]
        pts = []
        for i in idx:
            r, c = divmod(int(i), C)
            if a[r, c] <= 0:
                continue
            pts.append({"x_m": round(c * mpp, 1), "y_m": round(extent_m - r * mpp, 1), "px": [c, r], "value": round(float(a[r, c]), 1)})
        return pts

    out["worst_steps"] = where(step, worst)
    out["worst_spikes"] = where(spk, worst)
    out["worst_notches"] = where(ntc, worst)
    return out


def strata(h: np.ndarray, sea: float, step_m: float, strength: float = 1.0, sharpness: float = 0.6, freeze: np.ndarray | None = None) -> np.ndarray:
    """v7 E9 (optional look): benches at fixed heights across the whole ground. Within each `step_m` band of height above the sea the ground is held flat for the
    lower part and rises over the rest (`sharpness` 0..1: the share of the band that is the step itself, 0.6 = a bench and a steep riser), so ledges line up across ridge flanks,
    canyon walls and gullies. `strength` blends it with the ground. Below the sea nothing changes; locked cells are kept."""
    if step_m <= 0 or strength <= 0:
        return h
    rel = h.astype(np.float64) - sea
    band = np.floor(rel / step_m)
    f = rel / step_m - band
    riser = max(1.0 - float(np.clip(sharpness, 0.0, 1.0)), 1e-3)  # the step part of a band is its top `1 - bench` share
    t = np.clip((f - (1.0 - riser)) / riser, 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    out = sea + (band + t) * step_m
    new = np.where(rel > 0.0, rel * (1.0 - strength) + (out - sea) * strength + sea, h)
    if freeze is not None:
        new = np.where(freeze, h, new)
    return new.astype(np.float32)
