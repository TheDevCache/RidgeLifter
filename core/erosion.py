# core/erosion.py: copied from ridgelifter/stages/erosion.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Stage 4: erosion.

The performance-critical stage and the one that sells the terrain (5g).
Particle-based hydraulic erosion, parallelised across chunks with
per-chunk delta buffers summed at the end — no write contention, no
locks, and the result does not depend on thread scheduling. Determinism
under threading is an explicit, non-negotiable acceptance criterion: each chunk gets its own seeded RNG
stream keyed by chunk index, never by execution order.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from core.context import GenContext, stage_rng
from core.context import ProgressCallback
from core import rivers as _rivers


@njit(cache=True, fastmath=True, inline="always")
def _bilinear_sample(height: np.ndarray, x: np.float64, y: np.float64) -> np.float64:
    h, w = height.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    x0c = min(max(x0, 0), w - 1)
    x1c = min(max(x1, 0), w - 1)
    y0c = min(max(y0, 0), h - 1)
    y1c = min(max(y1, 0), h - 1)
    tx = x - x0
    ty = y - y0
    v00 = height[y0c, x0c]
    v10 = height[y0c, x1c]
    v01 = height[y1c, x0c]
    v11 = height[y1c, x1c]
    a = v00 + tx * (v10 - v00)
    b = v01 + tx * (v11 - v01)
    return a + ty * (b - a)


@njit(cache=True, fastmath=True, inline="always")
def _bilinear_gradient(height: np.ndarray, x: np.float64, y: np.float64):
    """Central-difference gradient of the bilinearly-sampled height at
    (x, y), in height-units per pixel."""
    eps = 1.0
    hL = _bilinear_sample(height, x - eps, y)
    hR = _bilinear_sample(height, x + eps, y)
    hD = _bilinear_sample(height, x, y - eps)
    hU = _bilinear_sample(height, x, y + eps)
    gx = (hR - hL) / (2.0 * eps)
    gy = (hU - hD) / (2.0 * eps)
    return gx, gy


@njit(cache=True, fastmath=True, inline="always")
def _deposit_bilinear(delta: np.ndarray, x: np.float64, y: np.float64, amount: np.float64) -> None:
    h, w = delta.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = x0 + 1
    y1 = y0 + 1
    tx = x - x0
    ty = y - y0
    w00 = (1 - tx) * (1 - ty)
    w10 = tx * (1 - ty)
    w01 = (1 - tx) * ty
    w11 = tx * ty
    if 0 <= y0 < h and 0 <= x0 < w:
        delta[y0, x0] += amount * w00
    if 0 <= y0 < h and 0 <= x1 < w:
        delta[y0, x1] += amount * w10
    if 0 <= y1 < h and 0 <= x0 < w:
        delta[y1, x0] += amount * w01
    if 0 <= y1 < h and 0 <= x1 < w:
        delta[y1, x1] += amount * w11


@njit(cache=True, fastmath=True, inline="always")
def _erode_brush(delta: np.ndarray, x: np.float64, y: np.float64, amount: np.float64, brush: np.ndarray, radius: int) -> None:
    h, w = delta.shape
    cx = int(round(x))
    cy = int(round(y))
    bsize = brush.shape[0]
    for by in range(bsize):
        gy = cy - radius + by
        if gy < 0 or gy >= h:
            continue
        for bx in range(bsize):
            gx = cx - radius + bx
            if gx < 0 or gx >= w:
                continue
            weight = brush[by, bx]
            if weight > 0.0:
                delta[gy, gx] -= amount * weight


def _make_brush(radius: int) -> np.ndarray:
    """Normalised radial weight kernel, precomputed once outside the
    per-droplet loop."""
    size = radius * 2 + 1
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64) - radius
    d = np.hypot(xs, ys)
    # radius 1 would be a single-cell brush (every other weight is 0); use a
    # 1.5-cell falloff there so coarse-resolution droplets still spread.
    w = np.maximum(0.0, 1.0 - d / max(float(radius), 1.5))
    total = w.sum()
    if total > 0:
        w /= total
    return w.astype(np.float64)


@njit(cache=True, fastmath=True)
def _simulate_droplet(
    height: np.ndarray,
    land_mask: np.ndarray,
    dh_local: np.ndarray,
    flow_local: np.ndarray,
    brush: np.ndarray,
    erode_radius: int,
    rng_state,
    max_steps: int,
    inertia: float,
    capacity_factor: float,
    min_capacity: float,
    deposit_rate: float,
    erode_rate: float,
    gravity: float,
    evaporation: float,
) -> None:
    h, w = height.shape
    pos_x = rng_state[0]
    pos_y = rng_state[1]
    dir_x = 0.0
    dir_y = 0.0
    speed = 1.0
    water = 1.0
    sediment = 0.0

    for _ in range(max_steps):
        if pos_x < 1.0 or pos_x >= w - 1.0 or pos_y < 1.0 or pos_y >= h - 1.0:
            # (pos_x, pos_y) is still the last valid on-land position from
            # the previous iteration (or the spawn point) — see the
            # end-of-loop deposit-remaining-sediment note below.
            break
        yi = int(pos_y)
        xi = int(pos_x)
        if not land_mask[yi, xi]:
            break

        # Sample height + this droplet's own chunk's accumulated delta so
        # far, NOT the static original `height`. 5h's pseudocode reads
        # only `height`, matching the letter of "droplets read the
        # unmodified height array and write only to deltas" — but taken
        # literally, that means a single droplet's own deposits/erosion
        # are invisible to its own later steps within the same run: if it
        # sits near a real local minimum, dh keeps being computed against
        # the frozen original terrain forever, so nothing ever signals
        # "this pit has partly filled in, slow down" and sediment,
        # capacity and deposited amount can grow without any physical
        # bound. Confirmed as the cause of an observed blowup (single
        # cells reaching 10^4-10^5 m) during testing (a test map, 
        # 2026-09-17): a droplet oscillating near a genuine local minimum
        # deposited unboundedly because it kept "seeing" the same pit.
        # Reading height + dh_local restores the correct within-droplet
        # feedback (a droplet's own deposits do raise the ground it next
        # samples) while dh_local remains the only thing mutated and each
        # chunk's buffer is still independent and summed at the end —
        # cross-chunk isolation (and therefore determinism under
        # threading) is unaffected, since droplets in *other* chunks still
        # never see this chunk's dh_local.
        h_here = _bilinear_sample(height, pos_x, pos_y) + _bilinear_sample(dh_local, pos_x, pos_y)
        gx_base, gy_base = _bilinear_gradient(height, pos_x, pos_y)
        gx_delta, gy_delta = _bilinear_gradient(dh_local, pos_x, pos_y)
        gx = gx_base + gx_delta
        gy = gy_base + gy_delta

        dir_x = dir_x * inertia - gx * (1.0 - inertia)
        dir_y = dir_y * inertia - gy * (1.0 - inertia)
        dlen = np.sqrt(dir_x * dir_x + dir_y * dir_y)
        if dlen < 1e-8:
            # Pick a pseudo-random direction from the droplet's own state
            # rather than reaching for a fresh RNG draw mid-loop (keeps
            # this function free of any RNG object, which numba's
            # nopython mode handles awkwardly inside parallel loops).
            ang = (pos_x * 12.9898 + pos_y * 78.233) % 6.28318530718
            dir_x = np.cos(ang)
            dir_y = np.sin(ang)
        else:
            dir_x /= dlen
            dir_y /= dlen

        new_x = pos_x + dir_x
        new_y = pos_y + dir_y

        if new_x < 1.0 or new_x >= w - 1.0 or new_y < 1.0 or new_y >= h - 1.0:
            break
        nyi = int(new_y)
        nxi = int(new_x)
        if not land_mask[nyi, nxi]:
            break

        h_new = _bilinear_sample(height, new_x, new_y) + _bilinear_sample(dh_local, new_x, new_y)
        dh = h_new - h_here

        capacity = max(-dh * speed * water * capacity_factor, min_capacity)

        if sediment > capacity or dh > 0:
            if dh > 0:
                amount = min(sediment, dh)
            else:
                amount = (sediment - capacity) * deposit_rate
            amount = max(amount, 0.0)
            sediment -= amount
            _deposit_bilinear(dh_local, pos_x, pos_y, amount)
        else:
            amount = min((capacity - sediment) * erode_rate, -dh if dh < 0 else 1e9)
            amount = max(amount, 0.0)
            sediment += amount
            _erode_brush(dh_local, pos_x, pos_y, amount, brush, erode_radius)

        # NOTE: the design notes pseudocode has `speed*speed +
        # dh*gravity`. With dh = h_new - h (negative when moving downhill,
        # as it is here), that formula REMOVES kinetic energy going
        # downhill and ADDS it going uphill — backwards, and the cause of
        # an observed unbounded-height blowup (single cells reaching
        # 10^4-10^5 m) during testing (a test map, 2026-09-17): a droplet
        # gaining speed on small uphill jitters feeds runaway capacity ->
        # sediment -> erosion amounts. The physically correct update
        # (droplets gain kinetic energy losing height) is `speed*speed -
        # dh*gravity`, equivalently `+ (-dh)*gravity`. Corrected here;
        # verified the blowup is gone (see test_stages.py / smoke test).
        speed = np.sqrt(max(speed * speed - dh * gravity, 0.0))
        water *= (1.0 - evaporation)

        fyi = min(max(int(round(pos_y)), 0), h - 1)
        fxi = min(max(int(round(pos_x)), 0), w - 1)
        flow_local[fyi, fxi] += 1.0

        pos_x = new_x
        pos_y = new_y

        if water < 1e-4:
            break

    # Deposit whatever sediment the droplet is still carrying at whatever
    # position it last validly occupied, rather than silently discarding
    # it. `pos_x, pos_y` only ever advances to `new_x, new_y` after both
    # the in-bounds and on-land checks for that new position pass (see
    # above), so at every one of this function's break points — bounds,
    # water, or the natural max_steps/water-exhausted end of the loop —
    # (pos_x, pos_y) is still a valid on-land position to deposit at.
    #
    # This matters: traced 200 droplets on a representative test terrain
    # (a test map, 2026-09-17) and found 53% exited straight onto water still
    # carrying sediment (mean ~0.9m each) that this function was
    # discarding outright — with hundreds of thousands of droplets, that
    # alone explained a large share of an observed erosion/deposition
    # mass imbalance (total erosion many times total deposition, net
    # island-wide elevation dropping far more than intended). A droplet
    # reaching a real river mouth SHOULD drop its load there, not have it
    # vanish. This also means a small amount of "sediment" can be
    # deposited into water_mask cells once stage 6 runs, which is
    # physically correct (river deltas / longshore deposition) even
    # though this stage doesn't know about water yet.
    if sediment > 0.0:
        _deposit_bilinear(dh_local, pos_x, pos_y, sediment)


@njit(parallel=True, cache=True, fastmath=True)
def _erode_chunks(
    height: np.ndarray,
    land_mask: np.ndarray,
    brush: np.ndarray,
    erode_radius: int,
    n_chunks: int,
    droplets_per_chunk: int,
    seed_positions: np.ndarray,  # [n_chunks, droplets_per_chunk, 2] pre-drawn (x,y) start positions
    max_steps: int,
    inertia: float,
    capacity_factor: float,
    min_capacity: float,
    deposit_rate: float,
    erode_rate: float,
    gravity: float,
    evaporation: float,
):
    h, w = height.shape
    dh_local = np.zeros((n_chunks, h, w), dtype=np.float64)
    flow_local = np.zeros((n_chunks, h, w), dtype=np.float32)  # visit counts: whole numbers, exact in float32 below 2**24, so this matches float64 bit for bit

    for c in prange(n_chunks):
        for d in range(droplets_per_chunk):
            rng_state = (seed_positions[c, d, 0], seed_positions[c, d, 1])
            _simulate_droplet(
                height, land_mask, dh_local[c], flow_local[c], brush, erode_radius,
                rng_state, max_steps, inertia, capacity_factor, min_capacity,
                deposit_rate, erode_rate, gravity, evaporation,
            )

    return dh_local, flow_local


def _group_size(n_chunks: int, h: int, w: int) -> int:
    """How many chunks run at once. Each holds a float64 and a float32 grid (at 4033 that is 195 MB a chunk, 3.1 GB for all 16), so on a machine without that
    much free memory the chunks run in groups. Their results are added in chunk order either way: the answer is bit-identical for any group size.
    RIDGELIFTER_EROSION_GROUP overrides (an integer >= 1)."""
    import os

    env = os.environ.get("RIDGELIFTER_EROSION_GROUP")
    if env and env.isdigit() and int(env) >= 1:
        return min(n_chunks, int(env))
    per = (8 + 4) * h * w
    try:
        import psutil

        avail = float(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001  (no psutil: assume the memory is there, as before)
        return n_chunks
    return int(max(1, min(n_chunks, (0.30 * avail) // per)))


def _erode_parallel(
    height, land_mask, brush, erode_radius, n_chunks, droplets_per_chunk, seed_positions, max_steps, inertia, capacity_factor, min_capacity,
    deposit_rate, erode_rate, gravity, evaporation,
):
    h, w = height.shape
    g = _group_size(n_chunks, h, w)
    dh_sum = np.zeros((h, w), dtype=np.float64)
    flow_sum = np.zeros((h, w), dtype=np.float32)
    for c0 in range(0, n_chunks, g):
        c1 = min(n_chunks, c0 + g)
        dh_local, flow_local = _erode_chunks(height, land_mask, brush, erode_radius, c1 - c0, droplets_per_chunk, seed_positions[c0:c1], max_steps, inertia,
                                             capacity_factor, min_capacity, deposit_rate, erode_rate, gravity, evaporation)
        for k in range(c1 - c0):  # in chunk order, exactly like sum(axis=0)
            dh_sum += dh_local[k]
            flow_sum += flow_local[k]
        del dh_local, flow_local
    return dh_sum, flow_sum


def _thermal_erosion(height: np.ndarray, land_mask: np.ndarray, metres_per_pixel: float,
                      talus_angle_deg: float, passes: int) -> np.ndarray:
    """Optional talus slumping: wherever the slope to a neighbour exceeds
    talus_angle, move a quarter of the excess height difference downhill
    to that neighbour. Vectorised via shifted-array differences.

    Mass-conserving by construction: for each of the 4 neighbour
    directions, `move` is subtracted from the source pixel and added to
    exactly the pixel it came from (found by shifting `move` itself back
    by (-dy,-dx)), so summing over one direction never creates or
    destroys material — only redistributes it. Four directions are
    accumulated independently per pass, then applied together.
    """
    if passes <= 0:
        return height
    talus_slope = np.tan(np.radians(talus_angle_deg)) * metres_per_pixel
    h = height.copy()
    shifts = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    for _ in range(passes):
        net_change = np.zeros_like(h)
        for dy, dx in shifts:
            neighbour = np.roll(np.roll(h, -dy, axis=0), -dx, axis=1)
            diff = h - neighbour  # positive where this pixel is higher
            excess = np.clip(diff - talus_slope, 0.0, None)
            move = excess * 0.25  # quarter of excess per direction, per pass
            net_change -= move  # this pixel loses `move`
            # The pixel that gains is the neighbour in direction (dy,dx);
            # scatter `move` there by shifting it the other way.
            net_change += np.roll(np.roll(move, dy, axis=0), dx, axis=1)
        h = h + net_change
        h = np.where(land_mask, h, height)
    return h


_REFERENCE_MPP = 3.0  # metres per pixel of the 4033 reference grid


def _clamp_to_neighbourhood(delta, height, land, mpp, window_m, allowance_m):
    """Bound the per-cell erosion/deposition: result in [min-allow, max+allow]
    of the ORIGINAL heights within window_m (land only)."""
    from scipy import ndimage as _ndi

    r = max(1, int(round(window_m / mpp)))
    size = 2 * r + 1
    h = height.astype(np.float32)
    hi = _ndi.maximum_filter(np.where(land, h, -1e9), size=size, mode="nearest") + allowance_m
    lo = _ndi.minimum_filter(np.where(land, h, 1e9), size=size, mode="nearest") - allowance_m
    new = h + delta
    new = np.minimum(np.maximum(new, lo), hi)
    return np.where(land, new - h, 0.0)


_RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)


def _despike(new_height, old_height, land, mpp, slope_deg, protect=None, passes=3):
    """Remove one-cell needles and pits left by the droplets (5.3b TEMP 18).
    A cell more than tan(slope) * mpp above the highest of its 8 neighbours
    is lowered to that limit; likewise for pits below the lowest neighbour.
    Only cells whose height erosion changed (> 0.25 m) are eligible."""
    from scipy import ndimage as _ndi

    if slope_deg <= 0:
        return new_height, 0
    lim = float(np.tan(np.radians(slope_deg)) * mpp)
    h = new_height.astype(np.float32).copy()
    eligible = land & (np.abs(h - old_height) > 0.25)
    if protect is not None:
        eligible &= protect < 0.5
    total = 0
    for _ in range(passes):
        mx = _ndi.maximum_filter(h, footprint=_RING, mode="nearest")
        mn = _ndi.minimum_filter(h, footprint=_RING, mode="nearest")
        spike = eligible & (h > mx + lim)
        pit = eligible & (h < mn - lim)
        n = int(spike.sum() + pit.sum())
        if n == 0:
            break
        total += n
        h[spike] = mx[spike] + lim
        h[pit] = mn[pit] - lim
    return h, total


def run(ctx: GenContext, progress: ProgressCallback | None) -> GenContext:
    cfg = ctx.cfg
    ecfg = cfg.erosion
    ctx = ctx.copy()

    # the design notes: authored rivers are carved BEFORE the droplets run (and their bed
    # forced down again after), so erosion works with the channel in place and
    # cannot dam it. Their channel + banks are protected from the droplets.

    _rivers.carve_rivers(ctx)

    if not ecfg.enabled or ecfg.droplets <= 0:
        ctx.flow = np.zeros_like(ctx.height, dtype=np.float32)
        ctx.meta["erosion"] = {"enabled": False}
        if progress:
            progress("erosion", 1.0)
        return ctx

    height = ctx.height
    land_mask = ctx.land_mask
    res = cfg.world.resolution

    work_res = res
    work_height = height
    work_land = land_mask
    scale = ecfg.resolution_scale
    if scale < 1.0:
        from scipy import ndimage as _ndi
        work_res = max(64, int(round(res * scale)))
        zoom = work_res / res
        work_height = _ndi.zoom(height, zoom, order=1).astype(np.float32)
        work_land = _ndi.zoom(land_mask.astype(np.float32), zoom, order=1) > 0.5

    if progress:
        progress("erosion", 0.02)

    # ecfg.droplets is calibrated for the reference resolution (4033, per
    # 5g/5h's default full-res target) — scale it by grid area so erosion
    # STRENGTH per unit area stays constant across resolutions, not just
    # runtime. Without this, running at a smaller resolution (e.g. a fast
    # GUI preview, or this stage's own resolution_scale fallback) doesn't
    # just go faster: the same absolute droplet count lands far more
    # densely per unit area and massively over-erodes, producing a
    # visibly different, more jagged island rather than a faithful
    # lower-detail preview of the same one. Confirmed concretely (a test map, 
    # 2026-09-17): the default 2,000,000 droplets at 513^2 (a ~62x smaller
    # area than the 4033^2 reference) turned a smooth ridge into a
    # comb-toothed one and carved rivers through roughly a quarter of the
    # coastline. User decision: previews should match the full-res look,
    # so droplet count scales with area automatically rather than staying
    # a fixed absolute number.
    _REFERENCE_RESOLUTION = 4033
    area_scale = (work_res / _REFERENCE_RESOLUTION) ** 2
    effective_droplets = max(1, int(round(ecfg.droplets * area_scale)))

    n_chunks = 16
    droplets_per_chunk = max(1, effective_droplets // n_chunks)

    # Pre-draw all droplet start positions deterministically, keyed by
    # chunk index (never by execution order) via stage_rng — this is what
    # makes parallel erosion reproducible (the design notes, an explicit acceptance
    # criterion). Positions restricted to land cells.
    land_ys, land_xs = np.nonzero(work_land)
    if len(land_ys) == 0:
        ctx.flow = np.zeros_like(height, dtype=np.float32)
        ctx.meta["erosion"] = {"enabled": True, "note": "no land pixels; skipped"}
        if progress:
            progress("erosion", 1.0)
        return ctx

    seed_positions = np.zeros((n_chunks, droplets_per_chunk, 2), dtype=np.float64)
    for c in range(n_chunks):
        rng = stage_rng(cfg.seed, "erosion", c)
        idx = rng.integers(0, len(land_ys), size=droplets_per_chunk)
        # Small sub-pixel jitter so droplets aren't glued to exact cell
        # centres, still fully deterministic from this chunk's rng stream.
        jitter = rng.random((droplets_per_chunk, 2)) - 0.5
        seed_positions[c, :, 0] = land_xs[idx].astype(np.float64) + jitter[:, 0]
        seed_positions[c, :, 1] = land_ys[idx].astype(np.float64) + jitter[:, 1]

    if progress:
        progress("erosion", 0.05)

    # the design notes: per-cell parameters are defined at the 3 m/px reference grid.
    mpp_work = cfg.world.metres_per_pixel * res / work_res
    k_ref = _REFERENCE_MPP / mpp_work
    steps_eff = max(4, int(round(ecfg.max_steps * k_ref)))
    radius_eff = max(1, int(round(ecfg.erode_radius * k_ref)))
    brush = _make_brush(radius_eff)

    dh_sum, flow_sum = _erode_parallel(
        work_height.astype(np.float64),
        work_land,
        brush,
        radius_eff,
        n_chunks,
        droplets_per_chunk,
        seed_positions,
        steps_eff,
        ecfg.inertia,
        ecfg.capacity_factor,
        ecfg.min_capacity,
        ecfg.deposit_rate,
        ecfg.erode_rate,
        ecfg.gravity,
        ecfg.evaporation,
    )

    if progress:
        progress("erosion", 0.85)

    # 5g (2026-10-01): protected pixels (cliff faces, cliff-beach strips)
    # keep their height — the per-pixel delta is scaled by 1 - protect.
    protect_full = ctx.layers.get("protect")
    protect_work = None
    if protect_full is not None:
        if scale < 1.0:
            from scipy import ndimage as _ndi
            protect_work = _ndi.zoom(protect_full.astype(np.float32), work_res / res, order=1).astype(np.float32)
            protect_work = protect_work[:work_res, :work_res]
        else:
            protect_work = protect_full
    dh_bounded = dh_sum
    clamp_stats = {}
    if ecfg.clamp_to_neighbourhood:
        mpp_w = cfg.world.metres_per_pixel * res / work_res
        dh_bounded = _clamp_to_neighbourhood(dh_sum, work_height, work_land, mpp_w,
                                             ecfg.clamp_window_m, ecfg.clamp_allowance_m)
        # TEMP 42: `max_removed_m` is how much of the RAW droplet delta the clamp cut,
        # not a change to the terrain (the raw sums pile up at pits and sinks: 2,400 m
        # was seen on 1,000 m of relief). The numbers that matter are the applied ones.
        _cut = np.abs(dh_bounded - dh_sum)
        _app = np.abs(dh_bounded[work_land]) if work_land.any() else np.zeros(1)
        clamp_stats = {"cells_clamped": int((_cut > 1e-3).sum()),
                       "clamped_fraction_of_land": round(float((_cut[work_land] > 1e-3).mean()) if work_land.any() else 0.0, 5),
                       "max_removed_m": float(_cut.max()),
                       "max_raw_delta_m": float(np.abs(dh_sum[work_land]).max()) if work_land.any() else 0.0,
                       "max_applied_delta_m": float(_app.max()),
                       "p99_applied_delta_m": float(np.percentile(_app, 99)),
                       "note": "max_removed_m is raw droplet delta cut by the clamp, not a terrain change; "
                               "the terrain changed by at most max_applied_delta_m (bounded by the clamp window +- allowance)"}
    ero_scale = ctx.layers.get("erosion_scale")  # the design notes: per-region erosion_scale
    if ero_scale is not None and not (scale < 1.0):
        dh_bounded = dh_bounded * ero_scale.astype(np.float32)
    delta_applied = dh_bounded if protect_work is None else dh_bounded * (1.0 - protect_work)
    new_height = (work_height.astype(np.float64) + delta_applied).astype(np.float32)
    new_height = np.where(work_land, new_height, work_height).astype(np.float32)

    if scale < 1.0:
        from scipy import ndimage as _ndi
        delta = new_height.astype(np.float32) - work_height.astype(np.float32)
        delta_full = _ndi.zoom(delta, res / work_res, order=1).astype(np.float32)
        flow_full = _ndi.zoom(flow_sum.astype(np.float32), res / work_res, order=1).astype(np.float32)
        # Ensure exact output shape after zoom rounding.
        delta_full = delta_full[:res, :res]
        flow_full = flow_full[:res, :res]
        if delta_full.shape != (res, res):
            padded = np.zeros((res, res), dtype=np.float32)
            sh, sw = delta_full.shape
            padded[:sh, :sw] = delta_full
            delta_full = padded
            padded_flow = np.zeros((res, res), dtype=np.float32)
            padded_flow[:sh, :sw] = flow_full
            flow_full = padded_flow
        new_height = np.where(land_mask, height + delta_full, height).astype(np.float32)
        flow_sum = flow_full

    if ecfg.thermal_passes > 0:
        before_thermal = new_height
        new_height = _thermal_erosion(
            new_height, land_mask, cfg.world.metres_per_pixel,
            ecfg.talus_angle_deg, ecfg.thermal_passes,
        ).astype(np.float32)
        if protect_full is not None:
            new_height = (protect_full * before_thermal + (1.0 - protect_full) * new_height).astype(np.float32)

    new_height, n_despiked = _despike(new_height, height, land_mask, cfg.world.metres_per_pixel,
                                      ecfg.despike_slope_deg, protect_full)
    ctx.height = new_height
    _rivers.recarve_beds(ctx)
    ctx.flow = flow_sum.astype(np.float32)
    ctx.meta["erosion"] = {
        "enabled": True,
        "n_chunks": n_chunks,
        "droplets_per_chunk": droplets_per_chunk,
        "total_droplets": n_chunks * droplets_per_chunk,
        "configured_droplets": ecfg.droplets,
        "area_scale": area_scale,
        "resolution_scale": scale,
        "steps_effective": steps_eff,
        "radius_effective": radius_eff,
        "clamp": clamp_stats,
        "despiked_cells": n_despiked,
    }

    if progress:
        progress("erosion", 1.0)

    return ctx
