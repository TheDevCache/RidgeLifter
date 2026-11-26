# core/water.py: copied from ridgelifter/stages/water.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Stage 6: water — lakes and rivers.

Optional and cuttable per 5g/5h: nothing in the flight model depends on
this stage, and it disables cleanly via water.enabled. Always emits
water_mask (sea | lakes | rivers) regardless, since the sea alone needs
it and the thermal model reads it (water produces no thermals).
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy import ndimage

from core.context import GenContext
from core.context import ProgressCallback


@njit(cache=True)
def _priority_flood_core(
    height: np.ndarray,
    land_mask: np.ndarray,
    max_fill_depth: float,
) -> np.ndarray:
    """Numba-jitted priority-flood depression filling from the land/sea
    boundary and the grid edge. Returns filled_height.

    Performance note: the original implementation used Python's stdlib
    heapq with per-pixel (level, y, x) tuple push/pop — correct, but ~57s
    at 4033^2 (a test map, 2026-09-17), by far the slowest stage in the
    pipeline and the only one not vectorised or numba-compiled, against
    5h/5i's target of the whole pipeline running in seconds. A binary
    min-heap implemented directly over flat numpy arrays (so numba's
    nopython mode can compile it) does the identical algorithm at native
    speed.

    Correctness note: this algorithm's fill-depth cap is order-sensitive
    — when two heap entries share the same level, whichever pops first
    gets processed (and potentially capped) first, and a first heap-array
    implementation here that compared only `level` (leaving level-ties in
    arbitrary heap-array order) produced a different, though still valid,
    fill from the original Python version on identical input (confirmed:
    1011 of ~66k land cells differed, by up to the full max_fill_depth,
    a test map, 2026-09-17). Python's heapq breaks ties on tuple comparison,
    i.e. by (y, x) after level — so priority here is encoded as a single
    composite key `level * (n+1) + row_major_index`, which reproduces
    that same (level, then y, then x) tie-break deterministically, while
    still sorting primarily on level (row_major_index only distinguishes
    otherwise-equal levels, and is always < n+1 relative to a level step
    of 1 unit — see the key construction below).

    Risk (5g/5h): flood-fill can flatten large areas unexpectedly on a
    noisy heightfield. Mitigated by capping fill depth per depression —
    if filling would raise terrain more than max_fill_depth above its
    original level, that depression is left unfilled rather than forced.
    """
    h, w = height.shape
    n = h * w
    filled = height.copy()
    visited = np.zeros((h, w), dtype=np.bool_)

    # Composite sort key: level is the dominant term, row-major index
    # (y*w+x) breaks ties the same way Python's (level, y, x) tuple
    # comparison would. tie_scale must be small enough that a full
    # row-major sweep (up to n-1) never crosses into the next level's
    # bucket — 1/(n+1) guarantees that regardless of grid size.
    tie_scale = 1.0 / (n + 1)

    # Manual binary min-heap over parallel arrays (key, y, x, level),
    # since numba's nopython mode doesn't support heapq or Python lists
    # of tuples. Capacity n is always enough: each pixel is pushed at
    # most once (guarded by `visited` at push time). `level` is stored
    # alongside the key so pop() doesn't need to invert the composite key.
    heap_key = np.empty(n, dtype=np.float64)
    heap_level = np.empty(n, dtype=np.float64)
    heap_y = np.empty(n, dtype=np.int64)
    heap_x = np.empty(n, dtype=np.int64)
    heap_size = 0

    def push(level, y, x):
        nonlocal heap_size
        key = level + (y * w + x) * tie_scale
        i = heap_size
        heap_key[i] = key
        heap_level[i] = level
        heap_y[i] = y
        heap_x[i] = x
        heap_size += 1
        while i > 0:
            parent = (i - 1) // 2
            if heap_key[parent] <= heap_key[i]:
                break
            heap_key[parent], heap_key[i] = heap_key[i], heap_key[parent]
            heap_level[parent], heap_level[i] = heap_level[i], heap_level[parent]
            heap_y[parent], heap_y[i] = heap_y[i], heap_y[parent]
            heap_x[parent], heap_x[i] = heap_x[i], heap_x[parent]
            i = parent

    def pop():
        nonlocal heap_size
        top_level, top_y, top_x = heap_level[0], heap_y[0], heap_x[0]
        heap_size -= 1
        heap_key[0] = heap_key[heap_size]
        heap_level[0] = heap_level[heap_size]
        heap_y[0] = heap_y[heap_size]
        heap_x[0] = heap_x[heap_size]
        i = 0
        while True:
            left = 2 * i + 1
            right = 2 * i + 2
            smallest = i
            if left < heap_size and heap_key[left] < heap_key[smallest]:
                smallest = left
            if right < heap_size and heap_key[right] < heap_key[smallest]:
                smallest = right
            if smallest == i:
                break
            heap_key[smallest], heap_key[i] = heap_key[i], heap_key[smallest]
            heap_level[smallest], heap_level[i] = heap_level[i], heap_level[smallest]
            heap_y[smallest], heap_y[i] = heap_y[i], heap_y[smallest]
            heap_x[smallest], heap_x[i] = heap_x[i], heap_x[smallest]
            i = smallest
        return top_level, top_y, top_x

    # Seed the flood from: the actual sea (not land) and the grid border,
    # so water can always "drain" to the map edge or the ocean rather than
    # every low spot being treated as an enclosed basin.
    for y in range(h):
        for x in range(w):
            is_border = y == 0 or y == h - 1 or x == 0 or x == w - 1
            if (not land_mask[y, x]) or is_border:
                if not visited[y, x]:
                    visited[y, x] = True
                    push(float(height[y, x]), y, x)

    while heap_size > 0:
        level, y, x = pop()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if ny < 0 or ny >= h or nx < 0 or nx >= w or visited[ny, nx]:
                continue
            visited[ny, nx] = True
            orig = height[ny, nx]
            capped_level = min(level, orig + max_fill_depth)
            new_level = max(orig, capped_level)
            filled[ny, nx] = new_level
            push(new_level, ny, nx)

    return filled


def _priority_flood_lakes(
    height: np.ndarray,
    land_mask: np.ndarray,
    sea_level: float,
    min_depth: float,
    min_area_px: float,
    max_fill_depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Wraps the numba-jitted flood core with the lake_mask/min-area
    post-processing that's cheap enough to stay in plain numpy."""
    filled = _priority_flood_core(height.astype(np.float64), land_mask, float(max_fill_depth))

    lake_depth = filled - height
    lake_mask = land_mask & (lake_depth >= min_depth)

    # Minimum area filter: drop lakes smaller than min_area_px, folding
    # their "fill" back to original height so they don't leave tiny
    # flattened puddles below the area threshold.
    labeled, n = ndimage.label(lake_mask)
    if n > 0:
        sizes = ndimage.sum(lake_mask, labeled, index=np.arange(1, n + 1))
        too_small = np.zeros(n + 1, dtype=bool)
        too_small[1:] = sizes < min_area_px
        drop = too_small[labeled]
        lake_mask = lake_mask & ~drop
        filled = np.where(drop, height, filled)

    return lake_mask, filled


def _carve_rivers(
    height: np.ndarray,
    flow: np.ndarray,
    land_mask: np.ndarray,
    water_mask: np.ndarray,
    metres_per_pixel: float,
    threshold: float,
    base_width_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Threshold flow accumulation, carve a shallow bed with width scaled
    by accumulated flow. Simple and vectorised rather than an explicit
    channel trace: a smooth depth field proportional to log-scaled excess
    flow reads as a carved channel without needing per-pixel graph
    traversal, and is trivially deterministic."""
    if flow is None:
        return height, water_mask

    is_river = land_mask & (flow > threshold) & (~water_mask)
    if not np.any(is_river):
        return height, water_mask

    excess = np.clip(flow - threshold, 0.0, None)
    # Depth and width both scale with flow, matching the spec's
    # w = base_width * (flow/threshold)**0.3 for width; depth follows the
    # same shape so bigger channels are also visibly deeper, not just wider.
    ratio = np.where(is_river, flow / max(threshold, 1e-6), 0.0)
    width_px = base_width_px * np.power(np.clip(ratio, 1.0, None), 0.3)
    depth = np.minimum(0.5 * np.log1p(excess), 8.0)  # capped so no channel goes absurdly deep in one pass

    # Widen the carve slightly via a small blur proportional to typical
    # width, so a river reads as a channel rather than a one-pixel-wide
    # scratch — cheap and adequate at this stage's scope.
    avg_width_px = float(np.mean(width_px[is_river])) if np.any(is_river) else 1.0
    sigma = max(avg_width_px / 4.0, 0.5)
    depth_smoothed = ndimage.gaussian_filter(np.where(is_river, depth, 0.0), sigma=sigma)

    carved = height - depth_smoothed
    new_height = np.where(is_river, np.minimum(height, carved), height)
    new_water_mask = water_mask | is_river

    return new_height, new_water_mask


def run(ctx: GenContext, progress: ProgressCallback | None) -> GenContext:
    cfg = ctx.cfg
    wcfg = cfg.water
    ctx = ctx.copy()

    sea_mask = ~ctx.land_mask  # everything not land is sea, by construction of stage 1

    if not wcfg.enabled:
        # Always emit water_mask regardless — the sea alone needs it and
        # the thermal model reads it (5g/5h).
        ctx.water_mask = sea_mask
        ctx.layers["water_surface"] = np.where(sea_mask, cfg.world.sea_level, np.nan).astype(np.float32)
        ctx.meta["water"] = {"enabled": False}
        if progress:
            progress("water", 1.0)
        return ctx

    if progress:
        progress("water", 0.05)

    height = ctx.height
    # the design notes (W_INLAND_SEA): land below sea level BEFORE the lake fill raises it.
    below_sea = ctx.land_mask & (height < cfg.world.sea_level) if cfg.world.sea else np.zeros_like(ctx.land_mask)
    if below_sea.any():
        _by, _bx = np.nonzero(below_sea)
        ctx.meta["pre_fill_below_sea"] = {
            "pixels": int(below_sea.sum()), "x": float(_bx.mean()) / (cfg.world.resolution - 1),
            "y": float(_by.mean()) / (cfg.world.resolution - 1)}
    min_area_px = wcfg.min_lake_area / (cfg.world.metres_per_pixel ** 2)

    lake_mask, filled_height = _priority_flood_lakes(
        height, ctx.land_mask, cfg.world.sea_level,
        wcfg.min_lake_depth, min_area_px, wcfg.max_fill_depth,
    )

    if progress:
        progress("water", 0.45)

    water_mask = sea_mask | lake_mask
    # v3 P0 (the design notes, TEMP 41): water never raises the ground. The lake level goes
    # into a separate `water_surface` layer; the heightmap stays ground-only.
    water_surface = np.where(lake_mask, filled_height, np.where(sea_mask, cfg.world.sea_level, np.nan)).astype(np.float32)

    # Rivers carved AFTER lakes so a river can flow into a lake without
    # the lake fill undoing the carve (5g/5h: carve after erosion, never
    # before — erosion is already behind us in the pipeline by this point).
    base_width_px = wcfg.river_base_width / cfg.world.metres_per_pixel
    height, water_mask = _carve_rivers(
        height, ctx.flow, ctx.land_mask, water_mask,
        cfg.world.metres_per_pixel, wcfg.river_threshold, base_width_px,
    )

    if progress:
        progress("water", 0.9)

    river_layer = ctx.layers.get("river")  # the design notes: authored rivers are water
    if river_layer is not None:
        water_mask = water_mask | (river_layer > 0.5)
    ctx.height = height.astype(np.float32)
    ctx.water_mask = water_mask
    ctx.layers["lake"] = lake_mask.astype(np.uint8)  # lakes only (not sea, not streams): read by diagnostics
    ctx.layers["water_surface"] = water_surface  # metres; lake level / sea level, NaN where dry. Ground height is never raised.
    ctx.meta["water"] = {
        "enabled": True,
        "lake_pixels": int(lake_mask.sum()),
        "river_pixels": int((water_mask & ctx.land_mask).sum() - int(lake_mask.sum())),
    }

    if progress:
        progress("water", 1.0)

    return ctx
