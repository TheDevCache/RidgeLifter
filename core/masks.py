# core/masks.py: copied from ridgelifter/stages/masks.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Stage 8: mask derivation.

All masks derived from the finished heightfield — none authored. See
the design notes. These become both material layers and the
thermal trigger map in Phase 2.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from core.context import GenContext
from core.context import ProgressCallback


# Plain integer ids, exported as-is (the user may hand-edit the PNG).
SURFACE_IDS = {"water": 0, "sand": 1, "grass": 2, "forest": 3, "rock": 4, "desert": 5, "snow": 6}


def _surface_ids(*, height, slope_deg, aspect_deg, flow_mask, water, cliff, sand_mask, beach_strip,
                 cliff_weight, sfc, mpp, region_surface=None) -> np.ndarray:
    """Rule-based surface map (5g Stage 8). Priority, highest first:
    water > rock > sand > forest > grass. Every threshold is a
    [masks.surface] config value."""
    # rock: steep, high, or a cliff face
    rock = (slope_deg > sfc.rock_slope_deg) | (height > sfc.rock_height_m) | cliff

    # sand: dune fields, cliff_beach strips, and low land on BEACH coast
    # (where no cliff/rocky coast type holds: cliff_weight < 0.5).
    beach_coast = np.ones_like(height, dtype=bool) if cliff_weight is None else (cliff_weight < 0.5)
    near_water = (ndimage.distance_transform_edt(~water) * mpp <= sfc.sand_coast_range_m) if water.any() else np.zeros_like(water)
    sand = (sand_mask > 0.3) | ((height < sfc.sand_below_m) & beach_coast & near_water)
    if beach_strip is not None:
        sand |= beach_strip > 0.5

    # forest: moderate slope AND mid altitude AND facing N/E, or a valley floor
    a0, a1 = sfc.forest_aspect_from_deg % 360.0, sfc.forest_aspect_to_deg % 360.0
    if a0 <= a1:
        facing = (aspect_deg >= a0) & (aspect_deg <= a1)
    else:  # window wraps through north, e.g. 300 -> 160
        facing = (aspect_deg >= a0) | (aspect_deg <= a1)
    forest = (
        (slope_deg >= sfc.forest_slope_min_deg) & (slope_deg <= sfc.forest_slope_max_deg)
        & (height >= sfc.forest_height_min_m) & (height <= sfc.forest_height_max_m) & facing
    ) | (flow_mask > sfc.forest_flow_threshold)

    out = np.full(height.shape, SURFACE_IDS["grass"], dtype=np.uint8)
    out[forest] = SURFACE_IDS["forest"]
    out[sand] = SURFACE_IDS["sand"]
    out[rock] = SURFACE_IDS["rock"]
    if region_surface is not None:  # the design notes: water > region surface > rule-based
        has = region_surface != 255
        out[has] = region_surface[has]
    out[water] = SURFACE_IDS["water"]
    return out


def run(ctx: GenContext, progress: ProgressCallback | None) -> GenContext:
    cfg = ctx.cfg
    mcfg = cfg.masks
    mpp = cfg.world.metres_per_pixel
    height = ctx.height

    if progress:
        progress("masks", 0.0)

    # Slope: gradient magnitude -> angle, normalised 0-1 over 0-slope_max_deg.
    gy, gx = np.gradient(height, mpp)
    slope_rad = np.arctan(np.hypot(gx, gy))
    slope_deg = np.degrees(slope_rad)
    slope_mask = np.clip(slope_deg / max(mcfg.slope_max_deg, 1e-6), 0.0, 1.0).astype(np.float32)

    if progress:
        progress("masks", 0.2)

    # Aspect: gradient direction -> compass-style angle, normalised 0-1
    # over 0-2pi. Convention recorded explicitly here and in
    # metadata.json (via export.py) since aspect sign errors are easy and
    # consequential for thermal triggering: 0 = pointing north
    # (+y in [y,x] array convention, since y increases downward/south in
    # image convention — north is -y), increasing clockwise through east.
    aspect_rad = np.arctan2(-gx, gy)  # matches render.hillshade's convention
    aspect_mask = ((aspect_rad + 2 * np.pi) % (2 * np.pi) / (2 * np.pi)).astype(np.float32)

    if progress:
        progress("masks", 0.4)

    # Altitude band: normalised height, for tree line / snow line.
    max_elev = max(cfg.world.max_elevation, 1e-6)
    altitude_mask = np.clip(height / max_elev, 0.0, 1.0).astype(np.float32)

    # Flow: log-scaled from erosion's buffer.
    if ctx.flow is not None and ctx.flow.max() > 0:
        flow_mask = (np.log1p(ctx.flow) / np.log1p(ctx.flow.max())).astype(np.float32)
    else:
        flow_mask = np.zeros_like(height, dtype=np.float32)

    if progress:
        progress("masks", 0.6)

    # Coast: distance_transform_edt from the waterline, normalised over
    # coast_mask_range metres. Uses water_mask (sea+lakes+rivers) if the
    # water stage ran, falling back to land_mask's own boundary otherwise
    # (water stage may be disabled).
    boundary_mask = ctx.water_mask if ctx.water_mask is not None else (~ctx.land_mask)
    if cfg.world.sea:
        dist_px = ndimage.distance_transform_edt(~boundary_mask)
        coast_mask = np.clip(dist_px * mpp / max(mcfg.coast_mask_range, 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        coast_mask = np.zeros_like(height, dtype=np.float32)  # v7.1 B1: no sea, no coast

    if progress:
        progress("masks", 0.8)

    water_mask_out = (ctx.water_mask if ctx.water_mask is not None else ~ctx.land_mask).astype(np.float32)
    sand_mask_out = ctx.sand_mask if ctx.sand_mask is not None else np.zeros_like(height, dtype=np.float32)

    # --- 5g (2026-10-01): cliff mask and surface map ----------------------
    sfc = mcfg.surface
    cliff_face = ctx.layers.get("cliff_face")
    if cliff_face is not None:
        cliff_mask = ((cliff_face > 0.5) & (slope_deg > sfc.cliff_slope_deg)).astype(np.float32)
    else:
        cliff_mask = np.zeros_like(height, dtype=np.float32)
    capped = ctx.layers.get("cliff_capped")  # v7 D3: the faces the steepness cap reshaped are cliff too
    if capped is not None:
        cliff_mask = np.maximum(cliff_mask, ((capped > 0.5) & (slope_deg > sfc.cliff_slope_deg)).astype(np.float32))

    water_bool = ctx.water_mask if ctx.water_mask is not None else ~ctx.land_mask
    aspect_deg = np.degrees(aspect_rad) % 360.0
    surface = _surface_ids(
        height=height, slope_deg=slope_deg, aspect_deg=aspect_deg, flow_mask=flow_mask,
        water=water_bool, cliff=cliff_mask > 0.5, sand_mask=sand_mask_out,
        beach_strip=ctx.layers.get("beach_strip"), cliff_weight=ctx.layers.get("cliff_weight"),
        sfc=sfc, mpp=mpp, region_surface=ctx.layers.get("region_surface"),
    )

    ctx = ctx.copy()
    ctx.masks = {
        "slope": slope_mask,
        "aspect": aspect_mask,
        "altitude": altitude_mask,
        "flow": flow_mask,
        "coast": coast_mask,
        "water": water_mask_out,
        "sand": sand_mask_out,
        "cliff": cliff_mask,
        "surface": surface,  # uint8 ids, NOT 0..1 — see SURFACE_IDS
    }
    ctx.meta["masks"] = {
        "aspect_convention": "0=N, increasing clockwise, normalised 0-1 over 0-2pi",
        "surface_ids": SURFACE_IDS,
        "slope_max_deg": mcfg.slope_max_deg,
        "coast_mask_range_m": mcfg.coast_mask_range,
    }

    if progress:
        progress("masks", 1.0)

    return ctx
