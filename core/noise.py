# core/noise.py: copied from ridgelifter/stages/noise.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Stage 3: noise dressing.

Multi-octave domain-warped noise, amplitude-modulated so it textures the
structural features from stage 2 without destroying them: full noise on
open slopes, reduced near feature crests. See
the design notes.
"""

from __future__ import annotations

import numpy as np

from core.context import GenContext
from core.fbm import fbm_grid
from core.context import ProgressCallback
from core.fbm import fbm as _fbm_raw


def run(ctx: GenContext, progress: ProgressCallback | None) -> GenContext:
    cfg = ctx.cfg
    ncfg = cfg.noise
    res = cfg.world.resolution

    if progress:
        progress("noise", 0.0)

    # Domain warp: offset the sampling coordinates by a second, lower-
    # frequency noise field before evaluating the main fbm, so the noise
    # itself isn't grid-aligned.
    warp_x = fbm_grid(res, res, freq_x=ncfg.frequency * 0.5, freq_y=ncfg.frequency * 0.5,
                       seed=cfg.seed, octaves=3, offset_x=100.0)
    warp_y = fbm_grid(res, res, freq_x=ncfg.frequency * 0.5, freq_y=ncfg.frequency * 0.5,
                       seed=cfg.seed, octaves=3, offset_x=-100.0, offset_y=250.0)

    if progress:
        progress("noise", 0.3)

    ys, xs = np.mgrid[0:res, 0:res].astype(np.float64)
    xs = xs / res * ncfg.frequency + warp_x * ncfg.warp_amplitude * ncfg.frequency
    ys = ys / res * ncfg.frequency + warp_y * ncfg.warp_amplitude * ncfg.frequency

    field = _fbm_raw(xs, ys, np.int64(cfg.seed + 777), np.int64(ncfg.octaves),
                      np.float64(ncfg.lacunarity), np.float64(ncfg.gain))

    if progress:
        progress("noise", 0.7)

    # Amplitude modulation: reduce noise near structural crests so it
    # textures rather than destroys them. crest_proximity is normalised
    # current height against the tallest structural point on the map —
    # simple and matches the spec's intent ("full noise on open slopes,
    # reduced near feature crests") without needing per-feature bookkeeping
    # carried over from stage 2.
    max_h = float(ctx.height.max())
    if max_h > 0:
        crest_proximity = np.clip(ctx.height / max_h, 0.0, 1.0)
    else:
        crest_proximity = np.zeros_like(ctx.height)
    amp = ncfg.base_amplitude * (1.0 - ncfg.crest_reduction * crest_proximity)
    # 5g (2026-10-01): keep noise off cliff faces and cliff-beach strips.
    protect = ctx.layers.get("protect")
    if protect is not None:
        amp = amp * (1.0 - protect)

    ns = ctx.layers.get("noise_scale")  # the design notes: plateau top_noise, region noise_scale
    if ns is not None:
        amp = amp * ns.astype(np.float32)

    sea = cfg.world.sea_level
    if ncfg.keep_land_above_sea:
        # Cap amplitude by local height above sea on land, so noise can
        # roughen the coast but never sink it below the waterline.
        cap = np.maximum(ctx.height - sea, 0.0)
        amp = np.where(ctx.land_mask, np.minimum(amp, cap), amp)

    new_height = ctx.height + amp * field
    if ncfg.keep_land_above_sea:
        # Only land that was ABOVE sea before noise is held above it; land the
        # structure stage deliberately cut below sea level (a basin) is left
        # alone, so the design notes' W_INLAND_SEA can see it instead of a flat plateau.
        new_height = np.where(ctx.land_mask & (ctx.height > sea), np.maximum(new_height, sea + 0.05), new_height)

    ctx = ctx.copy()
    ctx.height = new_height.astype(np.float32)
    ctx.meta["noise"] = {"max_amp_applied": float(amp.max())}

    if progress:
        progress("noise", 1.0)

    return ctx
