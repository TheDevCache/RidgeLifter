"""v7 phase E2: export presets and tiles.

  png     16-bit greyscale PNG (the default; written by core.export)
  r16     raw little-endian unsigned 16-bit, row 0 = north, no header (Unity and Unreal import it; the size is in metadata.json)
  tiff32  float32 TIFF in metres (no scaling, no z range to remember)
  obj     a mesh, every `mesh_step`-th sample (x east, y up, z north; metres)
  tiles   heightmap (every chosen format) and the 8-bit masks cut into tiles of `tile_size` samples that SHARE their edge samples, so neighbours meet exactly
          (a tile size of 1009 on a 4033 map gives 4 x 4; the sizes that fit are (samples - 1) / n + 1)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ridgelifter.kernel import ModelError

FORMATS = ("png", "r16", "tiff32", "obj")


def tile_sizes(samples: int) -> list[int]:
    """The tile sizes (in samples) that cut `samples` into whole tiles with shared edges."""
    n = samples - 1
    return sorted({n // k + 1 for k in range(1, n + 1) if n % k == 0 and n // k >= 8})


def check_args(formats: list[str] | None, tile_size: int | None, samples: int, mesh_step: int) -> list[str]:
    fm = list(formats or ["png"])
    bad = [f for f in fm if f not in FORMATS]
    if bad:
        raise ModelError(f"unknown export format(s) {bad}; formats are {list(FORMATS)}")
    if tile_size is not None and tile_size not in tile_sizes(samples):
        raise ModelError(f"tile_size {tile_size} does not cut a {samples}-sample map into whole tiles with shared edges; sizes that do: {tile_sizes(samples)}")
    if not (1 <= int(mesh_step) <= 256):
        raise ModelError("mesh_step must be 1..256")
    return fm


def write_r16(path: Path, img16: np.ndarray) -> None:
    np.ascontiguousarray(img16.astype("<u2")).tofile(path)


def write_tiff32(path: Path, height: np.ndarray) -> None:
    Image.fromarray(np.ascontiguousarray(height.astype(np.float32)), mode="F").save(path, format="TIFF")


def write_obj(path: Path, height: np.ndarray, mpp: float, step: int) -> dict:
    """Every `step`-th sample as a regular grid of triangles, north-west corner at x = 0, z = the north edge."""
    h = height[::step, ::step]
    R, C = h.shape
    ext = (height.shape[0] - 1) * mpp
    ys, xs = np.mgrid[0:R, 0:C]
    X = xs * step * mpp
    Z = ext - ys * step * mpp
    v = np.stack([X.ravel(), h.ravel(), Z.ravel()], axis=1)
    idx = np.arange(R * C).reshape(R, C) + 1
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])  # counter-clockwise seen from above
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# RidgeLifter terrain mesh: x east, y up, z north (metres)\n")
        np.savetxt(fh, v, fmt="v %.2f %.2f %.2f")
        np.savetxt(fh, f, fmt="f %d %d %d")
    return {"vertices": int(R * C), "triangles": int(len(f)), "step": int(step)}


def _tile_slices(samples: int, tile: int):
    n = (samples - 1) // (tile - 1)
    for iy in range(n):
        for ix in range(n):
            yield ix, iy, slice(iy * (tile - 1), iy * (tile - 1) + tile), slice(ix * (tile - 1), ix * (tile - 1) + tile)


def write_tiles(out: Path, img16: np.ndarray, height: np.ndarray, masks: dict, mpp: float, tile: int, formats: list[str], z_min: float, z_max: float) -> dict:
    """tiles/<name>_x<ix>_y<iy>.<ext> (ix from the west, iy from the north) and tiles/tiles.json with each tile's position."""
    d = out / "tiles"
    d.mkdir(parents=True, exist_ok=True)
    samples = img16.shape[0]
    ext = (samples - 1) * mpp
    listing = []
    for ix, iy, rs, cs in _tile_slices(samples, tile):
        stem = f"x{ix}_y{iy}"
        files = []
        Image.fromarray(np.ascontiguousarray(img16[rs, cs])).save(d / f"heightmap_{stem}.png")  # the PNG set is always written
        files.append(f"heightmap_{stem}.png")
        if "r16" in formats:
            write_r16(d / f"heightmap_{stem}.r16", img16[rs, cs])
            files.append(f"heightmap_{stem}.r16")
        if "tiff32" in formats:
            write_tiff32(d / f"heightmap_{stem}.tif", height[rs, cs])
            files.append(f"heightmap_{stem}.tif")
        for name, m in masks.items():
            m8 = m if m.dtype == np.uint8 else np.clip(m.astype(np.float64) * 255.0, 0, 255).round().astype(np.uint8)
            Image.fromarray(np.ascontiguousarray(m8[rs, cs]), mode="L").save(d / f"mask_{name}_{stem}.png")
        listing.append({"ix": ix, "iy": iy, "files": files, "origin_m": {"x": cs.start * mpp, "y": ext - rs.start * mpp}, "size_m": (tile - 1) * mpp})
    info = {"tile_samples": tile, "tiles_per_side": (samples - 1) // (tile - 1), "metres_per_pixel": mpp, "z_min_m": z_min, "z_max_m": z_max,
            "shared_edges": "neighbouring tiles share their edge samples (tile samples - 1 apart)", "origin": "north-west corner of the whole map = (0, extent); y is north",
            "masks": sorted(masks), "tiles": listing}
    (d / "tiles.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return {"tiles": len(listing), "tile_samples": tile}


# --- maps for texturing tools (E10): RidgeLifter is not a texturing tool, so only what a proper one can use ---------------------------------------

MAPS = ("splat", "curvature", "wetness")


def check_maps(maps: list[str] | None) -> list[str]:
    ms = list(maps or [])
    bad = [m for m in ms if m not in MAPS]
    if bad:
        raise ModelError(f"unknown map(s) {bad}; maps are {list(MAPS)}")
    return ms


def splat_weights(ids: np.ndarray, paint_stack: list, n_ids: int) -> np.ndarray:
    """Per-surface weights (n_ids, rows, cols) that add up to 1 everywhere: the hard surface map, then each paint layer blended over it in stack order, as the colour map does."""
    W = np.zeros((n_ids,) + ids.shape, np.float32)
    for i in range(n_ids):
        W[i] = ids == i
    for sid, w in paint_stack:
        wf = np.clip(w.astype(np.float32), 0.0, 1.0)
        W *= 1.0 - wf
        W[min(int(sid), n_ids - 1)] += wf
    return W


def curvature(height: np.ndarray, mpp: float, sigma_m: float = 9.0) -> np.ndarray:
    """Laplacian of the lightly smoothed ground (positive on crests, negative in hollows), as 1/m."""
    from scipy import ndimage

    g = ndimage.gaussian_filter(height.astype(np.float32), max(sigma_m / mpp, 0.7), mode="nearest")
    return -(ndimage.laplace(g) / (mpp * mpp)).astype(np.float32)


def wetness(water: np.ndarray, flow: np.ndarray, slope_deg: np.ndarray, mpp: float, reach_m: float = 120.0) -> np.ndarray:
    """0..1: near water or where water runs (the flow mask), less on steep ground: max(exp(-distance to water / reach), 0.8 x flow) x (1 - slope / 90)."""
    from scipy import ndimage

    d = ndimage.distance_transform_edt(~water.astype(bool)) * mpp
    w = np.maximum(np.exp(-d / reach_m), 0.8 * np.clip(flow.astype(np.float32), 0.0, 1.0))
    return np.clip(w * (1.0 - np.clip(slope_deg / 90.0, 0.0, 1.0)), 0.0, 1.0).astype(np.float32)


def write_texture_maps(out: Path, fin, mpp: float, maps: list[str], surface_names: dict) -> dict:
    """The chosen extra maps next to the other masks. splat_<surface>.png (one 8-bit weight per surface that is present anywhere; they add up to 255 within rounding), splat.json,
    mask_curvature.png (128 = flat, brighter = crest, scaled so +-0.05 per metre is full range), mask_wetness.png."""
    info: dict = {}
    if "splat" in maps:
        n = max(surface_names.values()) + 1
        W = splat_weights(fin.masks["surface"], fin.paint_stack, n)
        names = {v: k for k, v in surface_names.items()}
        present = []
        for i in range(n):
            if float(W[i].max()) > 0.0:
                Image.fromarray(np.clip(W[i] * 255.0, 0, 255).round().astype(np.uint8), mode="L").save(out / f"splat_{names[i]}.png")
                present.append(names[i])
        (out / "splat.json").write_text(json.dumps({"surfaces": present, "ids": {k: surface_names[k] for k in present}, "note": "8-bit weights that add up to 255 at every pixel (within rounding)"}, indent=2), encoding="utf-8")
        info["splat"] = present
    if "curvature" in maps:
        c = curvature(fin.height, mpp)
        Image.fromarray(np.clip(128.0 + c / 0.05 * 127.0, 0, 255).round().astype(np.uint8), mode="L").save(out / "mask_curvature.png")
        info["curvature"] = "mask_curvature.png"
    if "wetness" in maps:
        wmask = fin.water_mask
        gy, gx = np.gradient(fin.height.astype(np.float32), mpp)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
        wet = wetness(wmask, fin.masks.get("flow", np.zeros(fin.height.shape, np.float32)), slope_deg, mpp)
        Image.fromarray(np.clip(wet * 255.0, 0, 255).round().astype(np.uint8), mode="L").save(out / "mask_wetness.png")
        info["wetness"] = "mask_wetness.png"
    return info
