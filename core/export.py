# core/export.py: copied from ridgelifter/export.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Export pipeline: heightmap PNG, mask PNGs,
and metadata.json describing how to import them as a UE Landscape.

No GUI dependency — export_all() is a plain function over a GenContext,
callable from the app's Export button, the smoke-test script, or a
future CLI, and independently testable without a window.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from core.settings import RootConfig
from core.context import GenContext

GENERATOR_VERSION = "1.0.0"


def _dataclass_to_plain(value):
    """Local copy of config.py's _dataclass_to_plain: recursively turn
    dataclasses/tuples into plain dict/list so RootConfig round-trips
    through json.dumps the same way it round-trips through tomlkit.
    Not imported from config.py to avoid coupling export.py's public
    metadata shape to config.py's TOML-specific internal helper — if
    that helper's behaviour ever needs to change for TOML-specific
    reasons, metadata.json's shape shouldn't move with it."""
    if dataclasses.is_dataclass(value):
        return {f.name: _dataclass_to_plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (list, tuple)):
        return [_dataclass_to_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _dataclass_to_plain(v) for k, v in value.items()}
    return value


def compute_height_range(height: np.ndarray, sea_level: float) -> tuple[float, float]:
    """z_min/z_max for the 16-bit heightmap normalisation: the
    data's own min, extended to include sea_level so the waterline is
    always representable even on an all-land or all-underwater crop, and
    z_max guaranteed at least 1m above z_min so a flat/degenerate height
    array never produces a divide-by-zero normalisation."""
    z_min = min(float(height.min()), sea_level) if sea_level is not None else float(height.min())
    z_max = max(float(height.max()), z_min + 1.0)
    return z_min, z_max


def encode_heightmap_16bit(height: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """height -> uint16 [y,x], z_min maps to 0, z_max maps to 65535,
    per the design notes' own pseudocode."""
    norm = (height - z_min) / (z_max - z_min)
    norm = np.clip(norm, 0.0, 1.0)
    return (norm * 65535.0).round().astype(np.uint16)


def decode_heightmap_16bit(img16: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """Inverse of encode_heightmap_16bit — used by the round-trip test
    (the design notes' acceptance criterion: "Exported heightmap round-trips: load
    the PNG, rescale using metadata, compare against ctx.height within
    quantisation error") and available to any future importer/preview
    tooling that needs to read an exported heightmap back."""
    norm = img16.astype(np.float64) / 65535.0
    return (norm * (z_max - z_min) + z_min).astype(np.float32)


def compute_ue_import_scale(metres_per_pixel: float, z_min: float, z_max: float) -> dict:
    """UE Landscape import scale.

    xy: UE landscape XY scale is metres_per_pixel * 100 (Landscape scale
    units are effectively centimetres-per-100, i.e. a Scale.X/Y of 100 =
    1 world unit of spacing per heightmap texel at the landscape's native
    resolution).

    z: UE's 16-bit heightmap value 32768 is neutral height, and each LSB
    step represents (Scale.Z / 100) / 128 world-units of height (this is
    the standard UE Landscape convention: the full 16-bit range spans
    +-256m at Scale.Z=100, i.e. 65536 steps / 256 = 256 steps/metre =
    128 steps per +-1 unit of Scale.Z/100). Our own encode_heightmap_16bit
    stretches [z_min, z_max] across the FULL [0, 65535] range (not
    centred on 32768), so solving for the Scale.Z that reproduces exactly
    that stretch: Scale.Z = (z_max - z_min) * 100 / 512 (5i's own stated
    formula; 512 = 65536 / 128, i.e. spreading the whole value range
    across the whole height range at unit Scale.Z=100/128-per-step).

    5i is explicit that this constant is an assumption to be VERIFIED
    against the real 5.8 import dialog before trusting it, not just
    computed and shipped — see the module-level NOT VERIFIED note below
    and the corresponding note added to the project's learnings doc (3)
    doc.
    """
    xy = metres_per_pixel * 100.0
    z = (z_max - z_min) * 100.0 / 512.0
    return {"xy": xy, "z": z}


def compute_ue_landscape_import(resolution: int, metres_per_pixel: float, z_min: float, z_max: float) -> dict:
    """Everything a classic UE Landscape import needs so that the heightmap
    lands at the right size AND the right height (sea level at world Z = 0).

    UE Landscape: local height (cm) = (value - 32768) * Scale.Z / 128, and
    vertices are Scale.X/Y cm apart starting at the actor location. With our
    encoding value = (h - z_min) / (z_max - z_min) * 65535, the Scale.Z from
    compute_ue_import_scale gives the right SPAN; the actor's Z must then sit
    at the height that value 32768 stands for, i.e. z_min + (z_max - z_min) / 2
    (to within (z_max - z_min) / 65536 from the 65535 / 65536 step mismatch,
    ~2 cm on a 1.3 km range). Without location_z the island imports at the
    right shape and span but shifted vertically.
    """
    sc = compute_ue_import_scale(metres_per_pixel, z_min, z_max)
    extent_cm = (resolution - 1) * metres_per_pixel * 100.0
    return {
        "scale_cm": {"x": sc["xy"], "y": sc["xy"], "z": sc["z"]},
        "location_cm": {"x": -extent_cm / 2.0, "y": -extent_cm / 2.0, "z": (z_min + (z_max - z_min) / 2.0) * 100.0},
        "note": "location x/y centres the island on the world origin (Landscape actors sit at a corner); "
                "location z puts sea level at world Z = 0",
    }


def compute_mesh_terrain_import(resolution: int, metres_per_pixel: float, z_min: float, z_max: float) -> dict:
    """Settings for the UE 5.8 Mesh Terrain "Import Heightmap" tool (Size X/Y/Z
    in cm, Resolution). Epic does not document the tool's height mapping, so
    this ASSUMES the plain linear one: pixel 0 -> Z 0, pixel 65535 -> Size.Z,
    and Size X/Y = the vertex-to-vertex extent. Under that assumption the
    actor (or the imported mesh) must then be moved down by -z_min so sea
    level is at world Z = 0. out/ue_calibration/calib_meshterrain.png
    (scripts/make_meshterrain_calibration.py) checks the assumption in UE.
    """
    extent_cm = (resolution - 1) * metres_per_pixel * 100.0
    return {
        "mesh_size_cm": {"x": extent_cm, "y": extent_cm, "z": (z_max - z_min) * 100.0},
        "mesh_resolution": {"quads": resolution - 1, "vertices": resolution},
        "sea_level_offset_z_cm": z_min * 100.0,
        "assumption": "linear: pixel 0 -> Z 0, pixel 65535 -> Size.Z; place the result at Z = sea_level_offset_z_cm "
                      "so sea level is world Z 0. Not checked against the 5.8 tool (scripts/make_meshterrain_calibration.py)",
    }


def heightmap_encoding(resolution: int, metres_per_pixel: float, z_min: float, z_max: float) -> dict:
    """Engine-agnostic description of heightmap.png: exactly what a pixel
    means in metres, and where it is. This is the generator's side of the
    scale and is checked by tests/test_export.py."""
    return {
        "format": "16-bit greyscale PNG, unsigned",
        "height_m": f"z_min_m + value / 65535 * (z_max_m - z_min_m)",
        "metres_per_value": (z_max - z_min) / 65535.0,
        "value_of_sea_level": int(round((0.0 - z_min) / (z_max - z_min) * 65535.0)) if z_max > z_min else 0,
        "samples": resolution,
        "grid_spacing_m": metres_per_pixel,
        "extent_m": (resolution - 1) * metres_per_pixel,
        "sample_positions": "pixel (col, row) is at (col * grid_spacing_m, row * grid_spacing_m) from the "
                            "north-west corner; samples are vertices, so the extent is (samples - 1) * spacing",
        "orientation": "row 0 = north edge (world y = extent_m, normalised y = 1), rows run south; column 0 = west edge, columns run east",
    }


# The generator side of the scale (what a pixel means in metres, the grid
# spacing and extent, the Landscape span AND offset) is tested in
# tests/test_export.py. What is NOT verified is UE's own interpretation:
# the classic Landscape convention below is UE's documented one (32768 =
# neutral, +-256 m at Scale.Z = 100), and the Mesh Terrain tool's mapping is
# undocumented (see compute_mesh_terrain_import). The flag stays False until
# an import in the editor has been measured.
UE_IMPORT_SCALE_VERIFIED = False


def export_all(ctx: GenContext, out_dir: str | Path) -> dict:
    """Write heightmap.png, mask_<name>.png for every ctx.masks entry, and
    metadata.json into out_dir (created if missing). Returns the metadata
    dict that was written, so a caller (e.g. the GUI's export dialog) can
    show a summary without re-reading the file.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg: RootConfig = ctx.cfg
    z_min, z_max = compute_height_range(ctx.height, cfg.world.sea_level if cfg.world.sea else None)  # a world with no sea has no waterline to keep representable

    img16 = encode_heightmap_16bit(ctx.height, z_min, z_max)
    Image.fromarray(img16).save(out_dir / "heightmap.png")

    # v3 P0: the heightmap is ground only; the water level is its own image, in the
    # same encoding (dry cells = the ground height, so surface - ground = depth).
    ws = ctx.layers.get("water_surface")
    if ws is not None:
        surf = np.where(np.isnan(ws), ctx.height, np.maximum(ws, ctx.height)).astype(np.float32)
        surf16 = encode_heightmap_16bit(surf, z_min, z_max)
        Image.fromarray(surf16).save(out_dir / "water_surface.png")

    for name, mask in ctx.masks.items():
        if mask.dtype == np.uint8:
            # Id maps (mask_surface) are written as plain ids, not scaled
            # to 0..255 — 5g: "the user may hand-edit the PNG afterwards".
            mask8 = mask
        else:
            mask8 = np.clip(mask.astype(np.float64) * 255.0, 0, 255).round().astype(np.uint8)
        Image.fromarray(mask8, mode="L").save(out_dir / f"mask_{name}.png")

    ue_scale = compute_ue_import_scale(cfg.world.metres_per_pixel, z_min, z_max)

    metadata = {
        "generator_version": GENERATOR_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": cfg.seed,
        "resolution": cfg.world.resolution,
        "metres_per_pixel": cfg.world.metres_per_pixel,
        # Vertex-to-vertex extent: samples are vertices, (resolution - 1)
        # cells apart. (Was resolution * mpp, one cell too large.)
        "world_size_m": (cfg.world.resolution - 1) * cfg.world.metres_per_pixel,
        "sea_level_m": cfg.world.sea_level,
        "z_min_m": z_min,
        "z_max_m": z_max,
        "heightmap_encoding": heightmap_encoding(cfg.world.resolution, cfg.world.metres_per_pixel, z_min, z_max),
        "ue_import_scale": ue_scale,
        "ue_landscape_import": compute_ue_landscape_import(cfg.world.resolution, cfg.world.metres_per_pixel, z_min, z_max),
        "ue_mesh_terrain_import": compute_mesh_terrain_import(cfg.world.resolution, cfg.world.metres_per_pixel, z_min, z_max),
        "ue_import_scale_verified": UE_IMPORT_SCALE_VERIFIED,
        "prevailing_wind_deg": cfg.world.prevailing_wind_deg,
        "aspect_convention": "0=N, increasing clockwise, normalised 0-1 over 0-2pi",
        "heightmap_is_ground_only": True,
        "water_surface_image": "water_surface.png" if ws is not None else None,
        "masks": sorted(ctx.masks.keys()),
        "surface_ids": ctx.meta.get("masks", {}).get("surface_ids"),
        "config": _dataclass_to_plain(cfg),
    }

    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return metadata
