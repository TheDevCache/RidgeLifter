"""The names and lists the project format is made of (the design notes: split out of model.py; model.py re-exports them)."""

from __future__ import annotations

from typing import Any
from ridgelifter.kernel import ModelError


PROJECT_EXT = ".rl.json"
LEGACY_EXT = ".island.json"  # v8 A0: the extension before the rename to RidgeLifter. Projects with it still OPEN; they are saved under PROJECT_EXT.


def project_stem(name: str) -> str:
    """A project file's name without its extension (either one)."""
    for ext in (PROJECT_EXT, LEGACY_EXT):
        if name.endswith(ext):
            return name[: -len(ext)]
    return name


LAYER_TYPES = ("island", "zone", "hill", "network", "paint", "reference", "markup", "partition", "ridge", "spots", "mesh", "shore", "dunes", "relief", "line", "base", "land", "deck")


MARKUP_KINDS = ("pen", "line", "arrow", "polygon", "text", "pin")


MARKUP_STATUS = ("open", "acknowledged", "done")


MARKUP_PURPOSES = ("notes", "proposal", "pins")


VIEW_KINDS = ("2d", "3d")


VIEW_IMAGES = ("hillshade", "height", "surface", "overlap", "winner")


EVALUATED_TYPES = ("island", "zone", "hill", "network", "paint", "ridge", "spots", "shore", "dunes", "relief", "line", "base", "land")  # reference and markup are stored and round-tripped (P4/P5)


OPS = ("extrude", "inset", "set", "pull", "flatten", "mask_only")


HEIGHT_MODES = ("relative", "under", "absolute")


COMBINES = ("over", "max", "min", "add")


DEFAULT_COMBINE = {"extrude": "max", "inset": "min", "set": "over", "pull": "over", "flatten": "over", "mask_only": None}


FILL_TYPES_NOW = ("flat", "dome", "terraces", "mountain", "hills")


NET_KINDS = ("river", "canyon", "path")


PATH_MODES = ("cut_fill", "cut", "fill", "none")


PAINT_SURFACES = ("sand", "grass", "forest", "rock", "desert", "snow")  # not water: water is derived, never painted


SURFACE_ID = {"water": 0, "sand": 1, "grass": 2, "forest": 3, "rock": 4, "desert": 5, "snow": 6}


EDGE_PROFILES = ("smooth", "linear", "cliff", "concave", "convex", "terraced", "custom")


COAST_PROFILES = ("beach", "cliff_plunge", "cliff_beach", "rocky")


SHAPE_KINDS = ("polygon", "spline", "derived", "cell")


ANCHORS = ("top", "middle", "bottom", "auto")


DERIVE_OPS = ("inset", "offset", "scale", "union", "subtract", "intersect")


def normalise_points(pts: Any, where: str) -> list[list[float]]:
    if not isinstance(pts, (list, tuple)):
        raise ModelError(f"{where} must be a list of [x, y] points")
    out = []
    for i, p in enumerate(pts):
        if not (isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in p)):
            raise ModelError(f"{where}[{i}] must be [x, y] numbers, got {p!r}")
        if any(c != c or abs(c) == float("inf") for c in p):
            raise ModelError(f"{where}[{i}] must be finite")
        out.append([float(p[0]), float(p[1])])
    return out
