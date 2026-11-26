# core/shade.py: copied from ridgelifter/render.py (everything before the contact sheet) in v6.2 R1 (5.3d section 4); the contact sheet and the pipeline helpers are not copied. The v2 original is deleted in R7.
"""Rendering — pure functions, no GUI imports.

np.ndarray in, uint8 RGB array out, so these are testable and reusable
independent of any GUI: the smoke-test script (scripts/smoke_test.py)
uses hillshade() directly, and gui/viewport.py calls these same functions
for its view selector.

hillshade() was pulled forward from 5i during the core-pipeline build
(5i's own build-order item 1). render_mask() and contact_sheet() are the
GUI-phase additions from the design notes — colormap lookup tables rather than a
matplotlib import (5i's explicit instruction: matplotlib is fine in tests
and throwaway scripts, not as an app dependency for something this small).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

# Elevation tint ramp: deep blue below sea level, sand near zero, green
# through brown to grey-white at altitude. Control points are
# (normalised_altitude, RGB); altitude 0.0 = sea level, 1.0 = max_elevation.
_ELEVATION_RAMP: list[tuple[float, tuple[int, int, int]]] = [
    (-1.00, (20, 60, 110)),   # deep water
    (-0.05, (60, 110, 160)),  # shallow water
    (0.00, (194, 178, 128)),  # beach / sand at sea level
    (0.04, (110, 150, 70)),   # low green
    (0.30, (80, 120, 55)),    # mid green
    (0.55, (120, 100, 70)),   # brown, higher slopes
    (0.80, (150, 140, 130)),  # rock
    (1.00, (235, 235, 235)),  # snow / grey-white at altitude
]


def _elevation_ramp(norm_height: np.ndarray) -> np.ndarray:
    """norm_height: float array, roughly [-1, 1] (negative = below sea
    level, scaled by max_elevation). Returns uint8 [..., 3]."""
    stops = np.array([s[0] for s in _ELEVATION_RAMP], dtype=np.float32)
    colors = np.array([s[1] for s in _ELEVATION_RAMP], dtype=np.float32)

    clipped = np.clip(norm_height, stops[0], stops[-1])
    idx = np.searchsorted(stops, clipped, side="right")
    idx = np.clip(idx, 1, len(stops) - 1)
    lo, hi = idx - 1, idx
    t = (clipped - stops[lo]) / np.maximum(stops[hi] - stops[lo], 1e-6)
    t = t[..., None]
    return (colors[lo] * (1 - t) + colors[hi] * t)


def hillshade(
    height: np.ndarray,
    metres_per_pixel: float,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
    z_factor: float = 2.0,
    sea_level: float = 0.0,
    max_elevation: float | None = None,
) -> np.ndarray:
    """Standard Horn's-method hillshade, tinted by elevation. Returns
    uint8 [y, x, 3].

    z_factor must be adjustable by the caller: at typical
    metres-per-pixel over a many-km island, real relief is subtle and a
    1.0 hillshade looks flat — exaggeration is how shape becomes visible.
    Default 2.0 per spec.
    """
    if max_elevation is None:
        max_elevation = max(float(height.max()) - sea_level, 1.0)

    dy, dx = np.gradient(height.astype(np.float64) * z_factor, metres_per_pixel)
    slope = np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    az = np.radians(azimuth_deg)
    alt = np.radians(altitude_deg)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    shade = np.clip(shade, 0.0, 1.0)

    norm_height = (height - sea_level) / max_elevation
    ramp = _elevation_ramp(norm_height)
    tinted = ramp * shade[..., None]
    return np.clip(tinted, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Mask colormaps
# ---------------------------------------------------------------------------

# A handful of stops approximating matplotlib's viridis, hand-picked rather
# than imported (the design notes / §"Notes for the implementing session": no
# matplotlib dependency in the app). Good enough for a GUI preview — this
# is not going into any exported asset, only the on-screen mask view.
_VIRIDIS_STOPS: np.ndarray = np.array(
    [
        (0.00, 68, 1, 84),
        (0.13, 72, 40, 120),
        (0.25, 62, 74, 137),
        (0.38, 49, 104, 142),
        (0.50, 38, 130, 142),
        (0.63, 31, 158, 137),
        (0.75, 53, 183, 121),
        (0.88, 110, 206, 88),
        (1.00, 253, 231, 37),
    ],
    dtype=np.float32,
)

# Binary/near-binary masks (water, sand, coast right at the shoreline) read
# better as a flat two-colour ramp than a continuous gradient.
_BINARY_STOPS: np.ndarray = np.array(
    [
        (0.00, 30, 30, 35),
        (1.00, 230, 210, 60),
    ],
    dtype=np.float32,
)


def _apply_stops(norm: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour lookup. `stops` rows are (position, r, g, b),
    position in [0,1], ascending. `norm` any shape, values clipped to [0,1]."""
    positions = stops[:, 0]
    colors = stops[:, 1:]
    clipped = np.clip(norm, positions[0], positions[-1])
    idx = np.searchsorted(positions, clipped, side="right")
    idx = np.clip(idx, 1, len(positions) - 1)
    lo, hi = idx - 1, idx
    span = np.maximum(positions[hi] - positions[lo], 1e-6)
    t = ((clipped - positions[lo]) / span)[..., None]
    return colors[lo] * (1 - t) + colors[hi] * t


def render_mask(mask: np.ndarray, colormap: str = "viridis") -> np.ndarray:
    """Render a float [0,1] mask (or bool) as a uint8 [y,x,3] image.

    colormap: "viridis" for continuous masks (slope, aspect, altitude,
    flow, coast), "binary" for masks that are conceptually on/off (water,
    sand) even when stored as float — a two-colour ramp reads more clearly
    than viridis for those.
    """
    norm = mask.astype(np.float32)
    if norm.dtype != np.bool_ and (norm.min() < 0.0 or norm.max() > 1.0):
        # Defensive: masks are documented [0,1] (see stages/masks.py), but a
        # caller passing something else should get a clipped, not garbled,
        # image rather than a silent wraparound.
        norm = np.clip(norm, 0.0, 1.0)
    stops = _BINARY_STOPS if colormap == "binary" else _VIRIDIS_STOPS
    return np.clip(_apply_stops(norm, stops), 0, 255).astype(np.uint8)
