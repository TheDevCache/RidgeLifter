# core/readout.py: copied from ridgelifter/gui/readout.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Crosshair readout and cross-section sampling.

Pure functions over a GenContext + image coordinates — no Dear PyGui
dependency, so the sampling math is testable independent of any window,
same rationale as view_transform.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass
class CrosshairReadout:
    image_x: float
    image_y: float
    world_x_m: float
    world_y_m: float
    elevation_m: float
    slope_deg: float
    aspect_deg: float  # 0=N, clockwise — matches masks.py's documented convention
    aspect_compass: str


_COMPASS_POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def _compass_point(aspect_deg: float) -> str:
    idx = int(round(aspect_deg / 22.5)) % 16
    return _COMPASS_POINTS[idx]


def crosshair_readout(
    height: np.ndarray,
    image_x: float,
    image_y: float,
    metres_per_pixel: float,
) -> CrosshairReadout | None:
    """Sample height/slope/aspect at a fractional image coordinate via
    bilinear interpolation (order=1), matching the cross-section tool's
    own sampling method so the two stay consistent with each other.
    Returns None if the point falls outside the array (caller should
    simply not draw a readout, rather than clamp to the edge and show a
    misleading value).
    """
    h, w = height.shape
    if not (0.0 <= image_x <= w - 1 and 0.0 <= image_y <= h - 1):
        return None

    elevation = float(map_coordinates(height, [[image_y], [image_x]], order=1, mode="nearest")[0])

    # Slope/aspect from the same gradient convention as stages/masks.py
    # and render.hillshade (aspect_rad = atan2(-gx, gy)), sampled at the
    # same point rather than recomputing a full-array gradient per
    # readout call — cheap enough per-pixel via a local finite difference.
    eps = 1.0
    x0 = min(max(image_x - eps, 0.0), w - 1)
    x1 = min(max(image_x + eps, 0.0), w - 1)
    y0 = min(max(image_y - eps, 0.0), h - 1)
    y1 = min(max(image_y + eps, 0.0), h - 1)
    h_x0 = float(map_coordinates(height, [[image_y], [x0]], order=1, mode="nearest")[0])
    h_x1 = float(map_coordinates(height, [[image_y], [x1]], order=1, mode="nearest")[0])
    h_y0 = float(map_coordinates(height, [[y0], [image_x]], order=1, mode="nearest")[0])
    h_y1 = float(map_coordinates(height, [[y1], [image_x]], order=1, mode="nearest")[0])
    dx_span = max(x1 - x0, 1e-6) * metres_per_pixel
    dy_span = max(y1 - y0, 1e-6) * metres_per_pixel
    gx = (h_x1 - h_x0) / dx_span
    gy = (h_y1 - h_y0) / dy_span

    slope_deg = float(np.degrees(np.arctan(np.hypot(gx, gy))))
    aspect_rad = float(np.arctan2(-gx, gy))
    aspect_deg = (np.degrees(aspect_rad) + 360.0) % 360.0

    return CrosshairReadout(
        image_x=image_x,
        image_y=image_y,
        world_x_m=image_x * metres_per_pixel,
        world_y_m=image_y * metres_per_pixel,
        elevation_m=elevation,
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        aspect_compass=_compass_point(aspect_deg),
    )


@dataclass
class CrossSection:
    distance_m: np.ndarray  # [n], 0 at the line's start point
    elevation_m: np.ndarray  # [n]
    max_slope_deg: float


def sample_cross_section(
    height: np.ndarray,
    image_x0: float,
    image_y0: float,
    image_x1: float,
    image_y1: float,
    metres_per_pixel: float,
    n_samples: int | None = None,
) -> CrossSection:
    """Sample `height` along the line from (image_x0, image_y0) to
    (image_x1, image_y1) via map_coordinates order=1 (the design notes: "sample
    height along it with scipy.ndimage.map_coordinates (order 1)").

    n_samples defaults to roughly one sample per pixel of line length, so
    the profile doesn't lose real detail on a long line or waste work on
    a short one.
    """
    length_px = float(np.hypot(image_x1 - image_x0, image_y1 - image_y0))
    if n_samples is None:
        n_samples = max(2, int(round(length_px)) + 1)

    t = np.linspace(0.0, 1.0, n_samples)
    xs = image_x0 + t * (image_x1 - image_x0)
    ys = image_y0 + t * (image_y1 - image_y0)
    elev = map_coordinates(height, [ys, xs], order=1, mode="nearest").astype(np.float64)

    distance_m = t * length_px * metres_per_pixel

    if n_samples >= 2:
        d_elev = np.diff(elev)
        d_dist = np.diff(distance_m)
        d_dist_safe = np.where(d_dist == 0, 1e-9, d_dist)
        slopes_deg = np.degrees(np.arctan(np.abs(d_elev) / np.abs(d_dist_safe)))
        max_slope = float(slopes_deg.max()) if len(slopes_deg) else 0.0
    else:
        max_slope = 0.0

    return CrossSection(distance_m=distance_m, elevation_m=elev, max_slope_deg=max_slope)
