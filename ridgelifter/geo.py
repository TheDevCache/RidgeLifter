"""Metres on the map <-> longitude and latitude (v8 B3, B4).

The map is a flat sheet of metres (x east, y north) from its south-west corner. `world.geo_origin = [lon, lat]` says where on the Earth that corner is. The sheet is the tangent plane
at the origin (WGS84), so a point's east and north are measured in that plane: about 0.5 m off the true position at 50 km from the origin, well under a metre at 20 km.
"""

from __future__ import annotations

import numpy as np

from ridgelifter.kernel import ModelError

_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def _frame(lon0: float, lat0: float):
    lo, la = np.radians(lon0), np.radians(lat0)
    e = np.array([-np.sin(lo), np.cos(lo), 0.0])
    n = np.array([-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)])
    u = np.array([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    nu = _A / np.sqrt(1.0 - _E2 * np.sin(la) ** 2)
    p0 = np.array([nu * np.cos(la) * np.cos(lo), nu * np.cos(la) * np.sin(lo), nu * (1.0 - _E2) * np.sin(la)])
    return e, n, u, p0


def to_lonlat(origin: list[float], x, y):
    """(longitude, latitude) in degrees of map points (x east, y north, metres from the south-west corner at `origin` = [lon, lat])."""
    e, n, _u, p0 = _frame(origin[0], origin[1])
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    P = p0[None, :] + x.reshape(-1, 1) * e[None, :] + y.reshape(-1, 1) * n[None, :]
    lon = np.arctan2(P[:, 1], P[:, 0])
    p = np.hypot(P[:, 0], P[:, 1])
    lat = np.arctan2(P[:, 2], p * (1.0 - _E2))
    for _ in range(6):
        nu = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - nu
        lat = np.arctan2(P[:, 2], p * (1.0 - _E2 * nu / (nu + h)))
    return np.degrees(lon).reshape(x.shape), np.degrees(lat).reshape(x.shape)


def from_lonlat(origin: list[float], lon, lat):
    """(x, y) metres of longitude / latitude points in the map frame at `origin`."""
    e, n, u, p0 = _frame(origin[0], origin[1])
    lo, la = np.radians(np.asarray(lon, dtype=float)), np.radians(np.asarray(lat, dtype=float))
    nu = _A / np.sqrt(1.0 - _E2 * np.sin(la) ** 2)
    P = np.stack([nu * np.cos(la) * np.cos(lo), nu * np.cos(la) * np.sin(lo), nu * (1.0 - _E2) * np.sin(la)], axis=-1) - p0
    normal = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=-1)  # up to the point; the map's plane is the tangent plane, so slide along it to height 0 there
    h = -(P @ u) / (normal @ u)
    P = P + h[..., None] * normal
    return P @ e, P @ n


def check_origin(v) -> list[float] | None:
    if v is None:
        return None
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(q, (int, float)) and not isinstance(q, bool) for q in v)):
        raise ModelError("world.geo_origin is null or [longitude, latitude] of the map's south-west corner, in degrees")
    lon, lat = float(v[0]), float(v[1])
    if not (-180.0 <= lon <= 180.0 and -85.0 <= lat <= 85.0):
        raise ModelError(f"world.geo_origin [{lon}, {lat}] is not a place on Earth (longitude -180..180, latitude -85..85)")
    return [lon, lat]
