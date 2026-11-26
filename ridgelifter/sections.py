"""v6 X4: shared cross-section pieces for line features (valley sections, cliff face). NOT profiles.py, which holds the zone and coast profiles.


A side shape u(x) rises from 0 on the line (the floor of a valley) to 1 at x = 1 (the edge of its reach, where the ground is again the local ground):
  v    straight walls
  u    a rounded floor (parabola)
  box  a flat floor out to 45% of the reach, then a wall

`edge_fade` takes whatever cut a profile asks for to zero over the outer fifth of the reach, so a line never ends in a step however rough the ground it meets.
Used by the Line layer (valley, cliff); the river and canyon bank profiles (network.py) keep their own code for now (see 4-outstanding-issues).
"""

from __future__ import annotations

import numpy as np

SIDE_SHAPES = ("v", "u", "box")
SHAPE_ID = {k: i for i, k in enumerate(SIDE_SHAPES)}


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def rise(shape_id: np.ndarray, x: np.ndarray) -> np.ndarray:
    """u(x) for an array of shape ids (SHAPE_ID) and x = distance / reach (clipped to 0..1)."""
    x = np.clip(x, 0.0, 1.0)
    out = np.empty_like(x, dtype=np.float64)
    v, u, b = (shape_id == SHAPE_ID[k] for k in ("v", "u", "box"))
    out[v] = x[v]
    out[u] = x[u] ** 2
    out[b] = smoothstep((x[b] - 0.45) / 0.55)
    return out


def edge_fade(x: np.ndarray) -> np.ndarray:
    """1 inside 80% of the reach, falling smoothly to 0 at the reach."""
    return 1.0 - smoothstep((np.asarray(x, dtype=np.float64) - 0.8) / 0.2)


def smooth_min(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum: the lower of a and b, rounded over a band of width k (k <= 0: the plain minimum)."""
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25
