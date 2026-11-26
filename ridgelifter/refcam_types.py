"""The plain types of the picture solver: the error, the terrain it looks at, the solved camera (the design notes: split out of refcam.py)."""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np
from scipy import ndimage


class RefError(ValueError):
    """A reference problem the person can fix (not enough pairs, collinear points, ...)."""


class Terrain:
    """Bilinear access to the ground height (absolute metres, the sea surface where the ground is below it)."""

    def __init__(self, height: np.ndarray, mpp: float, sea: float):
        self.h = np.asarray(height, dtype=np.float32)
        self.mpp = float(mpp)
        self.sea = float(sea)
        self.res = self.h.shape[0]
        self.extent = (self.res - 1) * self.mpp

    def z(self, x, y, surface: bool = True) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        x, y = np.broadcast_to(x, shape).ravel(), np.broadcast_to(y, shape).ravel()
        col = x / self.mpp
        row = (self.extent - y) / self.mpp
        out = ndimage.map_coordinates(self.h, [np.clip(row, 0, self.res - 1), np.clip(col, 0, self.res - 1)], order=1).reshape(shape)
        out = np.maximum(out, self.sea) if surface else out
        return out

    def inside(self, x, y) -> np.ndarray:
        x = np.asarray(x)
        y = np.asarray(y)
        return (x >= 0) & (x <= self.extent) & (y >= 0) & (y <= self.extent)


@dataclass
class Camera:
    C: np.ndarray  # position, world metres (x east, y north, z up)
    R: np.ndarray  # world -> camera rotation; camera axes: x right, y DOWN, z forward
    f: float  # focal length, pixels
    W: int
    H: int

    @property
    def cx(self) -> float:
        return (self.W - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.H - 1) / 2.0

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N x 2 pixels, N depths) for world points N x 3."""
        Xc = (np.asarray(X, dtype=np.float64) - self.C) @ self.R.T
        z = Xc[:, 2]
        zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
        return np.c_[self.f * Xc[:, 0] / zs + self.cx, self.f * Xc[:, 1] / zs + self.cy], z

    def rays(self, uv: np.ndarray) -> np.ndarray:
        """Unit world-space ray directions through pixels N x 2."""
        uv = np.asarray(uv, dtype=np.float64)
        d = np.c_[(uv[:, 0] - self.cx) / self.f, (uv[:, 1] - self.cy) / self.f, np.ones(len(uv))]
        w = d @ self.R  # R^T d
        return w / np.linalg.norm(w, axis=1, keepdims=True)

    def scaled(self, W: int, H: int) -> "Camera":
        s = W / self.W
        return Camera(self.C, self.R, self.f * s, W, H)

    # derived, human readable
    def forward(self) -> np.ndarray:
        return self.R[2]

    def heading_deg(self) -> float:
        f = self.forward()
        return float(math.degrees(math.atan2(f[0], f[1])) % 360.0)

    def pitch_deg(self) -> float:
        return float(-math.degrees(math.asin(np.clip(self.forward()[2], -1, 1))))

    def roll_deg(self) -> float:
        return float(math.degrees(math.asin(np.clip(self.R[0][2], -1, 1))))

    def fov_v_deg(self) -> float:
        return float(math.degrees(2 * math.atan(self.H / (2 * self.f))))

    def fov_h_deg(self) -> float:
        return float(math.degrees(2 * math.atan(self.W / (2 * self.f))))

    def to_dict(self) -> dict:
        return {
            "position": [round(float(v), 3) for v in self.C],
            "R": [[round(float(v), 9) for v in row] for row in self.R],
            "f_px": round(float(self.f), 4),
            "width": self.W,
            "height": self.H,
            "heading_deg": round(self.heading_deg(), 3),
            "pitch_deg": round(self.pitch_deg(), 3),
            "roll_deg": round(self.roll_deg(), 3),
            "fov_v_deg": round(self.fov_v_deg(), 4),
            "fov_h_deg": round(self.fov_h_deg(), 4),
            "azimuth_from_deg": round((self.heading_deg() + 180.0) % 360.0, 3),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(np.array(d["position"], dtype=np.float64), np.array(d["R"], dtype=np.float64), float(d["f_px"]), int(d["width"]), int(d["height"]))

    @classmethod
    def look(cls, position, heading_deg: float, pitch_deg: float, roll_deg: float, fov_v_deg: float, W: int, H: int) -> "Camera":
        """Build a camera from human numbers (compass heading it looks TOWARD, pitch down-positive, roll, vertical FOV)."""
        h, p, r = math.radians(heading_deg), math.radians(pitch_deg), math.radians(roll_deg)
        fwd = np.array([math.sin(h) * math.cos(p), math.cos(h) * math.cos(p), -math.sin(p)])
        right0 = np.array([math.cos(h), -math.sin(h), 0.0])  # level, to the right of the heading
        down0 = np.cross(fwd, right0)
        right = right0 * math.cos(r) + (-down0) * math.sin(r)  # positive roll lifts the right side
        down = np.cross(fwd, right)
        Rm = np.vstack([right, down, fwd])
        return cls(np.array(position, dtype=np.float64), Rm, (H / 2.0) / math.tan(math.radians(fov_v_deg) / 2.0), W, H)
