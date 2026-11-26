# core/reference.py: copied from ridgelifter_mcp/reference.py in v6.2 R1 (5.3d section 4); unchanged apart from the import lines. The v2 original is deleted in R7.
"""Reference image registration (`set_reference`).

The user's concept art / map is registered to the map plane with a
homography from >= 4 point pairs {img: [px, py], map: [x, y]} (img in image
pixels, map in normalised 0..1, x east, y south). DLT with Hartley
normalisation; RANSAC when there are more than 4 pairs.

A homography is exact for a top-down picture and only approximate for
oblique concept art (heights lean), so the report says so.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


def _normalise(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return T, (np.c_[pts, np.ones(len(pts))] @ T.T)[:, :2]


def dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Homography H with dst ~ H @ src (both Nx2), N >= 4."""
    Ts, s = _normalise(src)
    Td, d = _normalise(dst)
    rows = []
    for (x, y), (u, v) in zip(s, d):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def _degenerate(pts: np.ndarray) -> bool:
    """True when any three of the points are (nearly) collinear."""
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = pts[i], pts[j], pts[k]
                area = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
                scale = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 1e-9) ** 2
                if area / scale < 1e-4:
                    return True
    return False


@dataclass
class Reference:
    image_path: str
    size: tuple[int, int]  # (w, h) of the image
    pairs: list[dict]
    H_img_to_map: list[list[float]]
    errors_px: list[float] = field(default_factory=list)  # per pair, in IMAGE pixels
    errors_m: list[float] = field(default_factory=list)  # per pair, metres on the map
    inliers: list[bool] = field(default_factory=list)
    alpha: float = 0.5

    def H(self) -> np.ndarray:
        return np.array(self.H_img_to_map, dtype=np.float64)

    def to_json(self) -> dict:
        return {"image_path": self.image_path, "size": list(self.size), "pairs": self.pairs, "H_img_to_map": self.H_img_to_map,
                "errors_px": self.errors_px, "errors_m": self.errors_m, "inliers": self.inliers}


def solve(image_path: Path, pairs: list[dict], extent_m: float, seed: int = 0) -> Reference:
    if len(pairs) < 4:
        raise ValueError(f"need at least 4 pairs of points, got {len(pairs)}")
    try:
        img = np.array([p["img"] for p in pairs], dtype=np.float64)
        mp = np.array([p["map"] for p in pairs], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"each pair must be {{img: [px, py], map: [x, y]}} ({exc})") from None
    if img.shape != (len(pairs), 2) or mp.shape != (len(pairs), 2):
        raise ValueError("img and map must each be two numbers")
    with Image.open(image_path) as im:
        size = im.size
    n = len(pairs)
    # error in image pixels: map -> image through the inverse homography
    thresh = 0.02 * max(size)  # inlier threshold: 2 % of the longer image side

    def errors(H_img_to_map: np.ndarray) -> np.ndarray:
        back = apply_h(np.linalg.inv(H_img_to_map), mp)
        return np.hypot(*(back - img).T)

    if n == 4:
        if _degenerate(img) or _degenerate(mp):
            raise ValueError("the 4 points are (nearly) collinear in the image or on the map - pick points that spread out")
        H, inl = dlt(img, mp), np.ones(4, dtype=bool)
    else:
        rng = random.Random(seed)
        best, best_in = None, None
        for _ in range(300):
            idx = rng.sample(range(n), 4)
            if _degenerate(img[idx]) or _degenerate(mp[idx]):
                continue
            try:
                H = dlt(img[idx], mp[idx])
                e = errors(H)
            except np.linalg.LinAlgError:
                continue
            m = e < thresh
            if best_in is None or m.sum() > best_in.sum():
                best, best_in = H, m
        if best_in is None or best_in.sum() < 4:
            raise ValueError("no consistent solution: fewer than 4 pairs agree with each other (check for mismatched pairs)")
        inl = best_in
        H = dlt(img[inl], mp[inl])  # refit on all inliers
    e_px = errors(H)
    mpx = apply_h(H, img)
    e_m = np.hypot(*(mpx - mp).T) * extent_m
    return Reference(image_path=str(image_path), size=size, pairs=pairs, H_img_to_map=H.tolist(),
                     errors_px=[round(float(v), 3) for v in e_px], errors_m=[round(float(v), 1) for v in e_m],
                     inliers=[bool(v) for v in inl])


def warp_affine(ref: Reference, out_size: tuple[int, int], out_to_map: np.ndarray) -> Image.Image:
    """Resample the reference into an (w, h) RGBA canvas. `out_to_map` is the
    3x3 matrix taking canvas pixel coordinates to normalised map coordinates
    (affine for every view the GUI and renders use). Pixels the picture does
    not cover are transparent."""
    w, h = out_size
    M = np.linalg.inv(ref.H()) @ out_to_map  # canvas -> reference image pixels
    M = M / M[2, 2]
    with Image.open(ref.image_path) as im:
        im = im.convert("RGBA")
        return im.transform((w, h), Image.PERSPECTIVE, tuple(M.ravel()[:8]), resample=Image.BILINEAR, fillcolor=(0, 0, 0, 0))


def warp(ref: Reference, size: int, region=(0.0, 0.0, 1.0, 1.0)) -> Image.Image:
    """The reference image resampled onto the map plane (or a region of it) as
    an RGBA image whose longer side is `size`."""
    x0, y0, x1, y1 = region
    longer = max(x1 - x0, y1 - y0)
    w = max(1, int(round(size * (x1 - x0) / longer)))
    h = max(1, int(round(size * (y1 - y0) / longer)))
    A = np.array([[(x1 - x0) / w, 0, x0], [0, (y1 - y0) / h, y0], [0, 0, 1.0]])
    return warp_affine(ref, (w, h), A)


class PairPicker:
    """The GUI's "pick pairs" mode: click a point on the reference
    image, then the matching point on the map; repeat. Pure state, so it is
    testable without a window."""

    def __init__(self) -> None:
        self.pairs: list[dict] = []
        self.pending_img: tuple[float, float] | None = None

    def click_image(self, px: float, py: float) -> None:
        self.pending_img = (float(px), float(py))  # a second image click replaces the first

    def click_map(self, x: float, y: float) -> bool:
        """True when this click completed a pair (an image point was waiting)."""
        if self.pending_img is None:
            return False
        self.pairs.append({"img": [round(self.pending_img[0], 2), round(self.pending_img[1], 2)],
                           "map": [round(float(x), 5), round(float(y), 5)]})
        self.pending_img = None
        return True

    def undo(self) -> None:
        if self.pending_img is not None:
            self.pending_img = None
        elif self.pairs:
            self.pairs.pop()

    def ready(self) -> bool:
        return len(self.pairs) >= 4

    def clear(self) -> None:
        self.pairs.clear()
        self.pending_img = None


def save(ref: Reference, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ref.to_json(), indent=2), encoding="utf-8")


def load(path: Path) -> Reference:
    d = json.loads(path.read_text(encoding="utf-8"))
    return Reference(image_path=d["image_path"], size=tuple(d["size"]), pairs=d["pairs"], H_img_to_map=d["H_img_to_map"],
                     errors_px=d.get("errors_px", []), errors_m=d.get("errors_m", []), inliers=d.get("inliers", []))
