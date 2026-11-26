"""Wide Gaussian blurs on a coarse grid.

A blur whose width is set in metres gets more pixels wide as the grid gets finer, and scipy's gaussian_filter costs in proportion to that
width, so per cell the cost grows with resolution: a 300 m blur at 1 m per pixel takes about 100 times longer than at 10 m. A blur that wide
carries no detail finer than a few pixels, so `blur` does it on a grid `k` times coarser (k = sigma / 6) and interpolates back. The
block averaging and the linear interpolation add about (k/2)^2 of variance between them, which the coarse sigma takes off, so the result is
the same width. The largest difference from gaussian_filter is well under 1 % of the range being blurred (about 0.1 % for a step).
Narrow blurs (sigma <= DIRECT_MAX_PX) go straight to gaussian_filter and give the same numbers as before.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

DIRECT_MAX_PX = 12.0  # at or below this sigma (in pixels) the blur is done directly
_COARSE_SIGMA_PX = 6.0  # the sigma the coarse grid works at
_PAD_MODE = {"nearest": "edge", "reflect": "symmetric", "mirror": "reflect", "constant": "constant"}


def blur(a: np.ndarray, sigma_px: float, mode: str = "reflect", cval: float = 0.0, truncate: float = 4.0) -> np.ndarray:
    """ndimage.gaussian_filter(a, sigma_px, mode=mode, cval=cval, truncate=truncate) for a 2-D array with one scalar sigma; wide blurs run on a coarse grid. Keeps the dtype of `a`, as gaussian_filter does; a non-float array, or a mode with no padding rule here (wrap), is blurred directly."""
    a = np.asarray(a)
    k = int(sigma_px // _COARSE_SIGMA_PX)
    if sigma_px <= DIRECT_MAX_PX or a.ndim != 2 or mode not in _PAD_MODE or k < 2 or not np.issubdtype(a.dtype, np.floating):
        return ndimage.gaussian_filter(a, sigma_px, mode=mode, cval=cval, truncate=truncate)
    h, w = a.shape
    work = a.astype(np.float32, copy=False) if a.dtype == np.float16 else a
    # pad by the kernel's reach with the blur's own edge rule, so the border comes out as gaussian_filter's would; the padding is a whole number of blocks
    reach = int(math.ceil(truncate * sigma_px)) + k
    p = -(-reach // k) * k
    ph, pw = p + (-(h + 2 * p)) % k, p + (-(w + 2 * p)) % k
    pad_kw = {"constant_values": cval} if mode == "constant" else {}
    work = np.pad(work, ((p, ph), (p, pw)), mode=_PAD_MODE[mode], **pad_kw)
    coarse = work.reshape(work.shape[0] // k, k, work.shape[1] // k, k).mean(axis=(1, 3))
    sc = math.sqrt(max(sigma_px * sigma_px - k * k / 4.0, 0.25)) / k
    coarse = ndimage.gaussian_filter(coarse, sc, mode=mode, cval=cval, truncate=truncate)
    out = _upsample(coarse, k, work.shape[0], work.shape[1])[p:p + h, p:p + w]
    return out.astype(a.dtype, copy=False)


def _axis_taps(n_fine: int, n_coarse: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each fine index: the two coarse cells around it and the weight of the second (coarse cell j is centred on fine index j*k + (k-1)/2)."""
    pos = (np.arange(n_fine, dtype=np.float64) - (k - 1) / 2.0) / k
    pos = np.clip(pos, 0.0, n_coarse - 1)
    i0 = np.minimum(np.floor(pos).astype(np.intp), n_coarse - 1)
    i1 = np.minimum(i0 + 1, n_coarse - 1)
    return i0, i1, (pos - i0)


def _upsample(c: np.ndarray, k: int, h: int, w: int) -> np.ndarray:
    """Bilinear interpolation of the coarse grid back to (h, w), one axis at a time."""
    r0, r1, rw = _axis_taps(h, c.shape[0], k)
    c0, c1, cw = _axis_taps(w, c.shape[1], k)
    rw = rw.astype(c.dtype)[:, None]
    cw = cw.astype(c.dtype)[None, :]
    rows = c[r0] * (1 - rw) + c[r1] * rw
    return rows[:, c0] * (1 - cw) + rows[:, c1] * cw
