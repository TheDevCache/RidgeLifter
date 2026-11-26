"""Prototype: dunes from crest lines. A crest is a polyline with heights per node.
Profile: gentle windward (stoss) back, slip face on the lee side, both relative to the local crest normal
oriented downwind. Crests combine by max. Then a light brink rounding and an angle-of-repose limiter."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

DX = 5.0          # metres per cell
N = 600           # 3 km square
WIND = np.array([1.0, 0.0])   # blows toward +x (from the west)
SLIP = np.radians(32.0)
STOSS = np.radians(11.0)

ys, xs = np.mgrid[0:N, 0:N].astype(np.float64) * DX
P = np.stack([xs.ravel(), ys.ravel()], 1)

def densify(pts, hs, step=5.0):
    """Catmull-Rom through the traced points (a smooth crest), heights linear, tangents smoothed along the line."""
    P = np.asarray(pts, float); Hn = np.asarray(hs, float)
    if len(P) == 2:
        P = np.vstack([P[0], (P[0] + P[1]) / 2, P[1]]); Hn = np.array([Hn[0], Hn.mean(), Hn[1]])
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out, hh = [], []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        n = max(2, int(np.linalg.norm(p2 - p1) / step))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        c = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
        out.append(c); hh.append(Hn[i - 1] + (Hn[i] - Hn[i - 1]) * t[:, 0])
    out.append(P[-1][None]); hh.append(Hn[-1:])
    C = np.concatenate(out); H = np.concatenate(hh)
    T = np.gradient(C, axis=0)
    T = np.stack([ndimage.gaussian_filter1d(T[:, 0], 6, mode="nearest"), ndimage.gaussian_filter1d(T[:, 1], 6, mode="nearest")], 1)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return C, H, T

def crest_height(pts, hs, wind=WIND):
    """Height field of one crest over the whole grid (evaluated in its bbox)."""
    C, H, T = densify(pts, hs)
    reach_lee = H.max() / np.tan(SLIP) + 10
    reach_stoss = H.max() / np.tan(STOSS) * 1.2 + 10
    r = max(reach_lee, reach_stoss)
    x0, y0 = C.min(0) - r; x1, y1 = C.max(0) + r
    i0, i1 = max(0, int(y0 / DX)), min(N, int(y1 / DX) + 1)
    j0, j1 = max(0, int(x0 / DX)), min(N, int(x1 / DX) + 1)
    sub = np.stack([xs[i0:i1, j0:j1].ravel(), ys[i0:i1, j0:j1].ravel()], 1)
    d, k = cKDTree(C).query(sub)
    c, h, t = C[k], H[k], T[k]
    nrm = np.stack([-t[:, 1], t[:, 0]], 1)
    sgn = np.sign(nrm @ wind); sgn[sgn == 0] = 1; nrm *= sgn[:, None]      # normal points downwind
    across = np.abs(nrm @ wind)                                              # 1 = transverse crest, 0 = along wind
    v = sub - c
    side = (v * nrm).sum(1)                                                  # >0 lee, <0 stoss
    # lee: slip face; for crests parallel to the wind both sides are steep-ish (seif)
    lee_ang = SLIP
    stoss_ang = STOSS * across + np.radians(24) * (1 - across)
    # ends: beyond the crest's end the distance is radial; use the end node height (nodes taper to 0)
    lee = h - d * np.tan(lee_ang)
    u = np.clip(d / np.maximum(h / np.tan(stoss_ang), 1e-6), 0, 1)
    stoss = h * (1 - u) ** 1.35 * (1 + 0.35 * u * (1 - u))                  # convex near brink, long tail
    z = np.where(side >= 0, lee, stoss)
    # end caps: beyond either end of the crest, fall off along the line too (no radial fans)
    last = len(C) - 1
    for idx, sgn_t in ((0, -1.0), (last, 1.0)):
        m = k == idx
        if m.any():
            e = np.maximum((v[m] * (T[idx] * sgn_t)).sum(1), 0)
            z[m] = np.minimum(z[m], h[m] - e * np.tan(np.radians(26)) - d[m] * 0)
        out = np.zeros((N, N)); out[i0:i1, j0:j1] = np.maximum(z, 0).reshape(i1 - i0, j1 - j0)
    lee = np.zeros((N, N), bool); lee[i0:i1, j0:j1] = (side >= 0).reshape(i1 - i0, j1 - j0)
    return out, lee

def relax(z, ang=np.radians(32), it=400):
    """Angle-of-repose limiter without wrap-around at the map edges."""
    lim = np.tan(ang) * DX
    for _ in range(it):
        moved = False
        for axis in (0, 1):
            for fwd in (True, False):
                a = z[1:] if axis == 0 else z[:, 1:]
                b = z[:-1] if axis == 0 else z[:, :-1]
                hi, lo = (a, b) if fwd else (b, a)
                ex = hi - lo - lim
                m = ex > 0
                if not m.any(): continue
                moved = True
                q = np.where(m, ex * 0.25, 0)
                dz = np.zeros_like(z)
                if axis == 0:
                    if fwd: dz[1:] -= q; dz[:-1] += q
                    else: dz[:-1] -= q; dz[1:] += q
                else:
                    if fwd: dz[:, 1:] -= q; dz[:, :-1] += q
                    else: dz[:, :-1] -= q; dz[:, 1:] += q
                z = z + dz
        if not moved: break
    return z

def field(crests, base=None, sheet=0.0):
    z = np.zeros((N, N)) if base is None else base.copy()
    lee = np.zeros((N, N), bool)
    for pts, hs in crests:
        c, l = crest_height(pts, hs)
        win = c > z
        lee = np.where(win, l, lee); z = np.maximum(z, c)
    # smooth the windward backs (they are wind-smoothed in nature), keep slip faces and brinks sharp
    zs = ndimage.gaussian_filter(z, 3.0)
    lee_soft = ndimage.gaussian_filter(lee.astype(float), 1.0)
    z = lee_soft * ndimage.gaussian_filter(z, 0.7) + (1 - lee_soft) * np.minimum(zs, z + 1.5)
    return relax(z)

def fbm(seed, scale_cells, oct=4):
    rng = np.random.default_rng(seed); acc = np.zeros((N, N)); amp = 1; tot = 0
    for o in range(oct):
        s = max(2, int(N / (scale_cells / 2 ** o)))
        g = rng.standard_normal((s + 1, s + 1))
        acc += amp * ndimage.zoom(g, (N / (s + 1)), order=3)[:N, :N]; tot += amp; amp *= 0.5
    return acc / tot
