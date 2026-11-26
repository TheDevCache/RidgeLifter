"""Prototype 2: a sand sea. One continuous sand body over the terrain, with a connected crest network on top.
1. Terrain (rock/soil) is given.
2. Sand thickness T(x, y): grows with distance from the shore, noise-modulated, thins over high ground.
   The sand-sea surface S = smooth(terrain + T): sand drapes over and banks against the terrain.
3. Crest network: the edges of a wind-stretched, warped Voronoi pattern (crests link up; junctions are peaks).
   Crest height above S varies along the network (peaks at junctions, saddles between) and scales with T.
4. Each crest point sheds a surface downwind at the slip angle and upwind at the windward angle
   (an anisotropic max-propagation, i.e. the upper envelope of all crest 'cones'), so neighbouring crests
   meet in bowls above S instead of falling to flat ground.
5. Bowl floors are smoothed, brinks kept sharp; optional small dunes ride on the big ones."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

DX = 5.0; N = 600
ys, xs = np.mgrid[0:N, 0:N].astype(np.float64) * DX
SLIP, STOSS, SIDE = np.tan(np.radians(31)), np.tan(np.radians(12)), np.tan(np.radians(22))

def fbm(seed, scale_cells, oct=4):
    rng = np.random.default_rng(seed); acc = np.zeros((N, N)); amp = 1; tot = 0
    for o in range(oct):
        s = max(2, int(N / (scale_cells / 2 ** o)))
        g = rng.standard_normal((s + 1, s + 1))
        acc += amp * ndimage.zoom(g, (N / (s + 1)), order=3)[:N, :N]; tot += amp; amp *= 0.5
    return acc / tot

def smoothstep(t): t = np.clip(t, 0, 1); return t * t * (3 - 2 * t)

def terrain():
    """Test terrain: beach on the left rising inland, a rocky hill, rising rocky ground on the far right."""
    g = 2.0 + 35.0 * smoothstep(xs / 2500.0) + 6 * fbm(11, 120, 3)
    hill = 140.0 * np.exp(-(((xs - 2350) / 330) ** 2 + ((ys - 650) / 300) ** 2))
    ridge = 110.0 * smoothstep((xs - 2650) / 350.0) * (0.7 + 0.3 * fbm(12, 80, 3))
    return g + hill + ridge

def crest_network(seed, spacing, stretch=1.9, warp=0.25):
    """Raster crest lines: edges of an anisotropic Voronoi pattern with jittered seeds; spacing may vary (array)."""
    rng = np.random.default_rng(seed)
    pts = []
    # jittered seeds, density follows the local spacing
    y = 0.0
    while y < N * DX:
        x = 0.0
        while x < N * DX:
            i, j = min(N - 1, int(y / DX)), min(N - 1, int(x / DX))
            sp = spacing[i, j] if np.ndim(spacing) else spacing
            pts.append((x + rng.uniform(0, sp), y + rng.uniform(0, sp * stretch)))
            x += sp
        y += (np.mean(spacing) if np.ndim(spacing) else spacing) * stretch
    pts = np.array(pts)
    w = fbm(seed + 7, 140, 3) * warp
    qx = xs + w * 400; qy = ys + fbm(seed + 8, 140, 3) * warp * 400
    Q = np.stack([qx.ravel(), qy.ravel() / stretch], 1)   # cells long across the wind -> transverse crests
    P = pts.copy(); P[:, 1] /= stretch
    d, k = cKDTree(P).query(Q, k=2)
    edge = (d[:, 1] - d[:, 0]).reshape(N, N)
    return edge < DX * 1.2, k[:, 0].reshape(N, N)

def propagate(seed_h, mask, iters=200):
    """Upper envelope of crest cones: downwind (+x) drops at SLIP, upwind at STOSS, sideways at SIDE."""
    z = np.where(mask, seed_h, -1e9)
    steps = []   # (dy, dx, drop per step)
    for dy, dx in [(a, b) for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2) if (a, b) != (0, 0) and (abs(a), abs(b)) not in ((2, 2), (2, 0), (0, 2))]:
        if True:
            L = DX * np.hypot(dy, dx)
            ux, uy = dx / np.hypot(dy, dx), dy / np.hypot(dy, dx)
            # slope depends on travel direction relative to the wind (+x): downwind = slip face
            a = max(ux, 0); b = max(-ux, 0); c = abs(uy)
            s = (a * SLIP + b * STOSS + c * SIDE) / (a + b + c)
            steps.append((dy, dx, s * L))
    for it in range(iters):
        old = z
        for dy, dx, drop in steps:
            src = np.full_like(z, -1e9)
            ys_ = slice(max(0, -dy), N - max(0, dy)); yd = slice(max(0, dy), N - max(0, -dy))
            xs_ = slice(max(0, -dx), N - max(0, dx)); xd = slice(max(0, dx), N - max(0, -dx))
            src[yd, xd] = z[ys_, xs_] - drop
            z = np.maximum(z, src)
        if it % 10 == 9 and np.array_equal(z, old): break
    return z

def build(seed=5, shore_m=2400.0, t_max=55.0, h_frac=0.5, lam0=300.0, lam1=850.0, small=False, keep=-0.7, stretch=2.6):
    G = terrain()
    s = smoothstep(xs / shore_m)
    T = t_max * s * (0.75 + 0.25 * fbm(seed + 1, 160, 3))
    rel = G - ndimage.gaussian_filter(G, 60)                   # how much the ground stands above its surroundings
    T = T * np.clip(1 - rel / 35.0, 0, 1)
    S = ndimage.gaussian_filter(G + T, 10)
    S = np.where(T < 1, G, S)                    # the sand-sea surface, draped and smooth
    S = np.maximum(S, G)
    T_eff = np.clip(S - G, 0, None)                            # actual sand depth (thin over the hill and rock)
    lam = lam0 + (lam1 - lam0) * s
    mask, cell = crest_network(seed, lam, stretch=stretch, warp=0.35)
    mask &= fbm(seed + 9, 35, 3) > keep          # not every cell edge is a crest: open, linked networks
    # crest height above the sand surface: peaks at junctions, saddles between, scaled by sand depth and spacing
    junction = ndimage.uniform_filter(mask.astype(float), 9) > 0.18
    hn = 0.75 + 0.35 * fbm(seed + 3, 50, 3) + 0.35 * ndimage.gaussian_filter(junction.astype(float), 4) * 2
    Hc = np.minimum(h_frac * T_eff + 0.09 * lam, 0.2 * lam) * hn * smoothstep(T_eff / 15.0)
    z = propagate(S + Hc, mask & (Hc > 0.5))
    z = np.maximum(z, S)
    # wind-smoothed windward slopes; slip faces (steep, facing downwind) and brinks kept sharp
    gy, gx = np.gradient(z, DX)
    slope = np.hypot(gx, gy)
    slip = ndimage.gaussian_filter(((gx < 0) & (slope > np.tan(np.radians(22)))).astype(float), 1.5)
    zs = ndimage.gaussian_filter(z, 7)
    brink = ndimage.gaussian_filter(((z - ndimage.gaussian_filter(z, 3)) > 1.5).astype(float), 1.0)
    keep = np.clip(slip + brink, 0, 1)
    z_slip = ndimage.gaussian_filter(z, 2.2)                     # slip faces smooth but steep
    z = brink * z + (1 - brink) * (slip * np.minimum(z, z_slip + 1) + (1 - slip) * np.maximum(zs, z - 6))
    z = np.maximum(z, S)
    if small:
        mask2, _ = crest_network(seed + 20, lam * 0.28, stretch=1.6, warp=0.15)
        h2 = 0.035 * lam * smoothstep(T_eff / 20.0)
        z2 = propagate(h2, mask2 & (h2 > 0.3), iters=40)
        z = z + np.clip(z2, 0, None) * 0.6
    z = np.maximum(z, G)
    return G, z

def relax(z, ang=np.radians(33), it=300):
    lim = np.tan(ang) * DX
    for _ in range(it):
        moved = False
        for axis in (0, 1):
            for fwd in (True, False):
                a = z[1:] if axis == 0 else z[:, 1:]; b = z[:-1] if axis == 0 else z[:, :-1]
                hi, lo = (a, b) if fwd else (b, a)
                ex = hi - lo - lim; m = ex > 0
                if not m.any(): continue
                moved = True; q = np.where(m, ex * 0.25, 0); dz = np.zeros_like(z)
                if axis == 0:
                    if fwd: dz[1:] -= q; dz[:-1] += q
                    else: dz[:-1] -= q; dz[1:] += q
                else:
                    if fwd: dz[:, 1:] -= q; dz[:, :-1] += q
                    else: dz[:, :-1] -= q; dz[:, 1:] += q
                z = z + dz
        if not moved: break
    return z
