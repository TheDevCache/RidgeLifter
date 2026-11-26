# B: crest lines generated for a whole field (then editable), sized by distance from the shore
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from proto_crest_profile import field, fbm, N, DX, xs, ys
from proto_render_a import save

def generate(seed=3, shore_len=2200.0, lam0=230.0, lam1=620.0, h0=5.0, h1=75.0, gap_near=0.45, gap_far=-1.2, horn=0.45):
    s = np.clip(xs / shore_len, 0, 1); s = s * s * (3 - 2 * s)            # sand supply / maturity 0 at shore -> 1 inland
    lam = lam0 + (lam1 - lam0) * s
    phase = np.cumsum(DX / lam, axis=1)                                      # crests ~ every lam metres downwind
    warp = fbm(seed, 160, 4) * 1.6 + fbm(seed + 1, 60, 3) * 0.35             # crest sinuosity, in wavelengths
    phi = phase + warp * 0.22
    gap = fbm(seed + 2, 40, 3)                                               # where crests break (defects / barchans)
    hnoise = fbm(seed + 3, 50, 3)
    cs = plt.contour(xs, ys, phi, levels=np.arange(1, int(phi.max()) + 1))
    segs = [p[(p[:, 0] > 150) & (p[:, 0] < N * DX - 40) & (p[:, 1] > 40) & (p[:, 1] < N * DX - 40)] for lvl in cs.allsegs for p in lvl if len(p) > 3]
    plt.close("all")
    crests = []
    for p in segs:
        ii = np.clip((p[:, 1] / DX).astype(int), 0, N - 1); jj = np.clip((p[:, 0] / DX).astype(int), 0, N - 1)
        sv = s[ii, jj]
        keep = gap[ii, jj] > (gap_near + (gap_far - gap_near) * sv)            # many gaps near the shore, few inland
        # split into runs
        runs, cur = [], []
        for k, ok in enumerate(keep):
            if ok: cur.append(k)
            elif cur: runs.append(cur); cur = []
        if cur: runs.append(cur)
        for r in runs:
            q = p[r]
            if len(q) < 4: continue
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            if L[-1] < 60: continue
            t = L / L[-1]
            sm = sv[r].mean()
            H = (h0 + (h1 - h0) * sv[r]) * (0.75 + 0.5 * (hnoise[ii[r], jj[r]] * 0.5 + 0.5))
            taper = np.clip(np.minimum(L, L[-1] - L) / min(150.0, L[-1] / 2), 0, 1) ** 0.6
            H = np.minimum(H, L[-1] / 7.0)            # a dune is much longer than it is high
            H = np.maximum(H * taper, 1.0)
            # isolated, short crests bend their ends downwind into horns (barchans)
            iso = (1 - sm) * np.clip(1 - L[-1] / 1200.0, 0, 1)
            q = q.copy(); q[:, 0] += horn * iso * L[-1] * (2 * t - 1) ** 2
            step = max(1, len(q) // 40)
            crests.append((q[::step].tolist() + [q[-1].tolist()], list(H[::step]) + [H[-1]]))
    return crests

cr = generate()
print(len(cr), "crests")
z = field(cr)
np.save("b.npy", z)
save(z, "variant_b.png", f"B: {len(cr)} crest lines generated from wind + distance to shore (editable afterwards)")
