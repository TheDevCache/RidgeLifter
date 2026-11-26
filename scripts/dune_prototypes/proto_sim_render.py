import numpy as np, matplotlib, sys, glob
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage
SAND = np.array([0.88, 0.76, 0.52]); ROCK = np.array([0.55, 0.48, 0.42]); DX = 10.0
def colour(z, b, ve=2.0, az=290, alt=30, dx=DX):
    hs = LightSource(azdeg=az, altdeg=alt).hillshade(z, vert_exag=ve, dx=dx, dy=dx)
    sand = np.clip((z - b) / 1.0, 0, 1)[..., None]
    return np.clip((SAND * sand + ROCK * (1 - sand)) * (0.30 + 0.85 * hs[..., None]), 0, 1)
tag = sys.argv[1]
B = np.load(f"w_{tag}_bed.npy")
files = sorted(glob.glob(f"w_{tag}_[0-9]*.npy"), key=lambda f: int(f.split("_")[-1][:-4]))
Zs = [ndimage.gaussian_filter(np.load(f), 0.6) for f in files]
fig = plt.figure(figsize=(16, 10), dpi=100)
for k, (f, z) in enumerate(zip(files, Zs)):
    ax = fig.add_subplot(2, 3, k + 1)
    ax.imshow(colour(z, B)[::-1], extent=[0, 3, 0, 3]); ax.set_title(f"step {f.split('_')[-1][:-4]}  (relief {z.max()-z.min():.0f} m)")
    ax.set_xlabel("km (wind from the left)")
z = Zs[-1]
for k, (elev, azim, ttl) in enumerate([(30, -125, "final, from the south-east"), (24, -30, "final, from downwind")]):
    ax = fig.add_subplot(2, 2, 3 + k, projection="3d")
    zz = ndimage.zoom(z, 2, order=3); bb = ndimage.zoom(B, 2, order=1)
    X, Y = np.meshgrid(np.arange(zz.shape[1]) * 5.0, np.arange(zz.shape[0]) * 5.0)
    ax.plot_surface(X, Y, zz, facecolors=colour(zz, bb, ve=1, dx=5.0), rstride=2, cstride=2, linewidth=0, antialiased=False, shade=False)
    ax.set_box_aspect((1, 1, max(0.08, (zz.max() - zz.min()) / 3000 * 2.0)), zoom=1.3)
    ax.view_init(elev=elev, azim=azim); ax.set_axis_off(); ax.set_title(ttl + " (x2 vertical)")
fig.suptitle(f"Dune simulation '{tag}': same test terrain as prototype C (beach left, rocky hill, rock on the right)")
fig.tight_layout(); fig.savefig(f"sim_{tag}.png"); plt.close(fig)
