import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from proto_c_sandbody import N, DX
SAND = np.array([0.88, 0.76, 0.52]); ROCK = np.array([0.55, 0.48, 0.42])
def colour(z, G, ve=1.0, az=290, alt=30):
    hs = LightSource(azdeg=az, altdeg=alt).hillshade(z, vert_exag=ve, dx=DX, dy=DX)
    sand = np.clip((z - G) / 1.5, 0, 1)[..., None]
    base = SAND * sand + ROCK * (1 - sand)
    return np.clip(base * (0.30 + 0.85 * hs[..., None]), 0, 1)
def save(z, G, name, title, ve=1.8, elev=22, azim=-125):
    fig = plt.figure(figsize=(14, 6.4), dpi=110)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(colour(z, G, ve=2)[::-1], extent=[0, N * DX / 1000, 0, N * DX / 1000])
    ax1.set_title("top-down (wind from the left, shore on the left edge)"); ax1.set_xlabel("km")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d"); s = 2
    zz, gg = z[::s, ::s], G[::s, ::s]
    X, Y = np.meshgrid(np.arange(zz.shape[1]) * DX * s, np.arange(zz.shape[0]) * DX * s)
    ax2.plot_surface(X, Y, zz, facecolors=colour(zz, gg, ve=1), rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax2.set_box_aspect((1, 1, max(0.08, zz.max() / (N * DX) * ve)), zoom=1.4)
    ax2.view_init(elev=elev, azim=azim); ax2.set_axis_off(); ax2.set_title(f"3D (x{ve} vertical)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(name); plt.close(fig)
