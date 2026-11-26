import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from proto_crest_profile import N, DX

SAND = np.array([0.86, 0.72, 0.42])
def shade(z, az=300, alt=35, ve=1.0):
    ls = LightSource(azdeg=az, altdeg=alt)
    hs = ls.hillshade(z, vert_exag=ve, dx=DX, dy=DX)
    return np.clip(SAND[None, None] * (0.35 + 0.75 * hs[..., None]), 0, 1)

def save(z, name, title, ve=2.5):
    fig = plt.figure(figsize=(13, 6.2), dpi=110)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.imshow(shade(z, ve=2)[::-1], extent=[0, N * DX / 1000, 0, N * DX / 1000])
    ax1.set_title("top-down (wind from the left)"); ax1.set_xlabel("km"); ax1.set_ylabel("km")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    s = 2
    zz = z[::s, ::s]; X, Y = np.meshgrid(np.arange(zz.shape[1]) * DX * s, np.arange(zz.shape[0]) * DX * s)
    ax2.plot_surface(X, Y, zz, facecolors=shade(zz, ve=1)[..., :3], rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax2.set_box_aspect((1, 1, max(0.08, zz.max() / (N * DX) * ve)), zoom=1.35)
    ax2.view_init(elev=32, azim=-120); ax2.set_axis_off()
    ax2.set_title(f"3D, from the south-east (x{ve} vertical)")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(name); plt.close(fig)
