# A: crests traced by hand, as a user would draw them (wind from the west / left)
import numpy as np
from proto_crest_profile import field
from proto_render_a import save
cr = []
# three long sinuous transverse crests inland, heights rising inland, tapering at ends
def sin_crest(x0, y0, y1, amp, wl, h, n=14, ph=0):
    ys = np.linspace(y0, y1, n); xs = x0 + amp * np.sin(2 * np.pi * (ys / wl) + ph)
    hs = h * np.sin(np.linspace(0.15, np.pi - 0.15, n)) ** 0.4
    hs[0] = hs[-1] = 3
    return (list(zip(xs, ys)), list(hs))
cr.append(sin_crest(1500, 300, 2700, 140, 1100, 45))
cr.append(sin_crest(2150, 200, 2850, 180, 900, 60, ph=1.3))
cr.append(sin_crest(2700, 500, 2600, 120, 1300, 70, ph=2.2))
# crescents (barchans) near the shore: arcs with horns pointing downwind
def barchan(cx, cy, w, h):
    t = np.linspace(-1, 1, 9)
    xs = cx + 0.45 * w * t ** 2; ys = cy + 0.5 * w * t
    hs = h * (1 - np.abs(t) ** 1.6); hs = np.maximum(hs, 1.5)
    return (list(zip(xs, ys)), list(hs))
for cx, cy, w, h in [(500, 700, 320, 14), (650, 1500, 380, 17), (420, 2200, 280, 12), (900, 1050, 450, 22), (950, 2550, 400, 20)]:
    cr.append(barchan(cx, cy, w, h))
z = field(cr)
np.save("a.npy", z)
save(z, "variant_a.png", "A: crest lines traced by hand (8 lines)")
print("max", z.max())
