import time, numpy as np
from proto_c_sandbody import build, relax
from proto_render_c import save
t=time.time()
G, z = build()
z = relax(z)
print("built in %.1fs"%(time.time()-t), "sand max depth %.0f m"%((z-G).max()), "relief %.0f m"%(z.max()-z.min()))
np.save("c.npy", z); np.save("g.npy", G)
save(z, G, "variant_c.png", "C: one sand body over the terrain, crests linked into a network")
save(z, G, "variant_c_low.png", "C, low view looking upwind (slip faces toward the camera)", ve=1.5, elev=12, azim=10)
