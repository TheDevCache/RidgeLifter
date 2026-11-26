import numpy as np, time, sys
from scipy import ndimage
from proto_sim_werner import Sim, make_bedrock
tag = sys.argv[1]; L = int(sys.argv[2]); feed = float(sys.argv[3]); total = int(sys.argv[4]); init = float(sys.argv[5])
B = make_bedrock(); N = B.shape[0]
xs = np.arange(N)[None, :] * 10.0
rng = np.random.default_rng(0)
s = np.clip(xs / 2400.0, 0, 1); s = s * s * (3 - 2 * s)
rel = B - ndimage.gaussian_filter(B, 30)
T0 = np.clip(init * s * np.clip(1 - rel / 35.0, 0, 1) + rng.normal(0, 1.5, B.shape), 0, None)
if tag.startswith("sea"):
    B = np.zeros_like(B); T0 = np.clip(init + rng.normal(0, 2, B.shape), 0, None)
    sim = Sim(B, init_sand=np.round(T0), feed=0.0, L=L, periodic=True)
else:
    sim = Sim(B, init_sand=np.round(T0), feed=feed, L=L)
snaps = sorted(set([total // 12, total // 3, total]))
t = time.time()
for k in range(1, total + 1):
    sim.step()
    if k in snaps:
        np.save(f"w_{tag}_{k}.npy", sim.Z()); print(f"{tag}: step {k}, {time.time()-t:.0f}s, sand {sim.T.sum()}", flush=True)
np.save(f"w_{tag}_bed.npy", sim.B)
