"""Quick dune simulation (Werner-style slab model), vectorised numpy.
Grid: 300 x 300 cells of 10 m (3 km), heights in 1 m slabs. Wind from the west (+x, columns).
Bedrock = the prototype-C test terrain; sand thickness T (integer slabs) on top.
Each step: some exposed, unshadowed sand cells lose a slab; each slab hops L cells downwind until it lands
(always in a wind shadow, else with probability ps on sand / pns on bare ground); then avalanching keeps
slopes under the angle of repose. Sand is fed from the beach on the upwind edge."""
import numpy as np, time
from scipy import ndimage

def make_bedrock():
    import proto_c_sandbody as sandsea
    G = sandsea.terrain()[::2, ::2]          # 600 -> 300, 10 m cells
    return G

class Sim:
    def __init__(self, B, cell=10.0, slab=1.0, L=3, ps=0.6, pns=0.4, frac=0.04, repose=33, shadow=15,
                 init_sand=None, feed=0.0, seed=1, periodic=False):
        self.B = B / slab; self.N = B.shape[0]; self.L = L; self.ps, self.pns, self.frac = ps, pns, frac
        self.rep = np.tan(np.radians(repose)) * cell / slab
        self.sh = np.tan(np.radians(shadow)) * cell / slab
        self.rng = np.random.default_rng(seed)
        self.T = np.zeros_like(B, dtype=np.int32) if init_sand is None else init_sand.astype(np.int32)
        self.feed = feed; self.steps = 0; self.periodic = periodic
    def Z(self): return self.B + self.T
    def shadow_mask(self, Z):
        # running envelope along the wind: E[j] = max(Z[j], E[j-1] - sh); shadowed if E[j-1] - sh > Z[j] + 0.5
        N = Z.shape[1]; sh = np.zeros_like(Z, dtype=bool); E = Z[:, 0].copy()
        if self.periodic:
            for j in range(N): E = np.maximum(Z[:, j], E - self.sh)
        for j in range(1, N):
            prev = E - self.sh
            sh[:, j] = prev > Z[:, j] + 0.5
            E = np.maximum(Z[:, j], prev)
        return sh
    def avalanche(self, passes=6):
        T = self.T
        for _ in range(passes):
            moved = 0
            for axis, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
                Z = self.B + T
                Zn = np.roll(Z, -d, axis=axis)
                diff = Z - Zn
                m = (diff > self.rep) & (T > 0)
                if axis == 1 and not self.periodic:             # no wrap across the open x edges
                    if d == 1: m[:, -1] = False
                    else: m[:, 0] = False
                k = np.where(m, np.minimum(T, np.ceil((diff - self.rep) / 2)).astype(np.int32), 0)
                if k.any():
                    moved += 1
                    T -= k
                    T += np.roll(k, d, axis=axis)
            if not moved: break
        self.T = T
    def step(self):
        T = self.T; N = self.N
        Z = self.B + T
        shadow = self.shadow_mask(Z)
        cand = (T > 0) & ~shadow & (self.rng.random(T.shape) < self.frac)
        ii, jj = np.nonzero(cand)
        T[ii, jj] -= 1
        if self.feed > 0:                                       # sand blowing in off the beach: grains in flight at the upwind edge
            k = self.rng.poisson(self.feed * N)
            ii = np.r_[ii, self.rng.integers(0, N, k)]
            jj = np.r_[jj, self.rng.integers(-self.L, 0, k)]
        alive = np.ones(len(ii), bool)
        for hop in range(40):
            if not alive.any(): break
            jj = jj + self.L
            if self.periodic: jj = jj % N
            else:
                out = jj >= N
                alive &= ~out                                        # blown off the downwind edge
            idx = np.nonzero(alive)[0]
            i, j = ii[idx], jj[idx]
            p = np.where(shadow[i, j], 1.0, np.where(T[i, j] > 0, self.ps, self.pns))
            dep = self.rng.random(len(idx)) < p
            np.add.at(T, (i[dep], j[dep]), 1)
            alive[idx[dep]] = False
        self.T = T
        self.avalanche()
        self.steps += 1

if __name__ == "__main__":
    B = make_bedrock()
    N = B.shape[0]
    xs = np.arange(N)[None, :] * 10.0
    rng = np.random.default_rng(0)
    # initial sand: the same sand body idea as prototype C, as a rough sheet
    s = np.clip(xs / 2400.0, 0, 1); s = s * s * (3 - 2 * s)
    rel = B - ndimage.gaussian_filter(B, 30)
    T0 = np.clip(45 * s * np.clip(1 - rel / 35.0, 0, 1) + rng.normal(0, 1.5, B.shape), 0, None)
    T0 = np.repeat(T0, 1, 0)
    sim = Sim(B, init_sand=np.round(T0), feed=0.15)
    t = time.time()
    for k in range(50): sim.step()
    print("per step %.1f ms" % ((time.time() - t) / 50 * 1000), "sand slabs", sim.T.sum())
