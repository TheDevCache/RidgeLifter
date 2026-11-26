"""v6 phase X2: the gully finishing stage.

Runs between the detail noise and droplet erosion. On the composed ground, on a coarse grid of `cell_m` metres (so the result does not depend on the
map's resolution):

  1. fill pits (Planchon-Darboux), so every cell drains to the sea or the map edge;
  2. route the water and accumulate the drained area. The routing ground gets a small deterministic jitter (so a planar facet does not send every
     channel down the same straight line) and the area is spread over every lower neighbour in proportion to the slope to the power `flow_exp` (multiple-flow
     routing: a channel can fork and rejoin, and water collects into branches). `branching` sets both; 0 is the old single-direction (D8) routing;
  3. a cell is a CHANNEL where drained area x slope is over a threshold set by `density` (and the slope is over `min_slope_deg`);
  4. cut each channel cell down by a depth that grows with area and slope (capped at `max_depth_m`), and widen the cut into a V whose walls stand at
     `wall_deg` to the ground (a chamfer sweep: the cut at a cell is the deepest channel cut nearby minus distance * tan(wall));
  5. repeat for `rounds` rounds, so the first cuts concentrate the flow and the later ones deepen them;
  6. resample the cut to the map's grid with a smooth (cubic) filter, so a 10 m cut does not show as dotted trenches or facets on a 3 m grid.

Nothing is cut where the weight is 0: the sea, locked areas, `crisp` layers (the `protect` map), dune sand, lakes, river beds. Pure function of the ground
and the settings: deterministic, no randomness. The kernels are plain loops; numba compiles them when it is installed.
"""

from __future__ import annotations

import math
import threading
import time

import numpy as np
from scipy import ndimage
from ridgelifter.kernel import ModelError

GULLY_DEFAULTS = {
    "density": 0.0,  # 0 = off. The world default is off, so a project saved before v6 finishes as it always did
    "depth_m": 6.0,  # depth of a channel that drains 10 ha on a 30 degree slope; smaller catchments are shallower
    "max_depth_m": 40.0,
    "wall_deg": 35.0,  # slope of the V's walls
    "min_slope_deg": 8.0,  # no channel on ground flatter than this
    "cell_m": 10.0,
    "rounds": 3,
    "branching": 0.6,  # 0..1: how much the channels fork and meander (0 = straight single-direction routing)
}
GULLY_LIMITS = {"density": (0.0, 1.0), "depth_m": (0.0, 500.0), "max_depth_m": (0.0, 1000.0), "wall_deg": (5.0, 80.0), "min_slope_deg": (0.0, 60.0), "cell_m": (2.0, 100.0), "rounds": (1, 8), "branching": (0.0, 1.0)}
LAYER_KEYS = ("density", "depth_m")

A_REF = 1.0e5  # m^2: the catchment the nominal depth belongs to
S_REF = 0.5  # tan(slope) the nominal depth belongs to
T_REF = 5.0e4  # m^2: the area x slope a channel needs at density 0; every +1 of density divides it by 10^1.5 (about 32)

_D8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def normalise(g, where: str = "gullies") -> dict:
    """Validate a settings dict (a layer's or the world's): only known keys, numbers in range. Absent keys stay absent."""

    if g is None:
        return {}
    if not isinstance(g, dict):
        raise ModelError(f"{where} must be an object like {{\"density\": 0.5, \"depth_m\": 6}}")
    out: dict = {}
    for k, v in g.items():
        if v is None:
            continue  # null = back to the default
        if k not in GULLY_DEFAULTS:
            raise ModelError(f"{where}.{k} is not a setting; gullies has {sorted(GULLY_DEFAULTS)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
            raise ModelError(f"{where}.{k} must be a number, got {v!r}")
        lo, hi = GULLY_LIMITS[k]
        if v < lo or v > hi:
            raise ModelError(f"{where}.{k} must be {lo}..{hi}, got {v}")
        out[k] = int(v) if k == "rounds" else float(v)
    return out


def normalise_layer(g) -> dict:
    """A layer's own gully settings: only density and depth_m (the rest are the world's)."""

    out = normalise(g, "gullies")
    extra = set(out) - set(LAYER_KEYS)
    if extra:
        raise ModelError(f"a layer's gullies has density and depth_m; the rest ({sorted(extra)}) are set once, in world.detail.gullies")
    return out


def world_settings(project) -> dict:
    return {**GULLY_DEFAULTS, **((project.world.get("detail") or {}).get("gullies") or {})}


# ---------------------------------------------------------------------------
# Kernels (plain loops; numba compiles them when it can)
# ---------------------------------------------------------------------------
def _fill_py(Z, W, fixed, eps):
    """Planchon-Darboux: raise every pit to the lowest spill, plus eps per step so flats still drain. In place on W (init: Z at the fixed cells, huge elsewhere)."""
    ny, nx = Z.shape
    changed = True
    while changed:
        changed = False
        for p in range(4):
            for ii in range(ny):
                i = ii if (p == 0 or p == 1) else ny - 1 - ii
                for jj in range(nx):
                    j = jj if (p == 0 or p == 2) else nx - 1 - jj
                    if fixed[i, j] or W[i, j] <= Z[i, j]:
                        continue
                    for di in range(-1, 2):
                        for dj in range(-1, 2):
                            if di == 0 and dj == 0:
                                continue
                            ni = i + di
                            nj = j + dj
                            if ni < 0 or nj < 0 or ni >= ny or nj >= nx:
                                continue
                            wn = W[ni, nj] + eps
                            if Z[i, j] >= wn:
                                W[i, j] = Z[i, j]
                                changed = True
                                break
                            if W[i, j] > wn:
                                W[i, j] = wn
                                changed = True
                        if W[i, j] <= Z[i, j]:
                            break
    return W


def _accumulate_py(order, recv, area):
    """Drained area: walk the cells from the highest down; each hands its total to its receiver. In place."""
    for k in range(order.shape[0]):
        c = order[k]
        r = recv[c]
        if r != c:
            area[r] += area[c]
    return area


def _downstream_py(order, recv, chan, ok):
    """A channel keeps going downhill: a cell that a channel cell drains into is a channel too (where `ok`), so a trench is not cut into dashes. In place."""
    for k in range(order.shape[0]):
        c = order[k]
        if chan[c]:
            r = recv[c]
            if r != c and ok[r]:
                chan[r] = True
    return chan


def _strahler_py(order, recv, chan, out):
    """Strahler order of the channel cells (1 = a headwater). `out` is zero-filled; a channel's order is that of its largest tributary, +1 where two meet."""
    n = order.shape[0]
    top = np.zeros(out.shape[0], dtype=np.int32)
    cnt = np.zeros(out.shape[0], dtype=np.int32)
    for k in range(n):
        c = order[k]
        if not chan[c]:
            continue
        if top[c] == 0:
            o = 1
        elif cnt[c] >= 2:
            o = top[c] + 1
        else:
            o = top[c]
        out[c] = o
        r = recv[c]
        if r != c and chan[r]:
            if o > top[r]:
                top[r] = o
                cnt[r] = 1
            elif o == top[r]:
                cnt[r] += 1
    return out


def _spread_py(D, step_orth, step_diag):
    """D[x] = max(D[x], D[y] - step * distance(x, y)) for every pair, by two chamfer sweeps (8 neighbours): a cut of depth d on a channel cell
    widens into a V of the same depth profile on either side. In place."""
    ny, nx = D.shape
    for _ in range(2):
        for i in range(ny):
            for j in range(nx):
                v = D[i, j]
                if i > 0:
                    t = D[i - 1, j] - step_orth
                    if t > v:
                        v = t
                    if j > 0:
                        t = D[i - 1, j - 1] - step_diag
                        if t > v:
                            v = t
                    if j < nx - 1:
                        t = D[i - 1, j + 1] - step_diag
                        if t > v:
                            v = t
                if j > 0:
                    t = D[i, j - 1] - step_orth
                    if t > v:
                        v = t
                D[i, j] = v
        for i in range(ny - 1, -1, -1):
            for j in range(nx - 1, -1, -1):
                v = D[i, j]
                if i < ny - 1:
                    t = D[i + 1, j] - step_orth
                    if t > v:
                        v = t
                    if j < nx - 1:
                        t = D[i + 1, j + 1] - step_diag
                        if t > v:
                            v = t
                    if j > 0:
                        t = D[i + 1, j - 1] - step_diag
                        if t > v:
                            v = t
                if j < nx - 1:
                    t = D[i, j + 1] - step_orth
                    if t > v:
                        v = t
                D[i, j] = v
    return D


def _accumulate_mfd_py(order, W, cell, expo, area):
    """Multiple-flow accumulation: from the highest cell down, each hands its drained area to ALL lower neighbours, in proportion to (slope to it) ** expo. In place."""
    ny, nx = W.shape
    wts = np.zeros(8)
    ids = np.zeros(8, dtype=np.int64)
    root2 = 1.4142135623730951
    for k in range(order.shape[0]):
        c = order[k]
        i = c // nx
        j = c % nx
        tot = 0.0
        m = 0
        for di in range(-1, 2):
            for dj in range(-1, 2):
                if di == 0 and dj == 0:
                    continue
                ni = i + di
                nj = j + dj
                if ni < 0 or nj < 0 or ni >= ny or nj >= nx:
                    continue
                drop = W[i, j] - W[ni, nj]
                if drop <= 0.0:
                    continue
                dist = cell * (root2 if (di != 0 and dj != 0) else 1.0)
                w = (drop / dist) ** expo
                wts[m] = w
                ids[m] = ni * nx + nj
                tot += w
                m += 1
        if tot > 0.0:
            a = area[c]
            for q in range(m):
                area[ids[q]] += a * wts[q] / tot
    return area


_KERNELS: dict = {}
_KERNELS_LOCK = threading.Lock()


def _kernel(name: str, fn):
    """The numba-compiled kernel when numba is installed and compiles it, else the plain loops."""
    got = _KERNELS.get(name)
    if got is None:
        with _KERNELS_LOCK:  # each kernel is built once, even when two threads arrive together
            got = _KERNELS.get(name)
            if got is None:
                try:
                    import numba

                    got = numba.njit(cache=True)(fn)
                except Exception:  # noqa: BLE001: numba is optional
                    got = False
                _KERNELS[name] = got
    return got


def _run(name: str, fn, *args):
    k = _kernel(name, fn)
    if k:
        try:
            return k(*args)
        except Exception:  # noqa: BLE001: a compile problem must not break the evaluation
            _KERNELS[name] = False
    return fn(*args)


def numba_active() -> bool:
    return any(v for v in _KERNELS.values())


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------
def fill_pits(Z: np.ndarray, fixed: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    W = np.where(fixed, Z, Z.max() + 1000.0).astype(np.float64)
    return _run("fill", _fill_py, np.ascontiguousarray(Z, dtype=np.float64), W, fixed, float(eps))


def route(W: np.ndarray, cell: float):
    """(receiver flat index, slope tan to the receiver) by steepest descent over the 8 neighbours."""
    ny, nx = W.shape
    pad = np.pad(W, 1, mode="edge")
    best = np.zeros(W.shape)
    recv = np.arange(ny * nx, dtype=np.int64).reshape(ny, nx)
    ii, jj = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    for di, dj in _D8:
        d = cell * (math.sqrt(2.0) if di and dj else 1.0)
        nb = pad[1 + di:1 + di + ny, 1 + dj:1 + dj + nx]
        drop = (W - nb) / d
        better = drop > best + 1e-12
        if better.any():
            best = np.where(better, drop, best)
            tgt = np.clip(ii + di, 0, ny - 1) * nx + np.clip(jj + dj, 0, nx - 1)
            recv = np.where(better, tgt, recv)
    return recv.ravel().astype(np.int64), best


def accumulate(W: np.ndarray, recv: np.ndarray):
    """(drained cells per cell, the order cells were walked in: highest first)."""
    order = np.argsort(-W.ravel(), kind="stable").astype(np.int64)
    area = np.ones(W.size, dtype=np.float64)
    _run("accum", _accumulate_py, order, recv, area)
    return area.reshape(W.shape), order


def accumulate_mfd(W: np.ndarray, cell: float, expo: float):
    """Drained cells per cell with multiple-flow routing (see `_accumulate_mfd_py`). The surface must be pit-free (`fill_pits`)."""
    order = np.argsort(-W.ravel(), kind="stable").astype(np.int64)
    area = np.ones(W.size, dtype=np.float64)
    _run("accum_mfd", _accumulate_mfd_py, order, np.ascontiguousarray(W, dtype=np.float64), float(cell), float(expo), area)
    return area.reshape(W.shape)


JIT_SIGMA = 2.0  # cells: the wavelength of the routing jitter
JIT_AMP = 3.0  # of the height step between neighbouring cells, at branching 1
EXPO_MAX = 7.0  # flow exponent at branching 0; 1 at branching 1


def jitter(shape: tuple[int, int], seed: int = 7) -> np.ndarray:
    """A fixed, smooth-ish noise in -1..1 (a function of the grid only): bends the routing without a random generator in the result."""
    r = np.random.default_rng(seed).normal(size=shape)
    r = ndimage.gaussian_filter(r, JIT_SIGMA, mode="wrap")
    return r / max(float(np.abs(r).max()), 1e-9)


def strahler(order: np.ndarray, recv: np.ndarray, chan: np.ndarray) -> np.ndarray:
    out = np.zeros(chan.size, dtype=np.int32)
    _run("strahler", _strahler_py, order, recv, np.ascontiguousarray(chan.ravel()), out)
    return out.reshape(chan.shape)


def channels(area_cells: np.ndarray, slope: np.ndarray, density: np.ndarray, cell: float, min_slope_deg: float, weight: np.ndarray) -> np.ndarray:
    """The channel mask: drained area (m^2) x slope over a threshold that falls 10-fold for each +0.5 of density."""
    A = area_cells * cell * cell
    thr = np.where(density > 0, T_REF * np.power(10.0, -1.5 * density), np.inf)
    return (A * slope >= thr) & (slope >= math.tan(math.radians(min_slope_deg))) & (weight > 0.02)


def incision_depth(area_cells: np.ndarray, slope: np.ndarray, depth_m: np.ndarray, cell: float, max_depth: float, min_slope_deg: float) -> np.ndarray:
    A = area_cells * cell * cell
    sm = math.tan(math.radians(min_slope_deg))
    fade = np.clip((slope - sm) / max(0.5 * sm, 1e-3), 0.0, 1.0)  # the cut dies out gently toward the minimum slope
    fade = fade * fade * (3.0 - 2.0 * fade)
    d = depth_m * np.power(np.maximum(A, 1.0) / A_REF, 0.35) * np.sqrt(np.maximum(slope, 0.0) / S_REF) * fade
    return np.minimum(d, max_depth)


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------
def _down(a: np.ndarray, f: int) -> np.ndarray:
    if f <= 1:
        return a.astype(np.float64)
    ny, nx = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:ny, :nx].astype(np.float64).reshape(ny // f, f, nx // f, f).mean(axis=(1, 3))


def _up(a: np.ndarray, f: int, shape: tuple[int, int]) -> np.ndarray:
    if f <= 1:
        return a
    z = np.maximum(ndimage.zoom(ndimage.gaussian_filter(a, 0.5), f, order=3, mode="nearest"), 0.0)  # cubic, so a coarse cut is smooth on the fine grid
    out = np.zeros(shape, dtype=np.float64)
    ny, nx = min(shape[0], z.shape[0]), min(shape[1], z.shape[1])
    out[:ny, :nx] = z[:ny, :nx]
    if ny < shape[0]:
        out[ny:, :nx] = z[ny - 1:ny, :nx]
    if nx < shape[1]:
        out[:, nx:] = out[:, nx - 1:nx]
    return out


def apply(ground: np.ndarray, sea: float, density: np.ndarray, depth_m: np.ndarray, excluded: np.ndarray, mpp: float, p: dict) -> tuple[np.ndarray, dict]:
    """Cut the gullies into `ground` (float32 (res, res)); density / depth_m are per-cell maps (0 = no gullies); `excluded` is a boolean map of cells that
    must not change. Returns (new ground, info)."""
    t0 = time.perf_counter()
    cell_m = float(p["cell_m"])
    f = max(1, int(round(cell_m / mpp)))
    cell = f * mpp
    Zc = _down(ground, f)
    ny, nx = Zc.shape
    dens = _down(density, f)
    dep = _down(depth_m, f)
    ex = _down(excluded.astype(np.float32), f) > 0.3
    weight = np.where(ex, 0.0, 1.0)
    land = Zc > sea + 0.5
    weight = weight * land * (dens > 0.01)
    fixed = ~land
    fixed[0, :] = fixed[-1, :] = True
    fixed[:, 0] = fixed[:, -1] = True
    Zorig = Zc.copy()
    branching = float(p.get("branching", GULLY_DEFAULTS["branching"]))
    expo = 1.0 + EXPO_MAX * (1.0 - branching)  # 8 behaves like single-direction routing, 1 spreads the water wide
    jit = jitter(Zc.shape) if branching > 0 else None
    gy, gx = np.gradient(Zorig, cell)
    sm = math.tan(math.radians(float(p["min_slope_deg"])))
    gate = np.clip((np.hypot(gx, gy) - sm) / max(0.3 * sm, 1e-4), 0.0, 1.0)  # nothing is cut on ground flatter than min_slope_deg: a V's walls stop at the foot
    gate = gate * gate * (3.0 - 2.0 * gate)
    weight = weight * gate
    rounds = int(p["rounds"])
    tanw = math.tan(math.radians(float(p["wall_deg"])))
    n_chan = 0
    order_last = recv_last = chan_last = None
    for _ in range(rounds):
        Zr = Zc if jit is None else Zc + jit * (JIT_AMP * branching * cell * np.hypot(*np.gradient(Zorig, cell)))  # a fraction of the height step between cells
        W = fill_pits(Zr, fixed)
        recv, slope = route(W, cell)
        area, order = accumulate(W, recv)
        if jit is not None:
            area = accumulate_mfd(W, cell, expo)
        chan = channels(area, slope, dens, cell, float(p["min_slope_deg"]), weight)
        if jit is not None and chan.any():
            flat = np.ascontiguousarray(chan.ravel())
            _run("downstream", _downstream_py, order, recv, flat, np.ascontiguousarray((weight > 0.02).ravel()))
            chan = flat.reshape(chan.shape)
        if not chan.any():
            order_last, recv_last, chan_last = order, recv, chan
            break
        d = incision_depth(area, slope, dep, cell, float(p["max_depth_m"]), float(p["min_slope_deg"])) * weight / rounds
        D = np.where(chan, d, 0.0)
        _run("spread", _spread_py, D, cell * tanw, cell * math.sqrt(2.0) * tanw)
        cut = np.maximum(D - (W - Zr), 0.0) * weight
        Zc = Zc - cut
        n_chan = int(chan.sum())
        order_last, recv_last, chan_last = order, recv, chan
    delta_c = Zorig - Zc
    info: dict = {"cell_m": cell, "channel_cells": n_chan, "rounds": rounds}
    if chan_last is not None and chan_last.any():
        st = strahler(order_last, recv_last, chan_last)
        info["strahler_max"] = int(st.max())
        info["channel_length_m"] = round(float(chan_last.sum()) * cell, 0)
        info["strahler_cells"] = [int((st == k).sum()) for k in range(1, int(st.max()) + 1)]
    else:
        info["strahler_max"] = 0
        info["channel_length_m"] = 0.0
    info["max_cut_m"] = round(float(delta_c.max()), 2) if delta_c.size else 0.0
    out = ground.astype(np.float64)
    if info["max_cut_m"] > 0:
        du = _up(delta_c, f, ground.shape)
        out = out - du * (~excluded)
    info["seconds"] = round(time.perf_counter() - t0, 3)
    info["numba"] = numba_active()
    return out.astype(np.float32), info
