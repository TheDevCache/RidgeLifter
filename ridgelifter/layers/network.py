"""Networks (5.3.1f 3): rivers, canyons and paths as a graph of nodes and links that cuts into the surface.

A river's WATER SURFACE is graded downhill from source to mouth (a cumulative minimum along every link, in flow order,
with a least fall per metre; pins and 'even' grading as set); a confluence takes the lower surface; where the surface had to
be cut far below the terrain to keep flowing that is reported (W_RIVER_UPHILL_FORCED), and a river that cannot reach water
is an error (W_RIVER_NO_WATER), never a silent flood. The ground is cut as a cross-section measured from the waterline
(network_apply.py, section.py): channel, bank, approach. A canyon adds a valley floor and walls on top. A path holds a grade
by cut and fill. The result is a height window (cut into the ground below this layer) plus the river's water level per cell,
which the water stage turns into water. The finishing stage re-carves the channel after noise and erosion.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ridgelifter.kernel import LayerResult
from ridgelifter.geom import Grid
from ridgelifter.curves import apply_meander
import ridgelifter.layers.section as SEC
from ridgelifter.layers.network_apply import apply, apply_pools  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.layers.network_data import NetData
from ridgelifter.model import Project


# ---------------------------------------------------------------------------
# Graph and geometry
# ---------------------------------------------------------------------------


def _node_val(layer: dict, node: dict, key: str):
    v = node.get(key)
    return layer["defaults"][key] if v is None else v


def _tangents(layer: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per node: (previous point, next point) used for the Catmull-Rom tangents of the links meeting there."""
    pos = {n["id"]: np.array([n["x"], n["y"]], dtype=np.float64) for n in layer["nodes"]}
    prev: dict[str, list] = {i: [] for i in pos}
    nxt: dict[str, list] = {i: [] for i in pos}
    for a, b in layer["links"]:
        nxt[a].append(pos[b])
        prev[b].append(pos[a])
    out = {}
    for i, p in pos.items():
        pv = np.mean(prev[i], axis=0) if prev[i] else p
        nx = np.mean(nxt[i], axis=0) if nxt[i] else p
        out[i] = (pv, nx)
    return out


def _hermite(p0, p1, m0, m1, n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def link_polyline(layer: dict, a: str, b: str, step: float, tang: dict, meander: bool = True) -> np.ndarray:
    """The centreline of one link: straight, or (smooth) a Hermite spline through the nodes; with a meander set on its upstream node (or the layer's defaults) a deterministic sideways swing is laid on it (v7.2 E2)."""
    pos = {n["id"]: np.array([n["x"], n["y"]], dtype=np.float64) for n in layer["nodes"]}
    pa, pb = pos[a], pos[b]
    pl = _base_polyline(layer, pa, pb, a, b, step, tang)
    if meander:
        m = _meander_of(layer, a)
        if m is not None and m["amplitude_m"] > 0:
            pl, _info = apply_meander(pl, m, _half_width(layer, a), f"{a}>{b}")
    return pl


def _meander_of(layer: dict, a: str):
    """The meander of the link leaving node `a`: the node's own, else the layer default's (None = straight)."""
    node = next((n for n in layer["nodes"] if n["id"] == a), None)
    if node is not None and node.get("meander") is not None:
        return node["meander"]
    return (layer.get("defaults") or {}).get("meander")


def _half_width(layer: dict, a: str) -> float:
    """Half the channel (a path: the way) at node `a`, for keeping a meander from folding over itself."""
    node = next((n for n in layer["nodes"] if n["id"] == a), None) or {}
    df = layer.get("defaults") or {}
    key = "width_m" if layer.get("kind") == "path" else "channel_width_m"
    v = node.get(key)
    return float(df.get(key, 10.0) if v is None else v) / 2.0


def _base_polyline(layer: dict, pa: np.ndarray, pb: np.ndarray, a: str, b: str, step: float, tang: dict) -> np.ndarray:
    L = float(np.hypot(*(pb - pa)))
    n = int(min(max(math.ceil(L / step), 2) + 1, 6000))
    if not layer["smooth"] or L < 1e-6:
        t = np.linspace(0.0, 1.0, n)[:, None]
        return pa * (1 - t) + pb * t
    prev_a, _ = tang[a]
    _, next_b = tang[b]
    m0 = (pb - prev_a) * 0.5
    m1 = (next_b - pa) * 0.5
    # keep the tangents from overshooting short links
    for m in (m0, m1):
        ml = float(np.hypot(*m))
        if ml > 1.2 * L:
            m *= 1.2 * L / ml
    return _hermite(pa, pb, m0, m1, n)


def _bilinear(H: np.ndarray, grid: Grid, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    rr = (grid.extent - y) / grid.mpp
    cc = x / grid.mpp
    return ndimage.map_coordinates(H, [rr, cc], order=1, mode="nearest").astype(np.float64)


# ---------------------------------------------------------------------------
# Building the sampled network
# ---------------------------------------------------------------------------


SEC_NUMERIC = ("wall_deg", "bank_width_m", "bank_height_m", "approach_width_m", "approach_fade_m")  # each per side (_l, _r)


def _pick(layer: dict, node: dict, key: str, side: str = ""):
    """A setting of a node for one side: the node's side value, the node's shared value, the layer default's side value, the default."""
    for src in (node, layer["defaults"]):
        for k in ((key + side, key) if side else (key,)):
            v = src.get(k)
            if v is not None:
                return v
    return None


def _along(layer: dict, na: dict, nb: dict, key: str, side: str, u: np.ndarray) -> np.ndarray:
    """A number along a link, blended from node to node. A node with no value (approach_deg: none) takes the other end's; neither: NaN."""
    a, b = _pick(layer, na, key, side), _pick(layer, nb, key, side)
    if a is None and b is None:
        return np.full(len(u), np.nan)
    a = b if a is None else a
    b = a if b is None else b
    return float(a) * (1 - u) + float(b) * u


def _nearer(layer: dict, na: dict, nb: dict, key: str, side: str, u: np.ndarray, names: tuple | None = None) -> np.ndarray:
    """A name or flag along a link: the nearer node's (as a code into `names` when given)."""
    a, b = _pick(layer, na, key, side), _pick(layer, nb, key, side)
    if names is not None:
        a, b = names.index(a), names.index(b)
    return np.where(u < 0.5, a, b)


def tangent_and_bend(pl: np.ndarray, along: np.ndarray, hw: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit tangent and signed bend (+ turning left, - right; 1 = a tight bend: a radius of about 6 half widths or less) at each sample of one link."""
    n = len(pl)
    if n < 3 or along[-1] < 1e-6:
        return np.ones(n), np.zeros(n), np.zeros(n)
    s = along + np.arange(n) * 1e-9
    dx, dy = np.gradient(pl[:, 0], s), np.gradient(pl[:, 1], s)
    nrm = np.where(np.hypot(dx, dy) < 1e-12, 1.0, np.hypot(dx, dy))
    tx, ty = dx / nrm, dy / nrm
    kappa = np.gradient(np.unwrap(np.arctan2(ty, tx)), s)
    win = int(max(3, round(6.0 * float(np.mean(hw)) / step)))
    kappa = ndimage.uniform_filter1d(kappa, win, mode="nearest")
    return tx, ty, np.clip(6.0 * hw * kappa, -1.0, 1.0)


def _section_samples(layer: dict, na: dict, nb: dict, u: np.ndarray, n: int) -> dict:
    """The river cross-section settings at the samples of one link, per side."""
    out: dict = {}
    for side in ("_l", "_r"):
        for key in (*SEC_NUMERIC, "approach_deg"):
            out[key + side] = _along(layer, na, nb, key, side, u)
        out["bank_shape" + side] = _nearer(layer, na, nb, "bank_shape", side, u, SEC.BANK_SHAPES)
        out["approach_shape" + side] = _nearer(layer, na, nb, "approach_shape", side, u, SEC.APPROACH_SHAPES)
        out["levee" + side] = _nearer(layer, na, nb, "levee", side, u).astype(bool)
    ta, tb = _pick(layer, na, "thalweg"), _pick(layer, nb, "thalweg")
    out["thal_auto"] = np.where(u < 0.5, ta == "auto", tb == "auto")
    out["thal"] = (0.0 if ta == "auto" else float(ta)) * (1 - u) + (0.0 if tb == "auto" else float(tb)) * u
    out["bank_auto"] = _nearer(layer, na, nb, "bank_auto", "", u).astype(float)
    reach = np.zeros(n)
    for side in ("_l", "_r"):
        app = np.where(np.isnan(out["approach_deg" + side]), out["approach_width_m" + side], SEC.APPROACH_DEG_MAX_M)
        wall = np.tan(np.radians(np.clip(out["wall_deg" + side], 20.0, 89.0)))
        reach = np.maximum(reach, out["bank_width_m" + side] * 1.8 + out["bank_height_m" + side] * 1.4 / wall + app + out["approach_fade_m" + side])
    out["reach"] = reach
    shelf = 0.5 * (out["bank_height_m_l"] * (out["bank_width_m_l"] > 0) + out["bank_height_m_r"] * (out["bank_width_m_r"] > 0))
    out["rise"] = np.maximum(shelf, 0.5)  # how far below the ground at the centreline the graded water surface starts out (before pins and grading)
    return out


def build(project: Project, layer: dict, k: int, H_before: np.ndarray, results: list[LayerResult], grid: Grid) -> NetData:
    kind = layer["kind"]
    path = kind == "path"
    sea = project.world["sea_level_m"]
    step = float(max(grid.mpp * 0.5, 4.0))
    nodes = {n["id"]: n for n in layer["nodes"]}
    tang = _tangents(layer)
    links = layer["links"]
    cols = {k_: [] for k_ in ("X", "Y", "link", "along", "hw", "dch", "bank", "prof", "vd", "vhw", "vwall", "tx", "ty", "bend", "wset")}
    secs: list[dict] = []
    link_rec = []
    pos = 0
    wkey = "width_m" if path else "channel_width_m"
    for li, (a, b) in enumerate(links):
        pl = link_polyline(layer, a, b, step, tang)
        seg = np.hypot(*np.diff(pl, axis=0).T)
        along = np.concatenate([[0.0], np.cumsum(seg)])
        u = along / max(along[-1], 1e-9)
        na, nb = nodes[a], nodes[b]
        lerp = lambda key: _pick(layer, na, key) * (1 - u) + _pick(layer, nb, key) * u  # noqa: E731
        hw = np.maximum(lerp(wkey) / 2.0, 0.75 * grid.mpp)
        cols["X"].append(pl[:, 0]); cols["Y"].append(pl[:, 1])
        cols["link"].append(np.full(len(pl), li)); cols["along"].append(along)
        cols["hw"].append(hw)
        cols["wset"].append(lerp(wkey))  # the width as set (hw is held to at least 1.5 pixels for the drawing)
        tx, ty, bend = tangent_and_bend(pl, along, hw, step)
        cols["tx"].append(tx); cols["ty"].append(ty); cols["bend"].append(bend)
        if path:
            cols["dch"].append(np.zeros(len(pl)))
            cols["bank"].append(lerp("bank_width_m"))
            cols["prof"].append(np.zeros(len(pl), dtype=int))
            cols["vd"].append(np.zeros(len(pl))); cols["vhw"].append(np.zeros(len(pl))); cols["vwall"].append(np.zeros(len(pl)))
        else:
            sec = _section_samples(layer, na, nb, u, len(pl))
            secs.append(sec)
            cols["dch"].append(lerp("depth_m"))
            cols["bank"].append(np.maximum(sec["bank_width_m_l"], sec["bank_width_m_r"]))
            cols["prof"].append(_nearer(layer, na, nb, "shape", "", u, SEC.CHANNEL_SHAPES))
            cols["vd"].append(lerp("valley_depth_m"))
            cols["vhw"].append(np.full(len(pl), layer["defaults"]["valley_width_m"] / 2.0))
            wall = layer["defaults"]["valley_wall_m"]
            cols["vwall"].append(lerp("valley_depth_m") * 0.8 if wall is None else np.full(len(pl), wall))
        link_rec.append((a, b, pos, pos + len(pl) - 1))
        pos += len(pl)
    if not links:
        z = np.zeros(0)
        return NetData(kind, z, z, z.astype(int), z, z, z, z, z, z, z.astype(int), z, z, z, {"layer": layer["name"]})
    cat = {k_: np.concatenate(v) for k_, v in cols.items()}
    T = _bilinear(H_before, grid, cat["X"], cat["Y"])
    nd = NetData(kind, cat["X"], cat["Y"], cat["link"].astype(int), cat["along"], T.copy(), T, cat["hw"], cat["dch"], cat["bank"], cat["prof"].astype(int),
                 cat["vd"] if kind == "canyon" else np.zeros_like(T), np.maximum(cat["vhw"], cat["hw"] + cat["bank"]), cat["vwall"],
                 params={"layer": layer["name"], "kind": kind, "valley_profile": layer["defaults"].get("valley_profile"), "mode": layer["defaults"].get("mode"),
                         "max_grade": layer["defaults"].get("max_grade"), "sea": sea, "min_fall": layer["min_fall"]},
                 links=link_rec, tx=cat["tx"], ty=cat["ty"], bend=cat["bend"], width_set=cat["wset"])
    if not path:
        nd.sec = {k_: np.concatenate([s_[k_] for s_ in secs]) for k_ in secs[0]}
    if path:
        _grade_path(nd, layer, grid, project)
    else:
        _river_beds(project, layer, k, results, nd, grid, nodes)
    return nd


# ---------------------------------------------------------------------------
# Paths: hold a grade by cut and fill
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Evaluation hook for the stack
# ---------------------------------------------------------------------------


def eval_network(project: Project, layer: dict, k: int, H_before: np.ndarray, results: list[LayerResult], grid: Grid, seed: int) -> LayerResult:
    res = grid.resolution
    info: dict = {"rule": "cut" if layer["kind"] != "path" else layer["defaults"]["mode"], "kind": layer["kind"]}
    if not layer["links"]:
        info["problem"] = "no links yet: add nodes and connect them"
        return LayerResult(layer["id"], layer["name"], "network", H_before, None, info=info)
    nd = build(project, layer, k, H_before, results, grid)
    # extensions over a cliff: terrain under them is read now, then the whole thing is re-run once with them included
    pend = nd.params.pop("_ext_pending", None)
    if pend:
        _apply_extensions(nd, layer, pend, H_before, grid)
    if nd.n == 0:
        info["problem"] = "no samples"
        return LayerResult(layer["id"], layer["name"], "network", H_before, None, info=info)
    R = nd.reach_m() + 2 * grid.mpp
    c0 = max(int(np.floor((nd.X.min() - R) / grid.mpp)), 0)
    c1 = min(int(np.ceil((nd.X.max() + R) / grid.mpp)) + 1, res)
    r0 = max(int(np.floor((grid.extent - (nd.Y.max() + R)) / grid.mpp)), 0)
    r1 = min(int(np.ceil((grid.extent - (nd.Y.min() - R)) / grid.mpp)) + 1, res)
    if c1 <= c0 or r1 <= r0:
        info["problem"] = "the network is outside the map"
        return LayerResult(layer["id"], layer["name"], "network", H_before, None, info=info)
    X = grid.xs(c0, c1)[None, :]
    Y = grid.ys(r0, r1)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    Hb = H_before[r0:r1, c0:c1]
    new, level, cut, core = apply(nd, Xg, Yg, Hb, grid)
    if nd.pools:
        apply_pools(nd, Xg, Yg, new, level)
    H = H_before.copy()
    H[r0:r1, c0:c1] = new
    nd.params["window"] = (r0, r1, c0, c1)
    info.update(_summary(nd, layer))
    extras = {"level": level, "cut": cut, "core": core}
    alpha = cut.astype(np.float32)
    return LayerResult(layer["id"], layer["name"], "network", H, None, (r0, r1, c0, c1), cut.copy(), alpha, new, info, extras=extras, data={"net": nd})


def _apply_extensions(nd: NetData, layer: dict, exts: list[dict], H_before: np.ndarray, grid: Grid) -> None:
    """Append the over-the-cliff samples to the NetData (the water surface follows the terrain down the face, never rising)."""
    fall = nd.params["min_fall"]
    new: dict[str, list] = {k_: [] for k_ in ("X", "Y", "link", "along", "water", "T", "tx", "ty")}
    same: dict[str, list] = {k_: [] for k_ in ("hw", "dch", "bank", "prof", "valley_depth", "valley_hw", "valley_wall", "bend")}
    same_sec: dict[str, list] = {k_: [] for k_ in nd.sec}
    for e in exts:
        li = e["li"]
        s1 = nd.links[li][3]
        n = max(int(e["length"] / max(grid.mpp * 0.5, 4.0)), 3)
        d = np.linspace(0.0, e["length"], n + 1)[1:]
        pts = np.array(e["from"])[None, :] + d[:, None] * np.array(e["normal"])[None, :]
        t = _bilinear(H_before, grid, pts[:, 0], pts[:, 1])
        raw = t - float(nd.sec["rise"][s1]) - float(nd.valley_depth[s1])
        c = np.minimum.accumulate(np.minimum(raw + fall * (nd.along[s1] + d), e["water0"] + fall * nd.along[s1])) - fall * (nd.along[s1] + d)
        for key, v in (("X", pts[:, 0]), ("Y", pts[:, 1]), ("link", np.full(len(d), li)), ("along", nd.along[s1] + d), ("water", c), ("T", t), ("tx", np.full(len(d), e["normal"][0])), ("ty", np.full(len(d), e["normal"][1]))):
            new[key].append(v)
        for key, lst in same.items():
            lst.append(np.full(len(d), float(getattr(nd, key)[s1]), dtype=getattr(nd, key).dtype))
        for key, lst in same_sec.items():
            lst.append(np.full(len(d), nd.sec[key][s1], dtype=nd.sec[key].dtype))
    if not new["X"]:
        return
    for key, lst in new.items():
        setattr(nd, key, np.concatenate([getattr(nd, key), *lst]))
    nd.link = nd.link.astype(int)
    for key, lst in same.items():
        setattr(nd, key, np.concatenate([getattr(nd, key), *lst]))
    nd.sec = {key: np.concatenate([nd.sec[key], *lst]) for key, lst in same_sec.items()}
    nd.bed = nd.water - nd.dch
    _find_waterfalls(nd, grid)


def _summary(nd: NetData, layer: dict) -> dict:
    out: dict = {"samples": nd.n, "length_m": round(float(sum(nd.along[nd.links[li][3]] for li in range(len(nd.links)))), 1)}
    if nd.kind != "path":
        out["water_start_m"] = round(float(nd.water[0]), 2)
        out["water_end_m"] = round(float(nd.water[-1]), 2)
        out["bed_start_m"] = round(float(nd.bed[0]), 2)
        out["bed_end_m"] = round(float(nd.bed[-1]), 2)
        if nd.mouths:
            out["mouths"] = [{k_: (round(v, 1) if isinstance(v, float) else v) for k_, v in m.items()} for m in nd.mouths]
        if nd.forced:
            out["forced_cuts"] = nd.forced
        if nd.waterfalls:
            out["waterfalls"] = [{k_: v for k_, v in w.items() if k_ not in ("foot_sample", "link", "top_sample")} for w in nd.waterfalls]
    else:
        out["steep_spots"] = nd.params.get("steep_spots", [])
    return out


# ---------------------------------------------------------------------------
# Helpers for the tools
# ---------------------------------------------------------------------------


def downhill_route(H: np.ndarray, grid: Grid, start: tuple[float, float], sea: float, max_cells: int = 160000, uphill_cost: float = 25.0) -> list[tuple[float, float]] | None:
    """A route from `start` to the nearest sea cell that prefers going downhill, crossing a small pit if it must.
    Returns world points (coarse, ~stride cells apart), or None if the sea is unreachable (a closed basin)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    res = H.shape[0]
    stride = max(1, int(math.ceil(math.sqrt(res * res / max_cells))))
    Hc = H[::stride, ::stride]
    n = Hc.shape[0]
    cs = grid.mpp * stride
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, w = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = idx[max(0, -dy):n - max(0, dy), max(0, -dx):n - max(0, dx)]
        b = idx[max(0, dy):, max(0, dx):] if dx >= 0 else idx[dy:, :n + dx]
        if dx < 0:
            a = idx[:n - dy, -dx:]
        ha = Hc.reshape(-1)[a.reshape(-1)]
        hb = Hc.reshape(-1)[b.reshape(-1)]
        dist = cs * math.hypot(dx, dy)
        rise_ab = np.maximum(hb - ha, 0.0)
        rise_ba = np.maximum(ha - hb, 0.0)
        rows += [a.reshape(-1), b.reshape(-1)]
        cols += [b.reshape(-1), a.reshape(-1)]
        w += [dist * (1.0 + uphill_cost * rise_ab / dist), dist * (1.0 + uphill_cost * rise_ba / dist)]
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tocsr()
    sr = int(np.clip(round((grid.extent - start[1]) / cs), 0, n - 1))
    sc = int(np.clip(round(start[0] / cs), 0, n - 1))
    dist, pred = dijkstra(g, directed=True, indices=sr * n + sc, return_predecessors=True)
    sea_cells = np.nonzero((Hc.reshape(-1) <= sea) & np.isfinite(dist))[0]
    if len(sea_cells) == 0:
        return None
    target = int(sea_cells[np.argmin(dist[sea_cells])])
    path = [target]
    while path[-1] != sr * n + sc:
        p = int(pred[path[-1]])
        if p < 0:
            return None
        path.append(p)
    path.reverse()
    pts = [(float((i % n) * cs), float(grid.extent - (i // n) * cs)) for i in path]
    return pts


def simplify_polyline(pts: list[tuple[float, float]], tol: float) -> list[tuple[float, float]]:
    from shapely.geometry import LineString

    if len(pts) < 3:
        return pts
    ls = LineString(pts).simplify(tol, preserve_topology=False)
    return [(float(x), float(y)) for x, y in ls.coords]


# --- registration (v6.2 R2) ---

from ridgelifter import inert as INERT
from ridgelifter.registry import LayerType, fld, register  # noqa: E402


def _evaluate(ctx, layer):
    return eval_network(ctx.project, layer, ctx.k, ctx.H_before, ctx.results, ctx.grid, ctx.seed)


# --- validation and defaults (moved out of model.py in v6.2 R2) ---

from ridgelifter.layers.network_beds import _apply_steps, _cliff_edge_near, _find_waterfalls, _grade_path, _other_river_water, _river_beds, _set_beds, _topo_order  # noqa: F401  (moved there to keep this file short; re-exported)
from ridgelifter.layers.network_norm import _NODE_KEYS, _normalise_net_defaults, _normalise_network, network_defaults  # noqa: F401  (moved there to keep this file short; re-exported)


def _defaults() -> dict:
    return {
                "kind": "river",
                "nodes": [],
                "links": [],
                "routes": [],
                "defaults": network_defaults("river"),
                "smooth": True,
                "min_fall": 0.0008,
                "max_cut_m": 15.0,
                "grade": "natural",
                "snap_tolerance_m": 120.0,
                "partition_boundary": False,
                "keep_out_m": 0.0,
                "surface": None,
            }


FIELDS = {
    "kind": fld("what the network is", values={"river": "water flowing downhill to the sea or a lake, cut into the ground", "canyon": "a steep-walled valley without water", "path": "a way: a road or track, cut and filled to a grade (path_modes)"}),
    "nodes": fld("[{'id': 'n1', 'x': m, 'y': m, 'width_m': null, ...}]; null = inherit `defaults`"),
    "links": fld("[['n1', 'n2']]: direction is the flow (rivers) or the walking order (paths)"),
    "routes": fld("[{'id': 'r1', 'name': 'Main Street', 'nodes': ['n1', 'n2', ...]}]: named roads along the nodes in order (a route may run through junctions). A chain with no route is named chain-<first node>. The name appears in warnings, layer_profile and the line exports"),
    "defaults": fld("the width, depth and bank settings that a node without its own inherits; see schema network.defaults"),
    "smooth": fld("round the polyline with a spline"),
    "min_fall": fld("rivers: least fall of the water surface per metre of length (keeps water moving)"),
    "max_cut_m": fld("rivers: a water surface forced further than this below the terrain raises W_RIVER_UPHILL_FORCED", units='m'),
    "grade": fld("rivers: how the water surface falls between pinned nodes", values={"natural": "the water surface follows the ground, kept falling by min_fall", "even": "the water surface falls evenly with distance between nodes that pin it (water_m)"}),
    "snap_tolerance_m": fld("a node this close to another or to the coast snaps onto it, metres", units='m'),
    "partition_boundary": fld("the centreline also cuts the island into partition cells"),
    "keep_out_m": fld("ridge flanks do not rise within this distance of the centreline (a hanging valley kept clear of the mountains)", units='m'),
    "surface": fld("paint this surface along the channel (paths: sand, rock...)"),
}


def _normalise(d: dict, layer: dict) -> None:
    """Validate and complete `d` in place (`layer` is what the caller passed in, before defaults)."""
    _normalise_network(d)


from ridgelifter.layers.network_items import GRAPH as _GRAPH, ITEMS as _ITEMS  # noqa: E402

register(LayerType("network", _evaluate, defaults=_defaults, fields=FIELDS, inert=INERT.network, normalise=_normalise, items=_ITEMS, graph=_GRAPH, tools=('river', 'canyon', 'path'), creates=('river', 'canyon', 'path'), group='Water and ways'))
