"""v6.1: the dune crest generator. It writes an EDITABLE crest network (nodes and links, `generated: true`) for a Dunes layer's footprint.

  1. Crest lines are contours of a phase field that advances one step per crest spacing downwind (the spacing grows with the size gradient s from spacing_start_m to
     spacing_full_m), warped by world-seeded noise (`sinuosity`).
  2. A gap noise breaks crests apart: often where s is small, rarely where it is large (a high `supply` shifts the balance toward fewer breaks).
  3. Short isolated crests get their ends bent downwind into horns (`horn`).
  4. LINKING: a free crest end that comes within reach of another crest is joined to it (a junction node is added on a generated crest; a node of an edited crest is
     joined as it is, so edited crests stay byte-identical). The reach is (0.8 + 1.5 * link_ratio) spacings, along a connector no more than 70 degrees off the end's direction.
  5. Heights per node from s, world-seeded variation, highest at junctions, tapered at free ends, capped by max_height_ratio times the local spacing.
  6. The FOREDUNE: when the field grows from the shore, one long crest at foredune_m inland, taller than its neighbours.
  7. Deterministic: nothing but hashes of the world seed, the layer id and the settings.

Pure numpy; the marching-squares tracer is written here (no matplotlib / skimage needed). The generator takes the dunes.Ctx the layer evaluation built (the window, the footprint
weight, the size gradient and wind fields), so it sees exactly what the evaluator sees."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ridgelifter.lattice import noise_at
from ridgelifter.layers.dunes_polish import cap_heights, resample, vary_chains  # noqa: F401  (resample is used by the tests as DG.resample)
from ridgelifter.lattice import _u01

CS_M = 20.0  # the phase grid's cell
MAX_LINK_ANGLE_DEG = 70.0  # a connector may leave an end at most this far off the end's own direction
MIN_LEN_SP = 0.8  # a traced piece shorter than this many spacings is dropped


# ---------------------------------------------------------------------------
# Marching squares
# ---------------------------------------------------------------------------


def trace_contours(f: np.ndarray, level: float, cell_ok: np.ndarray | None = None) -> list[np.ndarray]:
    """The `level` contour of the 2-D array f as polylines of fractional (row, col) points. Only cells whose entry in `cell_ok` (shape (nr - 1, nc - 1)) is true are used, so a
    contour breaks where the mask does. Open lines come first, then closed loops (the first point repeated at the end)."""
    a = f - level
    nr, nc = f.shape
    if nr < 2 or nc < 2:
        return []
    pos = a > 0.0
    tl, tr, bl, br = pos[:-1, :-1], pos[:-1, 1:], pos[1:, :-1], pos[1:, 1:]
    mixed = ~((tl == tr) & (tl == bl) & (tl == br))
    if cell_ok is not None:
        mixed &= cell_ok
    adj: dict[tuple, list[tuple]] = {}

    def link(e1: tuple, e2: tuple) -> None:
        adj.setdefault(e1, []).append(e2)
        adj.setdefault(e2, []).append(e1)

    for i, j in zip(*np.nonzero(mixed)):
        i, j = int(i), int(j)
        top, right, bottom, left = ("h", i, j), ("v", i, j + 1), ("h", i + 1, j), ("v", i, j)
        cross = []
        if tl[i, j] != tr[i, j]:
            cross.append(top)
        if tr[i, j] != br[i, j]:
            cross.append(right)
        if bl[i, j] != br[i, j]:
            cross.append(bottom)
        if tl[i, j] != bl[i, j]:
            cross.append(left)
        if len(cross) == 2:
            link(cross[0], cross[1])
        elif len(cross) == 4:
            centre = 0.25 * (a[i, j] + a[i, j + 1] + a[i + 1, j] + a[i + 1, j + 1]) > 0.0
            if bool(tl[i, j]) == bool(br[i, j]):  # tl and br on one side, tr and bl on the other
                if bool(tl[i, j]) == centre:
                    link(top, right)
                    link(bottom, left)
                else:
                    link(top, left)
                    link(bottom, right)
            else:
                if bool(tr[i, j]) == centre:
                    link(top, left)
                    link(bottom, right)
                else:
                    link(top, right)
                    link(bottom, left)

    def pt(e: tuple) -> tuple[float, float]:
        k, i, j = e
        if k == "h":
            t = a[i, j] / (a[i, j] - a[i, j + 1])
            return float(i), float(j + t)
        t = a[i, j] / (a[i, j] - a[i + 1, j])
        return float(i + t), float(j)

    seen: set[tuple] = set()
    out: list[np.ndarray] = []
    for start in sorted(e for e, nb in adj.items() if len(nb) == 1):
        if start in seen:
            continue
        run, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            run.append(cur)
        out.append(np.array([pt(e) for e in run]))
    for start in sorted(adj):
        if start in seen:
            continue
        run, cur, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = [n for n in adj[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            run.append(cur)
        run.append(start)
        out.append(np.array([pt(e) for e in run]))
    return out


def _length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(p, axis=0).T).sum()) if len(p) > 1 else 0.0


# ---------------------------------------------------------------------------
# The generator
# ---------------------------------------------------------------------------


def _sample(a: np.ndarray, x0: float, y0: float, dx: float, x: np.ndarray, y: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Bilinear sample of a window array (row 0 at world y0, column 0 at world x0, cell dx) at world points; outside the array -> fill."""
    r = (y0 - y) / dx
    c = (x - x0) / dx
    return ndimage.map_coordinates(a, [r, c], order=1, mode="constant", cval=fill)


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
    return v / n


def generate_nodes(c, layer: dict, settings: dict | None = None, keep_nodes: list | None = None, keep_links: list | None = None) -> tuple[list[dict], list[list[str]], dict]:
    """Generate crest nodes for the layer inside its footprint. `c` is the dunes.Ctx. `keep_nodes` / `keep_links` are the user's crests that stay: generated crests are cut where they
    come near them and are linked to their nodes. Returns (new nodes, new links, report). Every new node has generated True; a new link may join a new node to a kept node."""
    g = dict(layer["generator"])
    if settings:
        g.update(settings)
    keep_nodes = list(keep_nodes or [])
    keep_links = [list(lk) for lk in (keep_links or [])]
    seed = int(c.seed) * 31 + int(g.get("seed_offset", 0)) * 7919 + 17
    F = c.F
    sp0, sp1 = float(g["spacing_start_m"]), float(g["spacing_full_m"])
    h0, h1 = layer["height_m"]
    supply = float(layer["supply"])

    rep: dict = {"crests": 0, "free_ends_linked": 0, "horns": 0, "foredune_m": None, "dropped_short": 0}
    live = c.w > 0.5
    if not live.any():
        return [], [], {**rep, "note": "the footprint is empty"}

    wv, pv, U, Pp, cs, phase, ok_pt, cell_ok, fore, ext = _phase_field(c, layer, g, seed, live, sp0, sp1, supply)
    keep_poly = _polylines_of(keep_nodes, keep_links)
    chains = _trace_chains(phase, ok_pt, cell_ok, U, Pp, cs, wv, pv, keep_poly, sp0, sp1, F, rep)
    n_traced = len(chains)

    def sp_here(x: float, y: float) -> float:
        return float(sp0 + (sp1 - sp0) * np.clip(F.at(F.s, np.array([x]), np.array([y]))[0], 0.0, 1.0))

    chains = vary_chains(chains, g, seed, sp_here, wv)  # C3: split long crests, mix the shapes
    rep["pieces"] = len(chains) - n_traced

    nodes: list[dict] = []
    links: list[list[str]] = []
    used = {n["id"] for n in keep_nodes}
    counter = [0]

    def new_id() -> str:
        while True:
            counter[0] += 1
            nid = f"g{counter[0]}"
            if nid not in used:
                used.add(nid)
                return nid

    chain_ids: list[list[str]] = []
    for ch in chains:
        ids = []
        for p in ch:
            nid = new_id()
            nodes.append({"id": nid, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "generated": True})
            ids.append(nid)
        for a_, b_ in zip(ids[:-1], ids[1:]):
            links.append([a_, b_])
        chain_ids.append(ids)
    by_id = {n["id"]: n for n in nodes}

    # --- linking -----------------------------------------------------------------------------------------------------------------------------------
    reach_k = (0.8 + 1.5 * float(g["link_ratio"])) * min(1.0, 1.4 * supply)  # a low supply leaves its crests isolated
    cos_max = math.cos(math.radians(MAX_LINK_ANGLE_DEG))
    junction_ids: set[str] = set()

    def sp_at(x: float, y: float) -> float:
        return float(sp0 + (sp1 - sp0) * np.clip(F.at(F.s, np.array([x]), np.array([y]))[0], 0.0, 1.0))

    cands = None
    ends = []
    for ci, ids in enumerate(chain_ids):
        ends.append((ci, 0))
        ends.append((ci, 1))
    for ci, which in ends:
        ids = chain_ids[ci]
        if len(ids) < 2:
            continue
        e_id = ids[0] if which == 0 else ids[-1]
        n_id = ids[1] if which == 0 else ids[-2]
        if sum(1 for lk in links if e_id in lk) != 1:
            continue  # this end already took a link (or became a junction)
        e = np.array([by_id[e_id]["x"], by_id[e_id]["y"]])
        sp = sp_at(*e)
        t = _end_dir([by_id[i] for i in (ids if which == 1 else ids[::-1])], 0.6 * sp)
        reach = reach_k * sp
        if cands is None:
            cands = _link_candidates(chain_ids, by_id, keep_nodes)
        P_, tags_, own_ = cands
        v = P_ - e
        dd = np.hypot(v[:, 0], v[:, 1])
        ok = (own_ != ci) & (dd > 1e-6) & (dd <= reach)
        ok[ok] = ((v[ok] / dd[ok, None]) @ t) >= cos_max
        best = None
        if ok.any():
            k_ = int(np.argmin(np.where(ok, dd, np.inf)))
            best = (P_[k_], tags_[k_])
        if best is None:
            continue
        q, tag = best
        if tag[0] == "kept":
            tgt = tag[1]
        else:
            _, tci, j, tt = tag
            tids = chain_ids[tci]
            if tt < 0.25 or j == len(tids) - 1:
                tgt = tids[j]
            elif tt > 0.75 and j + 1 < len(tids):
                tgt = tids[j + 1]
            else:  # a new junction node in the middle of a generated link
                a_id, b_id = tids[j], tids[j + 1]
                nid = new_id()
                nodes.append({"id": nid, "x": round(float(q[0]), 2), "y": round(float(q[1]), 2), "generated": True})
                by_id[nid] = nodes[-1]
                links[:] = [lk for lk in links if set(lk) != {a_id, b_id}]
                links.append([a_id, nid])
                links.append([nid, b_id])
                tids.insert(j + 1, nid)
                cands = None  # the chains changed: the candidate points are rebuilt
                tgt = nid
        links.append([e_id, tgt])
        junction_ids.add(tgt)
        rep["free_ends_linked"] += 1

    _add_horns(g, F, chain_ids, links, nodes, by_id, new_id, sp_at, rep)

    _set_heights(nodes, links, layer, F, seed, h0, h1, sp_at)

    if fore:
        _add_foredune(c, layer, g, F, ext, keep_poly, sp0, h0, h1, seed, sp_at, new_id, nodes, links, by_id, rep)

    rep["heights_lowered"] = cap_heights(nodes, links, float(layer["max_height_ratio"]), [np.array([[n["x"], n["y"]] for n in keep_nodes])] if keep_nodes else None)  # C5
    rep["crests"] = len(chain_ids) + rep.get("foredune_pieces", 0)
    rep["nodes"] = len(nodes)
    rep["junctions"] = len(junction_ids)
    return nodes, links, rep


def _phase_field(c, layer: dict, g: dict, seed: int, live: np.ndarray, sp0: float, sp1: float, supply: float):
    """The crest phase over the whole map in the wind frame (u along the wind, p across), with the places crests may not run (breaks, defects, the foredune band).
    Returns (wind unit vector, across unit vector, U, P axes, cell size, phase, ok per point, ok per cell, foredune wanted, map extent)."""
    mpp, F = c.mpp, c.F
    x0, y0 = float(c.xs[0]), float(c.ys[0])
    # mean wind over the footprint
    rr, cc = np.nonzero(live[:: max(1, live.shape[0] // 60), :: max(1, live.shape[1] // 60)])
    sx, sy = max(1, live.shape[0] // 60), max(1, live.shape[1] // 60)
    px, py = x0 + cc * sy * mpp, y0 - rr * sx * mpp
    wx, wy = F.wind_at(px, py)
    wv = np.array([float(wx.mean()), float(wy.mean())])
    if np.hypot(*wv) < 1e-6:
        wv = np.array([1.0, 0.0])
    wv = wv / np.hypot(*wv)
    pv = np.array([-wv[1], wv[0]])

    # the phase grid covers the whole map in the wind frame (u along the wind, p across), so the crests do not move when the footprint is redrawn
    ext = c.grid.extent
    corners = np.array([[0, 0], [ext, 0], [0, ext], [ext, ext]], dtype=float)
    cu, cp = corners @ wv, corners @ pv
    u_lo, u_hi, p_lo, p_hi = float(cu.min()), float(cu.max()), float(cp.min()), float(cp.max())
    cs = max(CS_M, mpp)
    nu, npp = int((u_hi - u_lo) / cs) + 2, int((p_hi - p_lo) / cs) + 2
    U = u_lo + np.arange(nu) * cs
    Pp = p_lo + np.arange(npp) * cs
    UU, PP = np.meshgrid(U, Pp)  # (npp, nu)
    X = UU * wv[0] + PP * pv[0]
    Y = UU * wv[1] + PP * pv[1]
    s_g = np.clip(F.at(F.s, X, Y).astype(np.float64), 0.0, 1.0)
    sp_g = sp0 + (sp1 - sp0) * s_g
    phase = np.cumsum(cs / sp_g, axis=1) - cs / sp_g[:, :1]
    phase = phase + float(g["sinuosity"]) * 2.4 * noise_at(X, Y, seed + 1, max(1.5 * sp1, 300.0))
    off = float(np.random.default_rng(seed).random())
    phase = phase + off

    # defects: crests do not all run the whole way. Pairs of opposite phase dislocations (a crest tip at each, the cut between them held dead) make terminations and bifurcations,
    # the places where a crest comes up against its neighbour and the linking step joins them into Y-junctions
    dead = np.zeros(phase.shape, dtype=bool)
    Dc = 3.2 * sp0
    if float(g.get("defects", 1.0)) > 0.0:
        gx0, gx1 = int(math.floor(float(X.min()) / Dc)) - 1, int(math.floor(float(X.max()) / Dc)) + 1
        gy0, gy1 = int(math.floor(float(Y.min()) / Dc)) - 1, int(math.floor(float(Y.max()) / Dc)) + 1
        IX, IY = np.meshgrid(np.arange(gx0, gx1 + 1), np.arange(gy0, gy1 + 1))
        IX, IY = IX.ravel(), IY.ravel()
        cx = (IX + 0.15 + 0.7 * _u01(IX, IY, seed, 0, 11)) * Dc
        cy = (IY + 0.15 + 0.7 * _u01(IX, IY, seed, 0, 12)) * Dc
        sd = np.clip(F.at(F.s, cx, cy).astype(np.float64), 0.0, 1.0)
        spd = sp0 + (sp1 - sp0) * sd
        keepd = (_u01(IX, IY, seed, 0, 13) < np.clip(1.0 * (sp0 / spd) ** 2 * float(g.get("defects", 1.0)), 0.04, 0.95)) & (_sample(c.w, x0, y0, mpp, cx, cy) > 0.5)
        for xd, yd, spl, sgn in zip(cx[keepd], cy[keepd], spd[keepd], np.where(_u01(IX, IY, seed, 0, 14)[keepd] < 0.5, 1.0, -1.0)):
            ud, pd_ = xd * wv[0] + yd * wv[1], xd * pv[0] + yd * pv[1]
            half = 0.9 * spl  # the two cores sit this far either side of the point, along the wind
            for ucore, sg in ((ud - half, sgn), (ud + half, -sgn)):
                phase += sg * np.arctan2(PP - pd_, UU - ucore) / (2.0 * math.pi)
            band = (np.abs(PP - pd_) < 1.2 * cs) & (UU > ud - half) & (UU < ud + half)
            dead |= band
    w_g = _sample(c.w, x0, y0, mpp, X, Y)
    thin_g = _sample(c.thin, x0, y0, mpp, X, Y, 1.0)
    ok_pt = (w_g >= 0.5) & (thin_g >= 0.6)
    # breaks: a smooth gap noise against a threshold that rises where s is small and the supply low
    gapn = noise_at(X, Y, seed + 2, max(1.2 * 0.5 * (sp0 + sp1), 250.0))
    thr = -0.95 + 1.5 * (1.0 - supply) * (1.3 - s_g)
    ok_pt &= gapn >= thr
    ok_pt &= ~dead

    fore = bool(g["foredune"]) and layer["grow_from"] == "shore" and F.have_coast and float(g["foredune_m"]) > 0.0
    if fore:
        dist_g = F.at(F.dist, X, Y)
        ok_pt &= dist_g >= float(g["foredune_m"]) + 0.5 * sp0
    cell_ok = ok_pt[:-1, :-1] & ok_pt[1:, :-1] & ok_pt[:-1, 1:] & ok_pt[1:, 1:]
    return wv, pv, U, Pp, cs, phase, ok_pt, cell_ok, fore, ext


def _trace_chains(phase: np.ndarray, ok_pt: np.ndarray, cell_ok: np.ndarray, U: np.ndarray, Pp: np.ndarray, cs: float, wv: np.ndarray, pv: np.ndarray, keep_poly: list, sp0: float, sp1: float, F, rep: dict) -> list[np.ndarray]:
    """Trace the whole-number phase contours into crest polylines, cut away from the kept crests, drop the short ones, resample."""
    pieces: list[np.ndarray] = []  # world polylines
    if cell_ok.any():
        lo, hi = float(phase[ok_pt].min()), float(phase[ok_pt].max())
        for k in range(int(math.floor(lo)) + 1, int(math.ceil(hi))):
            for ln in trace_contours(phase, float(k), cell_ok):
                if len(ln) < 2 or np.allclose(ln[0], ln[-1]):
                    continue
                xy = np.stack([U[0] + ln[:, 1] * cs, Pp[0] + ln[:, 0] * cs], 1)  # (u, p)
                pieces.append(np.stack([xy[:, 0] * wv[0] + xy[:, 1] * pv[0], xy[:, 0] * wv[1] + xy[:, 1] * pv[1]], 1))

    # cut away from the user's crests; drop what is too short; resample into nodes
    chains: list[np.ndarray] = []
    for pc in pieces:
        for sub in _cut_near(pc, keep_poly, 0.4 * sp0):
            sloc = float(sp0 + (sp1 - sp0) * np.clip(F.at(F.s, sub[:, 0].mean(keepdims=True), sub[:, 1].mean(keepdims=True))[0], 0.0, 1.0))
            if _length(sub) < max(MIN_LEN_SP * sloc, 80.0):
                rep["dropped_short"] += 1
                continue
            chains.append(resample(sub, max(0.3 * sloc, 40.0)))
    return chains


def _link_candidates(chain_ids: list[list[str]], by_id: dict, keep_nodes: list) -> tuple[np.ndarray, list[tuple], np.ndarray]:
    """Every point a free crest end may link to, about 20 m apart along the generated crests plus the kept nodes: (points (N, 2), a tag per point, the owner chain per point (-1 = a kept node))."""
    parts: list[np.ndarray] = []
    tags: list[tuple] = []
    owner: list[np.ndarray] = []
    for ci, ids in enumerate(chain_ids):
        if not ids:
            continue
        xy = np.array([[by_id[i]["x"], by_id[i]["y"]] for i in ids])
        if len(ids) > 1:
            seg = xy[1:] - xy[:-1]
            m = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]) / 20.0).astype(int))
            j = np.repeat(np.arange(len(seg)), m)
            t = (np.arange(len(j)) - np.repeat(np.cumsum(m) - m, m)) / m[j]
            parts.append(xy[:-1][j] + seg[j] * t[:, None])
            tags.extend(("gen", ci, int(jj), float(tt)) for jj, tt in zip(j, t))
            owner.append(np.full(len(j), ci, dtype=int))
        parts.append(xy[-1:])
        tags.append(("gen", ci, len(ids) - 1, 0.0))
        owner.append(np.array([ci], dtype=int))
    if keep_nodes:
        parts.append(np.array([[n["x"], n["y"]] for n in keep_nodes]))
        tags.extend(("kept", n["id"]) for n in keep_nodes)
        owner.append(np.full(len(keep_nodes), -1, dtype=int))
    return (np.concatenate(parts) if parts else np.zeros((0, 2))), tags, (np.concatenate(owner) if owner else np.zeros(0, dtype=int))


def _add_horns(g: dict, F, chain_ids: list[list[str]], links: list, nodes: list, by_id: dict, new_id, sp_at, rep: dict) -> None:
    """Horns on short, isolated crests: two nodes leaning downwind from each end."""
    deg: dict[str, int] = {}
    for a_, b_ in links:
        deg[a_] = deg.get(a_, 0) + 1
        deg[b_] = deg.get(b_, 0) + 1
    horn = float(g["horn"])
    if horn > 0.0:
        for ci, ids in enumerate(chain_ids):
            if len(ids) < 2 or any(deg.get(i, 0) != (1 if i in (ids[0], ids[-1]) else 2) for i in ids):
                continue
            pts = np.array([[by_id[i]["x"], by_id[i]["y"]] for i in ids])
            mid = pts[len(pts) // 2]
            s_mid = float(np.clip(F.at(F.s, np.array([mid[0]]), np.array([mid[1]]))[0], 0.0, 1.0))
            sp = sp_at(*mid)
            if _length(pts) > 6.0 * sp or s_mid > 0.6:
                continue
            for which in (0, 1):
                e_id = ids[0] if which == 0 else ids[-1]
                n_id = ids[1] if which == 0 else ids[-2]
                e = np.array([by_id[e_id]["x"], by_id[e_id]["y"]])
                t = _end_dir([by_id[i] for i in (ids if which == 1 else ids[::-1])], 0.6 * sp_at(*e))
                wl = np.array(F.wind_at(np.array([e[0]]), np.array([e[1]]))).ravel()
                L = horn * sp
                p1 = e + (t * 0.55 + wl * 0.45) * L
                p2 = p1 + (t * 0.15 + wl * 0.85) * L * 0.9
                prev = e_id
                for pp in (p1, p2):
                    nid = new_id()
                    nodes.append({"id": nid, "x": round(float(pp[0]), 2), "y": round(float(pp[1]), 2), "generated": True})
                    by_id[nid] = nodes[-1]
                    links.append([prev, nid])
                    prev = nid
                rep["horns"] += 1


def _set_heights(nodes: list, links: list, layer: dict, F, seed: int, h0: float, h1: float, sp_at) -> None:
    """Height of every generated node: from the supply field, a little noise, taller at junctions, shorter at free ends, capped by the spacing."""
    deg = {}
    for a_, b_ in links:
        deg[a_] = deg.get(a_, 0) + 1
        deg[b_] = deg.get(b_, 0) + 1
    if not nodes:
        return
    xq, yq = np.array([n["x"] for n in nodes]), np.array([n["y"] for n in nodes])
    s_n = np.clip(F.at(F.s, xq, yq), 0.0, 1.0)
    h = (h0 + (h1 - h0) * s_n) * (1.0 + 0.22 * noise_at(xq, yq, seed + 3, 350.0))
    d_n = np.array([deg.get(n["id"], 0) for n in nodes])
    h = np.where(d_n >= 3, h * 1.15, np.where(d_n == 1, h * 0.6, h))
    cap = float(layer["max_height_ratio"]) * np.array([sp_at(x, y) for x, y in zip(xq, yq)])
    for n, hv in zip(nodes, np.maximum(np.minimum(h, cap), 0.5)):
        n["height_m"] = round(float(hv), 2)


def _add_foredune(c, layer: dict, g: dict, F, ext: float, keep_poly: list, sp0: float, h0: float, h1: float, seed: int, sp_at, new_id, nodes: list, links: list, by_id: dict, rep: dict) -> None:
    """The foredune: a crest parallel to the shore at the set distance."""
    mpp = c.mpp
    x0, y0 = float(c.xs[0]), float(c.ys[0])
    cs_f = F.cs
    nr_f, nc_f = F.dist.shape
    Xf = (np.arange(nc_f) * cs_f)[None, :] + np.zeros((nr_f, 1))
    Yf = (ext - np.arange(nr_f) * cs_f)[:, None] + np.zeros((1, nc_f))
    okf = (_sample(c.w, x0, y0, mpp, Xf, Yf) >= 0.5) & (_sample(c.thin, x0, y0, mpp, Xf, Yf, 1.0) >= 0.6)
    okc = okf[:-1, :-1] & okf[1:, :-1] & okf[:-1, 1:] & okf[1:, 1:]
    best_lines = []
    for ln in trace_contours(F.dist.astype(np.float64), float(g["foredune_m"]), okc):
        wl_pts = np.stack([ln[:, 1] * cs_f, ext - ln[:, 0] * cs_f], 1)
        for sub in _cut_near(wl_pts, keep_poly, 0.4 * sp0):
            if _length(sub) >= 2.0 * sp0:
                best_lines.append(sub)
    for sub in best_lines:
        pts = resample(sub, max(0.3 * sp0, 40.0))
        ids = []
        for p in pts:
            nid = new_id()
            xq, yq = np.array([p[0]]), np.array([p[1]])
            s_n = float(np.clip(F.at(F.s, xq, yq)[0], 0.0, 1.0))
            h = (h0 + (h1 - h0) * s_n) * 1.35 * (1.0 + 0.12 * float(noise_at(xq, yq, seed + 4, 300.0)[0]))
            h = min(h, float(layer["max_height_ratio"]) * 1.2 * sp_at(float(p[0]), float(p[1])))
            nodes.append({"id": nid, "x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "generated": True, "height_m": round(max(h, 0.5), 2)})
            by_id[nid] = nodes[-1]
            ids.append(nid)
        for a_, b_ in zip(ids[:-1], ids[1:]):
            links.append([a_, b_])
        rep["foredune_m"] = float(g["foredune_m"])
        rep["foredune_pieces"] = rep.get("foredune_pieces", 0) + 1


def _end_dir(chain_nodes: list[dict], back_m: float) -> np.ndarray:
    """Unit direction a crest leaves its LAST node, measured over about back_m of the line before it (a single short last segment can point anywhere)."""
    e = np.array([chain_nodes[-1]["x"], chain_nodes[-1]["y"]])
    acc = 0.0
    prev = e
    for n in chain_nodes[-2::-1]:
        p = np.array([n["x"], n["y"]])
        acc += float(np.hypot(*(p - prev)))
        prev = p
        if acc >= back_m:
            break
    return _unit(e - prev)


def _polylines_of(nodes: list, links: list) -> list[np.ndarray]:
    """Each link as a 2-point polyline (for distance tests against the user's crests)."""
    by = {n["id"]: n for n in nodes}
    return [np.array([[by[a]["x"], by[a]["y"]], [by[b]["x"], by[b]["y"]]], dtype=float) for a, b in links if a in by and b in by]


def _cut_near(pc: np.ndarray, polys: list[np.ndarray], dist: float) -> list[np.ndarray]:
    """Split the polyline where it comes within `dist` of any of `polys` (segments). No polys -> the polyline whole."""
    if not polys:
        return [pc]
    dense = resample(pc, 10.0)
    near = np.zeros(len(dense), dtype=bool)
    for sg in polys:
        a, b = sg[0], sg[1]
        ab = b - a
        L2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((dense - a) @ ab) / L2, 0.0, 1.0)
        d = np.hypot(*(dense - (a + t[:, None] * ab)).T)
        near |= d < dist
    out, cur = [], []
    for p, nr_ in zip(dense, near):
        if nr_:
            if len(cur) >= 2:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) >= 2:
        out.append(np.array(cur))
    return out
