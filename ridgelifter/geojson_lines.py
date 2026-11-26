"""How imported GeoJSON lines are joined into one network (5.8a item 96).

Only the places where roads really meet become junctions: the ENDS of a line, and the points where two different lines cross or touch. Neighbouring vertices along ONE line are never merged, however
close they lie (a densely drawn road keeps its shape). `snap_tolerance_m` is how near an end or a crossing must be to count as joined. `simplify_m` then thins each line with Douglas-Peucker, always
keeping the line's ends and every junction.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Point
from shapely.strtree import STRtree


def _insert(line: np.ndarray, extra: list[tuple[float, float]]) -> np.ndarray:
    """The line with each extra point put in along it (at the place where it lies closest), in order along the line."""
    if not extra:
        return line
    ls = LineString(line)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    new = sorted((ls.project(Point(p)), p) for p in extra)
    out, k = [], 0
    for i in range(len(line)):
        while k < len(new) and new[k][0] < cum[i] - 1e-9:
            out.append(new[k][1])
            k += 1
        out.append(tuple(line[i]))
    out.extend(p for _d, p in new[k:])
    return np.asarray(out, dtype=float)


def _points_of(g) -> list[tuple[float, float]]:
    if g.is_empty:
        return []
    if isinstance(g, Point):
        return [(g.x, g.y)]
    if isinstance(g, MultiPoint) or hasattr(g, "geoms"):
        return [p for sub in g.geoms for p in _points_of(sub)]
    return []  # a shared stretch of line: its ends are found as vertices


def add_meeting_points(lines: list[np.ndarray], snap: float) -> list[np.ndarray]:
    """Put a vertex into each line where another line crosses it or where another line's END touches it within `snap` (and no vertex is already there)."""
    geoms = [LineString(a) for a in lines]
    tree = STRtree(geoms)
    extra: list[list[tuple[float, float]]] = [[] for _ in lines]
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(snap)):
            j = int(j)
            if j <= i:
                continue
            for p in _points_of(g.intersection(geoms[j])):  # a crossing
                extra[i].append(p)
                extra[j].append(p)
            for a, b in ((i, j), (j, i)):  # an end of a that comes up to the side of b
                for e in (lines[a][0], lines[a][-1]):
                    pe = Point(e)
                    if geoms[b].distance(pe) <= snap:
                        d = geoms[b].project(pe)
                        extra[b].append((geoms[b].interpolate(d).x, geoms[b].interpolate(d).y))
    out = []
    for a, ex in zip(lines, extra):
        tree_a = cKDTree(a)
        ex = [p for p in ex if tree_a.query(p)[0] > 1e-6]  # not where a vertex already is
        out.append(_insert(a, ex))
    return out


def _dp_keep(pts: np.ndarray, tol: float, keep: np.ndarray) -> np.ndarray:
    """Douglas-Peucker on one line, never dropping a vertex marked in `keep`."""
    n = len(pts)
    kept = keep.copy()
    kept[0] = kept[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = pts[b] - pts[a]
        ln = float(np.hypot(*seg))
        mid = pts[a + 1:b] - pts[a]
        d = np.hypot(*mid.T) if ln == 0 else np.abs(seg[0] * mid[:, 1] - seg[1] * mid[:, 0]) / ln
        forced = np.nonzero(kept[a + 1:b])[0]
        if forced.size:
            k = a + 1 + int(forced[0])  # split at a vertex that must stay
        elif d.max() > tol:
            k = a + 1 + int(np.argmax(d))
            kept[k] = True
        else:
            continue
        stack.append((a, k))
        stack.append((k, b))
    return kept


def join(lines: list[list[list[float]]], snap: float, simplify_m: float = 0.0) -> tuple[list[dict], list[list[str]]]:
    """(nodes [{id, x, y}], the node ids along each line). A line whose ends and vertices all fall into one node comes back as a sequence of fewer than two ids."""
    arrs = [np.asarray(ln, dtype=float) for ln in lines]
    if snap > 0:
        arrs = add_meeting_points(arrs, snap)
    pts = np.concatenate(arrs)
    owner = np.concatenate([[i] * len(a) for i, a in enumerate(arrs)])
    start = np.cumsum([0] + [len(a) for a in arrs])
    is_end = np.zeros(len(pts), dtype=bool)
    is_end[start[:-1]] = True
    is_end[start[1:] - 1] = True
    parent = list(range(len(pts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if snap > 0 and len(pts) > 1:
        for i, j in cKDTree(pts).query_pairs(snap):
            if owner[i] != owner[j] or (is_end[i] and is_end[j]):  # never two neighbouring vertices of one line; the two ends of one line may close a loop
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[max(ri, rj)] = min(ri, rj)
    grp = np.array([find(i) for i in range(len(pts))])
    size = np.bincount(grp, minlength=len(pts))
    junction = size[grp] > 1
    survive = np.ones(len(pts), dtype=bool)
    if simplify_m > 0:
        for a, b in zip(start[:-1], start[1:]):
            survive[a:b] = _dp_keep(pts[a:b], simplify_m, junction[a:b] | is_end[a:b])
    members_of: dict[int, list[int]] = {}
    for k in range(len(pts)):
        if survive[k]:
            members_of.setdefault(int(grp[k]), []).append(k)
    ids: dict[int, str] = {}
    nodes: list[dict] = []
    seqs: list[list[str]] = []
    for li, (a, b) in enumerate(zip(start[:-1], start[1:])):
        seq: list[str] = []
        for k in range(a, b):
            if not survive[k]:
                continue
            g = int(grp[k])
            if g not in ids:
                cen = pts[members_of[g]].mean(axis=0)
                ids[g] = f"n{len(nodes) + 1}"
                nodes.append({"id": ids[g], "x": float(cen[0]), "y": float(cen[1])})
            if not seq or seq[-1] != ids[g]:
                seq.append(ids[g])
        seqs.append(seq)
    return nodes, seqs
