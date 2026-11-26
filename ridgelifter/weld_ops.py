"""Plain field paths for update_item, and welding vertices of different layers: merge, unmerge, zip, list."""

from __future__ import annotations

import re
import numpy as np
from ridgelifter import vertices as V
from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project
from ridgelifter.registry import pick as _pick
from ridgelifter.toolkit import _locked, _ok


_TOK = re.compile(r"^(\w+)(?:\[([^\]]+)\])?$")


def _parse(path: str) -> list[tuple[str, str | None]]:
    out = []
    for part in path.split("."):
        m = _TOK.match(part.strip())
        if not m:
            raise ModelError(f"bad path segment {part!r}; paths look like 'nodes[n12].width_m' or 'vertices[v7].top_m' or 'fill.rise_m'")
        out.append((m.group(1), m.group(2)))
    return out


def apply_path(p: Project, lay: dict, path: str, value) -> None:
    toks = _parse(path)
    cur = lay
    for name, key in toks[:-1]:
        if not isinstance(cur, dict) or name not in cur:
            raise ModelError(f"{lay['name']!r} has no field {name!r} here; fields: {sorted(cur) if isinstance(cur, dict) else cur}")
        cur = cur[name]
        if key is not None:
            cur = _pick(cur, key, name)
    name, key = toks[-1]
    if not isinstance(cur, dict) or (name not in cur and name != "unset"):
        raise ModelError(f"no field {name!r} to set here; fields: {sorted(cur) if isinstance(cur, dict) else cur}. (A plain field path changes a field that exists; the elements of an item list are changed with a path like 'nodes[n12].width_m' or 'nodes[n12]' and a dict.)")
    if key is not None:
        seq = cur[name]
        el = _pick(seq, key, name)
        seq[seq.index(el)] = value
    else:
        cur[name] = value


def _vref(p: Project, v) -> tuple[dict, int]:
    """{'layer': name|id, 'vertex': id|index} or 'Layer name:v7' -> (layer, index)."""
    if isinstance(v, str):
        if ":" not in v:
            raise ModelError("a vertex reference is {'layer': ..., 'vertex': ...} or 'Layer:v7'")
        ln, vr = v.rsplit(":", 1)
        v = {"layer": ln, "vertex": vr}
    lay = p.layer(v["layer"])
    if not V.has_vertices(lay):
        raise ModelError(f"{lay['name']!r} has no drawn vertices to merge")
    return lay, V.index_of(lay, v["vertex"])


def merge_vertices(eng: Engine, vertices: list, reason: str | None = None) -> dict:
    """Merge two or more vertices on DIFFERENT layers into one shared point. vertices: [{"layer": "North mesa", "vertex": "v3"}, ...] or ["North mesa:v3", ...] (vertex id or index). They move to their mean position; from then on moving any of them (update_item on a vertex, dragging in the editor) moves all of them, and when two zones both use vertex heights they share the height too. Closes gaps between hand-drawn zones. unmerge_vertices separates them again."""

    def fn(p: Project) -> dict:
        refs = [_vref(p, v) for v in vertices]
        if len(refs) < 2:
            raise ModelError("merge needs at least two vertices")
        if len({id(r[0]) for r in refs}) < len(refs):
            raise ModelError("merge joins vertices of different layers; a shape cannot be merged with itself")
        for lay, _ in refs:
            _locked(lay)
        pts = np.array([lay["shape"]["points"][i] for lay, i in refs])
        mean = [float(pts[:, 0].mean()), float(pts[:, 1].mean())]
        # join an existing weld when any member already belongs to one (merge is transitive)
        wids = {V.weld_of(p, lay["id"], lay["shape"]["vids"][i]) for lay, i in refs} - {None}
        ws = V.welds(p)
        wid = sorted(wids)[0] if wids else V.new_weld_id(p)
        mem = ws.setdefault(wid, [])
        for other in sorted(wids)[1:]:
            mem.extend(m for m in ws.pop(other) if m not in mem)
        for lay, i in refs:
            m = [lay["id"], lay["shape"]["vids"][i]]
            if m not in mem:
                mem.append(m)
        tops = [lay["shape"]["vtops"][i] for lay, i in refs if lay["shape"].get("vtops") is not None and lay["shape"]["vtops"][i] is not None]
        mean_top = float(np.mean(tops)) if tops else None
        for lay, j in V.members(p, wid):
            lay["shape"]["points"][j] = list(mean)
            if mean_top is not None and lay["shape"].get("vtops") is not None:
                lay["shape"]["vtops"][j] = mean_top
        return {"weld": wid, "members": len(mem), "position_m": [round(mean[0], 2), round(mean[1], 2)]}

    return _ok(eng.edit("merge_vertices", reason, fn))


def unmerge_vertices(eng: Engine, weld: str | None = None, vertex: dict | str | None = None, reason: str | None = None) -> dict:
    """Separate a merge: give the weld id (from merge_vertices or list_welds) or one member vertex ({'layer', 'vertex'} or 'Layer:v3'). The vertices stay where they are, now independent."""

    def fn(p: Project) -> dict:
        wid = weld
        if wid is None:
            if vertex is None:
                raise ModelError("give weld=<id> or vertex=<a member>")
            lay, i = _vref(p, vertex)
            wid = V.weld_of(p, lay["id"], lay["shape"]["vids"][i])
            if wid is None:
                raise ModelError(f"vertex {vertex!r} is not merged with anything")
        ws = p.meta.get("welds", {})
        if wid not in ws:
            raise ModelError(f"no weld {wid!r}; list_welds shows them")
        n = len(ws.pop(wid))
        if not ws:
            p.meta.pop("welds", None)
        return {"weld": wid, "separated": n}

    return _ok(eng.edit("unmerge_vertices", reason, fn))


def list_welds(eng: Engine) -> list[dict]:
    """Every merge in the document: its id and its member vertices (layer name, vertex id, index, position in metres)."""
    p = eng.project
    out = []
    for wid, mem in p.meta.get("welds", {}).items():
        rows = []
        for lay, i in V.members(p, wid):
            rows.append({"layer": lay["name"], "vertex": lay["shape"]["vids"][i], "index": i, "position_m": [round(c, 2) for c in lay["shape"]["points"][i]]})
        out.append({"weld": wid, "members": rows})
    return out


def _chain(lay: dict, edges: list[int]) -> list[int]:
    """The vertex indices along a run of consecutive edges (edge e runs from vertex e to e+1)."""
    n = len(lay["shape"]["points"])
    es = sorted(set(int(e) % n for e in edges))
    if not es:
        raise ModelError("give at least one edge")
    # find the start of the run (cyclic)
    start = next((e for e in es if (e - 1) % n not in es), es[0])
    run = [start]
    while (run[-1] + 1) % n in es and len(run) < len(es):
        run.append((run[-1] + 1) % n)
    if len(run) != len(es):
        raise ModelError("the edges must be consecutive (one unbroken run along the outline)")
    return [e for e in run] + [(run[-1] + 1) % n]


def zip_edges(eng: Engine, layer_a: str, edges_a: list[int], layer_b: str, edges_b: list[int], reason: str | None = None) -> dict:
    """Close a gap along two hand-drawn borders. edges_a / edges_b: a run of consecutive edge numbers on each layer (edge e runs from vertex e to e+1). The two runs' end vertices are merged (matched by nearest), the vertices of B are moved onto A's line, vertices are added to each run where the other has one, and every pair is merged, so the two borders coincide along their whole length and stay together when either is edited. Undo restores both layers."""

    def fn(p: Project) -> dict:
        A, B = p.layer(layer_a), p.layer(layer_b)
        for lay in (A, B):
            _locked(lay)
            if not V.has_vertices(lay):
                raise ModelError(f"{lay['name']!r} has no drawn vertices")
        if A is B:
            raise ModelError("zip joins two different layers")
        from shapely.geometry import LineString, Point

        ca, cb = _chain(A, edges_a), _chain(B, edges_b)
        pa = [A["shape"]["points"][i] for i in ca]
        pb = [B["shape"]["points"][i] for i in cb]
        if np.hypot(pa[0][0] - pb[0][0], pa[0][1] - pb[0][1]) + np.hypot(pa[-1][0] - pb[-1][0], pa[-1][1] - pb[-1][1]) > np.hypot(pa[0][0] - pb[-1][0], pa[0][1] - pb[-1][1]) + np.hypot(pa[-1][0] - pb[0][0], pa[-1][1] - pb[0][1]):
            cb = list(reversed(cb))  # the run on B goes the other way round
        a_ids = [A["shape"]["vids"][i] for i in ca]
        b_ids = [B["shape"]["vids"][i] for i in cb]
        pairs: list[tuple[str, str]] = [(a_ids[0], b_ids[0]), (a_ids[-1], b_ids[-1])]

        def weld_pair(av: str, bv: str) -> None:
            ia, ib = A["shape"]["vids"].index(av), B["shape"]["vids"].index(bv)
            ws = V.welds(p)
            wid = V.weld_of(p, A["id"], av) or V.weld_of(p, B["id"], bv) or V.new_weld_id(p)
            mem = ws.setdefault(wid, [])
            for m in ([A["id"], av], [B["id"], bv]):
                if m not in mem:
                    mem.append(m)
            return

        # 1. ends: both go to their mean
        for av, bv in pairs:
            ia, ib = A["shape"]["vids"].index(av), B["shape"]["vids"].index(bv)
            pa_, pb_ = A["shape"]["points"][ia], B["shape"]["points"][ib]
            mid = [(pa_[0] + pb_[0]) / 2, (pa_[1] + pb_[1]) / 2]
            A["shape"]["points"][ia], B["shape"]["points"][ib] = list(mid), list(mid)
            weld_pair(av, bv)
        # 2. interior vertices of B onto A's line, with a twin inserted into A
        def line_of(lay, ids):
            return LineString([lay["shape"]["points"][lay["shape"]["vids"].index(v)] for v in ids])

        added = 0
        la = line_of(A, a_ids)
        for bv in b_ids[1:-1]:
            ib = B["shape"]["vids"].index(bv)
            q = la.interpolate(la.project(Point(B["shape"]["points"][ib])))
            B["shape"]["points"][ib] = [q.x, q.y]
            # insert the twin into A after the A vertex whose segment holds q
            ids_now = [v for v in A["shape"]["vids"] if v in a_ids or v in [t for t in a_ids]]
            seg = 0
            run_pts = [A["shape"]["points"][A["shape"]["vids"].index(v)] for v in a_ids]
            for k in range(len(run_pts) - 1):
                if LineString([run_pts[k], run_pts[k + 1]]).distance(q) < 1e-6:
                    seg = k
                    break
            twin = V.insert_raw(A, A["shape"]["vids"].index(a_ids[seg]), [q.x, q.y])
            a_ids.insert(seg + 1, twin)
            weld_pair(twin, bv)
            added += 1
        # 3. original interior vertices of A that B does not have yet: twin into B
        lb = line_of(B, b_ids)
        for av in list(a_ids[1:-1]):
            if V.weld_of(p, A["id"], av) is not None:
                continue
            ia = A["shape"]["vids"].index(av)
            pt = A["shape"]["points"][ia]
            run_pts = [B["shape"]["points"][B["shape"]["vids"].index(v)] for v in b_ids]
            seg = 0
            best = 1e18
            for k in range(len(run_pts) - 1):
                d = LineString([run_pts[k], run_pts[k + 1]]).distance(Point(pt))
                if d < best:
                    best, seg = d, k
            twin = V.insert_raw(B, B["shape"]["vids"].index(b_ids[seg]), list(pt))
            b_ids.insert(seg + 1, twin)
            weld_pair(av, twin)
            added += 1
        # the merged vertices share one height when both layers use vertex heights
        for wid in {V.weld_of(p, A["id"], v) for v in a_ids} - {None}:
            mem = V.members(p, wid)
            tops = [lay["shape"]["vtops"][i] for lay, i in mem if lay["shape"].get("vtops") is not None and lay["shape"]["vtops"][i] is not None]
            if tops:
                for lay, i in mem:
                    if lay["shape"].get("vtops") is not None:
                        lay["shape"]["vtops"][i] = float(np.mean(tops))
        return {"zipped_vertices": len(a_ids), "vertices_added": added}

    return _ok(eng.edit("zip_edges", reason, fn))
