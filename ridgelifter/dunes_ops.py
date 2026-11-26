"""The dune crest network of a Dunes layer (v6.1; moved here from tools_dunes.py in v7 C, the design notes): `generate(kind="dune_crests")` and `sample(at="crest_profile")` call these.

A crest node belongs to a crest (a run of nodes between forks and ends). Editing a crest -- moving, adding or deleting one of its nodes, changing a height -- hands it to you: its nodes lose
`generated`, and Regenerate (keeping your edits) leaves it alone."""
from __future__ import annotations

import numpy as np

from ridgelifter.engine import Engine
from ridgelifter.model import ModelError, Project
from ridgelifter.toolkit import _locked, _ok
from ridgelifter.compose import Grid, _seed_for
from ridgelifter.model import normalise_layer
import ridgelifter.layers.dunes as D
import ridgelifter.layers.dunes_gen as DG


def generate_crests(eng: Engine, layer: str, settings: dict | None = None, keep_edited: bool = True, mode: str = "replace", reason: str | None = None) -> dict:
    """Fill a Dunes layer's footprint with a crest network: contour lines of a phase field that advances one crest spacing downwind (spacing_start_m 200 -> spacing_full_m 700 with the size gradient), warped by `sinuosity`, broken by gaps (more where the sand is thin / the supply low), with crescent horns on short isolated crests, crests joined into Y-junction networks where they come near each other (link_ratio), heights from the size gradient (highest at junctions, capped by max_height_ratio of the spacing), and a taller foredune parallel to the shore when the field grows from the shore. `settings` overrides the layer's generator settings (and is stored). keep_edited=true replaces only the crests marked generated (crests you drew or edited stay, byte for byte, and the new ones link to them); false replaces every crest. mode="gaps" (v7 C4) keeps EVERY crest there is, drawn or generated, and adds crests only where there are none: nothing is re-rolled. Deterministic: the same layer, settings and ground give the same crests. One history entry."""

    p0 = eng.project
    lay0 = p0.layer(layer)
    if lay0["type"] != "dunes":
        raise ModelError(f"{lay0['name']!r} is not a Dunes layer (type {lay0['type']!r})")
    _locked(lay0)
    gen = dict(lay0["generator"])
    gen.update(settings or {})
    if mode not in ("replace", "gaps"):
        raise ModelError("mode must be 'replace' (new generated crests replace the old ones) or 'gaps' (add crests only where there are none)")
    probe = {**lay0, "generator": gen}

    probe = normalise_layer(probe)  # validates the settings before any work is done
    ev = eng.evaluation()
    k = p0.index_of(lay0["id"])
    below = ev.results[k - 1].H_after if k > 0 else np.full_like(ev.height, p0.world["sea_level_m"])
    w = p0.world
    grid = Grid(w["resolution"], w["metres_per_pixel"])
    c = D.prepare(p0, probe, below, grid, _seed_for(p0, lay0), list(ev.results[:k]))
    if isinstance(c, str):
        raise ModelError(c)
    keep_all = mode == "gaps"  # fill gaps: every crest stays
    kept_nodes = list(probe["nodes"]) if keep_all else [n for n in probe["nodes"] if not n.get("generated")] if keep_edited else []
    kept_ids = {n["id"] for n in kept_nodes}
    kept_links = [lk for lk in probe["links"] if lk[0] in kept_ids and lk[1] in kept_ids] if (keep_edited or keep_all) else []
    new_nodes, new_links, rep = DG.generate_nodes(c, probe, None, kept_nodes, kept_links)

    def fn(p: Project) -> dict:
        lay = p.layer(layer)
        lay["generator"] = probe["generator"]
        lay["nodes"] = [dict(n) for n in kept_nodes] + new_nodes
        lay["links"] = kept_links + new_links
        return {"generated": rep, "kept_nodes": len(kept_nodes), "total_nodes": len(lay["nodes"])}

    return _ok(eng.edit("generate_dune_crests", reason, fn))


def crest_profile(eng: Engine, layer: str, crest: str | None = None, samples: int = 200) -> dict:
    """The profile strip of a dune crest as data: along each crest (the run of nodes between forks and ends; `crest` = any node id on it, or null for all), the distance, the crest elevation the nodes ask for (sand surface + height), the sand surface under it (before the crests) and the ground beneath the sand, and the height after the layer. Metres above sea level."""

    p = eng.project
    lay = p.layer(layer)
    if lay["type"] != "dunes":
        raise ModelError(f"{lay['name']!r} is not a Dunes layer (type {lay['type']!r})")
    ev = eng.evaluation()
    k = p.index_of(lay["id"])
    below = ev.results[k - 1].H_after if k > 0 else np.full_like(ev.height, p.world["sea_level_m"])
    w = p.world
    grid = Grid(w["resolution"], w["metres_per_pixel"])
    c = D.prepare(p, lay, below, grid, _seed_for(p, lay), list(ev.results[:k]))
    if isinstance(c, str):
        raise ModelError(c)
    sea, mpp = c.sea, c.mpp
    after = ev.results[k].H_after
    nodes = {n["id"]: n for n in lay["nodes"]}
    out = []
    for ch in D.chains_of(lay):
        if len(ch) < 2 or (crest is not None and crest not in ch):
            continue
        pts = np.array([[nodes[i]["x"], nodes[i]["y"]] for i in ch], dtype=float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if cum[-1] <= 0:
            continue
        sv = np.linspace(0.0, cum[-1], max(int(samples), 2))
        x, y = np.interp(sv, cum, pts[:, 0]), np.interp(sv, cum, pts[:, 1])
        r = (c.ys[0] - y) / mpp
        cc = (x - c.xs[0]) / mpp
        from scipy import ndimage

        S = ndimage.map_coordinates(c.S, [r, cc], order=1, mode="nearest")
        Gd = ndimage.map_coordinates(c.Hb, [r, cc], order=1, mode="nearest")
        s_n = c.F.at(c.F.s, pts[:, 0], pts[:, 1])
        S_n = np.interp(cum, sv, S)
        hs = [D.node_values(lay, nodes[i], float(S_n[j]), float(s_n[j]), sea)["h"] for j, i in enumerate(ch)]
        h = np.interp(sv, cum, hs)
        ra = np.clip(np.rint((grid.extent - y) / mpp).astype(int), 0, w["resolution"] - 1)
        ca = np.clip(np.rint(x / mpp).astype(int), 0, w["resolution"] - 1)
        out.append({"nodes": ch, "distance_m": [round(float(v), 1) for v in sv], "crest_m": [round(float(v - sea), 1) for v in S + h], "sand_surface_m": [round(float(v - sea), 1) for v in S],
                    "ground_m": [round(float(v - sea), 1) for v in Gd], "after_m": [round(float(v - sea), 1) for v in after[ra, ca]], "height_above_sand_m": [round(float(v), 1) for v in h]})
    return {"crests": out}
