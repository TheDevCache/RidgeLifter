"""Which profile each edge of a shape has, and whether it is a cliff (moved out of compose.py in v6.2 R2 so seams, network, diagnostics and the tools no longer import compose for it)."""

from __future__ import annotations

import numpy as np


def _edge_groups(edges_cfg: dict, n_edges: int, extra: list[tuple[list[int], dict]] | None = None):
    """(profiles, group_of_edge[n_edges]): group 0 is the default profile."""
    groups = [edges_cfg["default"]]
    gmap = np.zeros(max(n_edges, 1), dtype=np.int64)

    def gid(p: dict) -> int:
        for i, g in enumerate(groups):
            if g == p:
                return i
        groups.append(p)
        return len(groups) - 1

    for ov in list(edges_cfg.get("overrides", [])) + [{"edges": e, "profile": p} for e, p in (extra or [])]:
        k = gid(ov["profile"])
        ids = ov["edges"] or list(range(n_edges))
        for e in ids:
            if 0 <= e < len(gmap):
                gmap[e] = k
    return groups, gmap


_STEEP_PROFILES = ("cliff",)


def _is_cliff_edge(edges_cfg: dict, i: int, n: int) -> bool:
    """v5 4.1: an edge whose profile is a cliff is steep on purpose and is never blended."""
    groups, gmap = _edge_groups(edges_cfg, n)
    return groups[int(gmap[min(i, len(gmap) - 1)])].get("type") in _STEEP_PROFILES
