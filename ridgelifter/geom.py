"""Shapes: layer shape -> shapely geometry with per-edge ids, and their rasterisation.

Edge numbering (the numbers a user clicks and an agent passes to `set_edge_profile`):
exterior control edge i runs from control point i to point i+1 (wrapping); holes continue the
numbering after the exterior. A spline's dense segments inherit the id of their control edge.
Derived shapes inherit ids from their single parent by nearest edge; booleans use edge 0 only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union

from ridgelifter.model import ModelError, Project


@dataclass
class ResolvedShape:
    geom: Polygon | MultiPolygon | None
    # dense rings as (N+1, 2) closed coordinate arrays with an edge id per segment
    rings: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    n_edges: int = 0
    problem: str | None = None  # why geom is None, or a self-intersection note
    self_intersects: bool = False
    # cell shapes: per edge id, {"kind": "coast" | "line", "src": id, "neighbour": label | None}
    edge_info: list[dict] | None = None
    # cell shapes (5s B12): the cells that come before this one in the partition; a pixel centre exactly on a shared border belongs to the first
    lower_cells: list | None = None

    @property
    def empty(self) -> bool:
        return self.geom is None or self.geom.is_empty


# ---------------------------------------------------------------------------
# Splines
# ---------------------------------------------------------------------------


def catmull_rom_closed(pts: np.ndarray, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Centripetal Catmull-Rom through all control points, periodic. Returns (dense (M,2), segment_of_point (M,))."""
    n = len(pts)
    out, seg = [], []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-9) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-9) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-9) ** 0.5
        t = np.linspace(t1, t2, samples, endpoint=False)[:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        c = (t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2
        out.append(c)
        seg.extend([i] * samples)
    return np.vstack(out), np.array(seg, dtype=np.int64)


def _ring_dense(points: list, kind: str, samples: int) -> tuple[np.ndarray, np.ndarray]:
    """(closed dense ring (N+1, 2), edge id of each of its N segments, local to this ring)."""
    pts = np.asarray(points, dtype=np.float64)
    if kind == "spline" and len(pts) >= 3:
        dense, seg = catmull_rom_closed(pts, max(2, samples))
        ring = np.vstack([dense, dense[:1]])
        return ring, seg
    ring = np.vstack([pts, pts[:1]])
    return ring, np.arange(len(pts), dtype=np.int64)


# ---------------------------------------------------------------------------
# Resolving a layer's shape
# ---------------------------------------------------------------------------


_CELL_RESOLVER: list = []  # the partition module registers how a cell becomes a shape when it is imported (the partition needs this module, so this module cannot import it)


def register_cell_resolver(fn) -> None:
    _CELL_RESOLVER[:] = [fn]


def resolve_shape(project: Project, layer: dict, _seen: tuple[str, ...] = ()) -> ResolvedShape:
    sh = layer["shape"]
    if sh["kind"] in ("polygon", "spline"):
        return _resolve_explicit(sh)
    if sh["kind"] == "cell":
        if not _CELL_RESOLVER:
            raise ModelError("a cell shape needs the partition module: import ridgelifter.partition first")
        return _CELL_RESOLVER[0](project, sh)
    return _resolve_derived(project, layer, _seen)




def _resolve_explicit(sh: dict) -> ResolvedShape:
    pts = sh["points"]
    if len(pts) < 3:
        return ResolvedShape(None, problem=f"needs at least 3 points (has {len(pts)})")
    samples = sh.get("samples_per_segment", 12)
    rings: list[tuple[np.ndarray, np.ndarray]] = []
    ext, ext_seg = _ring_dense(pts, sh["kind"], samples)
    rings.append((ext, ext_seg))
    offset = len(pts)
    hole_polys = []
    for h in sh.get("holes", []):
        if len(h) < 3:
            continue
        ring, seg = _ring_dense(h, sh["kind"], samples)
        rings.append((ring, seg + offset))
        offset += len(h)
        hole_polys.append(ring)
    poly = Polygon(ext, [r for r in hole_polys])
    self_x = not poly.is_valid
    if self_x:
        fixed = poly.buffer(0)  # repair for rasterising; the diagnostic still reports it
        geom = fixed if not fixed.is_empty else None
    else:
        geom = poly
    return ResolvedShape(geom, rings, offset, problem="self-intersecting" if self_x else None, self_intersects=self_x)


def _nearest_edge_ids(seg_mids: np.ndarray, parent: ResolvedShape) -> np.ndarray:
    """For each query point, the control-edge id of the nearest parent segment."""
    best_d = np.full(len(seg_mids), np.inf)
    best_id = np.zeros(len(seg_mids), dtype=np.int64)
    for ring, ids in parent.rings:
        a, b = ring[:-1], ring[1:]
        ab = b - a
        denom = np.maximum((ab * ab).sum(axis=1), 1e-12)
        # (Q, S) distances; rings are small (hundreds of segments) so the dense form is fine
        ap = seg_mids[:, None, :] - a[None, :, :]
        t = np.clip((ap * ab[None]).sum(axis=2) / denom[None], 0.0, 1.0)
        proj = a[None] + ab[None] * t[:, :, None]
        d = np.hypot(*(seg_mids[:, None, :] - proj).transpose(2, 0, 1))
        k = d.argmin(axis=1)
        dk = d[np.arange(len(k)), k]
        better = dk < best_d
        best_d[better] = dk[better]
        best_id[better] = ids[k[better]]
    return best_id


def _resolve_derived(project: Project, layer: dict, seen: tuple[str, ...]) -> ResolvedShape:
    sh = layer["shape"]
    if layer["id"] in seen:
        return ResolvedShape(None, problem="derived shapes form a loop")
    parents = []
    for pid in sh["parents"]:
        try:
            pl = project.layer(pid)
        except ValueError:
            return ResolvedShape(None, problem=f"orphaned: parent layer {pid!r} no longer exists")
        r = resolve_shape(project, pl, seen + (layer["id"],))
        if r.empty:
            return ResolvedShape(None, problem=f"parent {pl['name']!r} has no usable shape ({r.problem})")
        parents.append(r)
    op = sh["op"]
    if op in ("inset", "offset", "scale") and len(parents) != 1:
        return ResolvedShape(None, problem=f"{op} takes exactly one parent")
    if op == "inset":
        geom = parents[0].geom.buffer(-abs(sh["distance_m"]), join_style="mitre", mitre_limit=3.0)
    elif op == "offset":
        geom = parents[0].geom.buffer(abs(sh["distance_m"]), join_style="mitre", mitre_limit=3.0)
    elif op == "scale":
        c = parents[0].geom.centroid
        geom = shapely.affinity.scale(parents[0].geom, sh["factor"], sh["factor"], origin=c)
    elif op == "union":
        geom = unary_union([p.geom for p in parents])
    elif op == "intersect":
        geom = parents[0].geom
        for p in parents[1:]:
            geom = geom.intersection(p.geom)
    else:  # subtract
        geom = parents[0].geom
        for p in parents[1:]:
            geom = geom.difference(p.geom)
    if geom.is_empty:
        return ResolvedShape(None, problem=f"the {op} of the parent shape(s) is empty")
    polys = list(geom.geoms) if isinstance(geom, MultiPolygon) else ([geom] if isinstance(geom, Polygon) else [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)])
    if not polys:
        return ResolvedShape(None, problem="the result has no area")
    rings = []
    n_ids = 0
    for poly in polys:
        for ring in [poly.exterior, *poly.interiors]:
            xy = np.asarray(ring.coords, dtype=np.float64)
            mids = 0.5 * (xy[:-1] + xy[1:])
            if len(parents) == 1:
                ids = _nearest_edge_ids(mids, parents[0])
            else:
                ids = np.zeros(len(mids), dtype=np.int64)
            rings.append((xy, ids))
            n_ids = max(n_ids, int(ids.max()) + 1 if len(ids) else 0)
    return ResolvedShape(geom, rings, n_ids)


# ---------------------------------------------------------------------------
# Rasterising onto the world grid
# ---------------------------------------------------------------------------


@dataclass
class Grid:
    resolution: int
    mpp: float

    @property
    def extent(self) -> float:
        return (self.resolution - 1) * self.mpp

    def xs(self, c0: int, c1: int) -> np.ndarray:
        return np.arange(c0, c1, dtype=np.float64) * self.mpp

    def ys(self, r0: int, r1: int) -> np.ndarray:
        return self.extent - np.arange(r0, r1, dtype=np.float64) * self.mpp

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """world metres -> (col, row) as floats."""
        return x / self.mpp, (self.extent - y) / self.mpp


@dataclass
class Window:
    """A rectangle of the world grid (may extend past it by the profile margin) plus the shape's rasters."""

    r0: int
    r1: int
    c0: int
    c1: int
    inside: np.ndarray  # bool (h, w)
    d_in: np.ndarray  # float32 metres, distance to the boundary for inside cells (0 outside)
    d_out: np.ndarray  # float32 metres, distance to the boundary for outside cells (0 inside)
    edge_id: np.ndarray  # int32 (h, w): control edge id of the nearest boundary pixel (-1 where unknown)

    @property
    def shape(self) -> tuple[int, int]:
        return self.inside.shape

    def world_slice(self, res: int) -> tuple[slice, slice, tuple[slice, slice]]:
        """(row slice, col slice) of the world grid, and the matching slices into this window."""
        gr0, gr1 = max(self.r0, 0), min(self.r1, res)
        gc0, gc1 = max(self.c0, 0), min(self.c1, res)
        return slice(gr0, gr1), slice(gc0, gc1), (slice(gr0 - self.r0, gr1 - self.r0), slice(gc0 - self.c0, gc1 - self.c0))


def _edt_to_false(mask: np.ndarray) -> np.ndarray:
    """Distance (cells) of each True cell to the nearest False cell; the outside of the array counts as False."""
    padded = np.pad(mask, 1, constant_values=False)
    return ndimage.distance_transform_edt(padded)[1:-1, 1:-1]


def rasterise(shape: ResolvedShape, grid: Grid, margin_m: float) -> Window | None:
    """Rasters of a shape over its bounding window (+ margin, clipped to the grid +- margin).

    Distances are exact to about half a cell; the nearest edge id comes from rasterising the
    edges and taking an EDT with indices ('Edge evaluation')."""
    if shape.empty:
        return None
    mpp = grid.mpp
    res = grid.resolution
    minx, miny, maxx, maxy = shape.geom.bounds
    mpx = int(np.ceil(margin_m / mpp)) + 2
    c_lo = int(np.floor(minx / mpp)) - mpx
    c_hi = int(np.ceil(maxx / mpp)) + mpx + 1
    r_lo = int(np.floor((grid.extent - maxy) / mpp)) - mpx
    r_hi = int(np.ceil((grid.extent - miny) / mpp)) + mpx + 1
    c0, c1 = max(c_lo, -mpx), min(c_hi, res + mpx)
    r0, r1 = max(r_lo, -mpx), min(r_hi, res + mpx)
    if c1 <= c0 or r1 <= r0:
        return None
    h, w = r1 - r0, c1 - c0
    X = (np.arange(c0, c1) * mpp)[None, :]
    Y = (grid.extent - np.arange(r0, r1) * mpp)[:, None]
    Xg, Yg = np.broadcast_arrays(X, Y)
    inside = shapely.contains_xy(shape.geom, Xg, Yg)
    if shape.lower_cells is not None and inside.size:
        # v5 B12: contains_xy leaves a pixel centre that lies exactly ON a shared border in neither cell (a slot of base ground). Such a pixel
        # belongs to the first cell (in partition order) that covers it.
        cand = ~inside & ndimage.binary_dilation(inside)
        ri, ci = np.nonzero(cand)
        if ri.size:
            pts = shapely.points(Xg[ri, ci], Yg[ri, ci])
            on = shapely.covers(shape.geom, pts)
            if on.any() and shape.lower_cells:
                on &= ~shapely.covers(shapely.union_all(shape.lower_cells), pts)
            inside[ri[on], ci[on]] = True

    # v7.3 A2: the same arithmetic as before (distance - 0.5, floored at 0, zero on the other side, times the cell size) done in place on one float64 array at a time: on a 4033 map with a wide
    # margin each of those intermediate arrays is a quarter of a GB, and the expression form held five of them at once.
    d = _edt_to_false(inside)
    d -= 0.5
    np.maximum(d, 0.0, out=d)
    d[~inside] = 0.0
    d *= mpp
    d_in = d.astype(np.float32)
    del d
    if inside.any():
        outside = ~inside
        padded = np.pad(outside, 1, constant_values=True)
        d = ndimage.distance_transform_edt(padded)[1:-1, 1:-1] - 0.5
        del padded
        np.maximum(d, 0.0, out=d)
        d[~outside] = 0.0
        d *= mpp
        d_out = d.astype(np.float32)
        del d, outside
    else:
        d_out = np.full((h, w), 1e9, dtype=np.float32)

    # edge ids: draw every dense segment into an integer image, then nearest-edge-pixel lookup
    img = Image.new("I", (w, h), 0)
    dr = ImageDraw.Draw(img)
    for ring, ids in shape.rings:
        px = (ring[:, 0] / mpp - c0)
        py = ((grid.extent - ring[:, 1]) / mpp - r0)
        for k in range(len(ring) - 1):
            dr.line([(float(px[k]), float(py[k])), (float(px[k + 1]), float(py[k + 1]))], fill=int(ids[k]) + 1, width=1)
    eimg = np.asarray(img, dtype=np.int32)
    drawn = eimg > 0
    if drawn.any():
        _, (ri, ci) = ndimage.distance_transform_edt(~drawn, return_indices=True)
        edge_id = eimg[ri, ci]
        del ri, ci
        edge_id -= 1
    else:
        edge_id = np.full((h, w), -1, dtype=np.int32)
    return Window(r0, r1, c0, c1, inside, d_in, d_out, edge_id.astype(np.int32, copy=False))


def shape_area_m2(shape: ResolvedShape) -> float:
    return 0.0 if shape.empty else float(shape.geom.area)


def centroid(shape: ResolvedShape) -> tuple[float, float] | None:
    if shape.empty:
        return None
    c = shape.geom.representative_point() if not shape.geom.contains(shape.geom.centroid) else shape.geom.centroid
    return float(c.x), float(c.y)
