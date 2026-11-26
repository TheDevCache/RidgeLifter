"""Composition: evaluate the layer stack bottom to top into one height field.

Each layer computes target(x) (the height it wants) and alpha(x) (its footprint weight: 1 inside,
the edge profile outside) and updates the running height H by its combine rule. Results are cached
per layer against a hash of that layer's inputs plus the hash of everything beneath it, so editing
layer k recomputes k and above only.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
import dataclasses
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

from ridgelifter import fills as F
from ridgelifter import profiles as P
from ridgelifter import registry
from ridgelifter.edgeprofile import _STEEP_PROFILES, _edge_groups, _is_cliff_edge  # noqa: F401  (moved to edgeprofile.py; still importable from here)
from ridgelifter.kernel import EvalContext, LayerResult, hash_obj  # noqa: F401  (LayerResult is re-exported: older code imports it from here)
from ridgelifter.geom import Grid, ResolvedShape, Window, centroid, rasterise, resolve_shape
from ridgelifter.model import DEFAULT_COMBINE, Project
from ridgelifter import partition as PT, jobs as _jobs, seams as _seams
from core.fbm import fbm

DEEP_EXTRA_M = 200.0


def ground_floor(w: dict) -> float:
    """The height the stack starts from: the seabed 200 m under the sea, or (a world with no sea, v7.1 B1) plain ground at the datum."""
    return float(w["sea_level_m"]) - (DEEP_EXTRA_M if w.get("sea", True) else 0.0)
_HASH_SKIP = {"name", "notes", "group", "locked"}


_hash = hash_obj


def world_signature(project: Project) -> str:
    w = project.world
    return _hash({k: w[k] for k in ("resolution", "metres_per_pixel", "sea_level_m", "sea", "seed")})


def _shape_signature(project: Project, layer: dict, seen=()) -> object:
    sh = layer["shape"]
    if sh["kind"] == "cell":
        try:
            return {"cell": sh, "partition": PT.inputs_signature(project, project.layer(sh["partition"]))}
        except ValueError:
            return {"cell": sh, "partition": "missing"}
    if sh["kind"] != "derived" or layer["id"] in seen:
        return sh
    parents = []
    for pid in sh["parents"]:
        try:
            pl = project.layer(pid)
            parents.append(_shape_signature(project, pl, seen + (layer["id"],)))
        except ValueError:
            parents.append(f"missing:{pid}")
    return {"derived": sh, "parents": parents}


# v6 2.2: what a layer reads from OUTSIDE itself. Everything BELOW a layer is already part of its cache key (the key chains the layers beneath it), so
# the only reads that must be declared are of layers ABOVE it, of other parts of the project (world, meta), and of whatever else is not in the stack below.
# Each layer type lists what it reads here; layer_signature folds those inputs into the layer's own signature, so an edit to them cannot leave a stale result.
DECLARED_READS: dict[str, dict[str, str]] = {
    # layer type -> {the type of layer it reads: what it reads}
    "ridge": {"network": "the lines and keep_out_m of every visible river, canyon and path (the keep-out corridors that lower the flanks)"},
    "line": {"network": "the river / canyon / path layer a valley follows: its lines (the bed itself is in the ground below)"},
    "zone": {"network": "a lake's outlet river(s) (water.outlets), whichever side of the lake they sit in the stack: the level is that of their water"},
    "relief": {"mesh": "the guide mesh (or heightmap) layer it takes heights from: its file, axes, units and placement", "paint": "the painted weight of the layer named as its mask"},
}
# world fields the layer cache key already contains (world_signature); an evaluator that reads any other world field has an undeclared input
_WORLD_IN_KEY = ("resolution", "metres_per_pixel", "sea_level_m", "sea", "seed")


def external_signature(project: Project, layer: dict) -> object | None:
    """The declared outside inputs of a layer, as something hashable; None when it has none (each layer type declares its own, in ridgelifter/layers/)."""
    return registry.get(layer["type"]).reads(project, layer)


def layer_signature(project: Project, layer: dict) -> str:
    d = {k: v for k, v in layer.items() if k not in _HASH_SKIP}
    if "shape" in layer:
        d["shape"] = _shape_signature(project, layer)
    if layer.get("foot"):
        d["foot"] = _shape_signature(project, {"id": layer["id"] + ":foot", "shape": layer["foot"]})
    ext = external_signature(project, layer)
    if ext is not None:
        d["__reads__"] = ext
    return _hash(d)


# ---------------------------------------------------------------------------
# Checking the declarations: record what evaluation reads (tests), and recompute cache hits (RIDGELIFTER_VERIFY_CACHE=1)
# ---------------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.current: int | None = None  # index of the layer being evaluated
        self.reads: set[tuple] = set()  # (reader index, read index | "world" | "meta", key)


class _RecLayer(dict):
    """A layer dict that logs which keys another layer's evaluation reads from it."""

    def __init__(self, src: dict, rec: _Recorder, idx: int) -> None:
        super().__init__(src)
        self._rec, self._idx = rec, idx

    def _log(self, key) -> None:
        r = self._rec
        if r.current is not None and r.current != self._idx:
            r.reads.add((r.current, self._idx, key))

    def __getitem__(self, key):
        self._log(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        self._log(key)
        return dict.get(self, key, default)

    def __contains__(self, key):
        self._log(key)
        return dict.__contains__(self, key)

    def items(self):
        self._log("*")
        return dict.items(self)

    def keys(self):
        self._log("*")
        return dict.keys(self)

    def values(self):
        self._log("*")
        return dict.values(self)

    def __iter__(self):
        self._log("*")
        return dict.__iter__(self)


class _RecTop(dict):
    """world or meta, logging reads (the evaluation of a layer may read only what the cache key contains)."""

    def __init__(self, src: dict, rec: _Recorder, name: str, allowed: tuple = ()) -> None:
        super().__init__(src)
        self._rec, self._name, self._allowed = rec, name, allowed

    def _log(self, key) -> None:
        r = self._rec
        if r.current is not None and key not in self._allowed:
            r.reads.add((r.current, self._name, key))

    def __getitem__(self, key):
        self._log(key)
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        self._log(key)
        return dict.get(self, key, default)


def _recording_project(project: Project, rec: _Recorder) -> Project:
    import copy as _copy

    proj = _copy.copy(project)
    proj.layers = [_RecLayer(x, rec, i) for i, x in enumerate(project.layers)]
    proj.world = _RecTop(project.world, rec, "world", _WORLD_IN_KEY)
    proj.meta = _RecTop(project.meta, rec, "meta")
    return proj


def undeclared_reads(project: Project, reads) -> list[dict]:
    """Reads an evaluation made that no cache key covers: of a layer ABOVE the reader whose type does not declare it, of a world field outside
    the key, or of project.meta. Empty means every layer type's declaration (DECLARED_READS) matches what it really reads.
    One entry per reader and per kind of thing read (not one per key and layer): `keys` lists what was read, `layers` the layers it was read from (5.3.1f A7)."""
    grouped: dict[tuple, dict] = {}
    for reader, read, key in sorted(reads, key=lambda t: (t[0], str(t[1]), str(t[2]))):
        rl = project.layers[reader]
        if read in ("world", "meta"):
            what, name = read, None
        elif read > reader and project.layers[read]["type"] not in DECLARED_READS.get(rl["type"], {}):
            other = project.layers[read]
            what, name = f"layers of type {other['type']!r} above it", other["name"]
        else:
            continue
        g = grouped.setdefault((reader, what), {"layer": rl["name"], "type": rl["type"], "reads": what, "keys": set(), "layers": []})
        g["keys"].add(str(key))
        if name is not None and name not in g["layers"]:
            g["layers"].append(name)
    return [{**g, "keys": sorted(g["keys"]), **({} if g["layers"] else {"layers": None})} for g in grouped.values()]


def verify_enabled() -> bool:
    import os

    return os.environ.get("RIDGELIFTER_VERIFY_CACHE", "") not in ("", "0")


# ---------------------------------------------------------------------------
# Results and cache
# ---------------------------------------------------------------------------


class LayerCache:
    def __init__(self, budget_bytes: int = 1_500_000_000):
        self.budget = budget_bytes
        self._d: OrderedDict[str, LayerResult] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.verify_failures: list[dict] = []  # v6 2.2: filled when verification is on

    def get(self, key: str) -> LayerResult | None:
        r = self._d.get(key)
        if r is not None:
            self._d.move_to_end(key)
            self.hits += 1
        return r

    def put(self, key: str, r: LayerResult) -> None:
        self._d[key] = r
        self._d.move_to_end(key)
        self.misses += 1
        # distinct arrays only: pass-through results share H_after with the layer below
        while len(self._d) > 1 and self.nbytes() > self.budget:
            self._d.popitem(last=False)

    def nbytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for r in self._d.values():
            for a in (r.H_after, r.inside, r.alpha, r.target, *r.extras.values()):
                if a is not None and id(a) not in seen:
                    seen.add(id(a))
                    total += a.nbytes
        return total

    def clear(self) -> None:
        self._d.clear()

    def __len__(self) -> int:
        return len(self._d)


@dataclass
class Evaluation:
    project_world: dict
    results: list[LayerResult]
    keys: list[str]
    height: np.ndarray
    seconds: float
    computed: list[str]  # layer names recomputed this call (the rest were cache hits)
    verify_failures: list = field(default_factory=list)  # v6 2.2: cache hits that did not equal a fresh computation (empty when the cache is trustworthy)
    reads: list = field(default_factory=list)  # v6 2.2: (reader index, read index | "world" | "meta", key) when record_reads was on
    ids: list = field(default_factory=list)  # v7.2 B1: layer ids in order, the layers' own signatures, and the world signature: what the next evaluation compares against to reuse layers an edit did not reach
    sigs: list = field(default_factory=list)
    world_sig: str = ""
    reused: list = field(default_factory=list)  # names of layers whose result was carried over from the previous evaluation (B1)
    dirty: list = field(default_factory=list)  # (r0, r1, c0, c1) boxes the edit changed, in the order found

    @property
    def sea_level(self) -> float:
        return self.project_world["sea_level_m"]

    @property
    def land_mask(self) -> np.ndarray:
        if not self.project_world.get("sea", True):
            return np.ones(self.height.shape, dtype=bool)  # no sea: everything is land
        return self.height > self.sea_level


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _seed_for(project: Project, layer: dict) -> int:
    h = hashlib.sha1(f"{project.world['seed']}:{layer['id']}".encode()).digest()
    return int.from_bytes(h[:4], "little") & 0x7FFFFFFF


def _noise(X: np.ndarray, Y: np.ndarray, wavelength_m: float, seed: int) -> np.ndarray:
    return fbm(np.ascontiguousarray(X / wavelength_m), np.ascontiguousarray(Y / wavelength_m), np.int64(seed), np.int64(4), np.float64(2.0), np.float64(0.5))


def _crop(win: Window, res: int):
    rs, cs, ws = win.world_slice(res)
    return rs, cs, ws


# ---------------------------------------------------------------------------
# Island
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Zone
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Anchors, clipping and foot outlines
# ---------------------------------------------------------------------------


def _sample(H: np.ndarray, grid: Grid, x: float, y: float) -> float:
    c = int(np.clip(round(x / grid.mpp), 0, grid.resolution - 1))
    r = int(np.clip(round((grid.extent - y) / grid.mpp), 0, grid.resolution - 1))
    return float(H[r, c])


# ---------------------------------------------------------------------------
# Hill
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# The stack
# ---------------------------------------------------------------------------


REUSE_MARGIN_PX = 4  # a local layer's reads reach this many cells past its crop (filters, bilinear taps)


def _diff_box(a: np.ndarray, b: np.ndarray) -> tuple[int, int, int, int] | None:
    """The bounding box (r0, r1, c0, c1) of the cells where a and b differ, or None."""
    if a is b:
        return None
    d = a != b
    rows = np.flatnonzero(d.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(d.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def _meets(boxes: list, crop: tuple, margin: int) -> bool:
    r0, r1, c0, c1 = crop
    return any(b[0] < r1 + margin and b[1] > r0 - margin and b[2] < c1 + margin and b[3] > c0 - margin for b in boxes)


def evaluate(project: Project, cache: LayerCache | None = None, progress: Callable[[str, float], None] | None = None, force: bool = False, verify: bool | None = None, record_reads: bool = False, prev: "Evaluation | None" = None) -> Evaluation:
    """Evaluate the stack. verify (default: RIDGELIFTER_VERIFY_CACHE): recompute every cache hit and report any difference in Evaluation.verify_failures
    (the stale result is replaced by the fresh one). record_reads: log what each layer's evaluation reads from elsewhere (Evaluation.reads; see undeclared_reads)."""
    t0 = time.perf_counter()
    if progress is None:
        progress = _jobs.hook()  # inside a background job: report progress, beat the heart, honour cancel (v6 2.3)
    verify = verify_enabled() if verify is None else verify
    rec = _Recorder() if record_reads else None
    proj = _recording_project(project, rec) if rec else project
    w = project.world
    res = w["resolution"]
    grid = Grid(res, w["metres_per_pixel"])
    cache = cache if cache is not None else LayerCache()
    base = np.full((res, res), ground_floor(w), dtype=np.float32)
    H = base
    results: list[LayerResult] = []
    keys: list[str] = []
    computed: list[str] = []
    failures: list[dict] = []
    chain = world_signature(project)
    n = len(proj.layers)

    last_cell = _seams.last_cell_zone_index(project)
    world_sig = chain
    ids = [x["id"] for x in proj.layers]
    sigs: list[str] = []
    reused: list[str] = []
    dirty: list[tuple] = []
    can_reuse = prev is not None and not force and prev.world_sig == world_sig and prev.ids == ids and len(prev.results) == n and len(prev.sigs) == n
    full_dirty = False

    def compute(k: int, layer: dict, Hin: np.ndarray) -> LayerResult:
        if rec is not None:
            rec.current = k
        try:
            lt = registry.get(layer["type"])
            if not layer["visible"] or lt.evaluate is None:
                return LayerResult(layer["id"], layer["name"], layer["type"], Hin, None, info={"rule": "skipped" if not layer["visible"] else "not evaluated yet"})
            out = lt.evaluate(EvalContext(proj, k, Hin, results, grid, _seed_for(proj, layer), last_cell), layer)
            if lt.inputs is not None and lt.local is not None and lt.local(layer):
                out.inputs = lt.inputs(proj, layer, results, grid)
            return out
        finally:
            if rec is not None:
                rec.current = None

    for k, layer in enumerate(proj.layers):
        sig = layer_signature(proj, layer)
        own = _hash([sig, layer["visible"]])
        sigs.append(own)
        chain = _hash([chain, sig, layer["visible"]])
        keys.append(chain)
        r = None if force else cache.get(chain)
        if r is None and can_reuse and not force and len(prev.keys) == n and prev.keys[k] == chain:
            r = prev.results[k]  # v7.2 B2: nothing at or below this layer changed since the last evaluation: its result stands, whatever the cache has dropped for lack of room (and whatever the layer's type)
            cache.put(chain, r)
        if r is not None and verify:
            fresh = compute(k, layer, H)
            if not np.array_equal(r.H_after, fresh.H_after):
                failures.append({"layer": layer["name"], "index": k, "max_abs_diff_m": round(float(np.abs(r.H_after.astype(np.float64) - fresh.H_after).max()), 4)})
                r = fresh
                cache.put(chain, r)
        was_cached = r is not None
        if r is None and can_reuse and not full_dirty and prev.sigs[k] == own:
            old = prev.results[k]
            lt = registry.get(layer["type"])
            Hin_old = prev.results[k - 1].H_after if k > 0 else None
            passthrough = old.crop is None and old.H_after is Hin_old if k > 0 else False
            reach = REUSE_MARGIN_PX + (lt.margin_px(proj, layer, grid) if lt.margin_px is not None and lt.local is not None else 0)
            if lt.local is not None and layer["visible"] and lt.local(layer) and (passthrough or (old.crop is not None and not _meets(dirty, old.crop, reach))) and (lt.inputs is None or lt.inputs(proj, layer, results, grid) == old.inputs):
                if passthrough:
                    cand = dataclasses.replace(old, H_after=H)
                else:
                    Hn = H.copy()
                    r0, r1, c0, c1 = old.crop
                    Hn[r0:r1, c0:c1] = old.H_after[r0:r1, c0:c1]
                    cand = dataclasses.replace(old, H_after=Hn)
                if verify:
                    fresh = compute(k, layer, H)
                    if not np.array_equal(cand.H_after, fresh.H_after):
                        failures.append({"layer": layer["name"], "index": k, "reuse": True, "max_abs_diff_m": round(float(np.abs(cand.H_after.astype(np.float64) - fresh.H_after).max()), 4)})
                        cand = fresh
                    else:
                        reused.append(layer["name"])
                else:
                    reused.append(layer["name"])
                r = cand
                cache.put(chain, r)
        if r is None:
            ts = time.perf_counter()
            r = compute(k, layer, H)
            r.seconds = round(time.perf_counter() - ts, 4)
            cache.put(chain, r)
            computed.append(layer["name"])
        # the dirty window: where this layer's output now differs from what it was (and its footprints), whenever it was not simply carried over
        if can_reuse and layer["name"] not in reused:
            old = prev.results[k]
            box = _diff_box(r.H_after, old.H_after)
            if box is None and old.H_after.shape != r.H_after.shape:
                full_dirty = True
            if box is not None:
                dirty.append(box)
            if prev.sigs[k] != own:
                for c in (old.crop, r.crop):
                    if c is not None:
                        dirty.append(tuple(c))
                if old.crop is None and r.crop is None and box is None:
                    pass
        results.append(r)
        H = r.H_after
        if progress:
            progress(layer["name"], (k + 1) / max(n, 1))
    cache.verify_failures.extend(failures)
    return Evaluation(dict(w), results, keys, H, round(time.perf_counter() - t0, 4), computed, failures, sorted(rec.reads, key=lambda t: (t[0], str(t[1]), str(t[2]))) if rec else [], ids, sigs, world_sig, reused, dirty)


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------


def stack_at(project: Project, ev: Evaluation, x_m: float, y_m: float, only_changed: bool = False) -> dict:
    """Every layer's contribution at a point (5p: 'explains every pixel'). only_changed: just the visible layers that act at the point, meaning they changed the height or cover it (5.3.1f A2)."""
    w = project.world
    grid = Grid(w["resolution"], w["metres_per_pixel"])
    col = int(round(x_m / grid.mpp))
    row = int(round((grid.extent - y_m) / grid.mpp))
    if not (0 <= row < grid.resolution and 0 <= col < grid.resolution):
        raise ValueError("the point is outside the map")
    rows = []
    prev = float(ground_floor(w))
    for layer, r in zip(project.layers, ev.results):
        after = float(r.H_after[row, col])
        entry = {"layer": layer["name"], "id": layer["id"], "type": layer["type"], "visible": layer["visible"], "before_m": round(prev, 2), "after_m": round(after, 2), "change_m": round(after - prev, 2)}
        entry["rule"] = r.info.get("rule")
        if r.crop is not None and r.alpha is not None:
            r0, r1, c0, c1 = r.crop
            if r0 <= row < r1 and c0 <= col < c1:
                # each result type reports what it has: paint has an alpha and a surface but no target height
                if r.inside is not None:
                    entry["inside_footprint"] = bool(r.inside[row - r0, col - c0])
                if r.alpha is not None:
                    entry["alpha"] = round(float(r.alpha[row - r0, col - c0]), 4)
                if r.target is not None:
                    entry["target_m"] = round(float(r.target[row - r0, col - c0]), 2)
                if layer["type"] == "paint":
                    entry["surface"] = layer.get("surface")
        if "problem" in r.info:
            entry["problem"] = r.info["problem"]
        acts_here = abs(entry["change_m"]) > 1e-3 or bool(entry.get("inside_footprint")) or entry.get("alpha", 0.0) > 0.0  # a paint layer changes no height but sets the surface here
        if not only_changed or (layer["visible"] and acts_here):
            rows.append(entry)
        prev = after
    return {"x_m": round(col * grid.mpp, 2), "y_m": round(grid.extent - row * grid.mpp, 2), "row": row, "col": col,
            "height_m": round(prev, 2), "layers": rows, "layers_listed": "only the visible layers that act here: they change the height or cover the point (all=true lists every layer)" if only_changed else "all",
            "winner": next((e["layer"] for e in reversed(rows) if abs(e["change_m"]) > 1e-3), None)}


def overlap_maps(project: Project, ev: Evaluation) -> tuple[np.ndarray, np.ndarray]:
    """(count of footprints covering each cell, index of the last layer that changed it or -1)."""
    res = project.world["resolution"]
    count = np.zeros((res, res), dtype=np.int16)
    winner = np.full((res, res), -1, dtype=np.int16)
    prev = np.full((res, res), ground_floor(project.world), dtype=np.float32)
    for k, (layer, r) in enumerate(zip(project.layers, ev.results)):
        if r.crop is not None and r.inside is not None and layer["type"] == "zone":
            r0, r1, c0, c1 = r.crop
            count[r0:r1, c0:c1] += r.inside.astype(np.int16)
        if r.H_after is not prev:
            ch = np.abs(r.H_after - prev) > 1e-3
            winner[ch] = k
        prev = r.H_after
    return count, winner


# ---------------------------------------------------------------------------
# Stored mountain spines
# ---------------------------------------------------------------------------


def fit_spine(project: Project, layer: dict) -> list[list[float]] | None:
    """The default spine of a mountain fill: the shape's long axis, computed ONCE (world metres), or None if the shape is empty."""
    rs = resolve_shape(project, layer)
    if rs.empty:
        return None
    return [[round(float(x), 2), round(float(y), 2)] for x, y in F.long_axis(rs.geom, 0.08)]


def materialise_spines(project: Project) -> list[str]:
    """Store a spine on every mountain fill that has none, so moving a vertex later cannot slide the peaks. Returns the layer names changed."""
    changed: list[str] = []
    for lay in project.layers:
        f = lay.get("fill") if isinstance(lay, dict) else None
        if f and f.get("type") == "mountain" and not f.get("spine"):
            sp = fit_spine(project, lay)
            if sp:
                f["spine"] = sp
                changed.append(lay["name"])
    return changed
