""": the guide mesh. A mesh (OBJ / glTF binary / heightmap) is loaded, rasterised from above (top surface only), placed on the map and drawn as contours or
as a ghost in 3D. It is NEVER evaluated as terrain and NEVER scored against the build: placement and looking only."""
from __future__ import annotations

import hashlib
import json
import struct
import threading
from pathlib import Path

import numpy as np

from ridgelifter.log import swallowed
from ridgelifter import outside_files as OF
from ridgelifter.cache import BoundedCache
from ridgelifter.model import ModelError

_CACHE = BoundedCache(max_items=5)  # rasterised guide heights, keyed by the file and the layer settings
OF.register_cache(_CACHE)
_NB_LOCK = threading.Lock()
_ROOT: Path | None = None  # v6 X3: the generator folder of the engine that is evaluating (a Relief layer reads the mesh while the stack is composed)


def set_root(root) -> None:
    global _ROOT
    _ROOT = Path(root)


def current_root() -> Path | None:
    return _ROOT


_ACCESS = None  # the file access (picked paths) of the evaluating engine, next to its root


def file_stamp(src: dict | None) -> list | None:
    """The stamp (size, modification time) of the file a mesh source names, for the layer cache key: an overwritten heightmap is a different input."""
    return None if src is None or _ROOT is None else OF.stamp(_ROOT, src["path"])


def set_access(access) -> None:
    global _ACCESS
    _ACCESS = access


def current_access():
    return _ACCESS


# --- loading -------------------------------------------------------------------------------------------------


def _load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                verts.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                n = len(verts)
                idx = [i - 1 if i > 0 else n + i for i in idx]
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not faces:
        raise ModelError(f"{path.name}: no vertices / faces found in the OBJ")
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _quat_matrix(q) -> np.ndarray:
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def _node_matrix(nd: dict) -> np.ndarray:
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF is column-major
    T = np.eye(4)
    T[:3, 3] = nd.get("translation", [0, 0, 0])
    R = _quat_matrix(nd.get("rotation", [0, 0, 0, 1]))
    S = np.diag([*nd.get("scale", [1, 1, 1]), 1.0])
    return T @ R @ S


def _fbx_nodes(data: bytes):
    """Binary FBX 7.x node tree -> [(name, props, children)]. Geometry only (v6 2.5; from scripts/v5_build/fbx2obj.py)."""
    import struct
    import zlib

    if data[:20] != b"Kaydara FBX Binary  ":
        raise ModelError("not a binary FBX file (an ASCII FBX must be re-exported as binary, or converted to .obj / .glb)")
    ver = struct.unpack("<I", data[23:27])[0]
    big = ver >= 7500

    def rd_prop(p: int):
        t = chr(data[p])
        p += 1
        if t == "Y":
            return struct.unpack("<h", data[p:p + 2])[0], p + 2
        if t == "C":
            return data[p], p + 1
        if t == "I":
            return struct.unpack("<i", data[p:p + 4])[0], p + 4
        if t == "F":
            return struct.unpack("<f", data[p:p + 4])[0], p + 4
        if t == "D":
            return struct.unpack("<d", data[p:p + 8])[0], p + 8
        if t == "L":
            return struct.unpack("<q", data[p:p + 8])[0], p + 8
        if t in "SR":
            n = struct.unpack("<I", data[p:p + 4])[0]
            return data[p + 4:p + 4 + n], p + 4 + n
        if t in "fdlib":
            n, enc, cl = struct.unpack("<III", data[p:p + 12])
            raw = data[p + 12:p + 12 + cl]
            if enc:
                raw = zlib.decompress(raw)
            return np.frombuffer(raw, dtype={"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "b"}[t]), p + 12 + cl
        raise ModelError(f"unreadable FBX (unknown property type {t!r}); is this a binary 7.x file?")

    def rd_node(p: int):
        if big:
            end, nprops, _pl = struct.unpack("<QQQ", data[p:p + 24])
            p += 24
        else:
            end, nprops, _pl = struct.unpack("<III", data[p:p + 12])
            p += 12
        nl = data[p]
        name = data[p + 1:p + 1 + nl].decode("latin-1")
        p += 1 + nl
        if end == 0:
            return None, p
        props = []
        for _ in range(nprops):
            v, p = rd_prop(p)
            props.append(v)
        kids = []
        sentinel = 25 if big else 13
        while p < end - sentinel or (p < end and end - p > sentinel):
            k, p = rd_node(p)
            if k is None:
                break
            kids.append(k)
        return (name, props, kids), end

    p, top = 27, []
    while p < len(data) - 200:
        n, p = rd_node(p)
        if n is None:
            break
        top.append(n)
    return top


def _load_fbx(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """All the geometries of a binary FBX 7.x file as one triangle mesh (polygons are fanned). Model transforms are NOT applied: place the mesh with align_mesh. FBX is usually in centimetres: set units_m=0.01."""
    top = _fbx_nodes(Path(path).read_bytes())
    geoms: list = []

    def walk(n):
        if n[0] == "Geometry":
            geoms.append(n)
        for k in n[2]:
            walk(k)

    for n in top:
        walk(n)
    Vs, Fs, off = [], [], 0
    for g in geoms:
        vn = next((k for k in g[2] if k[0] == "Vertices"), None)
        pn = next((k for k in g[2] if k[0] == "PolygonVertexIndex"), None)
        if vn is None or pn is None:
            continue
        V = np.asarray(vn[1][0], dtype=np.float64).reshape(-1, 3)
        I = np.asarray(pn[1][0], dtype=np.int64)
        ends = np.nonzero(I < 0)[0]
        starts = np.concatenate([[0], ends[:-1] + 1])
        tris = []
        for s, e in zip(starts, ends):
            idx = I[s:e + 1].copy()
            idx[-1] = ~idx[-1]
            for j in range(1, len(idx) - 1):
                tris.append((idx[0], idx[j], idx[j + 1]))
        if tris:
            Vs.append(V)
            Fs.append(np.asarray(tris, dtype=np.int64) + off)
            off += len(V)
    if not Vs:
        raise ModelError("no mesh geometry found in the FBX file")
    return np.vstack(Vs), np.vstack(Fs)


def load_mesh(kind: str, path: Path) -> tuple[np.ndarray, np.ndarray]:
    if kind == "obj":
        return _load_obj(path)
    if kind == "fbx":
        return _load_fbx(path)
    return _load_glb(path)


def _load_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Binary (.glb) or text (.gltf) glTF; node transforms are applied (translation / rotation / scale / matrix, down the scene graph)."""
    import base64

    data = path.read_bytes()
    binchunk = b""
    if path.suffix.lower() == ".gltf":
        js = json.loads(data)
        uri = (js.get("buffers") or [{}])[0].get("uri")
        if uri is None:
            raise ModelError(f"{path.name}: the first buffer has no uri")
        if uri.startswith("data:"):
            binchunk = base64.b64decode(uri.split(",", 1)[1])
        else:
            bp = (path.parent / uri).resolve()
            if not bp.is_file():
                raise ModelError(f"{path.name}: its buffer file {uri!r} is missing beside it")
            binchunk = bp.read_bytes()
    else:
        magic, _ver, _ln = struct.unpack_from("<4sII", data, 0)
        if magic != b"glTF":
            raise ModelError(f"{path.name} is not a binary glTF")
        off, js = 12, None
        while off < len(data):
            clen, ctype = struct.unpack_from("<II", data, off)
            body = data[off + 8: off + 8 + clen]
            if ctype == 0x4E4F534A:
                js = json.loads(body)
            elif ctype == 0x004E4942 and not binchunk:
                binchunk = body
            off += 8 + clen
        if js is None:
            raise ModelError(f"{path.name}: no JSON chunk")

    def accessor(i: int) -> np.ndarray:
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        dt = np.dtype(_CT[a["componentType"]])
        nc = _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * nc
        if stride == dt.itemsize * nc:
            return np.frombuffer(binchunk, dtype=dt, count=a["count"] * nc, offset=start).reshape(a["count"], nc).astype(np.float64)
        rows = [np.frombuffer(binchunk, dtype=dt, count=nc, offset=start + k * stride) for k in range(a["count"])]
        return np.asarray(rows, dtype=np.float64)

    V, F, base = [], [], 0
    nodes = js.get("nodes", [])

    def emit(mesh_i: int, M: np.ndarray) -> None:
        nonlocal base
        for pr in js["meshes"][mesh_i].get("primitives", []):
            if pr.get("mode", 4) != 4 or "POSITION" not in pr["attributes"]:
                continue
            pos = accessor(pr["attributes"]["POSITION"])
            pos = pos @ M[:3, :3].T + M[:3, 3]
            idx = accessor(pr["indices"]).astype(np.int64).ravel() if "indices" in pr else np.arange(len(pos))
            V.append(pos)
            F.append(idx.reshape(-1, 3) + base)
            base += len(pos)

    def walk(ni: int, parent: np.ndarray, depth: int = 0) -> None:
        if depth > 64:
            return
        nd = nodes[ni]
        M = parent @ _node_matrix(nd)
        if "mesh" in nd:
            emit(nd["mesh"], M)
        for c in nd.get("children", []):
            walk(c, M, depth + 1)

    scenes = js.get("scenes")
    if scenes and nodes:
        roots = scenes[js.get("scene", 0)].get("nodes", [])
        for r in roots:
            walk(r, np.eye(4))
    else:
        for mi in range(len(js.get("meshes", []))):
            emit(mi, np.eye(4))
    if not V:
        raise ModelError(f"{path.name}: no triangle meshes found")
    return np.concatenate(V), np.concatenate(F)


def _load_heightmap(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext == ".npy":
        a = np.load(path).astype(np.float64)
    elif ext in (".png", ".tif", ".tiff"):
        from PIL import Image

        im = Image.open(path)
        a = np.asarray(im).astype(np.float64)
        if a.ndim == 3:
            a = a[..., 0]
        if im.mode == "F" or np.asarray(im).dtype.kind == "f":  # v7 E12: a float TIFF (a DEM, or this tool's own tiff32 export) holds METRES: taken as they are (set place.z_scale to 1); no-data (-9999, -3e38...) has no height
            a = np.where(a < -1.0e6, np.nan, a)
            a = np.where(a == -9999.0, np.nan, a)
            return a
        a = a / (65535.0 if im.mode in ("I;16", "I") or a.max() > 255 else 255.0)
    else:
        raise ModelError("heightmaps: PNG (8 / 16 bit), TIFF or NPY (EXR is not supported: convert it to 16-bit PNG)")
    if a.ndim != 2:
        raise ModelError("the heightmap must be a single-channel image")
    return a


def holds_metres(path: Path) -> bool:
    """True for a float TIFF (a DEM, or this tool's own tiff32 export): its values are metres already, so z_min_m / z_max_m / z_scale do not apply."""
    if path.suffix.lower() not in (".tif", ".tiff"):
        return False
    from PIL import Image

    im = Image.open(path)
    return im.mode == "F" or np.asarray(im).dtype.kind == "f"


def _file(eng, src: dict) -> Path:
    path = (eng.root / src["path"]).resolve()
    access = getattr(eng, "access", None)
    if not (access.ok(path) if access is not None else path == eng.root or eng.root in path.parents):
        raise ModelError(f"the mesh path {src['path']!r} is outside the generator folder (and was not picked in the file dialog)")
    if not path.is_file():
        raise ModelError(f"the mesh file {src['path']!r} is missing from the generator folder: set it again with add_mesh / update_layer")
    return path


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- placement -----------------------------------------------------------------------------------------------


def _axes(layer: dict, V: np.ndarray) -> np.ndarray:
    """Source vertices (N, 3) -> (east, north, up) in source units, per the axis settings."""
    ax = layer["axis"]
    up_i = "xyz".index(ax["up"])
    others = [i for i in range(3) if i != up_i]
    # the two ground axes keep their order; Z-up: x east, y north. Y-up (glTF, many OBJ): x east, -z north.
    e_i, n_i = others
    E, N, U = V[:, e_i].copy(), V[:, n_i].copy(), V[:, up_i].copy()
    if ax["up"] == "y":
        N = -N
    if ax["swap_xy"]:
        E, N = N, E
    if ax["flip_x"]:
        E = -E
    if ax["flip_y"]:
        N = -N
    if ax["flip_up"]:
        U = -U
    return np.stack([E, N, U], axis=1)


def _place(layer: dict, enu: np.ndarray, sea: float) -> np.ndarray:
    """(east, north, up) in source units -> world metres (x, y, height above sea level in the project's frame)."""
    pl = layer["place"]
    k = layer["units_m"] * pl["scale"]
    q = enu * k
    c = (q[:, :2].min(axis=0) + q[:, :2].max(axis=0)) / 2.0
    xy = q[:, :2] - c
    a = np.radians(pl["rotation_deg"])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy = xy @ R.T + np.asarray(pl["offset_m"])
    h = (q[:, 2] - pl["sea_level_m"]) * pl["z_scale"] + sea
    tl = pl.get("tilt")
    if tl and (tl[0] or tl[1]):
        o = np.asarray(pl["offset_m"])
        h = h - tl[0] * (xy[:, 0] - o[0]) - tl[1] * (xy[:, 1] - o[1])
    return np.column_stack([xy, h])


def _raster_py(px, py, H, F, res):
    Z = np.full((res, res), -np.inf, dtype=np.float32)
    for f in F:
        ax_, bx, cx = px[f]
        ay, by, cy = py[f]
        ha, hb, hc = H[f]
        c0, c1 = int(max(np.ceil(min(ax_, bx, cx)), 0)), int(min(np.floor(max(ax_, bx, cx)), res - 1))
        r0, r1 = int(max(np.ceil(min(ay, by, cy)), 0)), int(min(np.floor(max(ay, by, cy)), res - 1))
        if c1 < c0 or r1 < r0:
            continue
        cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
        d = (by - cy) * (ax_ - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-12:
            continue
        l1 = ((by - cy) * (cc - cx) + (cx - bx) * (rr - cy)) / d
        l2 = ((cy - ay) * (cc - cx) + (ax_ - cx) * (rr - cy)) / d
        l3 = 1.0 - l1 - l2
        m = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not m.any():
            continue
        sub = Z[r0:r1 + 1, c0:c1 + 1]
        np.maximum(sub, np.where(m, l1 * ha + l2 * hb + l3 * hc, -np.inf).astype(np.float32), out=sub)
    return Z


_NB = None


def _raster_nb():
    """The same scan in numba when it is installed (a big OBJ then takes seconds instead of minutes); None otherwise."""
    global _NB
    if _NB is not None:
        return _NB or None
    with _NB_LOCK:
        return _build_raster_nb()


def _build_raster_nb():
    global _NB
    if _NB is not None:
        return _NB or None
    try:
        import numba

        @numba.njit(cache=True)
        def run(px, py, H, F, res):
            Z = np.full((res, res), -np.inf, dtype=np.float32)
            for t in range(F.shape[0]):
                i0, i1, i2 = F[t, 0], F[t, 1], F[t, 2]
                ax, bx, cx = px[i0], px[i1], px[i2]
                ay, by, cy = py[i0], py[i1], py[i2]
                ha, hb, hc = H[i0], H[i1], H[i2]
                d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
                if abs(d) < 1e-12:
                    continue
                c0 = max(int(np.ceil(min(ax, bx, cx))), 0)
                c1 = min(int(np.floor(max(ax, bx, cx))), res - 1)
                r0 = max(int(np.ceil(min(ay, by, cy))), 0)
                r1 = min(int(np.floor(max(ay, by, cy))), res - 1)
                for r in range(r0, r1 + 1):
                    for c in range(c0, c1 + 1):
                        l1 = ((by - cy) * (c - cx) + (cx - bx) * (r - cy)) / d
                        l2 = ((cy - ay) * (c - cx) + (ax - cx) * (r - cy)) / d
                        l3 = 1.0 - l1 - l2
                        if l1 >= -1e-6 and l2 >= -1e-6 and l3 >= -1e-6:
                            h = l1 * ha + l2 * hb + l3 * hc
                            if h > Z[r, c]:
                                Z[r, c] = h
            return Z

        _NB = run
    except Exception:  # noqa: BLE001 - numba is optional; without it the pure-Python path is used
        swallowed("guide.kernel", "numba kernel unavailable")
        _NB = False
    return _NB or None


def _rasterise(P: np.ndarray, F: np.ndarray, res: int, mpp: float) -> np.ndarray:
    """Top surface: each triangle is scanned onto the project grid, keeping the highest height. NaN where nothing is hit."""
    ext = (res - 1) * mpp
    px = np.ascontiguousarray(P[:, 0] / mpp)
    py = np.ascontiguousarray((ext - P[:, 1]) / mpp)
    H = np.ascontiguousarray(P[:, 2])
    nb = _raster_nb()
    Z = nb(px, py, H, np.ascontiguousarray(F), res) if nb is not None else _raster_py(px, py, H, F, res)
    Z[~np.isfinite(Z)] = np.nan
    return Z


def height_grid(eng, layer: dict) -> np.ndarray:
    """The guide's top-surface heights on the project grid (metres above sea level, NaN = no data), cached on the layer's own settings and the file."""
    p = eng.project
    src = layer["source"]
    if src is None:
        raise ModelError(f"mesh layer {layer['name']!r} has no source yet: add_mesh(path=...) or update_layer(source=...)")
    path = _file(eng, src)
    key = json.dumps([str(path), path.stat().st_size, path.stat().st_mtime_ns, src["kind"], layer["axis"], layer["units_m"], layer["place"], p.world["resolution"], p.world["metres_per_pixel"], p.world["sea_level_m"]], sort_keys=True)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit[0]
    res, mpp, sea = p.world["resolution"], p.world["metres_per_pixel"], p.world["sea_level_m"]
    if src["kind"] == "heightmap":
        a = _load_heightmap(path)
        float_src = holds_metres(path)
        ny, nx = a.shape
        # a heightmap covers a square of `units_m * pixels` metres per side (units_m = metres per heightmap pixel), heights 0..1 scaled by place.z_scale metres
        pl = layer["place"]
        mpp_src = layer["units_m"] * pl["scale"]
        gx = (np.arange(nx) - (nx - 1) / 2.0) * mpp_src
        gy = ((ny - 1) / 2.0 - np.arange(ny)) * mpp_src
        a = a if not layer["axis"]["flip_up"] else 1.0 - a
        a = a.T if layer["axis"]["swap_xy"] else a
        if pl.get("z_min_m") is not None and not float_src:  # v7.1 B7: black = z_min_m, white = z_max_m
            z = pl["z_min_m"] + a * (pl["z_max_m"] - pl["z_min_m"]) - pl["sea_level_m"] + sea
        else:
            z = (a - 0.0) * pl["z_scale"] - pl["sea_level_m"] + sea
        from scipy import ndimage

        ang = np.radians(pl["rotation_deg"])
        xs = np.arange(res) * mpp - pl["offset_m"][0]
        ys = (res - 1 - np.arange(res)) * mpp - pl["offset_m"][1]
        X, Y = np.meshgrid(xs, ys)
        u = np.cos(ang) * X + np.sin(ang) * Y  # back into the heightmap's own frame
        v = -np.sin(ang) * X + np.cos(ang) * Y
        col = (u - gx[0]) / mpp_src
        row = (gy[0] - v) / mpp_src
        out = ndimage.map_coordinates(z.astype(np.float32), [row, col], order=1, mode="constant", cval=np.nan)
        out[(col < 0) | (col > nx - 1) | (row < 0) | (row > ny - 1)] = np.nan
        Z = out.astype(np.float32)
    else:
        V, F = load_mesh(src["kind"], path)
        Pm = _place(layer, _axes(layer, V), sea)
        Z = _rasterise(Pm, F, res, mpp)
    _CACHE.put(key, (Z,), int(Z.nbytes))
    return Z


# --- contours ------------------------------------------------------------------------------------------------

_SEG = {1: [(3, 2)], 2: [(2, 1)], 3: [(3, 1)], 4: [(0, 1)], 5: [(3, 0), (2, 1)], 6: [(0, 2)], 7: [(0, 3)], 8: [(0, 3)], 9: [(0, 2)], 10: [(0, 1), (3, 2)], 11: [(0, 1)], 12: [(3, 1)], 13: [(2, 1)], 14: [(3, 2)]}


def contour_segments(Z: np.ndarray, level: float, mpp: float, extent: float) -> list[list[float]]:
    """Marching squares: segments [x0, y0, x1, y1] in world metres where the surface crosses `level`. Edges: 0 top, 1 right, 2 bottom, 3 left."""
    a = Z[:-1, :-1]
    b = Z[:-1, 1:]
    c = Z[1:, 1:]
    d = Z[1:, :-1]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
    code = (a >= level).astype(int) * 8 + (b >= level).astype(int) * 4 + (c >= level).astype(int) * 2 + (d >= level).astype(int)
    code = np.where(ok, code, 0)
    segs: list[list[float]] = []

    def t(v0, v1):
        den = v1 - v0
        return np.where(np.abs(den) < 1e-9, 0.5, (level - v0) / np.where(np.abs(den) < 1e-9, 1.0, den))

    for cs, pairs in _SEG.items():
        rr, cc = np.nonzero(code == cs)
        if len(rr) == 0:
            continue
        A, B, C, D = a[rr, cc], b[rr, cc], c[rr, cc], d[rr, cc]
        pts = {
            0: (cc + t(A, B), rr.astype(float)),
            1: (cc + 1.0 + 0 * rr, rr + t(B, C)),
            2: (cc + t(D, C), rr + 1.0),
            3: (cc.astype(float), rr + t(A, D)),
        }
        for e0, e1 in pairs:
            x0, y0 = pts[e0]
            x1, y1 = pts[e1]
            arr = np.round(np.stack([x0 * mpp, extent - y0 * mpp, x1 * mpp, extent - y1 * mpp], axis=1), 1)
            segs.extend(arr.tolist())
    return segs
