"""FBX mesh loading and levelling a mesh to the coast."""

from __future__ import annotations

import sys
from pathlib import Path
import struct
import zlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

pytest.importorskip("shapely")
from ridgelifter.model import ModelError  # noqa: E402
from tests.fixtures import C, EXT, mk  # noqa: E402


def _fbx_bytes(V, I) -> bytes:
    """A minimal binary FBX 7.4 with one Geometry node (Vertices, PolygonVertexIndex), zlib-compressed arrays."""

    def prop_arr(t, arr, dt):
        raw = np.asarray(arr, dtype=dt).tobytes()
        comp = zlib.compress(raw)
        return t.encode() + struct.pack("<III", len(arr), 1, len(comp)) + comp

    def node(name, props=b"", nprops=0, kids=b"", off=0):
        body_len = 13 + len(name) + len(props) + len(kids) + (13 if kids else 0)
        end = off + body_len
        return struct.pack("<III", end, nprops, len(props)) + bytes([len(name)]) + name.encode() + props + kids + (b"\x00" * 13 if kids else b"")

    # offsets are absolute in the file, so build inner nodes with their final positions
    header = b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7400)
    pos = len(header)
    pv = prop_arr("d", np.asarray(V, dtype=np.float64).ravel(), "<f8")
    pi = prop_arr("i", I, "<i4")
    # Geometry's children come first; compute their absolute offsets
    n1_len = 13 + len("Vertices") + len(pv)
    n2_len = 13 + len("PolygonVertexIndex") + len(pi)
    geom_head = 13 + len("Geometry")
    g_start = pos
    c1_start = g_start + geom_head
    c2_start = c1_start + n1_len
    g_end = c2_start + n2_len + 13
    c1 = struct.pack("<III", c1_start + n1_len, 1, len(pv)) + bytes([8]) + b"Vertices" + pv
    c2 = struct.pack("<III", c2_start + n2_len, 1, len(pi)) + bytes([18]) + b"PolygonVertexIndex" + pi
    g = struct.pack("<III", g_end, 0, 0) + bytes([8]) + b"Geometry" + c1 + c2 + b"\x00" * 13
    return header + g + b"\x00" * 13 + b"\x00" * 250


def test_fbx_loader_reads_vertices_and_triangulates(tmp_path):
    from ridgelifter import guide

    V = [[0, 0, 0], [10, 0, 0], [10, 10, 5], [0, 10, 5]]
    f = tmp_path / "quad.fbx"
    f.write_bytes(_fbx_bytes(V, [0, 1, 2, -4]))  # one quad: the last index of a polygon is stored as ~i
    Vv, Ff = guide.load_mesh("fbx", f)
    assert Vv.shape == (4, 3) and Ff.shape == (2, 3)
    assert np.allclose(Vv, np.asarray(V, dtype=float))


def test_fbx_rejects_a_non_fbx_file(tmp_path):
    from ridgelifter import guide

    f = tmp_path / "x.fbx"
    f.write_bytes(b"not an fbx" * 50)
    with pytest.raises(ModelError):
        guide.load_mesh("fbx", f)


def test_level_mesh_to_coast_removes_a_tilt(tmp_path):
    eng = mk(tmp_path)
    ext = EXT
    # a cone-shaped OBJ island, lopsided by a 2 degree tilt, standing in the generator folder
    n = 61
    xs = np.linspace(-1500, 1500, n)
    lines = []
    idx = lambda i, j: i * n + j + 1  # noqa: E731
    for i, y in enumerate(xs):
        for j, x in enumerate(xs):
            r = np.hypot(x, y)
            z = max(0.0, 300 * (1 - r / 1400)) + 0.0349 * x - 20 if r < 1400 else 0.0349 * x - 20
            lines.append(f"v {x:.2f} {y:.2f} {z:.3f}")
    for i in range(n - 1):
        for j in range(n - 1):
            lines.append(f"f {idx(i, j)} {idx(i, j + 1)} {idx(i + 1, j + 1)}")
            lines.append(f"f {idx(i, j)} {idx(i + 1, j + 1)} {idx(i + 1, j)}")
    (eng.root / "tilt.obj").write_text("\n".join(lines))
    C(eng, "add_layer", type="mesh", name="Scan", props={"path": "tilt.obj"})
    r = C(eng, "align", layer="Scan", op="level_to_coast")
    lay = eng.project.layer("Scan")
    assert abs(lay["place"]["tilt"][0]) > 0.01
    assert r["edge_after_m"][2] - r["edge_after_m"][0] < r["edge_before_m"][2] - r["edge_before_m"][0] + 1e-6
    assert abs(r["edge_after_m"][1]) < 1.0  # to_sea: the levelled edge's mean is at sea level
    assert ext > 0
