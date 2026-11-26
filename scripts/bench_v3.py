"""Times the the design notes budgets on a realistic 1009 layout. Usage: python scripts/bench_v3.py [--export] [--res 1009] [--mpp 12]"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ridgelifter import render as R  # noqa: E402
from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.model import new_project  # noqa: E402
from ridgelifter.tools import call_tool  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--res", type=int, default=1009)
ap.add_argument("--mpp", type=float, default=12.0)
ap.add_argument("--export", action="store_true")
ap.add_argument("--export-res", type=int, default=4033)
a = ap.parse_args()


def C(eng, t, **k):
    return call_tool(eng, t, k)


def timed(label, fn, budget=None, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    best, med = min(ts), sorted(ts)[len(ts) // 2]
    flag = "" if budget is None else ("  OK" if med <= budget else f"  OVER (budget {budget}s)")
    print(f"{label:<52} median {med*1000:8.0f} ms  best {best*1000:8.0f} ms{flag}", flush=True)
    return med


eng = Engine(Path(tempfile.mkdtemp()), new_project(a.res, a.mpp))
isl = [[0.08, 0.30], [0.20, 0.12], [0.45, 0.07], [0.75, 0.10], [0.92, 0.28], [0.94, 0.55], [0.85, 0.82], [0.60, 0.93], [0.32, 0.90], [0.12, 0.74], [0.06, 0.50]]
C(eng, "add_layer", type="island", name="Island", points=isl, shape_kind="spline", props={"base_height_m": 40, "fill": {"type": "dome", "rise_m": 120}})
rng = np.random.default_rng(1)
for i in range(10):
    cx, cy = rng.uniform(0.25, 0.75, 2)
    r = rng.uniform(0.04, 0.09)
    C(eng, "add_layer", type="zone", name=f"Z{i}", points=[[cx - r, cy - r], [cx + r, cy - r * 0.8], [cx + r, cy + r], [cx - r * 1.1, cy + r]], props={"op": "extrude", "height_m": float(rng.uniform(60, 260)), "height_mode": "relative", "edges": {"default": {"type": "smooth", "width_m": 500}}})
for i in range(3):
    C(eng, "add_layer", type="hill", name=f"H{i}", points=[[0.3 + 0.2 * i, 0.4]], props={"height_m": 180, "radius_m": 900})
print(f"grid {a.res} x {a.mpp} m  ({(a.res-1)*a.mpp/1000:.1f} km), {len(eng.project.layers)} layers", flush=True)

zid = "Z3"
state = {"k": 0}


def move_top():
    state["k"] += 1
    C(eng, "update_layer", layer=zid, changes={"height_m": 100 + state["k"] * 3})
    eng.evaluation()


def move_top_full():
    move_top()
    R.render_view(eng.project, eng.evaluation(), "hillshade", None, 1009, False, False, False, None, 2.0, None, None, None)


def move_top_513():
    move_top()
    R.render_view(eng.project, eng.evaluation(), "hillshade", None, 513, False, False, False, None, 2.0, None, None, None)


def island_edit():
    state["k"] += 1
    C(eng, "update_layer", layer="Island", changes={"base_height_m": 40 + state["k"]})
    eng.evaluation()
    R.render_view(eng.project, eng.evaluation(), "hillshade", None, 1009, False, False, False, None, 2.0, None, None, None)


eng.evaluation()
timed("first full evaluation", lambda: (eng.cache.clear() if hasattr(eng, "cache") and hasattr(eng.cache, "clear") else None, eng.evaluation()), None, 1)
timed("top layer edit -> evaluation only", move_top, 0.5)
timed("top layer edit -> 513 hillshade", move_top_513, 0.5)
timed("top layer edit -> 1009 hillshade", move_top_full, 0.5)
timed("bottom (Island) edit -> 1009 hillshade", island_edit, 2.0)


def heightfield():
    import numpy as np

    ev = eng.evaluation()
    h = ev.height
    step = max(1, (h.shape[0] - 1) // 512)
    sub = np.ascontiguousarray(h[::step, ::step], dtype="<f4")
    sub.tobytes()


timed("3D height payload (513)", lambda: (move_top(), heightfield()), 1.0)
timed("soaring_check (all 8, default config)", lambda: C(eng, "soaring_check"), None)
if a.export:
    t = time.perf_counter()
    d = tempfile.mkdtemp()
    r = C(eng, "export", out_dir=d, resolution=a.export_res)
    print(f"export at {a.export_res}: {time.perf_counter()-t:.1f} s (budget 120 s)", flush=True)
