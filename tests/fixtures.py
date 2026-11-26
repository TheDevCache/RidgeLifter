"""Shared test helpers: a small island engine (`mk`), the tool caller (`C`), world-metre conversion (`m`) and the constants they use. `mk_core` and the CORE_* constants are the older, smaller island the engine-core tests use."""

from __future__ import annotations

import hashlib
import numpy as np

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine
from ridgelifter.model import new_project
from ridgelifter.tools import call_tool


ISLAND = [[0.1, 0.3], [0.3, 0.1], [0.7, 0.1], [0.92, 0.35], [0.85, 0.8], [0.5, 0.92], [0.15, 0.75]]


RES, MPP = 513, 24.0


EXT = (RES - 1) * MPP


def C(eng, _tool, **a):
    return call_tool(eng, _tool, a)


def mk(tmp_path, base=60, rise=120, res=RES, mpp=MPP) -> Engine:
    eng = Engine(tmp_path, new_project(res, mpp))
    C(eng, "add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": base, "fill": {"type": "dome", "rise_m": rise}})
    return eng


def m(nx, ny, ext=EXT):
    return [nx * ext, (1 - ny) * ext]


def sha(a):
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


def _zone(eng, name, fill, op="extrude", h=40):
    C(eng, "add_layer", type="zone", name=name, points=[[0.3, 0.3], [0.7, 0.3], [0.7, 0.7], [0.3, 0.7]],
      props={"op": op, "height_m": h, "edges": {"default": {"type": "smooth", "width_m": 400}}, "fill": fill})


def _river(eng, name="R", pts=None, **props):
    pts = pts or [m(0.5, 0.4), m(0.52, 0.55), m(0.45, 0.7), m(0.48, 0.8), m(0.48, 0.97)]
    nodes = [{"id": f"n{i + 1}", "x": x, "y": y} for i, (x, y) in enumerate(pts)]
    links = [[nodes[i]["id"], nodes[i + 1]["id"]] for i in range(len(nodes) - 1)]
    p = {"kind": "river", "nodes": nodes, "links": links, "defaults": {"channel_width_m": 40, "depth_m": 8}}
    p.update(props)
    C(eng, "add_layer", type="network", name=name, props=p)


ISLAND_PTS = [[0.15, 0.5], [0.3, 0.2], [0.6, 0.12], [0.85, 0.4], [0.82, 0.75], [0.5, 0.88], [0.25, 0.78]]


CORE_RES, CORE_MPP = 513, 16.0  # 8192 m map


def mk_core(tmp_path: Path, zones: bool = True) -> Engine:
    eng = Engine(tmp_path)
    C(eng, "project", action="new", args={"resolution": CORE_RES, "metres_per_pixel": CORE_MPP, "name": "t"})
    C(eng, "add_layer", type="island", name="Island", points=ISLAND_PTS, shape_kind="spline")
    if zones:
        C(eng, "add_layer", type="zone", name="Hill", points=[[0.35, 0.35], [0.55, 0.35], [0.55, 0.55], [0.35, 0.55]],
          props={"op": "extrude", "height_m": 120, "edges": {"default": {"type": "smooth", "width_m": 400}}})
        C(eng, "add_layer", type="zone", name="Mesa", points=[[0.6, 0.5], [0.75, 0.5], [0.75, 0.65], [0.6, 0.65]],
          props={"op": "extrude", "height_m": 200, "edges": {"default": {"type": "cliff", "width_m": 300}}})
    return eng


def ev_height(eng: Engine) -> np.ndarray:
    return eng.evaluation().height
