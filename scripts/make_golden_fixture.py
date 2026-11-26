r"""Build the golden-output fixture project (v6.2): a small, deterministic island that uses every layer type the golden check should cover.

    python scripts\make_golden_fixture.py        writes tests\golden\projects\fixture_island.rl.json

The project is made only through the public engine calls, so it is always in the current format. It is not a real map: it exists so that a change to the terrain code that moves any
height, mask or export value is caught by golden_check.bat. Run golden_record.bat afterwards to store its hashes. Nothing in it is personal.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from ridgelifter.engine import Engine  # noqa: E402
from ridgelifter.model import new_project  # noqa: E402
from ridgelifter.tools import call_tool  # noqa: E402

RES, MPP = 513, 24.0
EXT = (RES - 1) * MPP
OUT = REPO / "tests" / "golden" / "projects" / "fixture_island.rl.json"
def fl(pts: list) -> list:
    """The points were written with y pointing down the picture; norm has y north since v7.1, so flip them (the terrain is unchanged)."""
    return [[x, round(1.0 - y, 6)] for x, y in pts]


ISLAND = fl([[0.1, 0.3], [0.3, 0.1], [0.7, 0.1], [0.92, 0.35], [0.85, 0.8], [0.5, 0.92], [0.15, 0.75]])

from ridgelifter.toolkit import invoke
from ridgelifter.ridge_ops import add_ridge
from ridgelifter.paint_ops import paint_polygon


def m(nx: float, ny: float) -> list[float]:
    return [nx * EXT, (1 - ny) * EXT]


def build(workdir: Path) -> Engine:
    eng = Engine(workdir, new_project(RES, MPP))

    def C(tool: str, **a):
        return call_tool(eng, tool, a)

    C("add_layer", type="island", name="Isle", points=ISLAND, shape_kind="spline", props={"base_height_m": 40, "fill": {"type": "dome", "rise_m": 90}})
    C("add_layer", type="zone", name="Massif", points=fl([[0.3, 0.3], [0.62, 0.3], [0.62, 0.55], [0.3, 0.55]]),
      props={"op": "extrude", "height_m": 30, "edges": {"default": {"type": "smooth", "width_m": 400}}, "fill": {"type": "mountain", "rise_m": 420, "peak_count": 4, "spine": [m(0.34, 0.42), m(0.58, 0.42)]}})
    C("add_layer", type="zone", name="Mesa", points=fl([[0.66, 0.5], [0.8, 0.5], [0.8, 0.66], [0.66, 0.66]]),
      props={"op": "extrude", "height_m": 120, "edges": {"default": {"type": "cliff", "width_m": 300}}})
    C("add_layer", type="zone", name="Foothills", points=fl([[0.18, 0.5], [0.34, 0.5], [0.34, 0.74], [0.18, 0.74]]),
      props={"op": "extrude", "height_m": 10, "edges": {"default": {"type": "smooth", "width_m": 300}}, "fill": {"type": "hills", "density": 4.0}})
    C("add_layer", type="hill", name="Knoll", points=[m(0.52, 0.72)], space="m", props={"radius_m": 500, "height_m": 90, "height_mode": "relative", "profile": {"type": "gaussian"}})
    nodes = [{"id": f"n{i + 1}", "x": x, "y": y} for i, (x, y) in enumerate([m(0.46, 0.34), m(0.48, 0.5), m(0.42, 0.68), m(0.44, 0.82), m(0.44, 0.97)])]
    links = [[nodes[i]["id"], nodes[i + 1]["id"]] for i in range(len(nodes) - 1)]
    C("add_layer", type="network", name="River", props={"kind": "river", "nodes": nodes, "links": links, "defaults": {"channel_width_m": 40, "depth_m": 8}})
    invoke(add_ridge, eng, name="Spine", points=[[*m(0.36, 0.38), 260], [*m(0.5, 0.4), 320], [*m(0.6, 0.38), 240]], space="m")
    C("add_layer", type="spots", name="Spots")
    C("add_item", layer="Spots", list_name="spots", item={"x": 0.5, "y": 0.4, "height_m": 70.0, "radius_m": 200.0})
    invoke(paint_polygon, eng, name="Grass", points=[m(0.2, 0.55), m(0.4, 0.55), m(0.4, 0.7), m(0.2, 0.7)], space="m", surface="grass")
    C("add_layer", type="dunes", name="Dunes", points=[m(0.55, 0.78), m(0.85, 0.78), m(0.85, 0.92), m(0.55, 0.92)], space="m", props={"height_m": [8.0, 60.0], "grow_distance_m": 2000.0})
    C("generate", kind="dune_crests", layer="Dunes", args={})
    return eng


def main() -> int:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="ridgelifter_fixture_") as d:
        eng = build(Path(d))
        eng.evaluation()  # fails here, not later in the golden check, if the project does not evaluate
        OUT.parent.mkdir(parents=True, exist_ok=True)
        eng.save(OUT, True)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes). Next: golden_record.bat")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
