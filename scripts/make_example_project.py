r"""Build the example project that ships with the release: a small island made from scratch through the public tools.

    python scripts\make_example_project.py        writes examples\example_island.rl.json

It uses the same recipe as the golden fixture (island, mountain massif, mesa, foothills, a knoll, a river, a ridge, spots, a painted meadow, dunes) at a larger size. Open it in the editor
with File > Open. Nothing in it is personal.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from ridgelifter import arg_rules  # noqa: E402

arg_rules.STRICT = False  # the golden recipe predates the rule that every position names its space
import make_golden_fixture as GF  # noqa: E402

OUT = REPO / "examples" / "example_island.rl.json"


def tidy(eng) -> None:
    """The golden recipe has a river that starts inside the mountains and a dune crest a little too tall for its spacing. An example that ships should open with no warnings."""
    from ridgelifter.tools import call_tool

    def C(tool: str, **a):
        return call_tool(eng, tool, a)

    for nid in ("n1", "n2"):  # the river rises at the foot of the massif, not inside it
        C("remove_item", layer="River", path=f"nodes[{nid}]")
    C("update_layer", layer="Dunes", changes={"max_height_ratio": 0.25})
    C("update_layer", layer="Foothills", changes={"combine": "over"})


def main() -> int:
    GF.RES, GF.MPP = 1009, 12.0
    GF.EXT = (GF.RES - 1) * GF.MPP
    with tempfile.TemporaryDirectory(prefix="ridgelifter_example_") as d:
        eng = GF.build(Path(d))
        tidy(eng)
        eng.evaluation()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        eng.save(OUT, True)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
