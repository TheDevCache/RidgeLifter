"""v7 E5: export a project without the editor.

    ridgelifter_export.bat my_island --res 4033 --out out/final --formats r16 tiff32 --tile-size 1009
    python scripts/export_cli.py projects/my_island.rl.json --res 4033

The project is a name (projects/<name>.rl.json) or a path inside the data folder; --out is relative to the data folder too. It prints the export's
result as JSON and exits 0, or prints the error and exits 1. The same heightmap the editor's Export gives (same code, same project, same seed).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", help="project name or path (projects/<name>.rl.json)")
    ap.add_argument("--out", help="output folder (default out/export under the data folder)")
    ap.add_argument("--res", type=int, help="export resolution in samples (4033 for the final bake); default: the project's own")
    ap.add_argument("--formats", nargs="*", default=None, help="extra heightmap formats: r16 tiff32 obj")
    ap.add_argument("--tile-size", type=int, help="also write tiles of this many samples with shared edges")
    ap.add_argument("--mesh-step", type=int, default=4, help="obj: every n-th sample")
    ap.add_argument("--no-project", action="store_true", help="do not copy the project file into the export")
    ap.add_argument("--root", help="the data folder (default: RIDGELIFTER_ROOT, then data_root.txt, then the code folder)")
    a = ap.parse_args(argv)
    from ridgelifter.kernel import ModelError
    from ridgelifter.tools import call_tool
    from ridgelifter.launch import build_engine

    try:
        eng = build_engine(a.project, Path(a.root) if a.root else None)
        out = call_tool(eng, "export", {"out_dir": a.out, "resolution": a.res, "include_project": not a.no_project, "formats": a.formats, "tile_size": a.tile_size, "mesh_step": a.mesh_step})
    except (ModelError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
