"""Calibration heightmap for the UE 5.8 Mesh Terrain "Import Heightmap" tool.

The tool's settings are Mesh Size (X, Y, Z in cm) and Mesh Resolution, and
Epic does not document how a 16-bit pixel becomes a height, where the mesh is
placed, or which way the image rows run. This writes a 129 x 129 16-bit PNG
(the same encoder export.py uses) with four flat blocks of known value, one
per quadrant, on a 0 background:

    NW (top-left of the image)      65535   (1.00)
    NE (top-right)                  49152   (0.75)
    SW (bottom-left)                32768   (0.50)
    SE (bottom-right)               16384   (0.25)

Import it with Sections Generation = Explicit, 2 x 2, Mesh Size 12800 x 12800
x 10000, Mesh Resolution 128 x 128. Each section's bounds then give one
quadrant's top height, which pins down: height = f(pixel value, Size.Z) (4
points -> linearity and offset), image row/column -> world X/Y orientation,
and the XY placement/extent. See 5.3a section 8 (Export to Unreal).

    python scripts/make_meshterrain_calibration.py   -> out/ue_calibration/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N = 129
BLOCKS = {  # name: (row slice, col slice, value)
    "NW": (slice(8, 57), slice(8, 57), 65535),
    "NE": (slice(8, 57), slice(72, 121), 49152),
    "SW": (slice(72, 121), slice(8, 57), 32768),
    "SE": (slice(72, 121), slice(72, 121), 16384),
}
SETTINGS = {"mesh_size_cm": [12800, 12800, 10000], "mesh_resolution": [128, 128],
            "sections_generation": "Explicit", "sections_resolution": [2, 2]}


def build() -> np.ndarray:
    img = np.zeros((N, N), dtype=np.uint16)
    for rs, cs, v in BLOCKS.values():
        img[rs, cs] = v
    return img


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    img = build()
    Image.fromarray(img).save(out_dir / "calib_meshterrain.png")
    (out_dir / "calib_meshterrain.json").write_text(json.dumps(
        {"size_px": N, "blocks": {k: {"rows": [r.start, r.stop - 1], "cols": [c.start, c.stop - 1], "value": v}
                                  for k, (r, c, v) in BLOCKS.items()},
         "import_settings": SETTINGS}, indent=2))
    print("wrote", out_dir / "calib_meshterrain.png")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "out" / "ue_calibration")
