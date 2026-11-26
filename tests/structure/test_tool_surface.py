r"""v6.2 S0 (5.3d section 2.2): the tool surface only changes on purpose. If this fails after an intended change, run `python scripts\tool_surface.py --update` (or
`update_tool_surface.bat`) and commit tests/golden/tools.json with the change, saying why in the message."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import pytest  # noqa: E402

pytest.importorskip("shapely")

import tool_surface  # noqa: E402


def test_the_tool_surface_matches_the_golden_file():
    old = json.loads(tool_surface.GOLDEN.read_text(encoding="utf-8"))
    cur = tool_surface.surface()
    a, b = set(old["tools"]), set(cur["tools"])
    assert not (a - b), f"tools removed: {sorted(a - b)}"
    assert not (b - a), f"tools added: {sorted(b - a)}"
    changed = sorted(n for n in a & b if old["tools"][n] != cur["tools"][n])
    assert not changed, f"tools whose parameters or kind changed: {changed}"
