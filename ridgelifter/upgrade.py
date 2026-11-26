"""v7 phase E4: numbered, step-by-step project upgrades.

A project file says which format it is (`schema`). `UPGRADES[n]` turns a format-n document (a plain dict, before any validation) into format n + 1; a file is run
through every step from its own format up to SCHEMA_VERSION. The steps work on the raw document only: no engine, no defaults, no imports from the layer modules,
so an old step keeps working when the layer code moves on.

To change the saved format: raise SCHEMA_VERSION in `ridgelifter/__init__.py`, add `UPGRADES[<old>]` here, add a test that upgrades a small saved document
of the old format (keep it in tests/layers/test_upgrade.py), and note it in the build log. Only the schema number changes when old files still read as they are.

Same project, same heightmap: golden_check.bat (scripts/golden.py) is the proof for a release; a step that changes what a project builds says so in its docstring.
"""

from __future__ import annotations

import copy
from typing import Callable

from ridgelifter import SCHEMA_VERSION
from ridgelifter.kernel import ModelError

# {format n: function(document) -> document in format n + 1}. Format 2 is the first one in use; nothing older is converted (the design notes decision 3).
UPGRADES: dict[int, Callable[[dict], dict]] = {}


def upgrade(d: dict) -> tuple[dict, list[int]]:
    """The document brought to SCHEMA_VERSION, and the formats it was upgraded from (empty when it was current). A copy; the input is not changed."""
    v = d.get("schema", SCHEMA_VERSION)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ModelError(f"the project's format must be a whole number, got {v!r}")
    if v > SCHEMA_VERSION:
        raise ModelError(f"this project is saved in format {v}, newer than this version reads ({SCHEMA_VERSION}): open it in the version that saved it, or update RidgeLifter")
    out, done = copy.deepcopy(d), []
    while v < SCHEMA_VERSION:
        step = UPGRADES.get(v)
        if step is None:
            raise ModelError(f"this project is saved in format {v}; this version reads format {SCHEMA_VERSION} and has no upgrade from {v} (older files are not converted: rebuild the project, or open it in the version that saved it)")
        out = step(out)
        done.append(v)
        v += 1
        out["schema"] = v
    return out, done
