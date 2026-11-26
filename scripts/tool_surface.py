r"""The MCP tool surface as data (v6.2 S0, 5.3d section 2.2).

    python scripts\tool_surface.py            print the current surface and compare it with tests\golden\tools.json
    python scripts\tool_surface.py --update   rewrite tests\golden\tools.json (do this in the same commit as an intended change, and say why in the message)

`tests/test_tool_surface.py` fails on any difference, so a tool is only added, removed or renamed on purpose. The totals (characters of names, signatures and descriptions) are how
5.3c section 0 measured the 122,614 characters that v6.2 brings down to 32,000.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
GOLDEN = REPO / "tests" / "golden" / "tools.json"


def surface() -> dict:
    from ridgelifter import tools as T

    tools = {}
    chars = 0
    for name in sorted(T.TOOLS):
        spec = T.TOOLS[name]
        if not spec.public:
            continue  # the surface is what the agent sees; the internal names are checked by the equivalence tests
        params = [{"name": p.name, "default": None if p.default is p.empty else repr(p.default), "annotation": None if p.annotation is p.empty else str(p.annotation)} for p in spec.signature.parameters.values()]
        tools[name] = {"kind": spec.kind, "params": params}
        chars += len(name) + len(str(spec.signature)) + len(spec.doc)
    return {"count": len(tools), "characters": chars, "tools": tools}


def main() -> int:
    cur = surface()
    if "--update" in sys.argv:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN}: {cur['count']} tools, {cur['characters']:,} characters")
        return 0
    print(f"{cur['count']} tools, {cur['characters']:,} characters of names, signatures and descriptions")
    if not GOLDEN.exists():
        print("no golden file yet: run with --update")
        return 1
    old = json.loads(GOLDEN.read_text(encoding="utf-8"))
    a, b = set(old["tools"]), set(cur["tools"])
    for n in sorted(a - b):
        print("removed:", n)
    for n in sorted(b - a):
        print("added:", n)
    for n in sorted(a & b):
        if old["tools"][n] != cur["tools"][n]:
            print("changed:", n)
    return 0 if old["tools"] == cur["tools"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
