"""Every registered tool is safe to expose over MCP."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ridgelifter.tools import TOOLS


def test_every_tool_is_mcp_safe():
    """No tool returns a bare `str` (the MCP wrapper rejects it) and every tool has a docstring."""
    for name, spec in TOOLS.items():
        ann = spec.signature.return_annotation
        assert ann not in (str, "str"), name
        assert (spec.fn.__doc__ or "").strip(), name
