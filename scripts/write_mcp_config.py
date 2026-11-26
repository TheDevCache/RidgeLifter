"""Write mcp_config.json: the block an MCP client (Claude Desktop, Claude Code, ...) needs to start RidgeLifter's tools.

    python scripts/write_mcp_config.py            # uses the Python running this script

The file is written with json.dumps, so a Windows path comes out with its backslashes escaped (a hand-typed one is the usual way a client's JSON ends up broken).
Copy the "ridgelifter" entry into the client's own settings: for Claude Desktop that is its claude_desktop_config.json, under "mcpServers".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]


def config(python: str | None = None) -> dict:
    return {"mcpServers": {"ridgelifter": {"command": str(python or sys.executable), "args": [str(CODE / "ridgelifter" / "mcp_server.py")]}}}


def main() -> int:
    out = CODE / "mcp_config.json"
    out.write_text(json.dumps(config(), indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    print('Copy its "ridgelifter" entry into your MCP client\'s settings (Claude Desktop: claude_desktop_config.json, under "mcpServers"), then restart the client.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
