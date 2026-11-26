"""The tool layer: the 28 public tools. Importing this module registers them, in this order, in `toolkit.TOOLS`.

Every tool is a verb with an action or kind argument and lives in one domain module (`tools_project`, `tools_layers`, `tools_items`, `tools_make`, `tools_view`, `tools_check`, `tools_markup`,
`tools_flow`); each only translates its arguments and calls the operations of the `*_ops` modules. The HTTP API, the editor and the MCP server all go through `toolkit.call_tool`.
Rule: a new feature adds a layer type, a field, an item list or a `generate` / `render` / `sample` / `check` kind, never a tool.

Two more tools are registered but not listed for the agent, on purpose: `set_agent_limits` (an agent must not be able to widen its own limits) and `layer_geometry` (the whole-project
geometry the editor draws from in one call).
"""

from __future__ import annotations

from ridgelifter import tools_check, tools_flow, tools_items, tools_layers, tools_make, tools_markup, tools_project, tools_view
from ridgelifter.dispatch import call_tool
from ridgelifter.toolkit import TOOLS, ImageResult, ToolSpec

PUBLIC = (
    "project", "schema", "history", "list_layers", "get_layer", "add_layer", "update_layer", "remove_layer", "add_item", "update_item", "remove_item", "edit_graph", "weld",
    "derive_shape", "adjust_heights", "generate", "align", "render", "sample", "views", "check", "markup", "batch", "variants", "status", "lock", "export", "job",
)

for _n, _s in TOOLS.items():
    _s.public = _n in PUBLIC

__all__ = ["PUBLIC", "TOOLS", "ImageResult", "ToolSpec", "call_tool", "tools_check", "tools_flow", "tools_items", "tools_layers", "tools_make", "tools_markup", "tools_project", "tools_view"]
