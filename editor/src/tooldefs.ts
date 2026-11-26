/** The drawing tools of the toolbar: label, key and hint. WHICH tools belong to which layer type is not here: the engine serves it in `schema.layer_tools` (v7 E15). */
import type { Tool } from "./store";

export const TOOLS: { id: Tool; label: string; key: string; title: string }[] = [
  { id: "select", label: "Select", key: "V", title: "select layers and edges, drag handles and shapes (V)" },
  { id: "zone", label: "Zone", key: "Z", title: "draw a zone with straight edges: click points, double-click to finish (Z)" },
  { id: "spline", label: "Curve", key: "S", title: "draw a zone with a smooth outline through the points you click (S)" },
  { id: "freehand", label: "Freehand", key: "Shift+F", title: "draw a smooth zone freehand (Shift+F; plain F fits the map in the window)" },
  { id: "island", label: "Island", key: "I", title: "draw the island's coastline (I)" },
  { id: "hill", label: "Hill", key: "H", title: "click to place a hill; drag its handles to set the size (H)" },
  { id: "river", label: "River", key: "R", title: "draw a river from its source toward the sea: click points, double-click to finish (R)" },
  { id: "path", label: "Path", key: "P", title: "draw a path: click points, double-click to finish (P)" },
  { id: "canyon", label: "Canyon", key: "C", title: "draw a canyon / gorge: click points, double-click to finish (C)" },
  { id: "paint", label: "Paint", key: "A", title: "paint a surface over a polygon: click points, double-click to finish (A)" },
  { id: "brush", label: "Brush", key: "B", title: "paint a surface with a freehand brush stroke (B)" },
  { id: "partition", label: "Border", key: "D", title: "draw region borders: click points, double-click to finish. Borders cut the island into cells you turn into zones that share their edges (D)" },
  { id: "ridge", label: "Ridge", key: "G", title: "draw a ridge: click the tops, double-click to end. Start on an existing node of the selected ridge to fork from it (G)" },
  { id: "valley", label: "Valley", key: "Shift+G", title: "draw a valley: click along its floor, double-click to end. The ground is lowered along the line and rises back to the surroundings either side; set depth, width and section in the properties (Shift+G)" },
  { id: "cliff", label: "Cliff", key: "Shift+C", title: "draw a cliff top: click along the edge, double-click to end. The ground drops on the side set in the properties (default: right of the drawing direction) (Shift+C)" },
  { id: "spot", label: "Spot", key: "T", title: "click to pin the ground to a height at a point; drag it, then set its height and radius (T)" },
  { id: "dunes", label: "Dunes", key: "Shift+D", title: "draw a dune field: click the corners of its footprint, double-click to finish. Wind, form and the size gradient are set in the properties (Shift+D)" },
  { id: "dunecrest", label: "Dune crest", key: "Shift+K", title: "trace a dune crest on the selected Dunes layer: click along the crest, double-click to end. Start on an existing node to fork from it. The steep slip face falls downwind; set heights in the properties or by typing (Shift+K)" },
  { id: "relief", label: "Relief", key: "Shift+R", title: "draw the area where a guide mesh's relief is brought into the ground: click the corners, double-click to finish. Choose the mesh, band and mode in the properties (Shift+R)" },
  { id: "deck", label: "Deck", key: "Shift+B", title: "draw a deck: a stand-in for a bridge, platform or building that the terrain is checked against, never exported. Click the corners, double-click to finish; set the top height, thickness and clearance in the properties (Shift+B)" },
  { id: "lock", label: "Lock", key: "L", title: "draw an area the agent may not change: click points, double-click to finish. Shown hatched; unlock it in the project panel (L)" },
  { id: "measure", label: "Measure", key: "M", title: "measure a distance, height difference and slope (M)" },
];
