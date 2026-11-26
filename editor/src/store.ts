import type { ActivityLine, Camera3D, Geometry, HistoryEntry, Layer, Project, Schema, VariantSet, Warning } from "./types";

export type MarkupTool = "mk_pen" | "mk_line" | "mk_arrow" | "mk_poly" | "mk_text" | "mk_pin" | "mk_erase";
export interface RefPick {
  id: string; // the reference layer being matched
  mode: "pair" | "outline" | "measure";
  img: [number, number] | null; // a picked picture point waiting for its map point
  map: [number, number] | null; // a picked map point waiting for its picture point
  measure: [number, number][]; // picture points of the line being measured
  height: string; // optional height (m) for the next pair; blank = the ground there
  tolerance: number;
  status: string;
}
export type Tool = MarkupTool | "select" | "zone" | "spline" | "freehand" | "island" | "measure" | "hill" | "river" | "path" | "canyon" | "paint" | "brush" | "partition" | "ridge" | "spot" | "lock" | "dunes" | "relief" | "deck" | "valley" | "cliff" | "dunecrest";

export const S = {
  schema: null as Schema | null,
  project: null as Project | null,
  version: 0, // the document version the map was last drawn from
  liveVersion: 0, // the newest version the engine has announced (the lag indicator)
  path: null as string | null,
  unsaved: false, // edits since the last save (the dot after the project name)
  geometry: [] as Geometry[],
  warnings: [] as Warning[],
  history: [] as HistoryEntry[],
  activity: [] as ActivityLine[],
  selected: null as string | null, // layer id
  multi: [] as string[], // v5 2.2: layers picked together (Ctrl/Shift-click in the list); empty = just `selected`
  selectedEdges: [] as number[],
  selectedNode: null as string | null, // node id inside the selected network layer
  selVerts: [] as { lid: string; vid: string; idx: number }[], // v5 2.3: Shift-clicked vertices (any layer) for merge / unmerge
  zipMark: null as { lid: string; edges: number[] } | null, // v5 2.3: edges remembered for 'zip with marked'
  proposals: [] as any[], // v5 2.6: pending agent proposals
  labels: "all" as "all" | "selected" | "none", // v8 A4: which names and notes the map writes (the top bar toggle)
  markupHover: null as string | null, // markup item under the pointer: its text is shown in full
  final: false, // show the finished result (noise, erosion, water) instead of the composition
  paintSurface: "snow" as string,
  brush: { radius_m: 60, hardness: 0.5 },
  tool: "select" as Tool,
  snap: true,
  snapMetres: 60,
  grid: true,
  view: "hillshade" as "hillshade" | "height" | "surface" | "overlap" | "winner",
  layout: "2d" as "2d" | "3d" | "split" | "ref",
  refPick: null as RefPick | null,
  matchRef: null as { id: string; blend: number } | null, // 3D view locked to a solved reference camera
  detail3d: true, // v8 D3: ask for a finer window when the 3D view is zoomed in close
  detail2d: false, // v8 D3: the 2D view's "Detail" toggle: the visible window as a hillshade on a finer grid
  pan3d: { x: 0, z: 0 }, // v8 A3: where the 3D camera looks, in metres from the map's centre (right-drag moves it)
  cam3d: { azimuth_deg: 180, elevation_deg: 35, distance: 1, vert_exag: 1.5 } as Camera3D,
  colour3d: "surface" as "surface" | "height",
  ghost: "build" as "build" | "mesh" | "both", // v5 W2: which of the build and the guide mesh the 3D view shows
  variants: [] as VariantSet[],
  markupFocus: null as string | null, // markup item id highlighted on the map
  markupColour: "#ff3b6b", // colour of the next markup stroke
  eraserPx: 14, // eraser radius on screen
  layerTab: "terrain" as "terrain" | "markup", // the layers panel tab
  connected: false,
  flash: new Map<string, number>(), // layer id -> time (ms) the flash started
  undoStack: [] as string[], // my own history ids, newest last
  redoStack: [] as string[],
  busy: 0,
};

type Listener = (what: Set<string>) => void;
const listeners: Listener[] = [];
let queued = new Set<string>();
let scheduled = false;

export function onChange(fn: Listener): void {
  listeners.push(fn);
}

/** Tell every panel that these parts of the state changed (coalesced into one animation frame). */
export function changed(...what: string[]): void {
  what.forEach((w) => queued.add(w));
  if (scheduled) return;
  scheduled = true;
  requestAnimationFrame(() => {
    scheduled = false;
    const q = queued;
    queued = new Set();
    for (const fn of listeners) fn(q);
  });
}

export function layerById(id: string | null): Layer | undefined {
  return id ? S.project?.layers.find((l) => l.id === id) : undefined;
}
export function layerByName(name: string): Layer | undefined {
  return S.project?.layers.find((l) => l.name === name);
}
export function extentM(): number {
  const w = S.project?.world;
  return w ? (w.resolution - 1) * w.metres_per_pixel : 1;
}

export const PALETTE = [
  [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48], [145, 30, 180], [70, 240, 240], [240, 50, 230],
  [210, 245, 60], [250, 190, 212], [0, 128, 128], [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195],
];
export function colourOf(layerId: string, alpha = 1): string {
  const i = S.project?.layers.findIndex((l) => l.id === layerId) ?? 0;
  const c = PALETTE[(i < 0 ? 0 : i) % PALETTE.length];
  return `rgba(${c[0]},${c[1]},${c[2]},${alpha})`;
}
