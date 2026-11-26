export type XY = [number, number];

export interface Layer {
  id: string;
  name: string;
  type: "island" | "zone" | string;
  visible: boolean;
  locked: boolean;
  group: string | null;
  notes: string;
  shape: { kind: "polygon" | "spline" | "derived"; points?: XY[]; holes?: XY[][]; op?: string; parents?: string[]; distance_m?: number; factor?: number };
  [k: string]: any;
}

export interface Project {
  world: { resolution: number; metres_per_pixel: number; sea_level_m: number; max_elevation_m: number; seed: number; sea?: boolean; border?: { width_m: number; mode: string; height_m: number | null; feather_m: number } };
  layers: Layer[];
  views: SavedView[];
  meta: { name?: string; [k: string]: unknown };
}

export interface Geometry {
  id: string;
  name: string;
  type: string;
  visible: boolean;
  locked: boolean;
  group: string | null;
  kind: "polygon" | "spline" | "derived" | "cell" | "partition" | "hill" | "river" | "canyon" | "path" | "ridge" | "line" | "spots" | "shore" | "mesh";
  problem: string | null;
  control: XY[] | null;
  vids?: string[]; // v5: stable vertex ids, parallel to control
  vtops?: (number | null)[] | null; // v5: per-vertex heights when the zone's top is 'vertices'
  welds?: (string | null)[]; // v5: the weld id of each merged vertex
  top_mode?: string;
  lock_by?: string | null;
  holes: XY[][];
  outline: XY[];
  outline_edge_ids: number[];
  outline_holes: XY[][];
  n_edges: number;
  // hill
  center?: XY;
  radius_m?: number;
  semi_major_m?: number;
  axis?: XY;
  elongation_eff?: number;
  // network
  nodes?: { id: string; x: number; y: number; [k: string]: any }[];
  links?: [string, string][];
  polylines?: { link: [string, string]; points: XY[] }[];
  // partition
  lines?: { id: string; points: XY[] }[];
  cells?: { label: string | null; point: XY | null; zone: string | null; area_km2: number; outline: XY[] }[];
  orphans?: string[];
  snap_m?: number;
  // ridge (v5 W2)
  crest_lines?: XY[][];
  foot_lines?: XY[][];
  defaults?: { [k: string]: any };
  // line (v6 X4)
  line_kind?: "valley" | "cliff";
  line_chains?: XY[][];
  // spots / shore
  points?: { id: string; x: number; y: number; height_m: number; radius_m: number; mode: string }[];
  segments?: any[];
  // paint
  strokes?: { points: XY[]; radius_m: number; hardness: number }[];
  // dunes (v6 X1)
  wind?: { at: XY; toward_deg: number } | null;
  grow?: { bbox: [number, number, number, number]; n: number; s: number[][] } | null;
  grow_line?: XY[];
  // dunes (v6.1): the traced crest lines (the sand-body numbers are on the layer)
  crests?: { chain: string[]; points: XY[]; generated: boolean; length_m: number; h_max: number }[];
  // deck (v8 C2): a virtual object (bridge, platform, building) the terrain is checked against
  form?: "slab" | "mesh";
  deck_kind?: string;
  thickness_m?: number;
  top_heights?: (number | null)[];
  control_tops?: (number | null)[];
  contact?: string;
  clearance_min_m?: number;
  opaque?: boolean;
  mesh?: { positions: number[][]; index: number[][]; thinned: boolean; triangles: number };
}

export interface Warning {
  code: string;
  severity: string;
  message: string;
  layer: string | null;
  x_m: number;
  y_m: number;
}

export interface HistoryEntry {
  id: string;
  seq: number;
  epoch: number;
  time: number;
  who: string;
  tool: string;
  reason: string | null;
  summary: string;
  layers: string[];
  undoes: string | null;
  undone?: boolean;
}

export interface ActivityLine {
  kind: "edit" | "status" | "project";
  time: number;
  who: string;
  text: string;
  reason?: string | null;
  layers?: string[];
  id?: string;
}

export interface Schema {
  layer_types: string[];
  anchors?: string[];
  markup_palette?: { name: string; hex: string }[];
  shape_kinds: string[];
  derive_ops: string[];
  ops: string[];
  height_modes: string[];
  combines: string[];
  default_combine: Record<string, string | null>;
  fills: Record<string, Record<string, unknown>>;
  fills_later?: string[];
  dome_profiles: string[];
  hill_profiles: Record<string, Record<string, unknown>>;
  network: { kinds: string[]; defaults: Record<string, Record<string, any>>; channel_shapes: string[]; bank_shapes: string[]; approach_shapes: string[]; path_modes: string[]; node_fields: Record<string, string[]> };
  paint: { surfaces: string[]; surface_ids: Record<string, number>; rule_fields: Record<string, number | null> };
  detail: Record<string, Record<string, { default: number | boolean; min?: number; max?: number; step?: number }>>;
  edge_profiles: Record<string, Record<string, unknown>>;
  coast_profiles: Record<string, Record<string, unknown>>;
  world_defaults: Record<string, unknown>;
  /** per layer type (v7 E15): tools for a selected layer of it, tools that create one, and the Add-menu group */
  layer_tools: Record<string, { tools: string[]; creates: string[]; group: string }>;
}

export interface MarkupItem {
  id: string;
  kind: "pen" | "line" | "arrow" | "polygon" | "text" | "pin";
  points: XY[];
  text: string;
  label: string;
  status: "open" | "acknowledged" | "done";
  author: string;
  reply: string;
  thread: { who: string; text: string; time: number }[];
  props: Record<string, unknown>;
  created: number;
  colour?: string;
  drawn_on?: { reference: string; basis: string } | null;
}

export interface Camera3D {
  azimuth_deg: number;
  elevation_deg: number;
  distance: number;
  vert_exag: number;
}

export interface SavedView {
  id: string;
  name: string;
  kind: "2d" | "3d";
  view: string;
  final: boolean;
  region_m: [number, number, number, number] | null;
  camera: Camera3D;
  layers: string[] | null;
  overlays: { outlines: boolean; edge_numbers: boolean; grid: boolean; warnings: boolean; markup: boolean; highlight: string | null; contours_m: number | null; ghost?: "build" | "mesh" | "both" };
  colour: "surface" | "height";
  notes: string;
  author: string;
}

export interface VariantRec {
  id: string;
  name: string;
  ops: { tool: string; args: Record<string, unknown> }[];
  peak_m?: number;
  land_percent?: number;
  warnings?: string[];
  summary?: string[];
  error?: string;
}
export interface VariantSet {
  id: string;
  created: number;
  base_version: number;
  stale: boolean;
  view: string;
  variants: VariantRec[];
}
